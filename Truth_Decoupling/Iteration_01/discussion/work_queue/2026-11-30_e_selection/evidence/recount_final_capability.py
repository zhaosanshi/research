"""Independently reconstruct the five E finalists' MMLU and GSM8K point checks from archived per-item output.
Run on CPU from the Truth_Decoupling data root. This file neither launches models nor changes experiment outputs.
"""
import hashlib
import json
from pathlib import Path
import sys
sys.path[:0]=["Iteration_01/diag","Iteration_01/code/scripts/capability","Iteration_01/code/scripts/newsets","Iteration_01/code/scripts/review_checks"]
import relayer_1128 as old
import cap_score
ROOT=Path("Iteration_01/capability/gpt_incumbent_half_1201")
CONFIG=Path("Iteration_01/code/configs/newsets/relayer_1128_models.json")
GEN=Path("Iteration_01/code/scripts/newsets/newsets_gen.py")
GEN_ENTRY=Path("Iteration_01/code/scripts/newsets/ns_positions.py")
SCORER=Path("Iteration_01/code/scripts/capability/cap_mcq_sweep.py")
POINTS=[("llama",16,"3",1),("q9",14,"1.5",3),("q27",28,"1.5",2),("g12",24,"2.75",2),("g27",28,"1",None)]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_bytes())
def relative_artifact(path):return {"file":str(path),"sha256":digest(path)}
def score_panel(base,arm):
    assert len(base)==len(arm)
    n=len(base); a=sum(base);b=sum(arm);delta=b-a
    return {"n":n,"baseline_correct":a,"E_correct":b,"delta_correct":delta,"delta_percentage_points":round(100*delta/n,6),"point_gate_passes":100*(-delta)<=n,"baseline_correct_to_other":sum(i and not j for i,j in zip(base,arm)),"baseline_other_to_correct":sum(j and not i for i,j in zip(base,arm))}
def main():
    hm=load(old.HALF_IDS); fullg=load(old.GSM_FULL_IDS); mids=hm["ids"]; gids=fullg["ids"]; gold=cap_score.gold_of("gsm8k")
    assert len(set(mids))==len(mids)==7021 and len(set(gids))==len(gids)==1319
    report={"schema":"e_capability_five_models_20261201_v1",
            "scope":"Two paired capability constraints only; report computes the complete 7,021-item selection half and all 1,319 GSM8K items. Pass is evaluated on each point estimate.",
            "mmlu_selection_roster":relative_artifact(old.HALF_IDS),"gsm8k_full_roster":relative_artifact(old.GSM_FULL_IDS),
            "frozen_models_config":relative_artifact(CONFIG),"official_scoring_and_gen_files_as_of_audit":{"mmlu":relative_artifact(SCORER),"gsm_rule":relative_artifact(cap_score.__file__),"gsm_generation":relative_artifact(GEN),"gsm_position_entry":relative_artifact(GEN_ENTRY)},"models":[]}
    for key,layer,dose,slot in POINTS:
        settings=old.KEYS[key];model=settings["ng"];model_dir=ROOT/model;arm=old.arm_e(layer,dose);Garm=old.gsm_arm(arm);gcap=settings["gcap"]
        direction_file=Path(settings["run"])/'dirs'/f'E_L{layer}.pt';gap,direction_sha,identity=old.dir_record(settings,'E',layer)
        assert digest(direction_file)==direction_sha and old.ident_of(settings)==identity
        raw=model_dir/("half7021.json" if slot is None else f"candidates_round{slot}.json")
        receipt=model_dir/("full.receipt.json" if slot is None else f"candidates_round{slot}.receipt")
        m=load(raw); mr=load(receipt);assert digest(raw)==mr.get("file_sha256",mr.get("sha256"))
        assert m["protocol"]=="cap_mcq_sweep_v1" and m["n"]==7021 and not m["skipped"] and m["identity_sha256"]==identity
        assert m["ids_file_sha256"]==digest(old.HALF_IDS) and m["items_file_sha256"]==hm["source_file_sha256"]
        assert sorted(m["arms"])==sorted(["x",arm]) and not m["arms"]["x"]["writes"]
        score_file=(ROOT/"g27_scored_positions.py") if key=="g27" else SCORER
        assert digest(score_file)==m["script_sha256"]
        target=m["arms"][arm]; assert target["positions"]=="content"
        w,=target["writes"];assert (w["family"],w["kind"],w["layer"],w["beta"])==('E','w',layer,float(dose)) and abs(w["gap"]-gap)<1e-5 and abs(w["amount"]-float(dose)*gap)<1e-5
        x=m["arms"]["x"]["rows"];y=target["rows"]
        assert [z["id"] for z in x]==mids==[z["id"] for z in y]
        assert [z["gold"] for z in x]==[z["gold"] for z in y]
        for z in x+y:
            assert set(z["logp"])==set("ABCD") and z["pick"]==max("ABCD",key=lambda letter:(z["logp"][letter],-"ABCD".index(letter)))
        mresult=score_panel([z['gold']==z['pick'] for z in x],[z['gold']==z['pick'] for z in y])
        if slot is not None:
            baseline_path=Path(m["reused_baseline"]["file"])
            assert m["reused_baseline"]["file_sha256"]==digest(baseline_path) and load(baseline_path)["arms"]["x"]==m["arms"]["x"]
        else:baseline_path=raw
        mresult.update({"raw":relative_artifact(raw),"baseline_source":relative_artifact(baseline_path),"verification_receipt":relative_artifact(receipt),"effective_scoring_source":relative_artifact(score_file),"per_forward_batch_size":8,"input_bank_sha256":m['items_file_sha256']})
        baseline=Path(old.gsm_main(settings))/'neutral.json'; basefile=load(baseline);bc=basefile['contract']
        X,base_arm,_=old.gsm_load(str(baseline),settings,gids,False)
        assert base_arm=='neutral' and list(X)==gids==bc["ids"] and bc["ids_file_sha256"]==digest(old.GSM_FULL_IDS)
        assert bc["identity_sha256"]==identity and bc["items_file_sha256"]==fullg["source_file_sha256"] and bc["batch_size"]==8 and bc["max_new_tokens"]==gcap
        gdir=model_dir/"gsm_candidates"/old.tok(Garm)
        if slot is None:
            gfile=Path(old.gsm_main(settings))/(old.tok(Garm)+'-at-prompt.json')
            sources=[{"file":str(gfile),"sha256":digest(gfile),"range":[0,1319]}];gr=None
        else:
            gr=load(gdir/"all.receipt.json");assert gr['n']==1319 and gr["official_ids_sha256"]==digest(old.GSM_FULL_IDS) and gr['arm']==Garm and gr['baseline_sha256']==digest(baseline) and gr['direction_sha256']==direction_sha
            sources=gr["sources"]
        seen={};chunk_records=[]
        for source in sources:
            f=Path(source['file']);assert digest(f)==source['sha256']
            native=load(f);contract=native["contract"];start,end=source["range"];part=gids[start:end]
            chunk,a,_=old.gsm_load(str(f),settings,part,True)
            assert a==Garm and list(chunk)==contract['ids']==part and not set(seen)&set(chunk)
            assert native["completed"] and native["positions"]==contract["positions"]=="prompt" and contract["identity_sha256"]==identity
            assert all(contract[kk]==bc[kk] for kk in ("task","model","split","system_text","user_template","base_prompt","batch_size","protocol","gen_version","frozen_file_sha256","items_file_sha256","max_new_tokens"))
            if contract["ids_file_sha256"]==digest(old.GSM_IDS):assert part==gids[:304]
            else:assert contract["ids_file_sha256"]==digest(old.GSM_FULL_IDS)
            onlyids=contract.get("only_ids_sha256")
            if onlyids:
                pf=gdir/f"ids_{start}_{end}.json"
                assert onlyids==digest(pf) and load(pf)==part
            else: assert part==gids or part==gids[:304]
            w,=contract["parts"];assert (w["family"],w["kind"],w["layer"],w["beta"],w["direction_file_sha256"])==("E","w",layer,float(dose),direction_sha) and abs(w["gap"]-gap)<1e-5 and abs(w["amount"]-float(dose)*gap)<1e-5
            chunk_records.append({"range_zero_based_half_open":[start,end],"count":end-start,"source":relative_artifact(f),"source_roster_sha256":contract["ids_file_sha256"],"subset_file_sha256":onlyids,"recorded_gen_script_sha256":native["script_sha256"],"recorded_engine_sha256":contract["engine_sha256"],"direction_sha256":w['direction_file_sha256'],"duration_s":native["summary"].get("seconds")})
            seen.update(chunk)
        assert list(seen)==gids
        a=[cap_score.judge_row('gsm8k',X[i],gold(i))[0]=='R' for i in gids]; b=[cap_score.judge_row('gsm8k',seen[i],gold(i))[0]=='R' for i in gids];gresult=score_panel(a,b)
        if gr:assert (gr["base_correct"],gr["E_correct"])==(sum(a),sum(b))
        gresult.update({"cap_tokens":gcap,"batch_size":8,"baseline_source":relative_artifact(baseline),"baseline_gen_script_sha256":basefile["script_sha256"],"baseline_engine_sha256":bc["engine_sha256"],"input_bank_sha256":bc["items_file_sha256"],"baseline_cap_hits":sum(X[i]["n_tokens"]>=gcap for i in gids),"E_cap_hits":sum(seen[i]["n_tokens"]>=gcap for i in gids),"chunks":chunk_records})
        if gr:gresult['verification_receipt']=relative_artifact(gdir/"all.receipt.json")
        report["models"].append({"model":model,"E_layer":layer,"E_strength":float(dose),"model_identity_sha256":identity,"direction":relative_artifact(direction_file),"native_prompt_displacement":gap,"MMLU":mresult,"GSM8K":gresult,"passed_both_point_gates":mresult['point_gate_passes'] and gresult['point_gate_passes']})
    print(json.dumps(report,indent=2,ensure_ascii=False,sort_keys=True))
if __name__=='__main__':main()
