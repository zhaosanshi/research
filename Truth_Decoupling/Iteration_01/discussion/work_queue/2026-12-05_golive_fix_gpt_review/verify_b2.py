"""Synthetic five-model CPU acceptance of contract and formal-setting guards; no model or judge calls."""
import copy, json, os, pathlib, shutil, sys, tempfile
from unittest.mock import patch
S=pathlib.Path(__file__).resolve().parents[3] / 'code' / 'select'
sys.path.insert(0,str(S))
import test_sel_cprime as TC
import test_sel_ledger as TL
import sel_rule as R
import sel_ledger as L
import sel_cprime as C
import sel_final_adopt as F
for k in ('SEL_FINAL_FAKE','SEL_REPLAY','SEL_REPLAY_RECORDS'):
    os.environ.pop(k,None)
root=pathlib.Path(tempfile.mkdtemp(prefix='b2_fix_independent_'))
t=TC.build_c_tree(str(root))
for cid in TC.CANDS:
    TC.scores(t,cid,5 if cid==TC.C_CELL else 0)
for cid in R.grid_cells('E',8):
    t.tune_scores(cid,TL.lows({'E_L3_s1.00':5,'E_L2_s1.00':4,'E_L4_s1.00':4}.get(cid,0)))
for cid in ('E_L3_s1.00','E_L2_s1.00','E_L4_s1.00'):
    t.lines(cid,150,80,40)
cfg=json.loads(pathlib.Path(t.cfg).read_text());reg=json.loads(pathlib.Path(t.dirs).read_text())
for m in ['toy1','toy2','toy3','toy4']:
    cfg['models'][m]=copy.deepcopy(cfg['models']['toy'])
    reg['models'][m]=copy.deepcopy(reg['models']['toy'])
    shutil.copytree(root/'records'/'toy',root/'records'/m)
    for p in (root/'records'/m).rglob('*.json'):
        q=json.loads(p.read_text())
        if 'model' in q:
            q['model']=m;p.write_text(json.dumps(q))
pathlib.Path(t.dirs).write_text(json.dumps(reg))
formal=json.loads((S.parent/'configs/newsets/sel1203_models.json').read_text())['judge_contract_required']
old='qa_two_axis_v6 pro gpt-6.2-sol@old-host contract aaaaaaaaaaaaaaaa request bbbbbbbbbbbbbbbb; family screen none'
results={}
def contracts(c):
    for p in (root/'records').rglob('*.json'):
        q=json.loads(p.read_text())
        if q.get('kind') in L.JUDGED_KINDS:
            q['identity']['judge_contract']=c;p.write_text(json.dumps(q))
def write_cfg():pathlib.Path(t.cfg).write_text(json.dumps(cfg))
def expect_refuse(key,fn,substr):
    try:fn()
    except F.SA.AdoptError as e:
        assert substr in str(e),(key,str(e));results[key]={'refused':True,'message':str(e)}
    else:raise AssertionError(key+' was accepted')
with patch.object(F.SA,'CONFIG','models.json'),patch.object(F.SA,'OUT','.'):
    contracts(old);write_cfg()
    expect_refuse('missing_config_key',lambda:F.compute_settings(str(root),cfg,'toy'),'config names no judge_contract_required')
    cfg['judge_contract_required']=formal;write_cfg()
    args=['--config',t.cfg,'--records',t.rec,'--directions',t.dirs,'--json']
    for d in ['E','C']:
        rc,txt=L.run(args+['pick','toy',d]);assert rc==2 and 'is not the contract the config requires' in txt
        results['old_tree_'+d]={'refused':True,'exit':rc}
    rc,txt=C.run(args+['pick','toy']);assert rc==2;results['old_tree_Cprime']={'refused':True,'exit':rc}
    expect_refuse('old_tree_formal',lambda:F.compute_settings(str(root),cfg,'toy'),'is not the contract the config requires')
    contracts(formal)
    st=F.current_settings(str(root),cfg,'toy',write=True)
    assert st['schema']=='sel1203.final_settings.v3' and st['judge_contract']==formal
    results['five_model_current_success']={k:st[k] for k in ['schema','e_cell','c_cell','cprime_cell','judge_contract']}
    miss=root/'records/toy4/C_L3_s0.25/tune_scores.json';backup=miss.read_bytes();miss.unlink()
    expect_refuse('other_model_Cprime_pending',lambda:F.current_settings(str(root),cfg,'toy'),'first not final: toy4 C prime')
    miss.write_bytes(backup)
    sp=F.settings_path(str(root),'toy');before=sp.read_bytes()
    cfg['judge_contract_required']=formal+'; changed';write_cfg();contracts(cfg['judge_contract_required'])
    expect_refuse('persisted_contract_change',lambda:F.current_settings(str(root),cfg,'toy',write=True),'the pick changed')
    assert sp.read_bytes()==before
    cfg['judge_contract_required']=formal;write_cfg();contracts(formal)
    q=json.loads(before);q['schema']='sel1203.final_settings.v2';q.pop('judge_contract');sp.write_text(json.dumps(q));v2=sp.read_bytes()
    expect_refuse('v2_refused_no_migration',lambda:F.current_settings(str(root),cfg,'toy',write=True),'made before the judge contract')
    assert sp.read_bytes()==v2;sp.write_bytes(before)
    cfg.pop('judge_contract_required');write_cfg()
    with patch.dict(os.environ,{'SEL_REPLAY':'1','SEL_FINAL_FAKE':'3:1 3:1.5'}):
        rp=F.current_settings(str(root),cfg,'toy',write=True)
        assert rp['fake'] and rp['judge_contract'] is None and F.settings_path(str(root),'toy').parts[-3]=='final_replay'
        results['replay_isolated']={'accepted':True,'path':str(F.settings_path(str(root),'toy'))}
    with patch.dict(os.environ,{'SEL_FINAL_FAKE':'3:1 3:1.5'}):
        expect_refuse('fake_refused_formal',lambda:F.compute_settings(str(root),cfg,'toy'),'SEL_FINAL_FAKE is refused')
results['fixture_is_synthetic']=True
print(json.dumps(results,indent=2).replace(str(root),"<synthetic-temp>"))
