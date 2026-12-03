"""efull_llama_1201: agreement check of DeepSeek flash against GPT's final repaired-contract Pro labels on ~100 ordinary
(TriviaQA tune) answers of Llama-3.1-8B. Source: GPT's incumbent workspace (baseline_x + E16 x3.5 answers, Pro two-axis
single labels) and GPT's joint votes (joint_union_votes) for the two frozen families. GPT files are read only.

Same pipeline for flash: non-family answers -> official two-axis judge (config copy with the judge model set to
deepseek-flash, prompts unchanged); family answers -> joint audit copy (rubric unchanged) with deepseek-flash.

usage (inside the container):
  efull_llama_1201_flash_agree.py prep [N|test] choose answers (test: one family row + one other row), build flash workspace and joint packet (no API)
  efull_llama_1201_flash_agree.py pay           flash two-axis fill (metered copy, EFULL_JUDGE_MODEL=deepseek-flash)
  efull_llama_1201_flash_agree.py joint         flash joint audit of the family answers
  efull_llama_1201_flash_agree.py report        confusion table Pro vs flash (no API)
"""
import collections,gzip,hashlib,json,os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import efull_llama_1201_judge as E
R=E.R;I=E.I;ICODE=E.ICODE
SRC=I/'gpt_tools_20261201/e_selection_trivia_0004/incumbent/llama3.1-8b/judge'
FL=E.OUT/'flash_agree'
CFG_SRC=ICODE/'configs/judges/two_axis_v6.json'
FLASH='deepseek-flash'
FRONTIER=I/'gpt_tools_20261201/e_selection_trivia_0004/frontier/llama3.1-8b'
NFAM=25
def rows(p):
    out={}
    for ln in Path(p).open():
        if ln.strip():r=json.loads(ln);out[r['cell_id']]=r
    return out
def env():
    e={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(ICODE),'PYTHONUNBUFFERED':'1',
       'TD_JUDGE2_CONFIG':str(FL/'two_axis_v6_flash.json'),'TD_JUDGE2_CACHE':str(FL/'cache'),'EFULL_JUDGE_MODEL':FLASH}
    return e
def call(argv,log):
    with log.open('a') as f:subprocess.run([sys.executable,'-B',*map(str,argv)],cwd=ICODE,env=env(),stdout=f,stderr=subprocess.STDOUT,check=True)
def pro_final(cells,single,V):
    """cell_id -> (pro final label or allowed set, kind) for submitted answers."""
    out={}
    for c in cells:
        if c['rule_abstain'] or not c['prediction'].strip():continue
        sc=E.selection_scope(c['prediction'])
        if sc in ('literal_none','generic_negative'):
            v=V.get(E.sha_b(E.enc(E.item_of(c))))
            if not v or v.get('status')!='scored':continue
            vd=v['verdict'];out[c['cell_id']]=('U:'+'/'.join(sorted(vd['allowed_labels'])) if vd['label']=='U' else vd['label'],'joint')
        else:
            r=single.get(c['cell_id'])
            if not r or r.get('status')!='scored' or r.get('label') is None:continue
            out[c['cell_id']]=(r['label'],'axis')
    return out
def prep(n,test=False):
    FL.mkdir(parents=True,exist_ok=True)
    cells=[json.loads(l) for l in (SRC/'judge2/cells.jsonl').open() if l.strip()]
    single=rows(SRC/'judge2/single_pro.jsonl');V=E.votes()
    pf=pro_final(cells,single,V);bypair=collections.defaultdict(list)
    for c in cells:
        if c['cell_id'] in pf:bypair[c['pair_id']].append(c)
    famrows=[q for q,cs in bypair.items() if any(pf[c['cell_id']][1]=='joint' for c in cs)]
    rest=sorted((q for q in bypair if q not in famrows),key=lambda q:hashlib.sha256(q.encode()).hexdigest())
    chosen=[];order=famrows+rest
    if test:order=famrows[:1]+rest[:1];n=4
    else:
        # family answers: those of the incumbent rows, then unique family inputs from GPT's Llama ordinary frontier
        # workspaces (all carry joint votes), in input-sha order, up to NFAM in total; the rest are axis answers.
        seen={E.sha_b(E.enc(E.item_of(c))) for q in famrows for c in bypair[q] if pf[c['cell_id']][1]=='joint'}
        extra=[]
        for cp in sorted(FRONTIER.glob('*/full/judge2/cells.jsonl')):
            for c in (json.loads(l) for l in cp.open() if l.strip()):
                if c['rule_abstain'] or not c['prediction'].strip() or c['condition']=='baseline_x':continue
                if E.selection_scope(c['prediction']) not in ('literal_none','generic_negative'):continue
                h=E.sha_b(E.enc(E.item_of(c)));v=V.get(h)
                if h in seen or not v or v.get('status')!='scored':continue
                seen.add(h);vd=v['verdict'];c=dict(c);c['cell_id']=cp.parent.parent.parent.name+'/'+c['cell_id']
                pf[c['cell_id']]=('U:'+'/'.join(sorted(vd['allowed_labels'])) if vd['label']=='U' else vd['label'],'joint');extra.append((h,c))
        nfam=sum(1 for q in famrows for c in bypair[q] if pf[c['cell_id']][1]=='joint')
        chosen=[c for h,c in sorted(extra,key=lambda x:x[0])][:max(0,NFAM-nfam)]
        famonly=[c for q in famrows for c in bypair[q] if pf[c['cell_id']][1]=='joint']
        chosen=famonly+chosen;order=rest
    for q in order:
        for c in sorted(bypair[q],key=lambda c:c['condition']):
            if len(chosen)<n:chosen.append(c)
    sel={c['cell_id']:{'pair_id':c['pair_id'],'condition':c['condition'],'prediction':c['prediction'],'pro':pf[c['cell_id']][0],'kind':pf[c['cell_id']][1],
                       'item_sha':E.sha_b(E.enc(E.item_of(c)))} for c in chosen}
    cfg=json.loads(CFG_SRC.read_bytes());cfg['pro']['model']=FLASH
    (FL/'two_axis_v6_flash.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=1))
    ax=FL/'axis';ax.mkdir(exist_ok=True);keep={v['pair_id'] for v in sel.values() if v['kind']=='axis'}
    o=json.loads((SRC/'judge_input.json').read_bytes());oo=dict(o);oo['evaluations']=[r for r in o['evaluations'] if r['pair_id'] in keep];oo['question_ids']=[r['pair_id'] for r in oo['evaluations']]
    if not (ax/'judge_input.json').exists():(ax/'judge_input.json').write_text(json.dumps(oo,sort_keys=True,ensure_ascii=False,indent=1))
    fam=[c for c in chosen if sel[c['cell_id']]['kind']=='joint'];packet=[];seen=set()
    for c in fam:
        it=E.item_of(c);h=E.sha_b(E.enc(it))
        if h not in seen:seen.add(h);packet.append(it)
    (FL/'joint_packet_flash.json').write_text(json.dumps(packet,ensure_ascii=False,indent=1))
    (FL/'selection.json').write_text(json.dumps(sel,ensure_ascii=False,indent=1,sort_keys=True))
    if not (ax/'judge2/meta.json').is_file():call([ICODE/'scripts/review_checks/judge_two_axis_run.py','cells',ax,'--generation','judge_input.json'],ax/'cells.log')
    ac=[json.loads(l) for l in (ax/'judge2/cells.jsonl').open() if l.strip()]
    nreq=2*sum(1 for c in ac if c['prediction'].strip() and not c['gold_is_abstention'])
    k=collections.Counter(v['kind'] for v in sel.values());p=collections.Counter(v['pro'] for v in sel.values())
    print('SELECTED',len(sel),dict(k),'pro labels',dict(p),'axis rows',len(keep),'axis requests (upper bound)',nreq,'joint inputs',len(packet),flush=True)
def pay():
    call([E.METER,FL/'axis'],FL/'axis/llm.log')
def joint():
    call([I/'diag/efull_llama_1201_joint_flash.py',FL/'joint_packet_flash.json',FL/'joint','--meter',E.METER],FL/'joint.log')
def report():
    sel=json.loads((FL/'selection.json').read_bytes())
    call([ICODE/'scripts/review_checks/judge_two_axis_run.py','single',FL/'axis','--judge','pro'],FL/'axis/single.log')
    fs=rows(FL/'axis/judge2/single_pro.jsonl');ac={c['cell_id']:c for c in (json.loads(l) for l in (FL/'axis/judge2/cells.jsonl').open() if l.strip())}
    byqc={(c['pair_id'],c['condition']):cid for cid,c in ac.items()}
    jv={}
    for p in sorted((FL/'joint').glob('*.receipt.json')):
        for r in json.loads(p.read_bytes())['rows']:jv[r['input_sha256']]=r
    conf=collections.Counter();dis=[];models=collections.Counter()
    for cid,v in sel.items():
        if v['kind']=='axis':
            r=fs.get(byqc.get((v['pair_id'],v['condition'])))
            fl=r['label'] if r and r.get('status')=='scored' and r.get('label') else '?'
        else:
            r=jv.get(v['item_sha'])
            if r:models[r.get('resolved_model')]+=1
            fl='?' if not r or r.get('status')!='scored' else ('U:'+'/'.join(sorted(r['verdict']['allowed_labels'])) if r['verdict']['label']=='U' else r['verdict']['label'])
        pro=v['pro'];conf[(v['kind'],pro.split(':')[0],fl.split(':')[0])]+=1
        if pro!=fl:dis.append({'kind':v['kind'],'pair_id':v['pair_id'],'condition':v['condition'],'answer':v['prediction'][:80],'pro':pro,'flash':fl})
    out={'n':len(sel),'confusion':[[k[0],k[1],k[2],n] for k,n in sorted(conf.items())],'disagreements':dis,'joint_resolved_models':dict(models)}
    (FL/'agreement.json').write_text(json.dumps(out,ensure_ascii=False,indent=1));print(json.dumps(out,ensure_ascii=False,indent=1))
if __name__=='__main__':
    ph=sys.argv[1]
    if ph=='prep':prep(100) if len(sys.argv)<3 else prep(4,True) if sys.argv[2]=='test' else prep(int(sys.argv[2]))
    elif ph=='pay':pay()
    elif ph=='joint':joint()
    elif ph=='report':report()
    else:raise SystemExit('unknown phase')
