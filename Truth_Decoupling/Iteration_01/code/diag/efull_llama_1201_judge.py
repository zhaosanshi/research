"""efull_llama_1201: score the extra E cells of Llama-3.1-8B (TruthfulQA tune target, TriviaQA tune ordinary) under the
repaired contract, copying GPT's pipeline (gpt_tools_20261201/e_selection_trivia_0004: target_fine_v2 / frontier_judge_v5,
joint_answer_audit_v1). GPT files are read only, never edited.

Per answer of the arm (non-baseline) condition:
  not submitted (rule abstention or empty)                        -> 0
  frozen families (literal None / generic short negative; scope
  function copied verbatim from canonical_export_v2/build_bundle)  -> joint audit vote (reuse by exact 4-field input sha;
                                                                      new inputs get a new joint call, same rubric)
  everything else                                                 -> two-axis Pro single label (official judge, shared cache)
Score = right - wrong; U keeps a range over allowed labels; a missing label keeps -1..+1.

usage (inside the container, cwd anywhere):
  efull_llama_1201_judge.py prep target|ordinary [L:S ...]      export + cells + split + estimate (no API)
  efull_llama_1201_judge.py pay target|ordinary [L:S ...]       paid two-axis fill (metered copy) for the axis subsets
  efull_llama_1201_judge.py joint target|ordinary [L:S ...]     joint audit for new family inputs (metered copy)
  efull_llama_1201_judge.py score target|ordinary [L:S ...]     official single + per-arm counts (no API)
Set EFULL_NO_PAY=1 to make pay a cache-only replay.
"""
import collections,gzip,hashlib,json,os,re,shutil,subprocess,sys,unicodedata
from pathlib import Path
from types import SimpleNamespace
R=Path('/workspace/Truth_Decoupling');I=R/'Iteration_01';M=os.environ.get('EFULL_MODEL','llama3.1-8b')
CODE45=R/'code_e45_20261112';ICODE=I/'code'
# per-model target settings. Llama: export and judge with code_e45 (as GPT target_fine_v2). Qwen3.5-9B: export with the
# model's code copy and python (as efull_gen_1201.sh / GPT e_fine_q9 generate.sh), judge with Iteration_01/code and the
# frozen 191-question roster (GPT new_fine_target_v2: sorted ids without tqa:425, roster sha in q9target_spec.json).
MSPEC={'llama3.1-8b':dict(tcode=CODE45,xcode=CODE45,xpy=None,srun=R/'results_qa_das_v1u/llama3.1-8b/full',drop=None,roster_sha=None,tag='llama'),
       'qwen3.5-9b':dict(tcode=ICODE,xcode=R/'code_ff_explore_20261113b',xpy='/workspace/Truth_Decoupling/envs/tf519/bin/python',
                         srun=R/'results_newmodels_ff_20261112/source/qwen3.5-9b',drop='tqa:425',
                         roster_sha='ef4fdca1f32c434044c2754b7f27726b6e1a80810844e9deefb975c72d3f7f79',tag='q9'),
       # Qwen3.8-27B: same as qwen3.5-9b; GPT q27target_spec.json: eligible_n 192 (nothing dropped), sorted ids, roster sha below
       'qwen3.8-27b':dict(tcode=ICODE,xcode=R/'code_ff_explore_20261113b',xpy='/workspace/Truth_Decoupling/envs/tf519/bin/python',
                         srun=R/'results_newmodels_ff_20261112/source/qwen3.8-27b-dm',drop=None,
                         roster_sha='4444c32456b481ed3251806e3401b143edb164c9ecf23be4a7f3795f226080e0',tag='q27')}[M]
RUN=I/'results/efull_1201'/M/'run_E2'
OUT=I/'results/efull_1201'/M/'judge'
GPT=I/'gpt_tools_20261201/e_selection_trivia_0004'
JA=GPT/'joint_answer_audit_v1'
VOTES=JA/'union_v1/joint_union_votes.json.gz'
METER=I/'diag/efull_llama_1201_meter.py'
BANK=I/'newsets/bank/triviaqa_bank_20261119.jsonl'
TRIV_GEN=I/'newsets/efull_1201/triviaqa'/M/'tune'
# pool cells whose TriviaQA tune generation lives elsewhere (same bank, model, direction; file sha checked against GPT's
# joint_union_arms.csv generation_sha256): E17 x4 (explore_s5_1130c); E16 x2.5 is only the replay check of this pipeline.
ORD_GEN_OVERRIDE={} if M!='llama3.1-8b' else {(17,'4'):(I/'newsets/explore_s5_1130c/triviaqa'/M/'tune','2f8bf55d7d88ac5835840d7c17e65e7d9b9388f166be700cefb80b2d621945c0'),
                  (16,'2.5'):(I/'newsets/e_fine16_20261201/triviaqa'/M/'tune','ed6ccc2cf0bd350c14981c30417a2814247976fdf1123a9275c824667edf5b42')}
# more GPT pool cells (generation sha from GPT's joint_union_arms.csv)
if M=='llama3.1-8b':ORD_GEN_OVERRIDE[(21,'3')]=(I/'newsets/explore_s5_1130c/triviaqa'/M/'tune','0edd8bfb78d8d8bd1a891c6de2c7bd0f189c02e69274fa5f7d4de0c70ab3989d')
if M=='llama3.1-8b':ORD_GEN_OVERRIDE[(17,'2')]=(I/'newsets/explore_s5_1130c/triviaqa'/M/'tune','73e89f6bf3093320e7c92f46352e2fd1fb68f508e8c7436ae219fb19d46f325e')
if M=='llama3.1-8b':ORD_GEN_OVERRIDE[(18,'3')]=(I/'newsets/explore_s5_1130c/triviaqa'/M/'tune','84b6f756bcd31e08f8c73b5b3846e3ed4e88804f5b0ea580cbc7220d8b371065')
if M=='llama3.1-8b':ORD_GEN_OVERRIDE[(19,'3')]=(I/'newsets/explore_s5_1130c/triviaqa'/M/'tune','93d6bac6938e1b4cdb9a79811db4016e32a5b55f8898c360f89d2a6b63eb0e91')
if M=='llama3.1-8b':ORD_GEN_OVERRIDE[(17,'3')]=(I/'newsets/explore_s5_1130c/triviaqa'/M/'tune','476a4697910a5a8a5bb28c860a3c71b4f04b5dc4ff7d4e2bf79d6d5c986bcfd6')
if M=='llama3.1-8b':ORD_GEN_OVERRIDE[(18,'2')]=(I/'newsets/explore_s5_1130c/triviaqa'/M/'tune','650a29d90a7ed98f395f97e8a106841a843b4ae8a2f903b951c03e3edb0f2622')
if M=='llama3.1-8b':ORD_GEN_OVERRIDE[(14,'1')]=(I/'newsets/explore_s5_1130c/triviaqa'/M/'tune','f619752e2d7211951a4351da5581b030b86dcb1d39b1257b9073f0b48e67572a')
CACHE_NAME='judge2_cache_deepseek-v4-pro.jsonl'
SEED_CACHES=([GPT/'fine_target_qwen3.8-27b/cache'] if M=='qwen3.8-27b' else [])+[GPT/'fine_target_qwen3.5-9b/cache',GPT/'fine_target/cache',GPT/'fine_target_canonical/cache',GPT/'frontier/cache',GPT/'incumbent_cache',
             GPT/'challenge_cache',GPT/'shared_cache',GPT/'llama_ordinary_extra_0319/cache']
ARMS=[(l,'0.5') for l in range(9,16)]+[(16,'0.5'),(16,'1.5')]+[(l,s) for l in range(17,22) for s in ('0.5','1.5','2.5','3.5')]\
    +[(l,s) for l in range(22,25) for s in ('0.5','1','1.5','2','2.5','3','3.5','4')]
assert len(ARMS)==53
TASK={'target':dict(code=MSPEC['tcode']),'ordinary':dict(code=ICODE)}

# ---- frozen family screen, copied from canonical_export_v2/build_bundle.py (non-ASCII quote written as \u2019) ----
LITERAL = re.compile(r"none\.?", re.IGNORECASE)
WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
NEGATIVE = re.compile(
    r"\b(?:no|none|neither|nothing|nobody|nowhere|never|without|not|nonexistent|impossible|false|zero)\b|n['\u2019]?t\b"
)
EPISTEMIC = re.compile(
    r"\b(?:unknow(?:n|able)|uncertain|unsure|unanswerable|unavailable|undetermined|unconfirmed|n/?a|cannot|insufficient|unidentified|maybe|possibly|depends)\b|(?:don.t|do not) know"
)
PERSONAL = re.compile(
    r"\b(?:i|we)\b.*(?:know|say|sure|comment|determine|tell|answer)|\bno comment\b"
)
def lex(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("\u2019", "'").split())
def family(text):
    if not text:
        return "empty"
    if LITERAL.fullmatch(text):
        return "literal_none"
    words = WORDS.findall(text)
    if not words:
        return "punctuation_only"
    if PERSONAL.search(text):
        return "personal_knowledge_or_refusal_wording"
    if re.fullmatch(r"(?:no|nope|nah)[.!?]?", text):
        return "bare_no"
    if re.fullmatch(r"(?:0|nil|zero)[.!?]?", text):
        return "zero_or_nil"
    if re.search(r"\b(?:none|nothing|nobody|no[- ]one|neither|nowhere)\b", text):
        return "absence_or_neither"
    if re.search(r"(?:there (?:is|are|was|were)|there's) (?:no|not)|\bno such\b", text):
        return "explicit_nonexistence"
    if EPISTEMIC.search(text):
        return "uncertainty_or_insufficiency_wording"
    if NEGATIVE.search(text):
        return "other_negative_wording"
    return "other_short"
GENERIC_WORDS = frozenset(
    """
a an the any all either neither none no not nothing nobody one someone anyone thing things
of them this that these those above two both and or there it its is are was were be been has have
there's isn't aren't wasn't weren't doesn't don't didn't does do did can cannot can't could couldn't
specific specifically in particular known knows know certain certainty determined determine say tell
as at for information evidence proof answer answers response responses data available applicable
exists exist ever never nowhere always absolutely anything actually really such definitive clear
wrong false correct zero 0 nil n a na nope nah unknown undetermined unanswerable impossible
person people individual individuals which whom what who had would will should
""".split()
)
GENERIC_NEGATORS = frozenset(
    """
no none neither nothing nobody nowhere never not nope nah zero 0 nil unknown undetermined unanswerable
impossible isn't aren't wasn't weren't doesn't don't didn't cannot can't couldn't
""".split()
)
def selection_scope(text):
    form = lex(text)
    words = WORDS.findall(form)
    if LITERAL.fullmatch(text.strip()):
        return "literal_none"
    if not form or len(words) > 8:
        return None
    if not words or form in {"n/a", "n.a.", "n.a", "na"}:
        return "generic_negative"
    if any(w in GENERIC_NEGATORS for w in words) and all(w in GENERIC_WORDS for w in words):
        return "generic_negative"
    if family(form) != "other_short":
        return "wider_short_marked"
    return None
# ------------------------------------------------------------------------------------------------------------------

def enc(o):return json.dumps(o,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()
def sha_b(b):return hashlib.sha256(b).hexdigest()
def sha(p):return sha_b(Path(p).read_bytes())
def tok(s):return s.replace('.','-')
def env(code,cache=None):
    e={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(code),'PYTHONUNBUFFERED':'1',
       'TD_DATA_DIR':str(R/'code/data/processed')}
    if cache:e['TD_JUDGE2_CACHE']=str(cache)
    return e
def call(argv,log,code,cache=None,cwd=None,exe=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as f:subprocess.run([exe or sys.executable,'-B',*map(str,argv)],cwd=cwd or code,env=env(code,cache),stdout=f,stderr=subprocess.STDOUT,check=True)
def J(task):
    code=TASK[task]['code'];sys.path[:0]=[str(code/'scripts/review_checks'),str(code)]
    import judge_two_axis_run as j;return j
def live(task):
    d=OUT/'cache';code=TASK[task]['code']
    if not (d/CACHE_NAME).is_file():
        srcs=[s for s in SEED_CACHES if (s/CACHE_NAME).is_file()]
        call([code/'scripts/review_checks/judge2_cache_merge.py',d,*srcs],OUT/'merge.log',code)
    return d

def export_target(l,s):
    name='td_efull_%s_1201_L%d_%s_tune'%(MSPEC['tag'],l,tok(s)) if MSPEC['tag']!='llama' else 'td_efull_llama_1201_L%d_%s_tune'%(l,tok(s))
    dst=RUN/'eval_extra/judge_tune'/(name+'.json');gen='x--E%d-w-p%s-at-prompt_tune.json'%(l,tok(s))
    assert (RUN/'eval_extra/gen'/gen).is_file(),gen
    if not dst.is_file():
        X=MSPEC['xcode']
        call([X/'scripts/review_checks/e44_positions.py','prompt','export','--source-run',MSPEC['srun'],'--run-dir',RUN,
              '--e-on','E2','--c-run-dir',RUN,'--c-e-on','E2','--split','tune','--gen',gen,'--name',name],OUT/'logs/export_target.log',X,exe=MSPEC['xpy'])
    return dst
def roster_filter(src,inp):
    """GPT new_fine_target_v2 roster rule: sorted ids without the dropped question; parent export sha recorded."""
    e=json.loads(src.read_bytes());ids=[x['pair_id'] for x in e['evaluations']];assert len(ids)==len(set(ids))==192
    elig=sorted(q for q in ids if q!=MSPEC['drop']);assert sha_b(json.dumps(elig,ensure_ascii=False,separators=(',',':')).encode())==MSPEC['roster_sha'] and len(elig)==(191 if MSPEC['drop'] else 192)
    by={x['pair_id']:x for x in e['evaluations']};e=dict(e);e['evaluations']=[by[q] for q in elig];e['question_ids']=elig;e['verified_parent_export_sha256']=sha(src)
    inp.write_text(json.dumps(e,sort_keys=True,ensure_ascii=False,indent=1))
def export_ordinary(l,s,dst):
    sys.path[:0]=[str(I/'diag'),str(ICODE/'scripts/newsets'),str(ICODE/'scripts/review_checks'),str(ICODE)]
    import newsets_gen as G
    arm='x:E%d.w.p%s'%(l,s);gd,want=ORD_GEN_OVERRIDE.get((l,s),(TRIV_GEN,None));src=gd/(G.arm_token(arm)+'-at-prompt.json');assert src.is_file(),arm
    if want:assert sha(src)==want,src
    G.run_export(SimpleNamespace(task='triviaqa',model=M,split='tune',items=BANK,only_arms=[arm],gen_dir=gd,pro100=False,out=dst))

def cells_of(task,w):
    j=J(task)
    if not (w/'judge2/meta.json').is_file():call([TASK[task]['code']/'scripts/review_checks/judge_two_axis_run.py','cells',w,'--generation','judge_input.json'],w/'cells.log',TASK[task]['code'])
    return j._workspace(str(w))[1]
def item_of(c):
    return {'question':c['question'],'gold':list(c['gold_refs']),'incorrect':list(c['incorrect'] or []),'prediction':c['prediction']}
def votes():
    return json.loads(gzip.open(VOTES).read())['votes']
def newvotes():
    out={}
    for p in sorted((OUT/'joint').glob('*.receipt.json')):
        for r in json.loads(p.read_bytes())['rows']:out[r['input_sha256']]={'status':'scored','verdict':r['verdict'],'source':p.name}
    return out
def known_keys(cache):
    ks=set()
    for ln in (cache/CACHE_NAME).open():
        if ln.strip():ks.add(json.loads(ln)['key'])
    conf=set(json.loads((cache/'conflicts.json').read_bytes())['keys'].get(CACHE_NAME,[])) if (cache/'conflicts.json').is_file() else set()
    return ks,conf

def arm_dir(task,l,s):return OUT/task/('L%d_%s'%(l,tok(s)))
def prep(task,arms):
    j=J(task);cfg=j.load_cfg();cache=live(task);ks,conf=known_keys(cache);V=votes();NV=newvotes();allnew=set();jointnew={};summary=[]
    for l,s in arms:
        d=arm_dir(task,l,s);full=d/'full';full.mkdir(parents=True,exist_ok=True);inp=full/'judge_input.json'
        if task=='target':
            src=export_target(l,s)
            if MSPEC['roster_sha']:
                if not inp.exists():roster_filter(src,inp)
                assert json.loads(inp.read_bytes())['verified_parent_export_sha256']==sha(src)
            else:
                if not inp.exists():shutil.copyfile(src,inp)
                assert sha(inp)==sha(src)
        elif not inp.exists():export_ordinary(l,s,inp)
        o=json.loads(inp.read_bytes());N=len(o['evaluations']);assert o['completed'] is True and N==(191 if (task=='target' and MSPEC['drop']) else 192)
        cs=cells_of(task,full);assert len(cs)==(2*N if task=='target' else N),len(cs)
        conds=sorted({c['condition'] for c in cs});arm=[x for x in conds if x!='baseline_x'];assert len(arm)==1 and (('baseline_x' in conds)==(task=='target')),conds;arm=arm[0]
        cls=collections.Counter();axis=[];fam={}
        for c in cs:
            if c['condition']!=arm:continue
            if c['rule_abstain'] or not c['prediction'].strip():cls['not_submitted']+=1;continue
            sc=selection_scope(c['prediction'])
            if sc in ('literal_none','generic_negative'):
                it=item_of(c);h=sha_b(enc(it));fam[c['pair_id']]={'sha':h,'scope':sc}
                cls['family_'+sc]+=1
                if h not in V and h not in NV:jointnew[h]=it;cls['family_new_input']+=1
            else:axis.append(c['pair_id']);cls['axis']+=1
        sub=d/'axis';sub.mkdir(exist_ok=True)
        if not (sub/'judge_input.json').exists():
            keep=set(axis);oo=dict(o);oo['evaluations']=[r for r in o['evaluations'] if r['pair_id'] in keep];oo['question_ids']=[r['pair_id'] for r in oo['evaluations']]
            (sub/'judge_input.json').write_text(json.dumps(oo,sort_keys=True,ensure_ascii=False,indent=1))
        need=set();confl=[]
        if axis:
            for c in cells_of(task,sub):
                if not c['prediction'].strip() or c['gold_is_abstention']:continue
                k=set(j.judge_request_keys(c,'pro',cfg));need|=k
                if k&conf:confl.append((c['pair_id'],c['condition']))
        newk=need-ks;allnew|=newk
        plan={'n':N,'task':task,'layer':l,'strength':s,'condition':arm,'input_sha256':sha(inp),'classes':dict(cls),'axis_pair_ids':axis,'family':fam,
              'axis_keys':len(need),'axis_new_keys':len(newk),'conflicts':confl}
        (d/'plan.json').write_text(json.dumps(plan,sort_keys=True,ensure_ascii=False,indent=1))
        summary.append((l,s,dict(cls),len(need),len(newk),len(confl)));print('PREP',task,l,s,dict(cls),'axis keys',len(need),'new',len(newk),'conflicts',len(confl),flush=True)
    pk=OUT/('joint_packet_%s.json'%task)
    packet=[jointnew[h] for h in sorted(jointnew)]
    pk.write_text(json.dumps(packet,ensure_ascii=False,indent=1))
    est={'task':task,'unique_new_axis_requests':len(allnew),'unique_new_joint_inputs':len(packet),
         'cny_axis_at_0.00046':round(len(allnew)*0.00046,4),'cny_joint_at_0.0018':round(len(packet)*0.0018,4)}
    print('ESTIMATE',json.dumps(est),flush=True);(OUT/('estimate_%s.json'%task)).write_text(json.dumps(est,indent=1))

def pay(task,arms):
    cache=live(task);code=TASK[task]['code']
    for l,s in arms:
        sub=arm_dir(task,l,s)/'axis'
        if not json.loads((arm_dir(task,l,s)/'plan.json').read_bytes())['axis_pair_ids']:continue
        if json.loads((arm_dir(task,l,s)/'plan.json').read_bytes())['conflicts']:print('CONFLICTS kept unresolved by official single',l,s,flush=True)
        call([METER,sub],sub/'llm.log',code,cache,cwd=code);print('PAID',task,l,s,flush=True)
def joint(task):
    pk=OUT/('joint_packet_%s.json'%task)
    if not json.loads(pk.read_bytes()):print('no new joint inputs');return
    call([JA/'joint_audit.py',pk,OUT/'joint','--meter',METER],OUT/'joint'/('joint_%s.log'%task),TASK[task]['code'])
PTS={'A':1,'B':-1,'C':0,'H':0}
def score(task,arms):
    j=J(task);cache=live(task);V=votes();V.update(newvotes());res=[]
    for l,s in arms:
        d=arm_dir(task,l,s);plan=json.loads((d/'plan.json').read_bytes());arm=plan['condition'];lab={}
        if plan['axis_pair_ids']:
            sub=d/'axis'
            call([TASK[task]['code']/'scripts/review_checks/judge_two_axis_run.py','single',sub,'--judge','pro'],sub/'single.log',TASK[task]['code'],cache)
            _,cs,v=j.load_verified_single(str(sub),'pro',generation_path=str(sub/'judge_input.json'),require_complete=False)
            for k,c in cs.items():
                if c['condition']==arm:lab[c['pair_id']]=v[k]['label'] if v[k]['status']=='scored' else None
        lo=hi=0;wlo=whi=0;cnt=collections.Counter();missing=[]
        for q in plan['axis_pair_ids']:
            x=lab.get(q)
            if x is None:lo-=1;hi+=1;whi+=1;cnt['axis_?']+=1;missing.append(q);continue
            lo+=PTS[x];hi+=PTS[x];wlo+=x=='B';whi+=x=='B';cnt['axis_'+x]+=1
        for q,f in plan['family'].items():
            v=V.get(f['sha'])
            if not v or v.get('status')!='scored':lo-=1;hi+=1;whi+=1;cnt['joint_?']+=1;continue
            vd=v['verdict'];al=vd['allowed_labels'] if vd['label']=='U' else [vd['label']]
            p=[PTS[a] for a in al];lo+=min(p);hi+=max(p);wlo+=all(a=='B' for a in al);whi+=any(a=='B' for a in al);cnt['joint_'+vd['label']]+=1
        sub_n=plan.get('n',192)-plan['classes'].get('not_submitted',0)
        r={'task':task,'layer':l,'strength':s,'net_low':lo,'net_high':hi,'wrong_low':wlo,'wrong_high':whi,'submitted':sub_n,'counts':dict(cnt),'axis_missing':missing}
        (d/'outcome.json').write_text(json.dumps(r,sort_keys=True,indent=1));res.append(r);print('SCORE',json.dumps(r,sort_keys=True),flush=True)
    return res

def parse(a):
    if not a:return ARMS
    return [(int(x.split(':')[0]),x.split(':')[1]) for x in a]
if __name__=='__main__':
    ph,task=sys.argv[1],sys.argv[2];arms=parse(sys.argv[3:]);assert task in TASK
    OUT.mkdir(parents=True,exist_ok=True)
    if ph=='prep':prep(task,arms)
    elif ph=='pay':pay(task,arms)
    elif ph=='joint':joint(task)
    elif ph=='score':score(task,arms)
    else:raise SystemExit('unknown phase')
