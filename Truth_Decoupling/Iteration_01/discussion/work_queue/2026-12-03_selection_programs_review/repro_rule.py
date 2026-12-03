import sys, os, json, tempfile, hashlib, shutil
sys.path.insert(0, '/tmp/td_select_review_1203/Truth_Decoupling/Iteration_01/code/select')
import sel_rule as R
import sel_ledger as LG
import test_sel_ledger as T

# Reproduction 1: exact same six unresolved answers in both arms.
base = {'status':'complete','n_done':1000,'n_total':1000,'net_low':988,'net_high':1000}
cell = dict(base)
print('SHARED_UNKNOWN', json.dumps({'actual_paired_difference':0,'candidate_low_minus_base_high':cell['net_low']-base['net_high'],'line_state':R.line_state('triv_scores',cell,base)},ensure_ascii=False))

# Reproduction 2: final choice changes with still-unsettled tie flag.
tmp=tempfile.mkdtemp(prefix='select_review_tie_')
try:
    t=T.Toy(tmp)
    t.tune_scores('x',T.lows(0)); t.tune_answers('x',[0]*8)
    t.lines('x',150,80,40)
    for layer in (2,3,4):
        for strength in R.GRID['E']:
            cid=R.cell_id('E',layer,strength)
            score=7 if layer in (2,4) and strength==0.5 else 0
            t.tune_scores(cid,T.lows(score))
            t.lines(cid,150,80,40)
    old=R.MIRROR_TIE_SHALLOWER_FIRST
    for flag in (True,False):
        R.MIRROR_TIE_SHALLOWER_FIRST=flag
        code,out=LG.run(['--config',t.cfg,'--records',t.rec,'--directions',t.dirs,'--json','pick','toy','E'])
        j=json.loads(out)
        print('PENDING_TIE',json.dumps({'shallower_first':flag,'code':code,'final':j['final'],'choice':j['choice'],'has_tie_policy_in_result':any('tie' in k for k in j)}))
    R.MIRROR_TIE_SHALLOWER_FIRST=old
finally:
    shutil.rmtree(tmp)

# Reproduction 3: production model/config accepted with old small-sample orders.
T.MODEL='qwen3.5-9b'
T.N.update({'tune':191,'mmlu7021':1000,'gsm1319':304,'triv':192})
tmp=tempfile.mkdtemp(prefix='select_review_fullsize_')
try:
    t=T.Toy(tmp)
    cfg='/tmp/td_select_review_1203/Truth_Decoupling/Iteration_01/code/configs/newsets/sel1203_models.json'
    layers=R.candidate_layers(32)
    for d in R.DIRECTIONS:
        t.registry['models'][T.MODEL][d]={str(l):{'sha256':T.dir_sha(d,l),'path':'direction.pt'} for l in layers}
    t.registry['models'][T.MODEL]['n_layers']=32
    t.registry['models'][T.MODEL]['candidate_layers']=layers
    t.write_registry()
    def tune(cid):
        t.write(cid,'tune_scores',[{'answered':1,'score_low':1,'score_high':1}]*191)
    tune('x');t.tune_answers('x',[1]*191);t.lines('x',800,250,100)
    for l in layers:
        for s in R.GRID['E']:
            cid=R.cell_id('E',l,s);tune(cid);t.lines(cid,800,250,100)
    code,out=LG.run(['--config',cfg,'--records',t.rec,'--directions',t.dirs,'--json','pick',T.MODEL,'E'])
    j=json.loads(out)
    print('SMALL_ROSTERS',json.dumps({'code':code,'final':j['final'],'choice':j['choice'],'grid_size':j['grid_size'],'baseline_counts':{k:v['n_total'] for k,v in j['baseline'].items()}}))
finally:
    shutil.rmtree(tmp)
