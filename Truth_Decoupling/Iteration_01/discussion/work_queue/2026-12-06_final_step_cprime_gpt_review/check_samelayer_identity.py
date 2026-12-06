import copy,hashlib,json,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
CHECKS=ROOT/'Iteration_01/code/scripts/review_checks'
sys.path[:0]=[str(CHECKS),str(ROOT/'Iteration_01/code/select')]
import e44_samelayer as S
import samelayer_identity as I
import sel_final_adopt as F
checks=[]
def ck(name,cond):assert cond,name;checks.append(name)
def frec(p):return {'file':p.name,'path':str(p.relative_to(ROOT)),'sha256':S.sha(p)}
parts=[{'family':'E','layer':15,'kind':'w','beta':2.0,'amount':3.2,'direction_file_sha256':'a'*64}, {'family':'C','layer':15,'kind':'w','beta':-1.5,'amount':-2.1,'direction_file_sha256':'b'*64}]
arm='x:E15.w.p2+C15.w.m1.5'
base={'protocol':'samelayer_v2','identity_module':frec(CHECKS/'samelayer_identity.py')}
hand=frec(CHECKS/'e44_positions2.py');imps=[frec(CHECKS/n) for n in ('e44_positions.py','e44_split_test.py')]
own={'script':S.ENGINE_SHA256,'samelayer_entry':S.sha(CHECKS/'e44_samelayer.py'),'samelayer':dict(base,handover=hand,handover_imports=imps,positions='prompt')}
tq={'protocol':'e44_eval_extra_v1','phase':'generate','identity':{},'identity_sha256':I._fingerprint({}),'completed':True,'execution_complete':True,'arm':arm,'base_prompt':'x','parts':parts,'split':'test','partial':False,'positions':'prompt','cohort_sha256':'c'*64,'frozen_file_sha256':'d'*64,'own_sha256':own,'max_new_tokens':48,'question_ids':['synthetic1'],'rows':[{'pair_id':'synthetic1','write':[{'layer':15,'decode_steps_total':0,'decode_steps_own':0},{'layer':15,'decode_steps_total':0,'decode_steps_own':0}]}]}
def seal(d):
 d['generation_contract']={k:d[k] for k in I.TQ_CONTRACT_KEYS};d['artifact_sha256']=I._fingerprint({k:v for k,v in d.items() if k!='artifact_sha256'});return d
seal(tq)
nsdir=ROOT/'Iteration_01/code/scripts/newsets'
sid=dict(base,entry=frec(CHECKS/'e44_samelayer.py'),handover=frec(nsdir/'ns_task.py'),chain=[frec(nsdir/'ns_positions.py')],generator=frec(nsdir/'newsets_gen.py'),engine=frec(ROOT/'Iteration_01/code/scripts/e44_eval_extra.py'),positions='prompt',pos_argument='prompt',parts=S.parts_summary(parts))
nsc={'protocol':'newsets_gen_v1','samelayer':sid,'full_pass':True,'engine_sha256':S.ENGINE_SHA256,'positions':'prompt','arm':arm,'parts':parts,'condition':'X_'+I._plain_token(arm),'base_prompt':'x','model_config':{'code':'synthetic'},'ids':['synthetic1']}
ns=dict(nsc,contract=copy.deepcopy(nsc),completed=True,script_sha256=S.sha(nsdir/'newsets_gen.py'),rows=[{'id':'synthetic1','text':'synthetic answer'}])
with tempfile.TemporaryDirectory(prefix='samelayer_identity_') as td:
 def test(kind,name,base,mut=None,allowed=False,partial=False):
  d=copy.deepcopy(base)
  if mut:mut(d)
  if kind=='tq':seal(d)
  else:
   for k,v in d['contract'].items():d[k]=copy.deepcopy(v)
  p=Path(td)/(name+'.json');p.write_text(json.dumps(d))
  try:
   v=I.inspect_file(p,kind,allow_partial=partial);got=True
  except ValueError:got=False
  ck(kind+' '+name,got==allowed)
  return p,d
 for k,b in [('tq',tq),('ns',ns)]:test(k,'current',b,allowed=True)
 test('tq','old_entry',tq,lambda d:d['own_sha256'].__setitem__('samelayer_entry','0'*64))
 test('tq','old_handover',tq,lambda d:d['own_sha256']['samelayer']['handover'].__setitem__('sha256','0'*64))
 test('tq','missing_identity',tq,lambda d:d['own_sha256'].pop('samelayer'))
 test('tq','decode_write',tq,lambda d:d['rows'][0]['write'][1].__setitem__('decode_steps_total',1))
 for partial in (False,True):test('tq','partial_'+str(partial),tq,lambda d:d.update(completed=False,partial=True),allowed=partial,partial=partial)
 test('ns','old_entry',ns,lambda d:d['contract']['samelayer']['entry'].__setitem__('sha256','0'*64))
 test('ns','old_handover',ns,lambda d:d['contract']['samelayer']['handover'].__setitem__('sha256','0'*64))
 test('ns','old_generator',ns,lambda d:d['contract']['samelayer']['generator'].__setitem__('sha256','0'*64))
 test('ns','suffix_condition',ns,lambda d:d['contract'].__setitem__('condition',d['contract']['condition']+'-at-prompt'))
 test('ns','carrier_layers',ns,lambda d:d['contract']['model_config'].update(el=15,cl=15))
 test('ns','wrong_parts',ns,lambda d:d['contract']['samelayer']['parts'][1].__setitem__('layer',14))
 for partial in (False,True):test('ns','partial_'+str(partial),ns,lambda d:d['contract'].__setitem__('full_pass',False),allowed=partial,partial=partial)
 st={'e_layer':15,'e_strength':2.0,'c_layer':15,'c_strength':1.5};dirs={'E':{'15':{'sha256':'a'*64}},'C':{'15':{'sha256':'b'*64}}}
 for k,b in [('tq',tq),('ns',ns)]:
  p,_=test(k,'current_for_adopt',b,allowed=True);bad=[]
  F.check_samelayer(p,k,st,dirs,bad);ck(k+' adoption accepts frozen layer15 pair',not bad)
  bad=[];other=copy.deepcopy(dirs);other['C']['15']['sha256']='e'*64
  F.check_samelayer(p,k,st,other,bad);ck(k+' adoption rejects other C file',bool(bad))
  bad=[];F.check_samelayer(p,k,dict(st,c_strength=1.75),dirs,bad);ck(k+' adoption rejects other C strength',bool(bad))
print(json.dumps({'passed':len(checks),'checks':checks,'scope':'synthetic metadata; current file hashes; real samelayer_identity and adopter checks; no question/output data'},indent=2))
