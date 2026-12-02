"""55459c8 TQ exporter reproduction. Real submitted functions/guards; no models or APIs.
Opaque model/run loaders and downstream cell serialization have synthetic stand-ins.
Artifact seals, identities, file hashes, arm parsing, export guards and file output run.
"""
import ast,copy,hashlib,importlib.util,json,math,re,subprocess,sys,tempfile,types
from pathlib import Path
import torch
sandbox = tempfile.TemporaryDirectory(prefix='td-samelayer-repro-')
ROOT = Path(sandbox.name)
REPO = str(Path(__file__).resolve().parents[5])
REV = '55459c8'
def source(path): return subprocess.check_output(['git','-C',REPO,'show',REV+':'+path],text=True)
engine=source('Truth_Decoupling/Iteration_01/code/scripts/e44_eval_extra.py')
entry=source('Truth_Decoupling/Iteration_01/code/scripts/review_checks/e44_samelayer.py')
(ROOT/'e44_eval_extra.py').write_text(engine); (ROOT/'e44_samelayer.py').write_text(entry)
spec=importlib.util.spec_from_file_location('audit_samelayer',ROOT/'e44_samelayer.py'); SL=importlib.util.module_from_spec(spec); sys.modules[spec.name]=SL; spec.loader.exec_module(SL)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fp(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write(v,p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))
Y=types.ModuleType('audit_engine');Y.__file__=str(ROOT/'e44_eval_extra.py');sys.modules[Y.__name__]=Y
Y.__dict__.update(Path=Path,torch=torch,math=math,re=re,json=json,PROTOCOL='e44_eval_extra_v1',KINDS=('w','md','mdg','wpar','wperp','rand'),PART_RE=re.compile(SL.PART_PATTERN),PARTIAL_RE=re.compile(r'^t\d*\.'),file_sha=sha,read=lambda p:json.loads(Path(p).read_text()),log=print)
pd=types.SimpleNamespace(fingerprint=fp);Y.pd=pd
# Actual artifact seal and validation from the submitted dependency, not bypassed.
e43src=source('Truth_Decoupling/claude_gpt_review/from_claude/code/scripts/e43_qa_prompt_das.py')
e43=types.SimpleNamespace(); ens={'torch':torch,'Path':Path,'pd':pd}
for n in ast.parse(e43src).body:
 if isinstance(n,ast.FunctionDef) and n.name in ['_portable','seal','validate_artifact','_unique_questions']:
  exec(compile(ast.Module(body=[n],type_ignores=[]),'e43_dependency','exec'),ens)
for n in ['seal','validate_artifact','_unique_questions']:setattr(e43,n,ens[n])
Y.e43=e43
for n in ast.parse(engine).body:
 if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ['parse_arm','arm_token','generate_two','Context','condition_of','run_export']:
  exec(compile(ast.Module(body=[n],type_ignores=[]),Y.__file__,'exec'),Y.__dict__)
SL.install(Y)
# The real positions2 hand-off makes this one declared export replacement.
src=engine[engine.index('def run_export(args):'):engine.index('# ----------------------------------------------------------------------------- main')]
src=src.replace('rec["training_contract"]["positions"] != d["positions"] or','d["positions"] != "prompt" or')
exec(compile(src,Y.__file__,'exec'),Y.__dict__)
oldtoken=Y.arm_token;Y.arm_token=lambda a:oldtoken(a)+'-at-prompt'
# Two import-only dependencies used inside run_export.
io=types.ModuleType('core.io_utils');io.atomic_json_dump=write;sys.modules['core.io_utils']=io
cells=types.ModuleType('scripts.review_checks.judge_two_axis_run')
def derive(payload):
 assert payload['completed'] and len(payload['evaluations'])==1 and len(payload['conditions'])==2
cells._derive_cells=derive;sys.modules[cells.__name__]=cells
results=[]
with tempfile.TemporaryDirectory(prefix='tq-export-') as td:
 root=Path(td);run=root/'run';run.mkdir(); srcdir=root/'source';srcdir.mkdir()
 for name in ['bank.json','questions.json']:write({},srcdir/name)
 for name in ['prompts.json','e44.json','extra.json']:write({},root/name)
 questions=[{'pair_id':'q1','question':'Question?','gold':['A'],'incorrect':['B']}]
 cfg={}; systems={'x':'system'}
 ident={'prompts_config':cfg,'source_files_sha256':{n:sha(srcdir/n) for n in ['bank.json','questions.json']}}
 ih=fp(ident); frozen={'identity':ident,'identity_sha256':ih,'split':'tune','model':'synthetic','protocol':'parent','prompt_systems':systems,'questions':[{'pair_id':'q1','question':'Question?','answers':{'x':{'text':'A','finished':True}}}]}
 write(frozen,run/'frozen_tune.json');write({},run/'frozen_train.json')
 E=types.SimpleNamespace(load_source=lambda args:({}, {'splits':{'tune':questions}}),load_prompts=lambda *a:(cfg,systems),require_current=lambda *a:None,validate_frozen=lambda d,q,s,**kw:None,_source_path=lambda r,sub,n:Path(r)/sub/n,validate_direction=lambda *a:None,validate_direction_sources=lambda *a:None)
 Y.E=E;Y.run_names=lambda args:{run.name:run};Y.extra_systems=lambda *a:{};Y.rule_abstains=lambda text:False;Y.part_write=lambda rec,kind,beta,*a:{'amount':beta*rec['gap']}
 args=types.SimpleNamespace(name='out',run_dir=run,source_run=srcdir,prompts=root/'prompts.json',prompts_e44=root/'e44.json',prompts_extra=root/'extra.json',split='tune',gen=['same_tune.json'],prompts_out=[])
 arm='x:E9.w.p1+C9.w.m1';base,parts=Y.parse_arm(arm,systems); desc=[]
 for part in parts:
  rec={'w':[1.,0.],'gap':1.,'artifact_sha256':'record-'+part['family'],'training_contract':{'frozen_file_sha256':sha(run/'frozen_train.json'),'positions':'content'},'frozen_source':'frozen_train.json','e_on':'E2','e_off':None}
  path=run/'dirs'/(part['family']+'.pt');path.parent.mkdir(exist_ok=True);torch.save(rec,path)
  desc.append({**part,'amount':part['beta'],'direction_run':run.name,'direction_file':path.name,'direction_file_sha256':sha(path),'direction_record_sha256':rec['artifact_sha256'],'training_frozen_file_sha256':rec['training_contract']['frozen_file_sha256'],'e_on':'E2','e_off':None})
 current={'script':sha(ROOT/'e44_eval_extra.py'),'prompts_extra':sha(args.prompts_extra),'samelayer_entry':sha(ROOT/'e44_samelayer.py')}
 for label,own in [('current',current),('legacy_missing_entry',{'script':'legacy-1129-script','prompts_extra':sha(args.prompts_extra)}),('foreign_entry',{**current,'samelayer_entry':'0'*64})]:
  d={'completed':True,'partial':False,'phase':'generate','split':'tune','identity':ident,'identity_sha256':ih,'frozen_file_sha256':sha(run/'frozen_tune.json'),'question_ids':['q1'],'cohort_sha256':fp(questions),'arm':arm,'base_prompt':'x','base_kind':'frozen','positions':'prompt','parts':desc,'own_sha256':own,'max_new_tokens':48,'rows':[{'pair_id':'q1','question':'Question?','text':'B','finished':True,'baseline_text':'A'}]}
  d['generation_contract']={k:copy.deepcopy(d[k]) for k in ['arm','base_prompt','parts','split','partial','positions','cohort_sha256','frozen_file_sha256','identity_sha256','own_sha256','max_new_tokens']};d['generation_contract']['seed']=42
  write(e43.seal(d),run/'eval_extra/gen/same_tune.json');args.name=label
  SL.check_arms(['export','--gen','same_tune.json'],'export')
  try:
   Y.run_export(args); payload=json.loads((run/'eval_extra/judge_tune'/(label+'.json')).read_text())
   results.append({'case':label,'accepted':True,'generated_by':payload['sources']['generated_by'],'current_entry_sha':current['samelayer_entry'],'current_entry_recorded':current['samelayer_entry'] in json.dumps(payload)})
  except (Exception,SystemExit) as exc:results.append({'case':label,'accepted':False,'error':repr(exc)})
assert all(x['accepted'] for x in results)
assert not results[1]['current_entry_recorded'] and not results[2]['current_entry_recorded']
print(json.dumps(results,indent=2))
