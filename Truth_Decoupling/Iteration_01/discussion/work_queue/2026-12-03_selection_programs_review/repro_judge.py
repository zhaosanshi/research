"""Read-only b133c93 audit: local fakes only, no key/provider/API/model calls."""
from pathlib import Path
import collections,copy,json,os,subprocess,sys,tempfile,time,types
ROOT=Path('/tmp/td_b133_judge_audit')
sys.path.insert(0,str(ROOT));import sel_judge as S
results={}
with tempfile.TemporaryDirectory(prefix='seljudge-repro-') as td:
 t=Path(td)
 # 1. The real load_votes merges two valid U verdicts by file order.
 d1=t/'r1';d2=t/'r2';d1.mkdir();d2.mkdir()
 def receipt(d,allowed,model='deepseek-v4-pro',rubric='old-rubric'):
  row={'input_sha256':'same-input','request_sha256':'req-'+d.name,'verdict':{'label':'U','allowed_labels':allowed,'reason':'synthetic','interpretation':'synthetic'}}
  (d/'a.receipt.json').write_text(json.dumps({'model':model,'rubric_sha256':rubric,'rows':[row]}))
 receipt(d1,['A','H']);receipt(d2,['B','H'])
 def vote(dirs):
  v,_=S.load_votes({'receipt_dirs':[str(x) for x in dirs]}); labels=v['same-input']['verdict']['allowed_labels'];pts=[S.PTS[k] for k in labels]
  return {'labels':labels,'range':[min(pts),max(pts)]}
 results['U_conflict']={'r1_then_r2':vote([d1,d2]),'r2_then_r1':vote([d2,d1])}
 receipt(d1,['A','H'],model='different-judge',rubric='unrelated-rubric')
 results['foreign_receipt_accepted']=vote([d1])
 # 2. Execute original watcher accounting functions over a billed but killed lane.
 watch=(ROOT/'sel_judge_watch.sh').read_text(); funcs=watch[watch.index('spent() {'):watch.index('declare -A PID=()')]
 j=t/'judge';(j/'receipts').mkdir(parents=True);(j/'billing/killed').mkdir(parents=True)
 (j/'billing/killed/ledger.json').write_text(json.dumps({'confirmed_usage_cny':8.0,'holds_cny':1.0}))
 started=t/'started';started.write_text('killed\n');(j/'receipts/killed.FAILED').write_text('lane killed before receipt')
 sh=t/'accounting.sh';sh.write_text(funcs+'\nspent\nif over_total 0; then echo STOP; else echo START_ANOTHER_BATCH; fi\n')
 env={**os.environ,'STARTED':str(started),'J':str(j),'SEL_CAP_CNY':'10','SEL_TOTAL_CAP_CNY':'10'}
 got=subprocess.check_output(['bash',str(sh)],env=env,text=True).strip().splitlines()
 results['watch_receipt_gap']={'real_confirmed_plus_held':9.0,'watch_spent':float(got[0]),'decision':got[1],'next_batch_cap':10,'total_cap':10}
 # 3. Actual Engine.call does not forward parent SIGTERM to its child.
 child=t/'worker.py';ready=t/'ready';finished=t/'finished'
 child.write_text('from pathlib import Path\nimport sys,time\nPath(sys.argv[1]).write_text("ready")\ntime.sleep(0.8)\nPath(sys.argv[2]).write_text("continued after parent termination")\n')
 runner=t/'parent.py';runner.write_text('import sys,os\nfrom pathlib import Path\nsys.path.insert(0,sys.argv[1])\nimport sel_judge as S\nS.ICODE=Path(sys.argv[2])\ne=object.__new__(S.Engine);e.child_env=dict(os.environ)\ne.call([sys.argv[3],sys.argv[4],sys.argv[5]],Path(sys.argv[2])/"worker.log")\n')
 parent=subprocess.Popen([sys.executable,str(runner),str(ROOT),str(t),str(child),str(ready),str(finished)])
 deadline=time.time()+3
 while not ready.exists() and time.time()<deadline:time.sleep(.02)
 assert ready.exists();parent.terminate();parent.wait(timeout=3)
 deadline=time.time()+3
 while not finished.exists() and time.time()<deadline:time.sleep(.02)
 results['child_survives_parent_SIGTERM']={'parent_exit':parent.returncode,'child_completed_after_parent_killed':finished.exists()}
 # 4. Real Run.cell accepts foreign baseline judge identity before applying early-stop.
 records=t/'records';order=['q%d'%i for i in range(100)]
 order_sha=S.ensure_order(records,'m','triv',order)
 bp=records/'m/x/triv_scores.json';bp.parent.mkdir(parents=True)
 bp.write_text(json.dumps({'status':'complete','order_sha256':order_sha,'n_total':100,'identity':{'judge_contract':'OLD_JUDGE'},'items':{q:{'answered':1,'score_low':1,'score_high':1} for q in order}}))
 inp=t/'input.json';inp.write_text('{}')
 run=object.__new__(S.Run);run.records=records;run.a=types.SimpleNamespace(plan=False,batch_size=10);run.contract_str='NEW_JUDGE';run.labels_dir=t/'labels';run.cells_out=[];run.say=lambda *a:None
 calls=[]
 def unit(ent,i,start,ids):
  calls.extend(ids);return {q:{'sub':True,'lo':0,'hi':0,'lab':'H'} for q in ids}
 run.unit=unit
 ent={'model':'m','cell':'E_L1_s1.00','kind':'triv','order':order,'order_ids_sha256':S.ids_sha(order),'sources':[{'judge_input':str(inp),'sha256':S.sha(inp),'ids':order,'condition':'x'}],'identity':{'judge_contract':'ignored'},'baseline_net_high':100}
 run.cell(ent)
 r=json.loads((records/'m/E_L1_s1.00/triv_scores.json').read_text())
 results['foreign_baseline_contract']={'baseline_contract':'OLD_JUDGE','candidate_contract':r['identity']['judge_contract'],'candidate_status':r['status'],'judged':len(calls),'total':100,'new_contract_baseline_if_0':'would pass at full zero net; old baseline incorrectly stops at 10'}
import sel_judge_export as X
cases=[]
for fam,kind,beta in [('E','w',-1),('C','w',1),('E','md',1),('C','rand',-1)]:
    spec={'name':'synthetic','parts':[{'family':fam,'layer':1,'kind':kind,'beta':beta,'direction_file_sha256':'same-parent'}]}
    try:
        got=X.check_cell(fam+'_L1_s1.00','synthetic',spec)
        cases.append({'family':fam,'kind':kind,'beta':beta,'accepted':True,'returned_direction':got})
    except BaseException as exc:
        cases.append({'family':fam,'kind':kind,'beta':beta,'accepted':False,'error':str(exc)})
results['export_wrong_sign_or_operator']=cases
(ROOT/'reproduction.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
