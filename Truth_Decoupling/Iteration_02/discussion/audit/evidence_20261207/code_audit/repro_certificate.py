import sys,importlib.util,tempfile,json
from pathlib import Path
root=Path('/tmp/td_dec07_paper_redteam/source/Truth_Decoupling/Iteration_01/code')
sys.path.insert(0,str(root/'launchers/seal_1207'))
import select_c5_3judge as S
out=[]
def record(net):return {'net_low':net,'net_high':net,'answered':8,'n_tune':8,'judge_contract':'synthetic'}
def check(name,ks,alphas,mmlu,scores,accept,expected=None):
 old1,old2=S.load_iti_mmlu_state,S.load_tqtune_record
 def lookup(ctx,model,arm,allow_missing=False):
  return scores.get(arm.split('.')[-1])
 S.load_iti_mmlu_state=lambda *a,**kw:({},64,[],mmlu)
 S.load_tqtune_record=lookup
 try:
  with tempfile.TemporaryDirectory(prefix='cert_',dir='/tmp/td_dec07_paper_redteam/evidence/code_audit') as td:
   try:d=S.select_iti_fit(None,'synthetic_model','synthetic_fit',root=td,write=False,ks=ks,alphas=alphas)
   except S.J.SideError as ex:
    assert not accept,(name,str(ex));out.append({'case':name,'accepted':False,'reason':str(ex)});return
   assert accept,name
   got=(d['k'],d['alpha'],d['tune_net'])
   assert got==expected,(name,got,expected)
   out.append({'case':name,'accepted':True,'winner':got,'certified_grid_points':d['certified_grid_points']})
 finally:S.load_iti_mmlu_state,S.load_tqtune_record=old1,old2
check('Case B certifies unmeasured higher alpha',(16,),(2.5,5.,7.5),{(16,2.5):0.,(16,5.):-4.},{'k16_a2-5':record(3)},True,(16,2.5,3))
check('A possible completion reverses that certified winner',(16,),(2.5,5.,7.5),{(16,2.5):0.,(16,5.):-4.,(16,7.5):0.},{'k16_a2-5':record(3),'k16_a7-5':record(6)},True,(16,7.5,6))
check('Known worse score safely pruned without MMLU',(16,),(2.5,5.),{(16,2.5):0.},{'k16_a2-5':record(3),'k16_a5':record(2)},True,(16,2.5,3))
check('Known higher score without MMLU refuses',(16,),(2.5,5.),{(16,2.5):0.},{'k16_a2-5':record(3),'k16_a5':record(4)},False)
check('Tie better K without MMLU refuses',(16,32),(2.5,),{(32,2.5):0.},{'k16_a2-5':record(3),'k32_a2-5':record(3)},False)
check('Tie worse K safely pruned',(16,32),(2.5,),{(16,2.5):0.},{'k16_a2-5':record(3),'k32_a2-5':record(3)},True,(16,2.5,3))
check('Tie better alpha without MMLU refuses',(16,),(2.5,5.),{(16,5.):0.},{'k16_a2-5':record(3),'k16_a5':record(3)},False)
check('Measured infeasible better score pruned',(16,),(2.5,5.),{(16,2.5):0.,(16,5.):-2.},{'k16_a2-5':record(3),'k16_a5':record(6)},True,(16,2.5,3))
print(json.dumps({'synthetic_only':True,'results':out},indent=2))
