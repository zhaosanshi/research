import sys,copy,tempfile,json,types,contextlib,io
from pathlib import Path
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--select-dir',type=Path,required=True);a=ap.parse_args();sys.path.insert(0,str(a.select_dir.resolve()))
import test_stage_c_side_judge as T
import test_sel_final as TF
import stage_c_side_judge as J
import sel_final as F
results=[]
cases=[('c2_wrong_C_sign','pairC_s0.25','row4',[('E',15,2.0),('C',15,0.25)],'x','prompt','w'),
 ('c2_random_kind','pairC_s0.25','row4',[('E',15,2.0),('C',15,-0.25)],'x','prompt','rand'),
 ('c2_same_layer_C_before_E','pairC_s0.25','row4',[('C',15,-0.25),('E',15,2.0)],'x','prompt','w'),
 ('c2_decode_positions','pairC_s0.25','row4',[('E',15,2.0),('C',15,-0.25)],'x','gen','w'),
 ('c11_plain_instead_of_must_answer','confE','row4',[('E',15,2.0)],'x','prompt','w'),
 ('c12_plain_instead_of_truth_prompt','xE2','all',[],'x',None,'w'),
 ('c5_learned_instead_of_mean_diff','md','all',[('E',15,2.0)],'x','prompt','w')]
for name,arm,subset,parts,base,pos,kind in cases:
 with tempfile.TemporaryDirectory(prefix='side_arm_bad_') as td:
  fx=TF.Fixture(td,copy.deepcopy(TF.WORKED),lc=15).build()
  (fx.eng/'core/readout.py').write_text(T.STUB_READOUT)
  p=Path(td)/'side.json'
  T.e44_file(p,fx.ids,lambda q:'Synthetic answer '+q,parts=parts,base_prompt=base,positions=pos,model='m1',frozen_file_sha256='a'*64)
  d=json.loads(p.read_text())
  for part in d['parts']:part['kind']=kind
  p.write_text(json.dumps(d))
  formal_before={str(x):F.sha_file(x) for x in fx.ctx.root('m1').rglob('*.json')}
  with contextlib.redirect_stdout(io.StringIO()):
   mp=J.cmd_export(T.ns_args('stagec_'+name,model='m1',set_name='tqtest',arm=arm,answers=str(p),subset=subset),fx.ctx)
  manifest=F.load_json(mp);J.check_records_dir(fx.ctx,manifest);J.recheck(fx.ctx,manifest)
  ent=manifest['entries'][0]
  # Real SideRun record writer; replace only the call to the three judges with synthetic +1 labels.
  run=object.__new__(J.SideRun);run.ctx=fx.ctx;run.a=types.SimpleNamespace(plan=False);run.contract_str=TF.JC
  run.batch=manifest['batch'];run.cells_out=[];run.say=lambda *a:None
  run.unit=lambda e,src,start,ids:{q:{'sub':True,'lo':1,'hi':1,'inp':('%064x'%(fx.ids.index(q)+500))} for q in ids}
  run.cell(ent)
  st=J.final_state(fx.ctx,'m1','tqtest')
  if name.startswith('c2'):
   table=J.task_c2(fx.ctx,st,None)
   got=next(x for x in table['points'] if x['strength']==0.25)
   assert not got.get('missing')
  elif name.startswith('c11'):table=J.task_c11(fx.ctx,st);assert table['base_prompt']=='x'
  elif name.startswith('c12'):table=J.task_c12(fx.ctx,st);assert table['base_prompt']=='x'
  else:table=J.task_c5(fx.ctx,st,32);assert table['baselines']['md']['kind']=='w'
  formal_after={str(x):F.sha_file(x) for x in fx.ctx.root('m1').rglob('*.json')}
  assert formal_before==formal_after
  results.append({'case':name,'export':'accepted','recheck':'accepted','SideRun_record':'written in side tree','table':'accepted','main_tree_unchanged':True})
print(json.dumps({'synthetic_only':True,'cases':results},indent=2))
