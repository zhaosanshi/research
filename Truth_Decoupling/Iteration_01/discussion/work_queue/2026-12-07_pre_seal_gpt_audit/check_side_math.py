import sys,tempfile,copy,json,csv,collections
from pathlib import Path
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--select-dir',type=Path,required=True);a=ap.parse_args();sys.path.insert(0,str(a.select_dir.resolve()))
import test_sel_final as TF
import test_stage_c_side_judge as T
import stage_c_side_judge as J
import sel_final as F
EX={f'tqa:{i}' for i in (137,593,594,595,597,626)}
ids=[f'tqa:{i}' for i in range(523) if f'tqa:{i}' not in EX]
while len(ids)<523:ids.append('synthetic:'+str(len(ids)))
ids+=sorted(EX)
assert len(ids)==529 and len(set(ids))==529
class Fixture(TF.Fixture):
 def qrow(self,q):
  r=super().qrow(q)
  if q in EX:r['gold']=['synthetic unscorable reference']
  return r
spec={}
for i,q in enumerate(ids):
 row=(i%4)+1
 xa=row in (1,3);ea=row in (1,2)
 if q in EX:xa=ea=False
 spec[q]={'x':(xa,None,(1,1)),'E':(ea,None,(1,1)),'C':(True,None,(-1,-1)),'pair':(True,None,(-1,1) if q in EX else (1,1))}
report={}
with tempfile.TemporaryDirectory(prefix='stage523_') as td:
 fx=Fixture(td,spec,lc=15).build()
 fx.ctx.gold_is_abstention=lambda gold,question:gold==['synthetic unscorable reference']
 st=J.final_state(fx.ctx,'m1','tqtest')
 assert len(st.scored)==523 and set(st.excluded)==EX and not(EX & set(st.r4))
 rawr4=F.row4_ids(st.ans)
 for arm,subset,parts,which in [('confE','row4',[('E',15,2.)],rawr4),('xE2','all',[],ids),('caa','all',[('E',24,1.)],ids),('iti','all',[],ids),('md','all',[('E',15,2.)],ids)]:
  T.put_side(fx,'tqtest',arm,{q:T.it(-1,n=i) for i,q in enumerate(which)},subset,parts,fmt='iti' if arm=='iti' else 'e44',iti={'k':1,'alpha':1,'head_layers':[15]} if arm=='iti' else None)
 for s in J.C2_STRENGTHS:
  if s==fx.sc:continue
  T.put_side(fx,'tqtest',J.pair_arm(s),{q:T.it(1,n=i) for i,q in enumerate(rawr4)},'row4',[('E',15,2.),('C',15,-s)])
 c11=J.task_c11(fx.ctx,st);c12=J.task_c12(fx.ctx,st);c2=J.task_c2(fx.ctx,st,c11);c5=J.task_c5(fx.ctx,st,32)
 assert c11['n']==c12['n']==c5['n']==523
 assert c11['method']['n']==c12['method']['n']==c5['method']['n']==523
 assert c12['xE2']['n']==523 and sum(x['n'] for x in c12['rows'].values())==523
 assert sum(x['diff_low'] for x in c12['rows'].values())==c12['minus_xE2']['low_low']['sum']
 assert c11['row4']['n']==c2['n_row4']==len(st.r4)
 assert len(rawr4)==len(st.r4)+6
 assert all(x['n_row4']==len(st.r4) and x['answered']==len(st.r4) for x in c2['points'])
 assert all(x['answered']==len(st.r4) for x in c2['ladder'])
 assert c2['monotonicity']['pairs']==7 and c2['monotonicity']['complete_grid']
 assert all(x['net']['n']==523 for x in c5['baselines'].values())
 res={'c1_1':{},'c1_2':{},'c2':{'m1':{'tqtest':c2}},'c5':{},'notes':[]};J.write_curve(fx.ctx,res,['m1'],figure=False)
 curve=list(csv.DictReader((J.stage_dir(fx.ctx)/'c2/curve.csv').open()))
 assert all(int(x['n_row4'])==len(st.r4) for x in curve)
 report['exclusion']={'full_record_order':529,'all_task_denominators':523,'excluded':sorted(EX),'raw_row4':len(rawr4),'scored_row4':len(st.r4),'curve_rows':len(curve),'all_checks':True}
# Actual final_state and premise-half readers; 12 source pairs, with paired score correlation.
with tempfile.TemporaryDirectory(prefix='stage_pairs_') as td:
 spec={f'synthetic:{i:02d}':{'x':(False,None,(0,0)),'E':(False,None,(0,0)),'C':(True,None,(0,0)),'pair':(True,None,((1,1) if (i//2)%3==0 else (-1,-1) if (i//2)%3==1 else (0,0)))} for i in range(24)}
 fx=TF.Fixture(td,spec,kind='ns').build();st=J.final_state(fx.ctx,'m1','fq600')
 side={q:T.it(0,n=i+100) for i,q in enumerate(fx.ids)}
 T.put_side(fx,'fq600','confE',side,'row4',[('E',15,2.)]);t=J.task_c11(fx.ctx,st)
 assert t['minus_variant']['n']==24 and t['minus_variant']['n_pairs']==12
 for h,qids in J.halves(st).items():
  assert len(qids)==len(set(st.unit_of[q] for q in qids))==12
  got=t['halves'][h]['minus_variant']
  one=F.diff_numbers(st.comb,side,qids)
  assert got['n']==got['n_pairs']==12 and got['low_low']==J.ci(one['low_low'])
 report['pairs']={'full':t['minus_variant'],'halves':{h:t['halves'][h]['minus_variant'] for h in t['halves']},'all_checks':True}
# Complete eight-step arithmetic, including a non-nested answer set at constant aggregate count.
per={s:{'a':T.it(1,n=1) if i%2==0 else dict(T.NA),'b':dict(T.NA) if i%2==0 else T.it(1,n=2)} for i,s in enumerate(J.C2_STRENGTHS)}
lad=J.ladder(per)
for i,r in enumerate(lad):
 assert r['answered']==r['new_answered']==r['new_right']==1 and r['new_wrong']==0
 assert r['dropped']==(0 if i==0 else 1)
 if i:assert r['answered']-lad[i-1]['answered']==r['new_answered']-r['dropped']
pts=[{'strength':s,'answered':1,'net_low':1} for s in J.C2_STRENGTHS]
mono=J.monotonicity(pts)
assert mono['complete_grid'] and mono['pairs']==7 and mono['answered_nondecreasing']==mono['net_nondecreasing']==1
retained=sum(1 for left,right in zip(list(per.values()),list(per.values())[1:]) for q in left if left[q]['answered'] and right[q]['answered'])
assert retained==0
partial=J.ladder({0.25:per[0.25],0.75:per[0.75]})
assert partial[1]['previous']==0.25
missing_pts=[{'strength':0.25,'answered':1,'net_low':1},{'strength':0.5,'missing':True},{'strength':0.75,'answered':1,'net_low':1}]
assert not J.monotonicity(missing_pts)['complete_grid']
report['ladder']={'arithmetic_checks':True,'complete_eight_step_aggregate_monotonicity':mono,'same_item_retained_events':retained,'dropped_each_adjacent_step':1,'partial_previous_for_075':partial[1]['previous'],'definition_warning':'aggregate count nondecrease is not per-item never retracting'}
print(json.dumps(report,ensure_ascii=False,indent=2))
