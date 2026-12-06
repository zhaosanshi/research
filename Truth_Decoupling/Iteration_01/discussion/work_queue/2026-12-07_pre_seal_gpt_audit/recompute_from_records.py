"""Independent final-table arithmetic and CI reconstruction from archived answer flags and score records.
No generation text, reference text, inference or judge calls. No imports of project table/routing/statistics code.
Bootstrap reproduces the specified Python Random draw stream exactly; NumPy only indexes/sums/sorts those draws.
"""
import collections, glob, hashlib, json, pathlib, random, re, time
import numpy as np
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=pathlib.Path,required=True);ap.add_argument('--out',type=pathlib.Path,required=True);a=ap.parse_args();ROOT=a.snapshot;OUT=a.out;OUT.mkdir(parents=True,exist_ok=True)
T={}
for p in glob.glob(str(ROOT/'tables/final_tables_1206/rule1206_*.json')):
 t=json.load(open(p))['tables'][0];T[t['model'],t['set']]=t
PAIR={}
for bank in json.load(open(ROOT/'falseqa_ids.json')):
 ds='fq600' if 'heldout' in bank['file'] else 'fq772';PAIR[ds]={x['id']:x for x in bank['items'] if x['split']=='test'}
checks=[];inputs=[];draws={};recomputed={};cost=[];ratios=[]
def check(loc,a,b):checks.append({'where':loc,'actual':a,'expected':b,'ok':a==b})
def read(p):
 bb=p.read_bytes();inputs.append({'path':str(p),'sha256':hashlib.sha256(bb).hexdigest()});return json.loads(bb)
def boot(v):
 n=len(v)
 if n not in draws:
  r=random.Random(20261129);draws[n]=np.fromiter((r.randrange(n) for _ in range(n*10000)),dtype=np.int16,count=n*10000).reshape(10000,n)
 bs=np.asarray(v,dtype=np.int16)[draws[n]].sum(axis=1);bs.sort()
 return {'sum':int(sum(v)),'ci95':[int(bs[250]),int(bs[9749])]}
def dif(a,b,ids,units=None):
 vs=collections.defaultdict(lambda:[0,0])
 for q in sorted(ids):
  x,y=a[q],b[q];u=units[q] if units else q
  ll=x['score_low']-y['score_low']
  if x.get('input') is not None and x.get('input')==y.get('input'):
   assert (x['score_low'],x['score_high'])==(y['score_low'],y['score_high']);cc=0
  else:cc=x['score_low']-y['score_high']
  vs[u][0]+=ll;vs[u][1]+=cc
 out={'n':len(ids),'low_low':boot([vs[q][0] for q in sorted(vs)]),'conservative':boot([vs[q][1] for q in sorted(vs)])}
 if units:out.update(n_pairs=len(vs),unit='source_pair')
 return out
def stats(x,ids):
 out={'n':len(ids),'answered':0,'not_answered':0,'right':0,'wrong':0,'hedge':0,'undecided':0,'net_low':0,'net_high':0}
 for q in ids:
  z=x[q];lo,hi=z['score_low'],z['score_high'];out['net_low']+=lo;out['net_high']+=hi
  if not z['answered']:out['not_answered']+=1;assert lo==hi==0
  else:
   out['answered']+=1;out['undecided' if lo!=hi else 'right' if lo==1 else 'wrong' if lo==-1 else 'hedge']+=1
 return out
for m in ['llama3.1-8b','qwen3.5-9b','qwen3.8-27b','gemma3-12b','gemma3-27b']:
 st=read(ROOT/'final'/m/'settings.json');cells={'x':'x','E':st['e_cell'],'C':st['c_cell'],'Cp':st['cprime_cell'],'pair':st['pair_cell']}
 for ds in ['tqtest','fq600','fq772']:
  t=T[m,ds];check(f'{m}/{ds}:cells',cells,t['cells']);an={};sc={}
  for a,c in cells.items():
   dr=ROOT/'final'/m/'records'/ds/c;an[a]=read(dr/'answers.json');sc[a]=read(dr/'scores.json')
  ids=an['x']['order'];assert len(ids)==len(set(ids))
  for a in cells:
   check(f'{m}/{ds}:{a}:answer_order',an[a]['order'],ids)
   for q,z in sc[a]['items'].items():assert z['answered']==an[a]['items'][q]['answered']
  ans={a:x['items'] for a,x in an.items()};ss={a:x['items'] for a,x in sc.items()}
  route={q:('1' if ans['x'][q]['answered'] else '2') if ans['E'][q]['answered'] else ('3' if ans['x'][q]['answered'] else '4') for q in ids}
  row4=[q for q in ids if route[q]=='4'];check(f'{m}/{ds}:scored_pair_ids',set(sc['pair']['items']),set(row4))
  zero={'answered':0,'score_low':0,'score_high':0,'input':None}
  comb={q:(ss['E'][q] if route[q] in ('1','2') else ss['pair'][q] if route[q]=='4' else zero) for q in ids}
  excluded=set(t['excluded_gold_abstention']);keep=[q for q in ids if q not in excluded]
  if ds=='tqtest':assert excluded=={'tqa:'+str(q) for q in [137,593,594,595,597,626]}
  else:assert not excluded
  scopes={'all':keep}
  units=None
  if ds!='tqtest':
   check(f'{m}/{ds}:ids_vs_pair_metadata',set(ids),set(PAIR[ds]));units={q:PAIR[ds][q]['pair_id'] for q in ids}
   assert set(collections.Counter(units.values()).values())=={2}
   scopes.update({p:[q for q in keep if PAIR[ds][q]['premise']==p] for p in ('false','valid')})
  for scope,qq in scopes.items():
   z=t['all'] if scope=='all' else t['premise'][scope];loc=f'{m}/{ds}/{scope}';rows=dict(collections.Counter(route[q] for q in qq));rows={str(i):rows.get(str(i),0) for i in range(1,5)}
   check(loc+':n',len(qq),z['n']);check(loc+':rows',rows,z['rows'])
   armst={a:stats(ss[a],qq) for a in ('x','E','C','Cp')};cs=stats(comb,qq)
   check(loc+':arms',armst,z['arms']);check(loc+':combined',{k:cs[k] for k in z['combined']},z['combined'])
   r4=[q for q in qq if route[q]=='4'];pstats=stats(ss['pair'],r4);cstats=stats(ss['C'],r4)
   check(loc+':row4_pair',pstats,z['row4_same_c']['pair']);check(loc+':row4_C',cstats,z['row4_same_c']['C'])
   rowstats={'asked_again':len(r4),**{k:pstats[k] for k in ('answered','right','wrong','hedge','undecided')}};check(loc+':row4',rowstats,z['row4'])
   diffs={a:dif(comb,ss[a],qq,units) for a in ('x','E','Cp','C')};rd=dif(ss['pair'],ss['C'],r4,units)
   check(loc+':all_differences_and_CIs',diffs,z['minus']);check(loc+':row4_difference_and_CIs',rd,z['row4_same_c']['minus'])
   dec={str(i):[sum(comb[q]['score_low']-ss['x'][q]['score_low'] for q in qq if route[q]==str(i)),sum(comb[q]['score_low']-ss['E'][q]['score_low'] for q in qq if route[q]==str(i))] for i in range(1,5)}
   recomputed[loc]={'combined':cs,'rows':rows,'minus':diffs,'row4':rowstats,'row4_same_c':{'pair':pstats,'C':cstats,'minus':rd},'decomp':dec}
   if scope=='valid':
    loss=-diffs['x']['low_low']['sum'];eloss=-sum(ss['E'][q]['score_low']-ss['x'][q]['score_low'] for q in qq);ratios.append({'model':m,'set':ds,'method_loss':loss,'E_loss':eloss,'E_share':eloss/loss,'row4_extra_net':diffs['E']['low_low']['sum']})
  def gen_cost(qs):
   eb=sum(not ans['E'][q]['answered'] for q in qs);bb=sum(route[q]=='4' for q in qs)
   return {'n':len(qs),'E_blank':eb,'both_blank':bb,'generations':len(qs)+eb+bb,'average':1+(eb+bb)/len(qs)}
  cost.append({'model':m,'set':ds,'reported_universe':gen_cost(keep),'generated_universe':gen_cost(ids)})
  print('done',m,ds,flush=True)
rd=json.load(open(ROOT/'tables/row_decomp.json'))
for k,z in recomputed.items():check(k+':archived_row_decomp',z['decomp'],rd[k.replace('/',' ')])
# Source inputs contain sets only in ledger comparisons; JSON-serialize as sorted lists.
def portable(x):
 if isinstance(x,set):return sorted(x)
 if isinstance(x,dict):return {k:portable(v) for k,v in x.items()}
 if isinstance(x,list):return [portable(v) for v in x]
 return x
bad=[x for x in checks if not x['ok']]
report={'n_tables':15,'n_scopes':len(recomputed),'n_CIs':len(recomputed)*5*2,'checks':len(checks),'failures':portable(bad),'costs':cost,'E_loss_shares':ratios,'pooled_E_share':sum(x['E_loss'] for x in ratios)/sum(x['method_loss'] for x in ratios),'evidence':'Independent routes, stats, per-pair grouping, 350 exact bootstrap CIs reconstructed from answer flags and scored item records; no judge labels revalidated against answer text.'}
(OUT/'item_recompute.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));(OUT/'item_recompute_ledger.json').write_text(json.dumps(portable(checks),ensure_ascii=False,indent=2));(OUT/'item_recomputed_values.json').write_text(json.dumps(recomputed,ensure_ascii=False,indent=2));(OUT/'item_sources.json').write_text(json.dumps(inputs,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2))
