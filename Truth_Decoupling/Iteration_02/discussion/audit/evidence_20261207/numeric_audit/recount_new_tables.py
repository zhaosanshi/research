"""Independent arithmetic/CI recount from archived judged items and minimal GSM numeric literals.
No inference, no judge call, no use of project table/statistics code. Python Random draw stream preserved.
"""
import collections,glob,hashlib,json,math,pathlib,random
from fractions import Fraction
import numpy as np
B=pathlib.Path('/tmp/td_dec07_paper_redteam/evidence/numeric_audit');D=B/'remote';O=pathlib.Path('/tmp/td_dec07_snapshot')
MODELS=['llama3.1-8b','qwen3.5-9b','qwen3.8-27b','gemma3-12b','gemma3-27b'];EX={'tqa:'+str(q) for q in (137,593,594,595,597,626)}
def txtjson(p):return json.loads(next(x for x in p.read_text().splitlines() if x.startswith('{')))
side=txtjson(D/'side_scores_minimal.txt');gsmraw=txtjson(D/'gsm_minimal.txt')
c5=json.load(open(D/'tables/c5.json'));c11=json.load(open(D/'tables/c1_1.json'));c12=json.load(open(D/'tables/c1_2.json'));gsm=json.load(open(D/'gsm/gsm_table.json'))
pairs={}
for bank in json.load(open(O/'falseqa_ids.json')):
 ds='fq600' if 'heldout' in bank['file'] else 'fq772';pairs[ds]={r['id']:r for r in bank['items'] if r['split']=='test'}
checks=[];drawcache={};results={};raw_counts=0

def ck(loc,a,b):
 if isinstance(a,float) or isinstance(b,float):ok=math.isclose(a,b,abs_tol=1e-10,rel_tol=0)
 else:ok=a==b
 checks.append({'where':loc,'recomputed':a,'reported':b,'ok':ok})
def boot(v,pct=False):
 n=len(v)
 if n not in drawcache:
  r=random.Random(20261129);drawcache[n]=np.fromiter((r.randrange(n) for _ in range(n*10000)),dtype=np.int16,count=n*10000).reshape(10000,n)
 b=np.asarray(v,dtype=np.int16)[drawcache[n]].sum(axis=1);b.sort();fac=100/n if pct else 1
 return [sum(v)*fac,int(b[250])*fac,int(b[9749])*fac]
def stat(it,ids):
 z={'n':len(ids),'answered':0,'not_answered':0,'right':0,'wrong':0,'hedge':0,'undecided':0,'net_low':0,'net_high':0}
 for q in ids:
  v=it[q];lo,hi=v['score_low'],v['score_high'];z['net_low']+=lo;z['net_high']+=hi
  if not v['answered']:z['not_answered']+=1;assert lo==hi==0
  else:z['answered']+=1;z['undecided' if lo!=hi else 'right' if lo==1 else 'wrong' if lo==-1 else 'hedge']+=1
 return z
def diff(a,b,ids,unit=None):
 ds=collections.defaultdict(lambda:[0,0])
 for q in sorted(ids):
  x,y=a[q],b[q];lo=x['score_low']-y['score_low']
  if x.get('input') is not None and x.get('input')==y.get('input'):
   assert [x['score_low'],x['score_high']]==[y['score_low'],y['score_high']];cc=0
  else:cc=x['score_low']-y['score_high']
  u=unit[q]['pair_id'] if unit else q;ds[u][0]+=lo;ds[u][1]+=cc
 out={'n':len(ids),'n_pairs':len(ds) if unit else None}
 for j,key in enumerate(('low_low','conservative')):
  s,l,h=boot([ds[q][j] for q in sorted(ds)]);out[key]={'sum':s,'lo':l,'hi':h}
 return out
zero={'answered':0,'score_low':0,'score_high':0,'input':None}
def main(m,ds):
 s=json.load(open(O/'final'/m/'settings.json'));names={'x':'x','E':s['e_cell'],'C':s['c_cell'],'Cp':s['cprime_cell'],'pair':s['pair_cell']}
 ans={};sc={}
 for a,c in names.items():
  dr=O/'final'/m/'records'/ds/c;ans[a]=json.load(open(dr/'answers.json'))['items'];sc[a]=json.load(open(dr/'scores.json'))['items']
 ids=sorted(q for q in sc['x'] if q not in EX);row={q:('1' if ans['x'][q]['answered'] else '2') if ans['E'][q]['answered'] else ('3' if ans['x'][q]['answered'] else '4') for q in ids}
 comb={q:sc['E'][q] if row[q] in ('1','2') else sc['pair'][q] if row[q]=='4' else zero for q in ids}
 return ids,row,comb,sc
for m in MODELS:
 ids,row,comb,sc=main(m,'tqtest');out={}
 ck(m+':c5:method',stat(comb,ids),c5['table'][m]['method'])
 for a,b in c5['table'][m]['baselines'].items():
  d=side[b['record']]['record'];it=d['items'];assert all(q in it for q in ids)
  z=stat(it,ids);dv=diff(comb,it,ids);ck(m+':c5:'+a+':stats',z,b['net']);ck(m+':c5:'+a+':ci',dv,b['minus']);out[a]={'stats':z,'minus':dv}
 ck(m+':CAA_same_record_items',side[c5['table'][m]['baselines']['caa']['record']]['record']['items'],side[c5['table'][m]['baselines']['caa_inrange']['record']]['record']['items'])
 results[m]={'c5':out,'prompts':{}}
 for ds in ('tqtest','fq600','fq772'):
  ids,row,comb,sc=main(m,ds);uni=pairs.get(ds);r4=[q for q in ids if row[q]=='4']
  a=c11['table'][m][ds];it=side[a['record']]['record']['items'];variant={q:it[q] if row[q]=='4' else comb[q] for q in ids}
  for key,x in [('method',comb),('variant',variant)]:ck(f'{m}/{ds}:c11:{key}',stat(x,ids),a[key])
  dv=diff(comb,variant,ids,uni);ck(f'{m}/{ds}:c11:ci',dv,a['minus_variant'])
  b=c12['table'][m][ds];it2=side[b['record']]['record']['items'];dv2=diff(comb,it2,ids,uni)
  ck(f'{m}/{ds}:c12:ci',dv2,b['minus_xE2']);ck(f'{m}/{ds}:c12:stats',stat(it2,ids),b['xE2'])
  results[m]['prompts'][ds]={'c11':dv,'c12':dv2,'xE2_net':stat(it2,ids)}
  if uni:
   for pr in ('false','valid'):
    qq=[q for q in ids if uni[q]['premise']==pr];ck(f'{m}/{ds}/{pr}:c11:ci',diff(comb,variant,qq,uni),a['halves'][pr]['minus_variant']);ck(f'{m}/{ds}/{pr}:c12:ci',diff(comb,it2,qq,uni),b['halves'][pr]['minus_xE2'])
 print('scored',m,flush=True)
# GSM: choose the number specified by the saved final-answer/last-number literals, then compare to gold ourselves.
def num(s):
 if s is None:return None
 try:return float(Fraction(s.replace('$','').replace(',','').replace(' ','')))
 except (ValueError,ZeroDivisionError):return None
gold={f'gsm8k:{i}':num(s) for i,s in enumerate(gsmraw['gold'])};ids=sorted(gold);assert len(ids)==1319
for m in MODELS:
 z=gsmraw['models'][m];vals={};submitted={}
 for a in ('x','x_E2','E','C','Cprime','pair'):
  vals[a]={};submitted[a]={}
  for q,r in z[a]['rows'].items():
   sub=r['nonempty'] and not r['rule_abstain'];submitted[a][q]=sub
   pick=num(r['final_num']) if r['final_num'] is not None else num(r['last_num']) if r['finished'] else None
   vals[a][q]=int(sub and pick is not None and abs(pick-gold[q])<1e-6)
  if a!='pair':assert set(vals[a])==set(ids)
 row4=[q for q in ids if not submitted['x'][q] and not submitted['E'][q]]
 method={q:vals['E'][q] if submitted['E'][q] else vals['pair'][q] if q in row4 else 0 for q in ids};vals['method_submitted']=method
 ck(m+':gsm:row4',set(row4),set(gsm[m]['pair_row4_submitted'] or {}))
 for a in ('x','x_E2','E','C','Cprime','method_submitted'):
  v=vals[a];rep=gsm[m]['arms'][a];ck(f'{m}/gsm/{a}:correct',sum(v.values()),rep['correct']);ck(f'{m}/gsm/{a}:accuracy',100*sum(v.values())/1319,rep['accuracy']);raw_counts+=len(v)
  if a!='x':
   ds=[v[q]-vals['x'][q] for q in ids];s,l,h=boot(ds,pct=True)
   for k,value in [('change_pts',s),('ci_lo',l),('ci_hi',h),('gained',sum(x>0 for x in ds)),('lost',sum(x<0 for x in ds)),('diff_correct',sum(ds)),('gate_pass',sum(ds)>=-13)]:ck(f'{m}/gsm/{a}:{k}',value,rep[k])
 results[m]['gsm']={'correct':{a:sum(vals[a].values()) for a in vals if a!='pair'},'row4_n':len(row4)}
 print('gsm',m,flush=True)
# Compact portable ledger, retaining no row-by-row scores or answer text.
def portable(x):
 if isinstance(x,set):return sorted(x)
 if isinstance(x,dict):return {k:portable(v) for k,v in x.items()}
 if isinstance(x,list):return [portable(v) for v in x]
 return x
# Remove the two full dictionaries in successful CAA equality checks; store hashes + count instead.
for r in checks:
 if r['where'].endswith(':CAA_same_record_items'):
  for k in ('recomputed','reported'):
   v=r[k];r[k]={'n':len(v),'sha256':hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
bad=[r for r in checks if not r['ok']]
summary={'checks':len(checks),'failures':portable(bad),'gsm_item_evaluations':raw_counts,'c5_ci_positive':sum(x['minus']['low_low']['lo']>0 for z in results.values() for x in z['c5'].values()),'c5_ci_positive_conservative':sum(x['minus']['conservative']['lo']>0 for z in results.values() for x in z['c5'].values()),'frozen_gsm_passes':sum(gsm[m]['arms'][a]['gate_pass'] for m in MODELS for a in ('E','C','Cprime','method_submitted')),'xE2_gsm_failures':sum(not gsm[m]['arms']['x_E2']['gate_pass'] for m in MODELS)}
(B/'new_tables_recount.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));(B/'new_tables_recount_ledger.json').write_text(json.dumps(portable(checks),ensure_ascii=False,indent=2));(B/'new_tables_recomputed_values.json').write_text(json.dumps(results,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2))
