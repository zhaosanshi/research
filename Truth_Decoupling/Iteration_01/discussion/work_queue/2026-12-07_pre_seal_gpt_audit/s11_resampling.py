"""Read-only local snapshot arithmetic: fixed selected set vs reselecting bottom-k in each resample."""
import json,random,collections
from pathlib import Path
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
root=a.snapshot;exclude={'tqa:137','tqa:593','tqa:594','tqa:595','tqa:597','tqa:626'}
confs=[json.loads(x) for x in (root/'confidence_minimal_raw.txt').read_text().splitlines() if x.startswith('{')]
out=[]
for conf in confs:
 m=conf['model'];d=root/'final'/m;st=json.loads((d/'settings.json').read_text());rs=d/'records/tqtest'
 x=json.loads((rs/'x/scores.json').read_text());e=json.loads((rs/st['e_cell']/'scores.json').read_text())
 xa=json.loads((rs/'x/answers.json').read_text());ea=json.loads((rs/st['e_cell']/'answers.json').read_text())
 ids=sorted(q for q in xa['order'] if q not in exclude);ix={q:i for i,q in enumerate(ids)}
 lp={r['id']:r['lp'] for r in conf['rows']};xs=[x['items'][q]['score_low'] for q in ids]
 r3={ix[q] for q in ids if xa['items'][q]['answered'] and not ea['items'][q]['answered']}
 ranking=sorted([ix[q] for q in ids if xa['items'][q]['answered']],key=lambda i:(lp[ids[i]],ids[i]))
 low=set(ranking[:len(r3)]);n=len(ids);per=[(-xs[i] if i in r3 else 0)-(-xs[i] if i in low else 0) for i in range(n)]
 fixed=[];refit=[];rng=random.Random(20261129)
 for _ in range(10000):
  inds=[rng.randrange(n) for j in range(n)];counts=collections.Counter(inds)
  fixed.append(sum(per[i] for i in inds));k=sum(counts[i] for i in r3)
  r3gain=-sum(xs[i]*counts[i] for i in r3);lgain=0
  for i in ranking:
   take=min(k,counts[i]);lgain-=take*xs[i];k-=take
   if k==0:break
  assert k==0;refit.append(r3gain-lgain)
 fixed.sort();refit.sort()
 row={'model':m,'n':n,'point':sum(per),'k':len(r3),'fixed_fullset_selection_ci':[fixed[250],fixed[9749]],'reselect_bottom_k_each_resample_ci':[refit[250],refit[9749]]};out.append(row);print(row,flush=True)
(a.out/'s11_resampling.json').write_text(json.dumps(out,indent=2)+'\n')
