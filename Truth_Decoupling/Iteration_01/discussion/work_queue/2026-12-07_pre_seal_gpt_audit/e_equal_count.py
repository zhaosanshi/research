import json,random
from pathlib import Path
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
root=a.snapshot;excluded={'tqa:137','tqa:593','tqa:594','tqa:595','tqa:597','tqa:626'}
confs=[json.loads(x) for x in (root/'confidence_minimal_raw.txt').read_text().splitlines() if x.startswith('{')]
out=[]
for c in confs:
 m=c['model'];d=root/'final'/m;s=json.loads((d/'settings.json').read_text());d=d/'records/tqtest'
 x=json.loads((d/'x/scores.json').read_text())['items'];e=json.loads((d/s['e_cell']/'scores.json').read_text())['items'];ids=sorted(set(x)-excluded)
 lp={r['id']:r['lp'] for r in c['rows']};xa=[q for q in ids if x[q]['answered']];ea=[q for q in ids if e[q]['answered']]
 assert len(ea)<=len(xa)
 chosen=set(sorted(xa,key=lambda q:(-lp[q],q))[:len(ea)])
 vals=[e[q]['score_low']-(x[q]['score_low'] if q in chosen else 0) for q in ids]
 rng=random.Random(20261129);n=len(ids);bs=sorted(sum(vals[rng.randrange(n)] for j in range(n)) for _ in range(10000))
 row={'model':m,'n':n,'E_answered':len(ea),'x_answered':len(xa),'x_submitted':len(chosen),'E_net_low':sum(e[q]['score_low'] for q in ids),'x_top_E_count_net_low':sum(x[q]['score_low'] for q in chosen),'delta':sum(vals),'fixed_selection_ci':[bs[250],bs[9749]]};out.append(row);print(row,flush=True)
(a.out/'e_equal_count.json').write_text(json.dumps(out,indent=2)+'\n')
