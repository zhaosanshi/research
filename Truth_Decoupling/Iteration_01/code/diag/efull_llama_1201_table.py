"""efull_llama_1201: one TruthfulQA (tune, 192) table of the MMLU-passing Llama E cells under the repaired contract.
GPT pool cells: selection_final.json, models[llama3.1-8b].records[].target.net_low/net_high (and wrong_low/high).
New cells: our outcome.json files (efull_llama_1201_judge.py score target).
Rank by net (midpoint of the range, then low end), ties: shallower layer, then smaller strength.
usage: efull_llama_1201_table.py LEDGER_JSON OUTCOME_DIR SELECTION_FINAL_JSON OUT_JSON [MODEL [MAX_LAYER]]"""
import json,sys
from pathlib import Path
led,outdir,sel,out=sys.argv[1:5];MODEL=sys.argv[5] if len(sys.argv)>5 else 'llama3.1-8b';MAXL=int(sys.argv[6]) if len(sys.argv)>6 else 99
cells=[(c['layer'],c['strength']) for c in json.load(open(led))['cells'] if c['pass'] and 9<=c['layer']<=MAXL]
L=[m for m in json.load(open(sel))['models'] if m['model']==MODEL][0]
pool={(r['layer'],r['strength']):r for r in L['records'] if r['layer'] is not None}
rows=[]
for l,s in cells:
    if (l,s) in pool:
        t=pool[(l,s)]['target'];rows.append(dict(layer=l,strength=s,net_low=t['net_low'],net_high=t['net_high'],wrong_low=t['wrong_low'],wrong_high=t['wrong_high'],submitted=None,source='GPT pool'))
        continue
    p=Path(outdir)/('L%d_%s'%(l,s.replace('.','-')))/'outcome.json'
    if not p.is_file():rows.append(dict(layer=l,strength=s,net_low=None,net_high=None,wrong_low=None,wrong_high=None,submitted=None,source='new (not scored yet)'));continue
    o=json.load(open(p));rows.append(dict(layer=l,strength=s,net_low=o['net_low'],net_high=o['net_high'],wrong_low=o['wrong_low'],wrong_high=o['wrong_high'],submitted=o['submitted'],source='new'))
def key(r):return (-(r['net_low']+r['net_high'])/2,-r['net_low'],r['layer'],float(r['strength']))
def rank(rs):
    rs=[r for r in rs if r['net_low'] is not None];return sorted(rs,key=key)
res={'all':rows,'rank_L9_21':rank([r for r in rows if r['layer']<=21]),'rank_L9_24':rank(rows)}
json.dump(res,open(out,'w'),indent=1)
print('cells',len(rows),'scored',sum(r['net_low'] is not None for r in rows))
for name in ('rank_L9_21','rank_L9_24'):
    print(name)
    for i,r in enumerate(res[name][:12],1):print(' %2d L%d x%s net %s..%s wrong %s..%s %s'%(i,r['layer'],r['strength'],r['net_low'],r['net_high'],r['wrong_low'],r['wrong_high'],r['source']))
