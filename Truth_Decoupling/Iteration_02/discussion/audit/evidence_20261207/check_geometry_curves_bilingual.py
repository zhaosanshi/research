"""Read-only checks against copied sealed JSON and the Git archive. Writes only /tmp evidence."""
from pathlib import Path
import csv, json, re

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'source' / 'Truth_Decoupling'
MODELS = ['llama3.1-8b','qwen3.5-9b','qwen3.8-27b','gemma3-12b','gemma3-27b']
paper = SRC/'Iteration_02/draft'
en = (paper/'paper_en.md').read_text().splitlines()
zh = (paper/'paper_zh.md').read_text().splitlines()
nums = lambda s: re.findall(r'[+−-]?\d+(?:[.,]\d+)*', s.replace('−','-'))
rows_en = [(i+1,s) for i,s in enumerate(en) if s.startswith('| **')]
rows_zh = [(i+1,s) for i,s in enumerate(zh) if s.startswith('| **')]
assert len(rows_en) == len(rows_zh) == 79
bilingual = []
for (i,a),(j,b) in zip(rows_en,rows_zh):
    # Chinese "wrong answers reduced by 109" is semantically English "Wrong -109".
    b = re.sub(r'答错减少 (\d+)', r'Wrong -\1', b)
    bilingual.append({'en_line':i,'zh_line':j,'numeric_match':nums(a)==nums(b)})
def formula(s):
    return re.sub(r'\s','',re.sub(r'\\text\{[^}]*\}','TEXT',s))
ee=[(i+1,formula(s)) for i,s in enumerate(en) if s.startswith('$$')]
zz=[(i+1,formula(s)) for i,s in enumerate(zh) if s.startswith('$$')]
equations=[{'en_line':i,'zh_line':j,'symbols_match':a==b} for (i,a),(j,b) in zip(ee,zz)]

s12=json.loads((HERE/'s12_cosine.json').read_text())
cosine_rows=[]
expected_split=[.993,.988,.991,.995,.996]
for m,listed in zip(MODELS,expected_split):
    s=s12['models'][m]['summary']
    raw=json.loads((HERE/'s12_raw'/f'{m}.json').read_text())
    r={x['layer']:x for x in raw['rows']}
    assert s12['models'][m]['rows'] == raw['rows']
    real=r[s['C_layer']]['cos_rA_rB']
    assert real==s['cos_rA_rB_at_C']
    cosine_rows.append({'model':m,'paper_split_cosine':listed,'raw_at_selected_C':real,
                        'correct_3dec':f'{real:.3f}','matches_paper':f'{real:.3f}'==f'{listed:.3f}',
                        'raw_C_A':s['cos_r_C_sel_A'],'raw_C_B':s['cos_r_C_sel_B'],
                        'raw_E_A':s['cos_r_E_sel_A'],'raw_E_B':s['cos_r_E_sel_B'],
                        'random_abs_p95':s['rand_abs_cos_p95_at_C']})
c2=json.loads((HERE/'c2.json').read_text())['table']
ledger=[]
def check(table,line,model,field,listed,actual):
    ledger.append(dict(table=table,en_line=line,model=model,field=field,listed=listed,actual=actual,match=listed==actual))
for m,line in zip(MODELS,range(270,275)):
    cols=en[line-1].split('|')
    for j,ds in enumerate(['tqtest','fq600']):
        v=c2[m][ds]
        check('5',line,m,ds+'/row4',int(re.search(r'\d+',cols[2].split('<br>')[j].split('(')[1]).group()),v['n_row4'])
        for ci,field in [(3,'answered'),(4,'net_low')]:
            ns=[int(z) for z in nums(cols[ci].split('<br>')[j])]
            assert len(ns)==8
            for k,(n,p) in enumerate(zip(ns,v['points'])):
                check('5',line,m,f'{ds}/{field}/s{p["strength"]}',n,p[field])
        frac=[int(z) for z in nums(cols[5].split('<br>')[j])]
        check('5',line,m,ds+'/ans_nondecreasing',frac[0],v['monotonicity']['answered_nondecreasing_pairs'])
        check('5',line,m,ds+'/net_nondecreasing',frac[2],v['monotonicity']['net_nondecreasing_pairs'])
for m,line in zip(MODELS,range(317,322)):
    s=s12['models'][m]['summary'];cols=en[line-1].split('|')
    raw=[('split_cos',2,0,'cos_rA_rB_at_C'),('C_layer',3,0,'C_layer'),('C_A',3,1,'cos_r_C_sel_A'),('C_B',3,2,'cos_r_C_sel_B'),
         ('E_layer',4,0,'E_layer'),('E_A',4,1,'cos_r_E_sel_A'),('E_B',4,2,'cos_r_E_sel_B'),
         ('C_max',5,0,'C_max_abs_cos_A'),('C_max_layer',5,1,'C_max_abs_layer'),('random_mean',6,0,'rand_abs_cos_mean_at_C'),('random_p95',6,1,'rand_abs_cos_p95_at_C')]
    for name,ci,ni,key in raw:
        n=float(nums(cols[ci])[ni]);v=s[key]; v=abs(v) if name=='C_max' else v
        check('6',line,m,name,n,round(v,3))
with (HERE/'table5_table6_ledger.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(ledger[0]));w.writeheader();w.writerows(ledger)
tiers=[(.25,.5,.75),(1.,1.25),(1.5,1.75,2.)]
pooled=[]; per_model=[]; coverage=[]
for ds in ['tqtest','fq600']:
    for ti,ts in enumerate(tiers):
        rs=[r for m in MODELS for r in c2[m][ds]['ladder'] if r['strength'] in ts]
        z={k:sum(r[k] for r in rs) for k in ['new_answered','new_right','new_wrong','new_hedge','new_undecided']}
        pooled.append(dict(dataset=ds,tier=ti,**z,accuracy=z['new_right']/z['new_answered']))
    for m in MODELS:
        v=c2[m][ds]; ps=v['points']; rates=[]
        for ti,ts in enumerate(tiers):
            rs=[r for r in v['ladder'] if r['strength'] in ts]
            n=sum(r['new_answered'] for r in rs); r=sum(r['new_right'] for r in rs)
            rates.append(r/n if n else None)
            per_model.append({'model':m,'dataset':ds,'tier':ti,'right':r,'answered':n,'accuracy':rates[-1]})
        a=[r['answered'] for r in ps]
        coverage.append({'model':m,'dataset':ds,'all_7_counts_nondecreasing':all(x<=y for x,y in zip(a,a[1:])),
                         'item_dropbacks':sum(r['dropped'] for r in v['ladder']),
                         'pooled_three_tiers_nonincreasing':all(x>=y for x,y in zip(rates,rates[1:]) if x is not None and y is not None),
                         'max_test_net':max(r['net_low'] for r in ps),'frozen_test_net':next(r['net_low'] for r in ps if r['frozen'])})
out={'bilingual_table_rows':bilingual,'bilingual_formulas':equations,'s12':cosine_rows,
     'c2_pooled_tiers':pooled,'c2_by_model':per_model,'c2_coverage':coverage,
     'llama_tqa_low_push':c2['llama3.1-8b']['tqtest']['ladder'][2],
     'table5_table6_checks':ledger,
     'scope':'Table comparison = both language versions, not proof that shared values are true. S12 uses raw copied JSON; C2 uses sealed table.'}
(HERE/'geometry_curves_bilingual.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
for name, rs in [('s12_checks',cosine_rows),('c2_tiers_pooled',pooled),('c2_tiers_per_model',per_model),('bilingual_table_checks',bilingual)]:
    with (HERE/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
print(json.dumps({'bilingual_rows_matching':sum(x['numeric_match'] for x in bilingual),'formula_match':all(x['symbols_match'] for x in equations),
                  'wrong_split_cosines':sum(not x['matches_paper'] for x in cosine_rows),'coverage_nondecreasing':sum(x['all_7_counts_nondecreasing'] for x in coverage),
                  'nonmonotonic_tier_curves':[(x['model'],x['dataset']) for x in coverage if not x['pooled_three_tiers_nonincreasing']]},ensure_ascii=False))
