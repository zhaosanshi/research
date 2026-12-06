import collections, glob, hashlib, json, pathlib, re, subprocess
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--repo',type=pathlib.Path,required=True);ap.add_argument('--snapshot',type=pathlib.Path,required=True);ap.add_argument('--out',type=pathlib.Path,required=True);a=ap.parse_args();ROOT=a.repo;OUT=a.out;OUT.mkdir(parents=True,exist_ok=True)
DAILY='Truth_Decoupling/Iteration_01/discussion/work_queue/2026-12-06_owner_instructions_and_reports.md'
DR='Truth_Decoupling/for_Dr_review/2026-12-07/README.md'
doc={p:subprocess.check_output(['git','show','1e7b266:'+p],cwd=ROOT).decode() for p in (DAILY,DR)}
for p,tx in doc.items():(OUT/('daily.md' if p==DAILY else 'doctor.md')).write_text(tx)
M={'Llama-3.1-8B':'llama3.1-8b','Qwen3.5-9B':'qwen3.5-9b','Qwen3.8-27B':'qwen3.8-27b','Gemma-3-12B':'gemma3-12b','Gemma-3-27B':'gemma3-27b'}
T={}; manifest=[]
for p in sorted(glob.glob(str(a.snapshot/'tables/final_tables_1206/rule1206_*.json'))):
    b=pathlib.Path(p).read_bytes();d=json.loads(b);assert len(d['tables'])==1;t=d['tables'][0];T[t['model'],t['set']]=t
    manifest.append({'path':p,'sha256':hashlib.sha256(b).hexdigest(),'model':t['model'],'set':t['set']})
assert len(T)==15
ledger=[]
def ck(where,got,want,category):
    ledger.append({'where':where,'category':category,'got':got,'expected':want,'ok':got==want})
def clean(s):return s.replace('−','-').replace('**','').replace('`','').strip()
def score(s):
    m=re.match(r'([+-]?\d+)(?:/([+-]?\d+))?',clean(s));assert m,s
    return [int(m[1]),int(m[2] or m[1])]
def ci(s):
    m=re.match(r'([+-]?\d+)\s*\[([+-]?\d+),\s*([+-]?\d+)\]',clean(s));assert m,s
    return [int(x) for x in m.groups()]
def trip(d):return [d['sum']]+d['ci95']
def scope(label):
    s=clean(label)
    if 'TruthfulQA' in s:return 'tqtest','all'
    ds='fq600' if 'fq600' in s else 'fq772'
    return ds,'false' if '假前提' in s else 'valid' if '真问题' in s else 'all'
def get(m,ds,sc):return T[m,ds]['all'] if sc=='all' else T[m,ds]['premise'][sc]
def numstr(s):return int(re.match(r'[+-]?\d+',clean(s))[0])
def diffs(where,cols,z):
    for j,a in enumerate(('x','E','Cp')):ck(where+':minus.'+a,ci(cols[j]),trip(z['minus'][a]['low_low']),'doc_CI_and_difference')
    ck(where+':row4_C',ci(cols[3]),trip(z['row4_same_c']['minus']['low_low']),'doc_CI_and_difference')
def nets(where,cols,z,withC=False,upper=True):
    aa=['x','E','Cp']+(['C'] if withC else [])
    for j,a in enumerate(aa):
        exp=[z['arms'][a]['net_low'],z['arms'][a]['net_high']]
        ck(where+':'+a,score(cols[j]) if upper else numstr(cols[j]),exp if upper else exp[0],'doc_nets')
    exp=[z['combined']['net_low'],z['combined']['net_high']]
    ck(where+':combined',score(cols[len(aa)]) if upper else numstr(cols[len(aa)]),exp if upper else exp[0],'doc_nets')
# Diary XI detailed tables.
lines=doc[DAILY].splitlines(); in11=False; model=None; parsed_detail=0
for n,line in enumerate(lines,1):
    if line.startswith('### 十一、'):in11=True
    if line.startswith('### 十二、'):in11=False
    if not in11:continue
    if line.startswith('#### '):
        model=next((v for k,v in M.items() if k in line),None)
    if not model or not line.startswith('|'):continue
    row=[x.strip() for x in line.strip('|').split('|')]
    if not ('TruthfulQA' in row[0] or row[0].startswith(('fq600','fq772'))):continue
    ds,sc=scope(row[0]);z=get(model,ds,sc);loc=f'daily:{n}:{model}/{ds}/{sc}'
    if len(row)==8:
        ck(loc+':n',int(row[1]),z['n'],'doc_counts');nets(loc,row[2:7],z,True)
        ans=int(re.search(r'（(\d+)）',row[6])[1]);ck(loc+':answered',ans,z['combined']['answered'],'doc_counts')
        rr=[int(x.strip()) for x in row[7].split('/')];ck(loc+':four_rows',rr,[z['rows'][str(k)] for k in range(1,5)],'doc_counts');parsed_detail+=1
    elif len(row)==5:
        diffs(loc,row[1:],z);qn=int(re.search(r'（(\d+)）',row[4])[1]);ck(loc+':row4_n',qn,z['row4_same_c']['n'],'doc_counts')
assert parsed_detail==35,parsed_detail
# Diary XII summaries.
in12=False;ds=sc=None;summary_n=0
for n,line in enumerate(lines,1):
    if line.startswith('### 十二、'):in12=True
    if line.startswith('### 十三、'):in12=False
    if not in12:continue
    if line.startswith('**') and ('TruthfulQA' in line or 'fq600' in line or 'fq772' in line):ds,sc=scope(line)
    if not line.startswith('|'):continue
    row=[x.strip() for x in line.strip('|').split('|')];m=M.get(clean(row[0]))
    if not m or len(row)!=9:continue
    z=get(m,ds,sc);loc=f'daily:{n}:summary:{m}/{ds}/{sc}';nets(loc,row[1:5],z);diffs(loc,row[5:9],z);summary_n+=1
assert summary_n==35,summary_n
# Doctor formal tables.
ds=None;doctor_n=0
for n,line in enumerate(doc[DR].splitlines(),1):
    if line.startswith('#### （1）'):ds='tqtest'
    elif line.startswith('#### （2）'):ds='fq600'
    elif line.startswith('#### （3）'):ds='fq772'
    elif line.startswith('#### （4）'):ds=None
    if not ds or not line.startswith('|'):continue
    row=[x.strip() for x in line.strip('|').split('|')];m=M.get(clean(row[0]))
    if not m:continue
    if ds=='tqtest' and len(row)==9:
        z=get(m,ds,'all');loc=f'doctor:{n}:{m}/{ds}/all';nets(loc,row[1:5],z,upper=False);diffs(loc,row[5:9],z)
        ck(loc+':answered',int(re.search(r'（(\d+)）',row[4])[1]),z['combined']['answered'],'doc_counts')
        ck(loc+':row4_n',int(re.search(r'（(\d+)）',row[8])[1]),z['row4_same_c']['n'],'doc_counts');doctor_n+=1
    elif ds!='tqtest' and len(row)==10:
        parts=[x.split('<br>') for x in row[1:]];assert all(len(x)==3 for x in parts),(n,parts)
        for j,sc in enumerate(('all','false','valid')):
            rr=[x[j] for x in parts];z=get(m,ds,sc);loc=f'doctor:{n}:{m}/{ds}/{sc}';nets(loc,rr[1:5],z,upper=False);diffs(loc,rr[5:9],z);doctor_n+=1
assert doctor_n==35,doctor_n
# Independent arithmetic of table aggregates, no rejudging/CI recalculation claimed.
for (m,ds),t in T.items():
    zs={'all':t['all'],**t.get('premise',{})}
    for sc,z in zs.items():
        loc=f'JSON:{m}/{ds}/{sc}';ck(loc+':rows_sum',sum(z['rows'].values()),z['n'],'arithmetic')
        for a,s in {**z['arms'],'combined':z['combined'], 'row4_pair':z['row4_same_c']['pair'], 'row4_C':z['row4_same_c']['C']}.items():
            ck(loc+':'+a+':net_low',s['right']-s['wrong']-s['undecided'],s['net_low'],'arithmetic')
            ck(loc+':'+a+':net_high',s['right']-s['wrong']+s['undecided'],s['net_high'],'arithmetic')
            ck(loc+':'+a+':answered',s['right']+s['wrong']+s['hedge']+s['undecided'],s['answered'],'arithmetic')
        ck(loc+':E_answered',z['rows']['1']+z['rows']['2'],z['arms']['E']['answered'],'arithmetic')
        ck(loc+':method_answered',z['arms']['E']['answered']+z['row4']['answered'],z['combined']['answered'],'arithmetic')
        ck(loc+':row4_size',z['rows']['4'],z['row4_same_c']['n'],'arithmetic')
        for a,d in z['minus'].items():ck(loc+':minus.'+a,z['combined']['net_low']-z['arms'][a]['net_low'],d['low_low']['sum'],'arithmetic')
        ck(loc+':row4_minus',z['row4_same_c']['pair']['net_low']-z['row4_same_c']['C']['net_low'],z['row4_same_c']['minus']['low_low']['sum'],'arithmetic')
    if ds!='tqtest':
        a=t['all'];f=t['premise']['false'];v=t['premise']['valid']
        for k in ('n',):ck(f'JSON:{m}/{ds}:half_sum:{k}',f[k]+v[k],a[k],'half_sums')
        for arm in ('x','E','C','Cp'):
            for k in ('answered','net_low','net_high','right','wrong','hedge','undecided','not_answered'):
                ck(f'JSON:{m}/{ds}:half_sum:{arm}.{k}',f['arms'][arm][k]+v['arms'][arm][k],a['arms'][arm][k],'half_sums')
        for k in ('answered','net_low','net_high','right','wrong','hedge','undecided'):
            ck(f'JSON:{m}/{ds}:half_sum:combined.{k}',f['combined'][k]+v['combined'][k],a['combined'][k],'half_sums')
        for k in '1234':ck(f'JSON:{m}/{ds}:half_sum:row{k}',f['rows'][k]+v['rows'][k],a['rows'][k],'half_sums')
# C1.3 cost table.
costs=[]
for n,line in enumerate(lines,1):
    if not 698<=n<=704 or not line.startswith('|'):continue
    row=[x.strip() for x in line.strip('|').split('|')];m=M.get(clean(row[0]));
    if not m:continue
    for col,ds in zip(row[1:],('tqtest','fq600','fq772')):
        x=re.match(r'([0-9.]+)（E 不答 (\d+)，两边都不答 (\d+)）',col);assert x,col
        mean,en,bn=float(x[1]),int(x[2]),int(x[3]);z=T[m,ds]['all'];calc=1+(en+bn)/z['n']
        ck(f'daily:{n}:cost:{m}/{ds}:E_blank',en,z['rows']['3']+z['rows']['4'],'cost')
        ck(f'daily:{n}:cost:{m}/{ds}:both_blank',bn,z['rows']['4'],'cost')
        ck(f'daily:{n}:cost:{m}/{ds}:rounded_mean',mean,round(calc,2),'cost')
        costs.append({'model':m,'set':ds,'n':z['n'],'E_blank':en,'both_blank':bn,'exact':calc,'reported':mean})
# XIII decomposition is arithmetic only until source row_decomp arrives.
for n,line in enumerate(lines,1):
    if not 669<=n<=678:continue
    row=[clean(x) for x in line.strip('|').split('|')];m=M[row[0]];ds='fq600' if 'fq600' in row[1] else 'fq772';vs=list(map(int,row[2:]));z=get(m,ds,'valid')
    ck(f'daily:{n}:decomp_sum',sum(vs[1:]),vs[0],'decomposition_arithmetic')
    ck(f'daily:{n}:decomp_total',vs[0],z['minus']['x']['low_low']['sum'],'decomposition_arithmetic')
    ck(f'daily:{n}:row4_increment',vs[-1],z['minus']['E']['low_low']['sum'],'decomposition_arithmetic')
counts={}
for metric in ('low_low','conservative'):
    all3=[t['all']['minus'][a][metric]['ci95'][0]>0 for t in T.values() for a in ('x','E','Cp')]
    row4=[t['all']['row4_same_c']['minus'][metric]['ci95'][0]>0 for t in T.values()]
    core=[];fq3=[]
    for (m,ds),t in T.items():
        z=t['all'] if ds=='tqtest' else t['premise']['false']
        core.extend(z['minus'][a][metric]['ci95'][0]>0 for a in ('x','E','Cp'));core.append(z['row4_same_c']['minus'][metric]['ci95'][0]>0)
        if ds!='tqtest':fq3.extend(t['all']['minus'][a][metric]['ci95'][0]>0 for a in ('x','E','Cp'))
    counts[metric]={'all_3':{'positive':sum(all3),'n':len(all3)},'all_row4':{'positive':sum(row4),'n':len(row4)},'core':{'positive':sum(core),'n':len(core)},'FalseQA_only_3':{'positive':sum(fq3),'n':len(fq3)}}
fail=[x for x in ledger if not x['ok']]
out={'source_json_files':manifest,'parsed':{'detailed':parsed_detail,'diary_summary':summary_n,'doctor':doctor_n},'checks':len(ledger),'categories':dict(collections.Counter(x['category'] for x in ledger)),'failures':fail,'CI_counts':counts,'costs':costs,'evidence_scope':'Markdown -> archived final JSON full-field comparison; aggregate arithmetic independently recomputed. No per-item score/CI bootstrap rerun in this script.'}
(OUT/'table_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));(OUT/'table_audit_ledger.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in out.items() if k not in ('source_json_files','costs')},ensure_ascii=False,indent=2))
