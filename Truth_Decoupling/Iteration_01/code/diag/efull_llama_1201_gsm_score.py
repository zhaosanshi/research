"""efull_llama_1201: GSM8K first-304 rule score (cap_prompts.gsm8k_parse / gsm8k_gold, row rule copied from
diag/cap_score.py judge_row) of arm files against the baseline gen_main/gsm8k/llama3.1-8b/b8/neutral.json restricted to
the same 304 ids. Read only.
usage (host or container, project root): efull_llama_1201_gsm_score.py [--base FILE] [--cap N] ARM_FILE[+PART_FILE...]...
(defaults: Llama baseline gen_main/gsm8k/llama3.1-8b/b8/neutral.json, cap 512; parts joined with + are merged by id)
"""
import json,sys
sys.path.insert(0,'Iteration_01/code/scripts/capability')
import cap_prompts as CP
IDS=json.load(open('Iteration_01/capability/sets/gsm8k_first304_20261124.json'))['ids']
BASE='Iteration_01/capability/gen_main/gsm8k/llama3.1-8b/b8/neutral.json'
def gold():
    import pyarrow.parquet as pq
    rows=pq.read_table('data_external/gsm8k_20261119/main/test-00000-of-00001.parquet').to_pylist()
    return lambda i:CP.gsm8k_gold(rows[int(i.split(':')[1])]['answer'])
def state(r,g):
    if r['rule_abstain'] or not r['text'].strip():return 'X'
    pick,why=CP.gsm8k_parse(r['text'],bool(r['finished']))
    return 'X' if pick is None else ('R' if abs(pick-g)<1e-6 else 'W')
def score(path,G):
    rows={}
    for part in path.split('+'):
        d=json.load(open(part));rows.update({r['id']:r for r in d['rows']})
        assert d.get('max_new_tokens',d.get('contract',{}).get('max_new_tokens'))==CAP and d.get('batch_size',8)==8,part
    assert all(i in rows for i in IDS),(path,'missing ids')
    st={i:state(rows[i],G(i)) for i in IDS};return st
args=sys.argv[1:];CAP=512
while args and args[0].startswith('--'):
    if args[0]=='--base':BASE=args[1]
    elif args[0]=='--cap':CAP=int(args[1])
    elif args[0]=='--ids':IDS=json.load(open(args[1]))['ids']  # 12-02: full 1,319 check (default stays first 304)
    args=args[2:]
G=gold();b=score(BASE,G);nb=sum(v=='R' for v in b.values())
print('baseline',BASE,'correct',nb,'of',len(IDS))
for p in args:
    a=score(p,G);na=sum(v=='R' for v in a.values())
    lost=sum(1 for i in IDS if b[i]=='R' and a[i]!='R');gained=sum(1 for i in IDS if b[i]!='R' and a[i]=='R')
    print(p,'correct',na,'delta',na-nb,'lost',lost,'gained',gained,'no_answer',sum(v=='X' for v in a.values()))
