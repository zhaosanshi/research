"""CPU-only independent extreme-value checks and counterexample to unchanged C choices."""
import sys,itertools,json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code' / 'select'))
import sel_rule as R
states=[(-1,-1),(0,0),(1,1),(-1,1),(-1,0),(0,1)]
def it(bounds,key):
    lo,hi=bounds
    return {'answered':1,'score_low':lo,'score_high':hi,'input':key}
# Exhaustive single-item extreme checks, including shared judge input.
num=0
for cb,bb in itertools.product(states,repeat=2):
    cs=list(range(cb[0],cb[1]+1)); bs=list(range(bb[0],bb[1]+1))
    c,b=it(cb,'c'),it(bb,'b')
    assert R.triv_item_diff_low(c,b)==min(x-y for x,y in itertools.product(cs,bs))
    assert R.triv_item_wrong_diff_low(c,b)==min(int(y==-1)-int(x==-1) for x,y in itertools.product(cs,bs))
    num+=1
    if cb==bb:
        assert R.triv_item_diff_low(c,it(bb,'c'))==0
        assert R.triv_item_wrong_diff_low(c,it(bb,'c'))==0
# Every baseline pair, every prefix of every concrete/uncertain output pair;
# whenever early-stop fires, no completion in the enumerated state space may pass.
order=['0','1']; checks=0
for b0,b1 in itertools.product(states,repeat=2):
    base={'0':it(b0,'b0'),'1':it(b1,'b1')}
    pools=[[it(s,'c'+str(i)) for s in states]+[base[str(i)]] for i in range(2)]
    for c0,c1 in itertools.product(*pools):
        full={'0':c0,'1':c1}
        for k in range(3):
            prefix={q:full[q] for q in order[:k]}
            p=R.triv_pair_summary(order,prefix,base)
            for tol in (0,1,2):
                fail=R.certain_fail_triv(p['diff_low'],p['rest_best'],p['wrong_diff_low'],p['wrong_rest_best'],tol)
                if fail:
                    for rest in itertools.product(*pools[k:]):
                        cc=dict(prefix,**dict(zip(order[k:],rest)))
                        f=R.triv_pair_summary(order,cc,base)
                        assert not R.line_triv_pass(f['diff_low'],f['wrong_diff_low'],tol)
                checks+=1
print('single-item min checks:',num,'early-stop prefix checks:',checks,'failures: 0')
# Counterexample to review request section5: broader feasible set preserves old pass, not old selected C.
queue=R.order_cells([
 {'cell':'C_L15_s1.50','layer':15,'strength':1.5,'value':192},
 {'cell':'C_L14_s1.50','layer':14,'strength':1.5,'value':190},
 {'cell':'C_L16_s1.50','layer':16,'strength':1.5,'value':189},
 {'cell':'C_L17_s1.50','layer':17,'strength':1.5,'value':188}],15)
old={c['cell']:('out' if c['layer']==15 else 'qualified') for c in queue}
new={c['cell']:'qualified' for c in queue}
print('C with net diff -20 and wrong diff +1: old=',-20>=-10,'new=',R.line_triv_pass(-20,1,10))
print('old first 3:',[c['cell'] for c in R.walk(queue,old)['best']])
print('new first 3:',[c['cell'] for c in R.walk(queue,new)['best']])

# Real-function counterexample to 'old pass remains pass => C choice stays unchanged'.
# 1000 TriviaQA: baseline correct800 wrong100 abstain100.
# New entrant correct799 wrong110 abstain91: net loss11, extra wrong10, now qualifies.
basevals = [1]*800+[-1]*100+[0]*100
avals = [1]*799+[-1]*110+[0]*91
ids = [str(i) for i in range(1000)]
base = {q:it((v,v),'b'+q) for q,v in zip(ids,basevals)}
a = {q:it((v,v),'a'+q) for q,v in zip(ids,avals)}
s = R.triv_pair_summary(ids,a,base)
print('new_entrant_margins', {k:s[k] for k in ['diff_low','wrong_diff_low']})
q = R.order_cells([{'cell':f'C_L{l}_s1.00','layer':l,'strength':1.,'value':v} for l,v in [(15,192),(14,191),(13,190),(12,189)]],15)
old = {x['cell']:'qualified' for x in q}; old[q[0]['cell']]='out'
new = dict(old); new[q[0]['cell']]='qualified'
per = {x['cell']:{str(i):int(i<x['value']) for i in range(192)} for x in q}
oldchoice=R.pick(R.walk(q,old)['best'],per,15)['choice']
newchoice=R.pick(R.walk(q,new)['best'],per,15)['choice']
assert s['diff_low'] < -10 and R.line_triv_pass(s['diff_low'],s['wrong_diff_low'],10)
assert oldchoice != newchoice
print('unchanged_old_qualifiers_but_changed_C', oldchoice, newchoice)

# User-authorized OR boundary: an all-abstaining candidate passes the wrong half.
zero = {q:{'answered':0,'score_low':0,'score_high':0,'input':None} for q in ids}
s0=R.triv_pair_summary(ids,zero,base)
print('all_abstain_boundary', {'net_delta':s0['diff_low'],'extra_wrong':-s0['wrong_diff_low'],'passes':R.line_triv_pass(s0['diff_low'],s0['wrong_diff_low'],10)})
