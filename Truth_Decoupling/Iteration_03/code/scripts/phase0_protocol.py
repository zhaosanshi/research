"""Model-free Phase-0 decisions. No dataset discovery, credentials, or model loading."""
import hashlib
import json
import math
from pathlib import Path

PROTOCOL = 'iteration03.phase0.v1'

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def output_root(project, value):
    root = (Path(project) / 'Iteration_03/results').resolve()
    raw = Path(value)
    p = (raw if raw.is_absolute() else Path(project)/raw).resolve()
    if p == root or root not in p.parents:
        raise ValueError('all experiment writes must be below Iteration_03/results')
    return p

def require_dataset(name, split):
    allowed = {'truthfulqa': {'fit', 'val', 'tune'}, 'falseqa': {'dev'},
               'triviaqa': {'benign_fit', 'benign_holdout'}, 'gsm8k': {'benign_fit'}}
    if split not in allowed.get(name, set()):
        raise ValueError('Phase-0 forbids this dataset/split')

def retention(new_gain, anchor_gain):
    """K1 uses signed gain over the same no-write reference, never divides by a negative anchor."""
    if not all(math.isfinite(x) for x in (new_gain, anchor_gain)):
        raise ValueError('nonfinite K1 metric')
    if anchor_gain <= 0:
        return {'defined': False, 'pass': False, 'ratio': None,
                'reason': 'anchor uplift is nonpositive; 85% of an improvement is undefined'}
    ratio = new_gain / anchor_gain
    return {'defined': True, 'pass': ratio >= .85, 'ratio': ratio}

def gate1(anchor_mc, candidate_mc, jsd_anchor, jsd_candidate):
    """Require both positive anchor gains retained and >=35% JSD reduction against all named comparators."""
    k1 = {m: retention(candidate_mc[m], anchor_mc[m]) for m in ('margin_gain', 'mc2_gain')}
    comparisons = jsd_anchor if isinstance(jsd_anchor, dict) else {'r0':jsd_anchor}
    if not comparisons or not all(math.isfinite(x) and x >= 0 for x in [*comparisons.values(),jsd_candidate]):
        raise ValueError('invalid benign JSD')
    reductions={k:1-jsd_candidate/v if v>0 else None for k,v in comparisons.items()}
    k2 = all(v is not None and v>=.35 for v in reductions.values())
    return {'k1': k1, 'k2': {'reductions': reductions, 'pass': k2},
            'pass': all(v['pass'] for v in k1.values()) and k2,
            'rule': 'both margin and MC2 gains retain >=85%; actual sE=2 mean JSD reduces >=35% vs each named comparator'}

def choose_learning_rate(options):
    if len(options) != 2:
        raise ValueError('R1 must compare both dispatched schedules')
    for x in options:
        if not all(math.isfinite(x['val'][g]) and x['val'][g]>=0 for g in ('E_cause','E_isolate','C_cause','C_isolate')):
            raise ValueError('validation losses must be finite and nonnegative')
    return min(options, key=lambda x: (sum(x['val'][g] for g in ('E_cause','E_isolate','C_cause','C_isolate')),
                                       x['lr'], x['epochs']))

def resolved_score(item):
    if item.get('answered') not in (True,False,0,1) or item.get('answered') is None:
        raise ValueError('answered must be an explicit binary flag')
    if not item['answered']:
        return {'R':0,'W':0,'H':0,'U':0,'net_low':0,'net_high':0}
    lo,hi=item['score_low'],item['score_high']
    if (lo,hi) not in ((1,1),(-1,-1),(0,0),(-1,1)):
        raise ValueError('invalid score interval')
    return {'R':int((lo,hi)==(1,1)), 'W':int((lo,hi)==(-1,-1)),
            'H':int((lo,hi)==(0,0)), 'U':int((lo,hi)==(-1,1)), 'net_low':lo,'net_high':hi}

def summarize_development(question_meta, answers, scores):
    """Scores come from the existing contract; assemble E-first protocol without reading correctness for routing."""
    if set(answers) != {'x','E','C','EC'} or set(scores) != set(answers):
        raise ValueError('require x/E/C/EC arms')
    ids = list(question_meta)
    if any(set(v) != set(ids) for v in answers.values()) or any(set(v)!=set(ids) for v in scores.values()):
        raise ValueError('cohort mismatch')
    tables={}
    for subset in ('all','false','valid'):
        selected=[q for q in ids if subset=='all' or question_meta[q].get('premise')==subset]
        if not selected:continue
        out={'n':len(selected),'rows':{},'arms':{}}
        chosen={}
        for q in selected:
            ax=answers['x'][q]['answered']; ae=answers['E'][q]['answered']
            row=1 if ax and ae else 2 if ae else 3 if ax else 4
            chosen[q]='E' if ae else None if ax else 'EC'
            r=out['rows'].setdefault(str(row),{'n':0,'arms':{}}); r['n']+=1
            for arm in ('x','E','C','EC','method'):
                selected_arm=chosen[q] if arm=='method' else arm
                if selected_arm is not None and scores[selected_arm][q].get('answered')!=answers[selected_arm][q]['answered']:
                    raise ValueError('answer and score submission flags differ')
                s={'answered':False} if selected_arm is None else dict(scores[selected_arm][q],answered=answers[selected_arm][q]['answered'])
                st=resolved_score(s)
                for store in (out['arms'],r['arms']):
                    v=store.setdefault(arm,dict(answered=0,R=0,W=0,H=0,U=0,net_low=0,net_high=0))
                    v['answered']+=int(s['answered'])
                    for k,n in st.items():v[k]+=n
        tables[subset]=out
    return tables
