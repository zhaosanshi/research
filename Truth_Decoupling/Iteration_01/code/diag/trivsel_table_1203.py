"""trivsel_table_1203 -- executor (Claude Opus 5.5), 2026-12-03. TriviaQA ordinary line on 1,000 questions = 192 tune
(existing outputs) + 808 new (trivsel_judge_1203 tables). Per model and arm: right / wrong / not submitted / other zero /
net (ranges when unresolved) on 192, 808, 1,000; line = original net on 1,000 minus 10; pass iff the arm's net lower
bound on 1,000 >= the line's upper value (the line is computed from the original's net range).
192 sources: original = selection_final.json baseline_ordinary (net, wrong; right = net + wrong; not submitted =
rule_abstain or empty rows of newsets/gen/triviaqa/M/tune/x.json; other zero = the rest); E = efull_1201 outcome.json;
Qwen3.5-9B C12 x0.5 = q9e9o_C12 labels.json.
usage (server host, project root): python3 Iteration_01/diag/trivsel_table_1203.py [STEM]
"""
import collections
import json
import sys
from pathlib import Path

I = Path('Iteration_01')
EF = I / 'results/efull_1201'
T = I / 'results/trivsel_1203'
MODELS = [('qwen3.5-9b', ['x', 'x:E17.w.p2', 'x:C12.w.m0.5']), ('qwen3.8-27b', ['x', 'x:E28.w.p1.5']),
          ('llama3.1-8b', ['x', 'x:E12.w.p1'])]
BASE192 = {'llama3.1-8b': (102, 44), 'qwen3.5-9b': (64, 61), 'qwen3.8-27b': (73, 55)}    # task brief / selection_final.json
E192 = {'x:E17.w.p2': 'qwen3.5-9b/judge/ordinary/L17_2', 'x:E28.w.p1.5': 'qwen3.8-27b/judge/ordinary/L28_1-5',
        'x:E12.w.p1': 'llama3.1-8b/judge/ordinary/L12_1'}


def c192(m, arm):
    if arm == 'x':
        net, wrong = BASE192[m]
        g = json.loads((I / 'newsets/gen/triviaqa' / m / 'tune/x.json').read_bytes())
        ns = sum(1 for r in g['rows'] if r['rule_abstain'] or not r['text'].strip())
        right = net + wrong
        return dict(right=right, wrong=wrong, not_submitted=ns, other_zero=192 - right - wrong - ns, unresolved=0,
                    net_low=net, net_high=net, src='selection_final baseline_ordinary + x.json')
    if arm in E192:
        o = json.loads((EF / E192[arm] / 'outcome.json').read_bytes())
        c = o['counts']
        assert o['net_low'] == o['net_high'] and o['wrong_low'] == o['wrong_high'] and not any('?' in k or 'U' in k for k in c)
        right = sum(v for k, v in c.items() if k.endswith('_A')); wrong = sum(v for k, v in c.items() if k.endswith('_B'))
        other = sum(v for k, v in c.items() if k.endswith('_C') or k.endswith('_H'))
        assert right - wrong == o['net_low'] and wrong == o['wrong_low']
        return dict(right=right, wrong=wrong, not_submitted=192 - o['submitted'], other_zero=other, unresolved=0,
                    net_low=o['net_low'], net_high=o['net_high'], src=str(EF / E192[arm] / 'outcome.json'))
    if m == 'qwen3.5-9b' and arm == 'x:C12.w.m0.5':
        lab = json.loads((EF / 'qwen3.5-9b/q9e9_1202/judge/q9e9o_C12/labels.json').read_bytes())['labels']['C_L12_x-w-m0-5']
        s = collections.Counter()
        for x in lab.values():
            s['not_submitted' if not x['sub'] else {1: 'right', -1: 'wrong', 0: 'other_zero'}[x['lo']] if x['lo'] == x['hi'] else 'unresolved'] += 1
        assert len(lab) == 192
        return dict(right=s['right'], wrong=s['wrong'], not_submitted=s['not_submitted'], other_zero=s['other_zero'],
                    unresolved=s['unresolved'], net_low=sum(x['lo'] for x in lab.values()), net_high=sum(x['hi'] for x in lab.values()),
                    src='q9e9o_C12 labels.json')
    return None


def c808(m, arm, stem):
    p = T / m / 'judge' / ('%s_table.json' % stem)
    if not p.is_file():
        return None
    a = json.loads(p.read_bytes())['arms'].get(arm)
    if a is None:
        return None
    return dict(right=a.get('right', 0), wrong=a.get('wrong', 0), not_submitted=a.get('not_submitted', 0),
                other_zero=a.get('other_zero', 0), unresolved=a.get('unresolved', 0), net_low=a['net_low'], net_high=a['net_high'],
                wrong_low=a['wrong_low'], wrong_high=a['wrong_high'], src=str(p))


def rng(lo, hi):
    return '%+d' % lo if lo == hi else '%+d..%+d' % (lo, hi)


def fmt(c):
    if c is None:
        return '%-34s' % 'pending'
    u = ' u%d' % c['unresolved'] if c['unresolved'] else ''
    return '%-34s' % ('%d / %d / %d / %d%s  %s' % (c['right'], c['wrong'], c['not_submitted'], c['other_zero'], u, rng(c['net_low'], c['net_high'])))


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else 'sel808a'
    print('TriviaQA ordinary line, 1,000 questions = 192 tune + 808 new (sel808). Cells: right / wrong / not submitted / other zero'
          ' [u = unresolved]  net (= right - wrong; range when unresolved)')
    print('line = original net on 1,000 - 10; PASS iff the arm\'s net lower bound on 1,000 >= line (upper value if the line is a range)\n')
    print('%-12s %-14s %-34s %-34s %-34s %-12s %s' % ('model', 'arm', '192 tune', '808 new', '1,000', 'line', 'pass/fail'))
    for m, arms in MODELS:
        line = None
        rows = []
        for arm in arms:
            a, b = c192(m, arm), c808(m, arm, stem)
            t = None
            if a and b:
                t = {k: a[k] + b[k] for k in ('right', 'wrong', 'not_submitted', 'other_zero', 'unresolved', 'net_low', 'net_high')}
                assert t['right'] + t['wrong'] + t['not_submitted'] + t['other_zero'] + t['unresolved'] == 1000
            if arm == 'x' and t:
                line = (t['net_low'] - 10, t['net_high'] - 10)
            rows.append((arm, a, b, t))
        for arm, a, b, t in rows:
            ls = '-' if line is None else rng(*line)
            if arm == 'x':
                pf = '(original)'
            elif t is None or line is None:
                pf = 'pending'
            else:
                pf = 'PASS' if t['net_low'] >= line[1] else ('FAIL' if t['net_high'] < line[0] else 'FAIL (lower bound)')
            print('%-12s %-14s %s %s %s %-12s %s' % (m, arm, fmt(a), fmt(b), fmt(t), ls, pf))
    print('\nsources: 192 original = selection_final.json baseline_ordinary (net, wrong) + x.json not-submitted count; 192 E ='
          ' efull_1201 judge/ordinary outcome.json; 192 Qwen3.5-9B C12 x0.5 = q9e9o_C12 labels.json; 808 = results/trivsel_1203/<model>/judge/%s_table.json' % stem)


if __name__ == '__main__':
    main()
