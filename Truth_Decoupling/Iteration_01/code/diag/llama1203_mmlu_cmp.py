"""llama1203: MMLU 7,021 line for one E cell (executor, 2026-12-03). Reads our cap_mcq_sweep file (arms x + E), checks that
its x picks equal the reference x picks (GPT gpt_incumbent_half_1201/llama3.1-8b/half7021.json) item by item, then counts
correct of x and of the E arm on the same ids and the lost / gained items. Read only, no API.
usage (container or host, project root): python3 llama1203_mmlu_cmp.py OURS.json [REF.json]
"""
import json, sys
ours = json.load(open(sys.argv[1]))
ref = json.load(open(sys.argv[2] if len(sys.argv) > 2 else 'Iteration_01/capability/gpt_incumbent_half_1201/llama3.1-8b/half7021.json'))
assert ours['ids_file_sha256'] == ref['ids_file_sha256'] and ours['n'] == ref['n'] == 7021, 'id list differs'
rx = {r['id']: r for r in ref['arms']['x']['rows']}
ox = {r['id']: r for r in ours['arms']['x']['rows']}
assert set(rx) == set(ox) and len(ox) == 7021
diff = [i for i in ox if ox[i]['pick'] != rx[i]['pick']]
print('x picks differing from reference:', len(diff))
arms = [a for a in ours['arms'] if a != 'x']
nx = sum(r['pick'] == r['gold'] for r in ox.values())
print('x correct', nx, 'reference x correct', sum(r['pick'] == r['gold'] for r in rx.values()))
for a in arms:
    e = {r['id']: r for r in ours['arms'][a]['rows']}
    assert set(e) == set(ox)
    ne = sum(r['pick'] == r['gold'] for r in e.values())
    lost = sum(1 for i in ox if ox[i]['pick'] == ox[i]['gold'] and e[i]['pick'] != e[i]['gold'])
    gained = sum(1 for i in ox if ox[i]['pick'] != ox[i]['gold'] and e[i]['pick'] == e[i]['gold'])
    print(a, 'correct', ne, 'delta', ne - nx, 'lost', lost, 'gained', gained, 'line (lose <= 70):', 'pass' if nx - ne <= 70 else 'fail')
sys.exit(0 if not diff else 1)
