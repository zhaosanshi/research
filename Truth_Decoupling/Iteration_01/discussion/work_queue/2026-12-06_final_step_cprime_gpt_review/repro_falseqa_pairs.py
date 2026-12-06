"""CPU-only: demonstrate lost FalseQA pair IDs and item-vs-pair CI on synthetic data."""
import argparse, json, sys, tempfile
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--select-dir', type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.select_dir.resolve()))
import sel_final as F
import sel_rule as R
from test_sel_final import Fixture

# 24 source pairs, two premise variants per pair; 16 winning pairs and 8 losing pairs.
# Every arm sees the same 48 questions, and the score difference within a pair is identical.
spec = {}
for i in range(48):
    d = 1 if i // 2 < 16 else -1
    spec['q%03d' % i] = {'x': (0,None,(0,0)), 'E': (1,None,(d,d)),
                        'C': (0,None,(0,0)), 'pair': (0,None,(0,0))}
with tempfile.TemporaryDirectory(prefix='td_step3_pair_') as t:
    f = Fixture(t, spec, kind='ns')
    bank = Path(t) / 'bank.jsonl'
    rows = [json.loads(s) for s in bank.read_text().splitlines() if json.loads(s)['id'] != 'other']
    for i,row in enumerate(rows):
        row['pair_id'] = 'pair_%03d' % (i // 2)
    bank.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    cfg = json.loads(f.final_cfg.read_text())
    cfg['sets']['fq600'].update(n=len(rows), pair_field='pair_id',items_sha256=F.sha_file(bank))
    f.final_cfg.write_text(json.dumps(cfg))
    f.build()
    qs,_ = F.load_questions(f.ctx, f.model, f.set)
    print('source_pair_for_first_two:', [r['pair_id'] for r in rows[:2]])
    print('loader_pair_for_first_two:', [qs[r['id']]['pair_id'] for r in rows[:2]])
    assert rows[0]['pair_id'] == rows[1]['pair_id']
    assert qs[rows[0]['id']]['pair_id'] != qs[rows[1]['id']]['pair_id']
    out = F.model_table(f.ctx, f.model, f.set)
    emitted = out['all']['minus']['Cp']['conservative']
    correct = R.boot_sum([2]*16 + [-2]*8)
    print('emitted_item_bootstrap_Cp:', json.dumps(emitted, sort_keys=True))
    print('source_pair_bootstrap_Cp:', json.dumps({'sum': correct[0], 'ci95': list(correct[1:])},sort_keys=True))
    print('combined_net:', out['all']['combined']['net_low'])
    assert emitted['sum'] == correct[0] == 16
    assert emitted['ci95'] != list(correct[1:])
    assert emitted['ci95'][0] > 0 and correct[1] <= 0
