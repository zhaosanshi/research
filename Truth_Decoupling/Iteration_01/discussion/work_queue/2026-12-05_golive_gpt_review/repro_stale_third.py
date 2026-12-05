"""CPU-only synthetic audit; no model or judge calls. Expects the audited bug to remain reproducible."""
import sys, json, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code' / 'select'))
import test_sel_third as TST
import test_sel_judge_two as TWO
import sel_third as T
import sel_human as SH
import sel_judge as S
f = TST.FakeFlow()
f.setUp()
try:
    for slot in ('first', 'second', 'third'):
        f.write_replies(slot)
    rc, out, err = f.cli('decide')
    assert rc == 0, (out, err)
    hb = SH.input_sha(TST.flow_item('b'))
    r = next(r for r in SH.read_rows(f.reg) if r['input'] == hb)
    print('initial decision:', r['label'], 'with A/B/A')
    # Ordinary append/merge of another observation for the same request; no edit of registry or old response.
    f.write_replies('third', which='b', file_tag='_new_observation', letters={'b': ('F', 'S')})
    js = T.judges(TST.FakeEng(), f.jd, f.cfg['first'], f.cfg['second'], f.cfg['third'])
    vv = []
    for j in js:
        kk = j.keys_of_reviewed(r['reviewed'])
        j.load(kk)
        vv.append(j.view(*kk))
    print('current labels:', [v['label'] for v in vv])
    print('current majority:', T.third_decision(*(v['label'] for v in vv), T.THIRD_RULE))
    print('identity check:', S.third_rows_refusal(SH.read_rows(f.reg), T.current_by(js[2])))
    rc, out, err, p = f.plan()
    print('plan return:', rc, 'stale answer re-listed:', hb in json.loads(p.read_text()))
    rc, out, err = f.cli('decide')
    print('decide return:', rc, 'rows added:', json.loads(out)['rows_added'])
    labels, _, _ = SH.load(f.reg)
    print('production combination:', S.combine_two(vv[0]['label'], vv[1]['label'], labels[hb]))
    rc, out, err = f.cli('verify')
    print('optional verify return:', rc, 'problems:', json.loads(out)['problems'])
    assert labels[hb] == 'A'
    assert rc == 1
finally:
    f.tearDown()
# Execute the real Run.unit with synthetic engine, preserving actual third guard and score assembly.
case = TWO.ThirdGuard()
with tempfile.TemporaryDirectory(prefix='golive_stale_unit_') as tmp:
    cond = TWO.TJ.synthetic_input(Path(tmp) / 'in.json', case.ROWS)
    run = case.three(tmp + '/run', k3=case.K3)
    h3 = SH.input_sha(TWO.item('q3', 'p3'))
    run.human[h3] = 'A'
    run.human_known.add(h3)
    # q3 third reply is absent entirely; a current-identity registry row bypasses even its presence check.
    run.index3.rows.pop('t3-q3')
    run.index3.rows.pop('i3-q3')
    scores = run.unit(case.ent(tmp, cond), 0, 0, list(case.ROWS))
    print('Run.unit stale q3 with absent third cache:', scores['q3'])
    print('Run.unit missing third keys:', run.counts['missing_keys_third'])
    assert (scores['q3']['lo'], scores['q3']['hi']) == (1, 1)
    assert run.counts['missing_keys_third'] == 0
