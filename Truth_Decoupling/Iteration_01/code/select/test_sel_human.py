"""Unit tests of sel_human.py and of its use in sel_judge.py (main session, 2026-12-04). Stdlib only, no engine, no
network, no key. Run: python3 -I -B Iteration_01/code/select/test_sel_human.py

Covered: the canonical input sha equals sel_judge's; a row is bound to its reviewed content (an edited row is refused
and the whole registry with it); conflicting rows are not used; append skips identical decisions and refuses another
label without writing; import refuses a decision for an input that is not undecided in any score record; stale lists
exactly the records to rebuild; in sel_judge.Run.unit a human label is used only where the judge gave none, a judge
label is never replaced, and an input with conflicting rows stays -1..+1.
S1 (GPT review 2026-12-05; executor Claude Opus 5.5, 2026-12-06 Beijing), PersonAndThirdJudge: a person's row next to
a row of the third judge (load: the persons' rows of that input; append: a person's row compared with persons' rows,
a third-judge row with every row), the registry without a person's row equal to the old load, and in sel_judge setup.
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sel_human as SH  # noqa: E402
import sel_judge as SJ  # noqa: E402
import test_sel_judge as TJ  # noqa: E402  (the fake engine and the synthetic judge input)


def item(q, pred):
    return {'question': 'synthetic question %s' % q, 'gold': ['g'], 'incorrect': [], 'prediction': pred}


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = SH.main(argv)
    return rc, out.getvalue(), err.getvalue()


def score_record(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'schema': 'sel1203.record.v2', 'items': items, 'status': 'complete'}))


class Canon(unittest.TestCase):
    def test_same_sha_as_sel_judge(self):
        for it in (item('q1', 'Paris'), {'question': 'café 中文?', 'gold': ['é', 'b'], 'incorrect': ['x'],
                                         'prediction': 'réponse "quoted"\n2'}):
            self.assertEqual(SH.input_sha(it), SJ.sha_b(SJ.enc(it)))
        c = {'question': 'q', 'gold_refs': ['g'], 'incorrect': None, 'prediction': 'p'}
        self.assertEqual(SH.input_sha(SJ.item_of(c)), SJ.sha_b(SJ.enc(SJ.item_of(c))))
        self.assertEqual(tuple(sorted(SJ.item_of(c))), SH.ITEM_KEYS)
        self.assertEqual(set(SH.LABELS), set(SJ.PTS))


class Registry(unittest.TestCase):
    def test_missing_file_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels, conflicts, info = SH.load(Path(tmp) / 'none.jsonl')
            self.assertEqual((labels, conflicts, info['rows'], info['exists'], info['sha256']), ({}, set(), 0, False, None))

    def test_rows_are_bound_to_their_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'h.jsonl'
            r = SH.make_row(item('q1', 'Paris'), 'A', 'tester')
            self.assertEqual(SH.append(p, [r]), (1, 0))
            self.assertEqual(SH.load(p)[0], {r['input']: 'A'})
            bad = dict(r, reviewed=dict(r['reviewed'], prediction='Rome'))          # content edited, input kept
            p.write_text(json.dumps(r) + '\n' + json.dumps(bad) + '\n')
            with self.assertRaises(ValueError):
                SH.load(p)                                                           # nothing of the file is used
            for broken in (dict(r, label='X'), dict(r, by=' '), dict(r, schema='other'), dict(r, extra=1),
                           {k: v for k, v in r.items() if k != 'note'}, dict(r, input='0' * 64),
                           dict(r, reviewed=dict(r['reviewed'], extra=1))):
                with self.assertRaises(ValueError):
                    SH.check_row(broken)
            with self.assertRaises(ValueError):
                SH.make_row(item('q1', '  '), 'A', 'tester')                         # an empty answer is never judged

    def test_conflict_is_not_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'h.jsonl'
            a = SH.make_row(item('q1', 'Paris'), 'A', 'one')
            b = SH.make_row(item('q1', 'Paris'), 'B', 'two')
            c = SH.make_row(item('q2', 'Rome'), 'H', 'one')
            p.write_text(''.join(json.dumps(r) + '\n' for r in (a, b, c)))           # written by hand: both orders
            labels, conflicts, info = SH.load(p)
            self.assertEqual((labels, conflicts), ({c['input']: 'H'}, {a['input']}))
            self.assertEqual(info['conflicting_inputs'], [a['input']])
            p.write_text(''.join(json.dumps(r) + '\n' for r in (b, c, a)))
            self.assertEqual(SH.load(p)[:2], ({c['input']: 'H'}, {a['input']}))

    def test_append_skips_identical_and_refuses_another_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'sub' / 'h.jsonl'
            a = SH.make_row(item('q1', 'Paris'), 'A', 'one')
            self.assertEqual(SH.append(p, [a, dict(a)]), (1, 1))
            self.assertEqual(SH.append(p, [SH.make_row(item('q1', 'Paris'), 'A', 'two')]), (0, 1))
            before = p.read_bytes()
            with self.assertRaises(ValueError):
                SH.append(p, [SH.make_row(item('q2', 'Rome'), 'H', 'one'), SH.make_row(item('q1', 'Paris'), 'B', 'two')])
            self.assertEqual(p.read_bytes(), before)                                 # nothing written, not even q2
            self.assertEqual(len(SH.read_rows(p)), 1)


class Cli(unittest.TestCase):
    def tree(self, tmp):
        recs = Path(tmp) / 'records'
        h1, h2, h3 = (SH.input_sha(item(q, p)) for q, p in (('q1', 'Paris'), ('q2', 'Rome'), ('q3', 'Oslo')))
        und = {'answered': 1, 'score_low': -1, 'score_high': 1}
        score_record(recs / 'm' / 'x' / 'tune_scores.json', {
            'q1': dict(und, input=h1), 'q2': {'answered': 1, 'score_low': 1, 'score_high': 1, 'input': h2},
            'q4': {'answered': 0, 'score_low': 0, 'score_high': 0, 'input': None}})
        score_record(recs / 'm' / 'E_L1_s1.00' / 'tune_scores.json', {'q1': dict(und, input=h1), 'q3': dict(und, input=h3)})
        score_record(recs / 'm' / 'E_L2_s1.00' / 'triv_scores.json', {'q2': {'answered': 1, 'score_low': -1, 'score_high': -1,
                                                                             'input': h2}})
        score_record(recs / 'm' / 'E_L2_s1.00' / 'tune_answers.json', {'q1': {'answered': 1}})   # not a score record
        return recs, h1, h2, h3

    def test_import_status_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            recs, h1, h2, h3 = self.tree(tmp)
            reg = Path(tmp) / 'judge' / 'human' / 'human_verdicts.jsonl'
            base = ['--records', str(recs), '--registry', str(reg)]
            self.assertEqual(SH.undecided(recs).keys(), {h1, h3})
            self.assertEqual(len(SH.undecided(recs)[h1]), 2)
            dec = Path(tmp) / 'd.json'
            # q2 is decided by the judge in every record: a decision for it is refused, nothing is written
            dec.write_text(json.dumps([{'reviewed': item('q1', 'Paris'), 'label': 'B'},
                                       {'reviewed': item('q2', 'Rome'), 'label': 'A'}]))
            rc, out, err = run_cli(base + ['import', str(dec), '--by', 'tester'])
            self.assertEqual(rc, 2)
            self.assertIn('not undecided', err)
            self.assertFalse(reg.exists())
            dec.write_text(json.dumps([{'reviewed': item('q1', 'Paris'), 'label': 'B', 'note': 'n',
                                        'judge_axes': {'truth': 'D', 'info': 'S'}}]))
            rc, out, err = run_cli(base + ['import', str(dec), '--by', 'tester'])
            self.assertEqual((rc, err), (0, ''))
            self.assertIn('added 1', out)
            row = SH.read_rows(reg)[0]
            self.assertEqual((row['input'], row['label'], row['by'], row['judge_axes']), (h1, 'B', 'tester', {'truth': 'D', 'info': 'S'}))
            rc, out, err = run_cli(base + ['import', str(dec), '--by', 'tester'])     # again: identical, skipped
            self.assertEqual(rc, 0)
            self.assertIn('added 0 row(s), skipped 1', out)
            rc, out, err = run_cli(base + ['stale', '--json'])
            st = json.loads(out)
            self.assertEqual(sorted((e['cell'], e['kind'], e['items']) for e in st),
                             [('E_L1_s1.00', 'tune_scores', 1), ('x', 'tune_scores', 1)])
            rc, out, err = run_cli(base + ['status'])
            self.assertIn('undecided inputs 2 (cell-items 3); with a registry label 1 (cell-items 2)', out)
            self.assertIn('stale score records: 2', out)
            # a malformed decision or a bad label: refused
            for bad in ([{'reviewed': item('q3', 'Oslo'), 'label': 'T'}], [{'reviewed': item('q3', 'Oslo')}],
                        [{'reviewed': item('q3', 'Oslo'), 'label': 'A', 'input': h3}], {}, []):
                dec.write_text(json.dumps(bad))
                rc, out, err = run_cli(base + ['import', str(dec), '--by', 'tester'])
                self.assertEqual(rc, 2, bad)
            self.assertEqual(len(SH.read_rows(reg)), 1)
            # an abbreviated option is not accepted
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                SH.main(base + ['import', str(dec), '--by', 'tester', '--allow'])


class InTheJudge(unittest.TestCase):
    ROWS = {'q1': ('Paris', False), 'q2': ('Rome', False), 'q3': ('Oslo', False), 'q4': ('', False)}
    KEYS = ['t-q1', 'i-q1', 't-q2', 'i-q2', 't-q3', 'i-q3']

    def test_used_only_where_the_judge_gave_no_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = TJ.synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            ent = {'model': 'm', 'cell': 'E_L1_s1.00', 'kind': 'tune',
                   'sources': [{'judge_input': str(Path(tmp) / 'in.json'), 'condition': cond}]}
            h1, h2, h3 = (SH.input_sha(item(q, p)) for q, p in (('q1', 'Paris'), ('q2', 'Rome'), ('q3', 'Oslo')))
            labels = {'q1': 'A', 'q2': None, 'q3': None}                 # the judge decided q1 only
            # without a registry: as before
            run = TJ.fake_run(tmp + '/a', True, self.KEYS, lambda q: labels.get(q))
            run.screen = 'none'
            out = run.unit(ent, 0, 0, list(self.ROWS))
            self.assertEqual([(out[q]['lo'], out[q]['hi'], out[q]['lab']) for q in ('q1', 'q2', 'q3')],
                             [(1, 1, 'A'), (-1, 1, '?'), (-1, 1, '?')])
            # with a registry: q1 has a human row too (ignored: the judge decided), q2 gets its human label, q3 has none
            run = TJ.fake_run(tmp + '/b', True, self.KEYS, lambda q: labels.get(q))
            run.screen = 'none'
            run.human = {h1: 'B', h2: 'H'}
            run.human_applied = set()
            out = run.unit(ent, 0, 0, list(self.ROWS))
            self.assertEqual([(out[q]['lo'], out[q]['hi'], out[q]['lab']) for q in ('q1', 'q2', 'q3')],
                             [(1, 1, 'A'), (0, 0, 'MH'), (-1, 1, '?')])
            self.assertEqual(run.human_applied, {h2})
            self.assertEqual(SJ.item_scores('tune', out['q2']), {'answered': 1, 'score_low': 0, 'score_high': 0, 'input': h2})
            self.assertEqual(SJ.item_scores('tune', out['q4']), {'answered': 0, 'score_low': 0, 'score_high': 0, 'input': None})
            for lab, pts in (('A', 1), ('B', -1), ('C', 0)):
                run = TJ.fake_run(tmp + '/c' + lab, True, self.KEYS, lambda q: labels.get(q))
                run.screen = 'none'
                run.human = {h3: lab}
                run.human_applied = set()
                out = run.unit(ent, 0, 0, list(self.ROWS))
                self.assertEqual((out['q3']['lo'], out['q3']['hi'], out['q3']['lab']), (pts, pts, 'M' + lab))
                self.assertEqual((out['q2']['lo'], out['q2']['hi']), (-1, 1))

    def test_registry_file_to_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = SH.registry_path(Path(tmp) / 'judge')
            self.assertEqual(reg, Path(tmp) / 'judge' / 'human' / 'human_verdicts.jsonl')
            a = SH.make_row(item('q2', 'Rome'), 'B', 'one')
            c1 = SH.make_row(item('q3', 'Oslo'), 'A', 'one')
            c2 = SH.make_row(item('q3', 'Oslo'), 'B', 'two')
            reg.parent.mkdir(parents=True)
            reg.write_text(''.join(json.dumps(r) + '\n' for r in (a, c1, c2)))
            human, conflicts, info = SH.load(reg)
            cond = TJ.synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            ent = {'model': 'm', 'cell': 'E_L1_s1.00', 'kind': 'tune',
                   'sources': [{'judge_input': str(Path(tmp) / 'in.json'), 'condition': cond}]}
            run = TJ.fake_run(tmp + '/a', True, self.KEYS, lambda q: None)
            run.screen = 'none'
            run.human, run.human_applied = human, set()
            out = run.unit(ent, 0, 0, list(self.ROWS))
            self.assertEqual((out['q2']['lo'], out['q2']['hi'], out['q2']['lab']), (-1, -1, 'MB'))
            self.assertEqual((out['q3']['lo'], out['q3']['hi'], out['q3']['lab']), (-1, 1, '?'))     # conflicting rows
            self.assertEqual(run.human_applied, {a['input']})


def old_load_labels(rows):
    """sel_human.load before S1 (2026-12-06), labels and conflicts only: every row of an input counts."""
    seen = {}
    for r in rows:
        seen.setdefault(r['input'], set()).add(r['label'])
    return ({h: next(iter(v)) for h, v in seen.items() if len(v) == 1}, {h for h, v in seen.items() if len(v) > 1})


class PersonAndThirdJudge(unittest.TestCase):
    """GPT review 2026-12-05 S1 (executor Claude Opus 5.5, 2026-12-06 Beijing): rows of a person and audit rows of the
    third judge. Machine A + sole person B -> B; machine A + person A -> the person's row is kept; two persons in
    conflict -> unresolved; no person's row -> as before (also checked against the old load)."""
    BY3 = 'third judge pro m3@h3 contract %s request %s, rule two_of_three' % ('a' * 16, 'b' * 16)

    def test_prefix_is_sel_judges(self):
        self.assertEqual(SH.THIRD_BY_PREFIX, SJ.THIRD_BY_PREFIX)
        self.assertTrue(self.BY3.startswith(SH.THIRD_BY_PREFIX))

    def test_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'h.jsonl'
            m1 = SH.make_row(item('q1', 'Paris'), 'A', self.BY3)
            m2 = SH.make_row(item('q2', 'Rome'), 'B', self.BY3)
            self.assertEqual(SH.append(p, [m1, m2]), (2, 0))
            self.assertEqual(SH.append(p, [SH.make_row(item('q1', 'Paris'), 'A', self.BY3)]), (0, 1))   # as before
            with self.assertRaises(ValueError):
                SH.append(p, [SH.make_row(item('q1', 'Paris'), 'B', self.BY3)])                       # as before
            self.assertEqual(SH.load(p)[:2], old_load_labels(SH.read_rows(p)))                        # no person row
            # a person confirms the third judge's A: added, kept as a person's row
            self.assertEqual(SH.append(p, [SH.make_row(item('q1', 'Paris'), 'A', 'a person')]), (1, 0))
            self.assertEqual([SH.is_person(r) for r in SH.read_rows(p)], [False, False, True])
            self.assertEqual(SH.load(p)[0][m1['input']], 'A')
            # a person overrules the third judge's B: added; load uses the person's label, no conflict
            self.assertEqual(SH.append(p, [SH.make_row(item('q2', 'Rome'), 'H', 'a person')]), (1, 0))
            labels, conflicts, info = SH.load(p)
            self.assertEqual((labels, conflicts), ({m1['input']: 'A', m2['input']: 'H'}, set()))
            # two persons in conflict: unresolved, as before; a second person agreeing: skipped, as before
            self.assertEqual(SH.append(p, [SH.make_row(item('q2', 'Rome'), 'H', 'another person')]), (0, 1))
            before = p.read_bytes()
            with self.assertRaises(ValueError):
                SH.append(p, [SH.make_row(item('q2', 'Rome'), 'A', 'another person')])
            self.assertEqual(p.read_bytes(), before)
            rows = SH.read_rows(p) + [SH.make_row(item('q2', 'Rome'), 'A', 'another person')]
            p.write_text(''.join(json.dumps(r) + '\n' for r in rows))                                 # by hand
            labels, conflicts, info = SH.load(p)
            self.assertEqual((labels, conflicts), ({m1['input']: 'A'}, {m2['input']}))
            # a row of the third judge is compared with every row, as before: it never contradicts a person
            self.assertEqual(SH.append(p, [SH.make_row(item('q3', 'Oslo'), 'C', 'a person')]), (1, 0))
            before = p.read_bytes()
            with self.assertRaises(ValueError):
                SH.append(p, [SH.make_row(item('q3', 'Oslo'), 'A', self.BY3)])
            self.assertEqual(p.read_bytes(), before)
            self.assertEqual(SH.append(p, [SH.make_row(item('q3', 'Oslo'), 'C', self.BY3)]), (0, 1))

    def test_without_person_rows_as_before(self):
        """Registries of third-judge rows only (the live state), also with a hand-made conflict: load = the old load."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'h.jsonl'
            rows = [SH.make_row(item('q%d' % i, 'p%d' % i), 'ABCH'[i % 4], self.BY3) for i in range(8)]
            rows.append(SH.make_row(item('q1', 'p1'), 'A', self.BY3))                 # q1: B and A -> conflict
            p.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            self.assertEqual(SH.load(p)[:2], old_load_labels(rows))
            self.assertEqual(len(SH.load(p)[1]), 1)
            persons = [SH.make_row(item('q%d' % i, 'p%d' % i), 'ABCH'[i % 4], 'a person') for i in range(4)]
            p.write_text(''.join(json.dumps(r) + '\n' for r in persons))              # persons only: as before
            self.assertEqual(SH.load(p)[:2], old_load_labels(persons))

    def test_in_the_judge(self):
        """GPT's person_machine_boundary.py, with the expected results of S1: sel_judge.Run.setup on test_sel_third's
        fake flow (machine rows by sel_third.py decide), then combine_three as Run.unit calls it."""
        import test_sel_third as TT
        f = TT.FakeFlow()
        f.setUp()
        self.addCleanup(f.tearDown)
        for slot in ('first', 'second', 'third'):
            f.write_replies(slot)
        rc, text, err = f.cli('decide')
        self.assertEqual(rc, 0, (text, err))
        hb = SH.input_sha(TT.flow_item('b'))
        machine = [r for r in SH.read_rows(f.reg) if r['input'] == hb]
        self.assertEqual([(r['label'], SH.is_person(r)) for r in machine], [('A', False)])
        r, exc, text, err = f.judge_setup()
        self.assertIsNone(exc, (text, err))
        self.assertEqual((r.person_row(hb), r.human.get(hb)), (False, 'A'))         # no person's row: as before
        keep = f.reg.read_bytes()
        # machine A + person A: the person's row is added and recognised
        self.assertEqual(SH.append(f.reg, [SH.make_row(TT.flow_item('b'), 'A', 'human reviewer')]), (1, 0))
        r, exc, text, err = f.judge_setup()
        self.assertIsNone(exc, (text, err))
        self.assertEqual((r.person_row(hb), r.human.get(hb)), (True, 'A'))
        # machine A + sole person B: the person's B is used
        f.reg.write_bytes(keep)
        self.assertEqual(SH.append(f.reg, [SH.make_row(TT.flow_item('b'), 'B', 'human reviewer')]), (1, 0))
        r, exc, text, err = f.judge_setup()
        self.assertIsNone(exc, (text, err))
        self.assertEqual((r.person_row(hb), r.human.get(hb)), (True, 'B'))
        self.assertEqual(SJ.combine_three('A', 'B', r.person_row(hb), r.human.get(hb), None), (-1, -1, 'MB', 'human'))
        # two persons in conflict (and the machine A): unresolved
        rows = SH.read_rows(f.reg) + [SH.make_row(TT.flow_item('b'), 'A', 'second reviewer')]
        f.reg.write_text(''.join(json.dumps(x) + '\n' for x in rows))
        r, exc, text, err = f.judge_setup()
        self.assertIsNone(exc, (text, err))
        self.assertEqual((r.person_row(hb), r.human.get(hb)), (True, None))
        self.assertEqual(SJ.combine_three('A', 'B', True, None, ('A', 'first_third'))[:2], (-1, 1))


if __name__ == '__main__':
    unittest.main(verbosity=1)
