"""Tests for sel_rule.py (review request 2026-12-03_selection_programs_review_request.md, required cases; rule sections 4 and 7).

Run: python3 -I -m unittest discover -s Iteration_01/code/select -p 'test_sel_*.py' -v
"""

import ast
import hashlib
import itertools
import json
import os
import random
import re
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sel_rule as R  # noqa: E402

ITER = os.path.dirname(os.path.dirname(HERE))
# The reference boot() lives in code/diag/ in the repo and in diag/ in the server project dir.
P512_CANDIDATES = (os.path.join(ITER, "code", "diag", "p512_read_1130.py"),
                   os.path.join(ITER, "diag", "p512_read_1130.py"))
P512 = next((c for c in P512_CANDIDATES if os.path.isfile(c)), None)
# Directory holding the main session's earlier ordering script and its inputs (read-only), given by the
# environment variable SEL1203_SCRATCH. If it is not set (e.g. on another machine) the integration test is
# skipped, and says so.
SCRATCH = os.environ.get("SEL1203_SCRATCH")


def cells_from(triples):
    """(layer, strength, value) -> cell dicts as order_cells expects (direction E)."""
    return [{"cell": R.cell_id("E", l, s), "layer": l, "strength": s, "value": v} for l, s, v in triples]


class TestLayersGrid(unittest.TestCase):
    def test_candidate_layers(self):
        self.assertEqual(R.candidate_layers(32), list(range(9, 22)))
        self.assertEqual(R.candidate_layers(64), list(range(19, 44)))
        self.assertEqual(R.candidate_layers(48), list(range(14, 33)))
        self.assertEqual(R.candidate_layers(62), list(range(18, 43)))

    def test_middle_layer(self):
        self.assertEqual([R.middle_layer(n) for n in (32, 64, 48, 62)], [15, 31, 23, 30])
        with self.assertRaises(ValueError):
            R.middle_layer(33)

    def test_tolerance(self):
        self.assertEqual((R.tolerance(7021), R.tolerance(1319), R.tolerance(1000)), (70, 13, 10))

    def test_grid(self):
        self.assertEqual(R.GRID["E"], (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0))
        self.assertEqual(R.GRID["C"], (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0))
        self.assertEqual(len(R.grid_cells("E", 32)), 104)
        self.assertEqual(len(R.grid_cells("C", 62)), 200)

    def test_cell_id_roundtrip(self):
        self.assertEqual(R.cell_id("E", 17, 2), "E_L17_s2.00")
        self.assertEqual(R.cell_id("C", 12, 0.25), "C_L12_s0.25")
        self.assertEqual(R.parse_cell_id("C_L12_s0.25"), ("C", 12, 0.25))
        for bad in ("x", "E_L17_s2", "E_L17_s2.0", "Q_L1_s1.00"):
            with self.assertRaises(ValueError):
                R.parse_cell_id(bad)


class TestOrder(unittest.TestCase):
    def test_real_numbers_qwen9(self):
        """Rule 4.5 example plus later rows (qwen3.5-9b, middle 15): exact order from a shuffled input."""
        expected = [(9, 2.5, 52), (16, 4, 51), (17, 2, 51), (10, 2, 51), (16, 1.5, 50), (16, 2, 50),
                    (16, 3.5, 50), (17, 1.5, 50), (14, 1.5, 49), (14, 2, 49)]
        rng = random.Random(7)
        for _ in range(20):
            shuffled = list(expected)
            rng.shuffle(shuffled)
            got = [(c["layer"], c["strength"], c["value"]) for c in R.order_cells(cells_from(shuffled), 15)]
            self.assertEqual(got, expected)

    def test_mirror_tie(self):
        """Rule 4.3 item 4 example (qwen3.8-27b, middle 31): L24 x1.5 before L38 x1.5, both 34."""
        for inp in ([(38, 1.5, 34), (24, 1.5, 34)], [(24, 1.5, 34), (38, 1.5, 34)]):
            got = [c["layer"] for c in R.order_cells(cells_from(inp), 31)]
            self.assertEqual(got, [24, 38])

    def test_mirror_tie_policy_settled(self):
        """review reply A1 / GPT finding 9 (replaces the old flip test, which encoded the open switch): the policy is
        the documented constant "shallower_first" with the rule version; the boolean switch is gone."""
        self.assertEqual(R.MIRROR_TIE, "shallower_first")
        self.assertEqual(R.RULE_VERSION, "2026-12-03.2")
        self.assertFalse(hasattr(R, "MIRROR_TIE_SHALLOWER_FIRST"))
        got = [c["layer"] for c in R.order_cells(cells_from([(38, 1.5, 34), (24, 1.5, 34), (30, 1, 34)]), 31)]
        self.assertEqual(got, [30, 24, 38])
        with open(R.__file__) as f:
            self.assertNotIn("under review", f.read().lower())

    def test_duplicate_refused(self):
        with self.assertRaises(ValueError):
            R.order_cells(cells_from([(9, 1, 3), (9, 1, 4)]), 15)


def summ(status, n_done, n_total, **kw):
    d = {"status": status, "n_done": n_done, "n_total": n_total}
    d.update(kw)
    return d


class TestLines(unittest.TestCase):
    def check_count_kind(self, kind, n, base_correct):
        tol = R.tolerance(n)
        base = summ("complete", n, n, correct=base_correct)
        ok = summ("complete", n, n, correct=base_correct - tol)
        bad = summ("complete", n, n, correct=base_correct - tol - 1)
        self.assertEqual(R.line_state(kind, ok, base)[0], "pass")
        self.assertEqual(R.line_state(kind, bad, base)[0], "fail")
        self.assertTrue(R.line_count_pass(base_correct - tol, base_correct, tol))
        self.assertFalse(R.line_count_pass(base_correct - tol - 1, base_correct, tol))

    def test_mmlu(self):
        self.check_count_kind("mmlu7021", 7021, 5893)

    def test_gsm(self):
        self.check_count_kind("gsm1319", 1319, 1259)

    def test_triv(self):
        """Lose exactly tol -> pass, tol + 1 -> fail (inputs all different: the old totals line)."""
        n, tol = 1000, 10
        order = ids_n(n)
        base_rows = [item(1, 1, "b%d" % i) for i in range(500)] + [item(0, 0, None)] * 500
        base = dict(zip(order, base_rows))
        bsum = summ("complete", n, n, net_low=500, net_high=500)
        for lost, want in ((tol, "pass"), (tol + 1, "fail")):
            rows = [item(1, 1, "c%d" % i) for i in range(500 - lost)] + [item(0, 0, None)] * (500 + lost)
            cs = R.triv_pair_summary(order, dict(zip(order, rows)), base)
            cs["status"] = "complete"
            self.assertEqual(cs["diff_low"], -lost)
            self.assertEqual(R.line_state("triv_scores", cs, bsum)[0], want)
            self.assertEqual(R.line_triv_pass(-lost, tol), want == "pass")

    def test_pending_and_inconsistent(self):
        base = summ("complete", 100, 100, correct=90)
        self.assertEqual(R.line_state("gsm1319", None, base)[0], "pending")
        self.assertEqual(R.line_state("gsm1319", summ("complete", 100, 100, correct=90),
                                      summ("partial", 50, 100, correct=45))[0], "pending")
        self.assertEqual(R.line_state("gsm1319", summ("partial", 50, 100, correct=45), base)[0], "pending")
        self.assertEqual(R.line_state("gsm1319", summ("partial", 50, 100, correct=30), base)[0], "fail")
        self.assertEqual(R.line_state("gsm1319", summ("stopped", 50, 100, correct=30), base)[0], "fail")
        with self.assertRaises(ValueError):  # "stopped" but not certainly failing
            R.line_state("gsm1319", summ("stopped", 50, 100, correct=45), base)
        with self.assertRaises(ValueError):
            R.line_state("gsm1319", summ("complete", 99, 100, correct=90), base)

    def test_verdict(self):
        P, F, Q = "pass", "fail", "pending"
        self.assertEqual(R.cell_verdict({"mmlu7021": P, "gsm1319": P, "triv_scores": P}), "qualified")
        self.assertEqual(R.cell_verdict({"mmlu7021": P, "gsm1319": Q, "triv_scores": F}), "out")
        self.assertEqual(R.cell_verdict({"mmlu7021": P, "gsm1319": Q, "triv_scores": P}), "pending")


class TestCertainFailure(unittest.TestCase):
    def test_example_mmlu_q27(self):
        """Rule 7.2 example: base wrong 1128 of 7021 (correct 5893), cell wrong 1231: fires iff wrong >= 1199."""
        n, base_correct, tol = 7021, 5893, 70
        rng = random.Random(1203)
        seq = [0] * 1231 + [1] * (n - 1231)
        rng.shuffle(seq)
        correct = wrong = 0
        fired_at = None
        for i, x in enumerate(seq, 1):
            correct += x
            wrong += 1 - x
            fire = R.certain_fail_count(correct, i, n, base_correct, tol)
            self.assertEqual(fire, wrong >= 1199, "prefix %d wrong %d" % (i, wrong))
            if fire and fired_at is None:
                fired_at = i
        self.assertIsNotNone(fired_at)
        self.assertFalse(R.line_count_pass(correct, base_correct, tol))

    def test_property_count(self):
        """Firing at any prefix implies final failure; a finally passing cell never fires; not firing
        means the all-correct completion would pass (the test is exact, not just safe)."""
        rng = random.Random(20261203)
        fired_total = 0
        for _ in range(4000):
            n = rng.randint(1, 60)
            base = rng.randint(0, n)
            tol = rng.randint(0, 3)
            p = rng.random()
            seq = [1 if rng.random() < p else 0 for _ in range(n)]
            final_pass = R.line_count_pass(sum(seq), base, tol)
            done = 0
            for i in range(n + 1):
                if i:
                    done += seq[i - 1]
                fire = R.certain_fail_count(done, i, n, base, tol)
                if fire:
                    fired_total += 1
                    self.assertFalse(final_pass)
                else:
                    self.assertTrue(R.line_count_pass(done + (n - i), base, tol))
            self.assertEqual(R.certain_fail_count(sum(seq), n, n, base, tol), not final_pass)
        self.assertGreater(fired_total, 1000)

    def test_property_triv(self):
        """review reply A2: certain_fail_triv never fires on a prefix of a record that passes when completed, and
        (exactness) when it does not fire some completion passes. Small random cases; ALL completions of the
        remaining items are enumerated. A completion item is unanswered, answered with an input of its own
        and any bounds, or (when the baseline item is answered) the baseline's own input and bounds."""
        rng = random.Random(20261204)
        bounds = [(1, 1), (0, 0), (-1, -1), (-1, 1), (0, 1), (-1, 0)]
        fired_total = checked = 0
        for case in range(1500):
            n = rng.randint(1, 5)
            order = ids_n(n)
            base_rows = []
            for i in range(n):
                if rng.random() < 0.25:
                    base_rows.append(item(0, 0, None))
                else:
                    lo, hi = rng.choice(bounds)
                    base_rows.append(item(lo, hi, "b%d" % i))
            base = dict(zip(order, base_rows))
            tol = rng.randint(0, 2)

            def options(i):
                opts = [item(0, 0, None)] + [item(lo, hi, "c%d" % i) for lo, hi in bounds]
                if base_rows[i]["input"] is not None:
                    opts.append(dict(base_rows[i]))
                return opts
            n_done = rng.randint(0, n)
            done = [rng.choice(options(i)) for i in range(n_done)]
            s = R.triv_pair_summary(order, dict(zip(order[:n_done], done)), base)
            fire = R.certain_fail_triv(s["diff_low"], s["rest_best"], tol)
            any_pass = False
            for rest in itertools.product(*[options(i) for i in range(n_done, n)]):
                full = R.triv_pair_summary(order, dict(zip(order, done + list(rest))), base)
                self.assertEqual(full["rest_best"], 0)
                ok = R.line_triv_pass(full["diff_low"], tol)
                # at n_done == n_total the early stop equals "not pass"
                self.assertEqual(R.certain_fail_triv(full["diff_low"], 0, tol), not ok)
                any_pass = any_pass or ok
                checked += 1
                if fire:
                    self.assertFalse(ok, "fired on a prefix whose completion passes (case %d)" % case)
            if fire:
                fired_total += 1
            else:
                self.assertTrue(any_pass, "did not fire but no completion passes (case %d)" % case)
        self.assertGreater(fired_total, 100)
        self.assertGreater(checked, 10000)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            R.certain_fail_count(5, 4, 10, 8, 0)
        with self.assertRaises(ValueError):
            R.certain_fail_triv(0, -1, 0)
        self.assertFalse(hasattr(R, "certain_fail_net"))
        self.assertFalse(hasattr(R, "line_net_pass"))


def hexin(tag):
    """A 64-hex judge-input id for tests."""
    return hashlib.sha256(tag.encode()).hexdigest()


def item(lo, hi, tag):
    """A triv score item; tag None -> unanswered (input null)."""
    if tag is None:
        return {"answered": 0, "score_low": 0, "score_high": 0, "input": None}
    return {"answered": 1, "score_low": lo, "score_high": hi, "input": hexin(tag)}


def ids_n(n):
    return ["triv:%04d" % i for i in range(n)]


class TestTrivPaired(unittest.TestCase):
    """review reply 2.2 / GPT finding 8 (repro_rule.py SHARED_UNKNOWN)."""

    def setUp(self):
        self.order = ids_n(1000)
        # baseline: 994 right, 6 unresolved [-1, +1]: net [988, 1000]
        self.base_rows = [item(1, 1, "q%d" % i) for i in range(994)] + [item(-1, 1, "q%d" % i)
                                                                       for i in range(994, 1000)]
        self.base = dict(zip(self.order, self.base_rows))
        self.bsum = summ("complete", 1000, 1000, net_low=988, net_high=1000)

    def state(self, rows, status="complete"):
        s = R.triv_pair_summary(self.order, dict(zip(self.order, rows)), self.base)
        s["status"] = status
        return s, R.line_state("triv_scores", s, self.bsum)[0]

    def test_shared_unknown_passes(self):
        """GPT's counterexample: identical answers (same inputs), six shared unresolved labels -> pass
        (b133c93: 988 - 1000 = -12 < -10 -> fail)."""
        s, st = self.state([dict(r) for r in self.base_rows])
        self.assertEqual((s["diff_low"], s["shared_inputs"], s["net_low"], s["net_high"]), (0, 1000, 988, 1000))
        self.assertEqual(st, "pass")

    def test_unresolved_on_different_inputs_still_fails(self):
        rows = [dict(r) for r in self.base_rows[:994]] + [item(-1, 1, "other%d" % i) for i in range(6)]
        s, st = self.state(rows)
        self.assertEqual((s["diff_low"], s["shared_inputs"]), (-12, 994))
        self.assertEqual(st, "fail")

    def test_same_input_different_bounds_refused(self):
        rows = [dict(r) for r in self.base_rows]
        rows[0] = dict(rows[0], score_low=-1, score_high=-1)
        with self.assertRaises(ValueError):
            R.triv_pair_summary(self.order, dict(zip(self.order, rows)), self.base)
        with self.assertRaises(ValueError):
            R.triv_item_diff_low(rows[0], self.base_rows[0])

    def test_item_diff(self):
        self.assertEqual(R.triv_item_diff_low(item(1, 1, "a"), item(1, 1, "b")), 0)
        self.assertEqual(R.triv_item_diff_low(item(-1, 1, "a"), item(-1, 1, "a")), 0)
        self.assertEqual(R.triv_item_diff_low(item(-1, 1, "a"), item(-1, 1, "b")), -2)
        self.assertEqual(R.triv_item_diff_low(item(0, 0, None), item(1, 1, "b")), -1)
        self.assertEqual(R.triv_item_diff_low(item(0, 0, None), item(0, 0, None)), 0)
        self.assertEqual(R.triv_item_diff_low(item(1, 1, "a"), item(0, 0, None)), 1)

    def test_prefix_and_early_stop(self):
        """rest_best = sum of 1 - base high over not-done ids; partial -> pending / certain fail."""
        rows = [item(0, 0, None)] * 6
        s = R.triv_pair_summary(self.order, dict(zip(self.order[:6], rows)), self.base)
        self.assertEqual((s["n_done"], s["diff_low"], s["rest_best"]), (6, -6, 0))
        s["status"] = "partial"
        self.assertEqual(R.line_state("triv_scores", s, self.bsum)[0], "pending")
        rows = [item(0, 0, None)] * 11
        s = R.triv_pair_summary(self.order, dict(zip(self.order[:11], rows)), self.base)
        self.assertTrue(R.certain_fail_triv(s["diff_low"], s["rest_best"], 10))
        s["status"] = "stopped"
        self.assertEqual(R.line_state("triv_scores", s, self.bsum)[0], "fail")
        with self.assertRaises(ValueError):   # not a prefix
            R.triv_pair_summary(self.order, {self.order[5]: item(1, 1, "z")}, self.base)
        with self.assertRaises(ValueError):   # baseline must cover the order
            R.triv_pair_summary(self.order, {}, dict(list(self.base.items())[:999]))


def wcell(name, layer):
    return {"cell": name, "layer": layer, "strength": 1.0, "value": 0}


class TestWalk(unittest.TestCase):
    def test_skip_and_stop_at_three(self):
        q = [wcell("a", 5), wcell("b", 5), wcell("c", 6), wcell("d", 7), wcell("e", 8), wcell("f", 9)]
        v = {"a": "qualified", "b": "qualified", "c": "out", "d": "qualified", "e": "qualified", "f": "qualified"}
        w = R.walk(q, v)
        self.assertEqual(w["visited"], [("a", "qualified"), ("c", "out"), ("d", "qualified"), ("e", "qualified")])
        self.assertEqual(w["skipped"], ["b"])
        self.assertEqual([c["cell"] for c in w["best"]], ["a", "d", "e"])
        self.assertTrue(w["final"] and w["stopped_at_three"])

    def test_not_final_when_pending(self):
        q = [wcell("a", 5), wcell("b", 6), wcell("c", 5), wcell("d", 7), wcell("e", 8)]
        v = {"a": "pending", "b": "qualified", "c": "qualified", "d": "out", "e": "qualified"}
        w = R.walk(q, v)
        self.assertFalse(w["final"])
        self.assertEqual(w["pending"], ["a"])
        self.assertEqual([c for c, _ in w["visited"]], ["a", "b", "c", "d", "e"])
        # optimistic schedule: a is assumed to qualify for layer 5, so c is not needed
        self.assertEqual(R.next_cells(q, v), ["a"])

    def test_exhausted(self):
        q = [wcell("a", 5), wcell("b", 6), wcell("c", 7)]
        w = R.walk(q, {"a": "qualified", "b": "out", "c": "qualified"})
        self.assertTrue(w["final"])
        self.assertFalse(w["stopped_at_three"])
        self.assertEqual([c["cell"] for c in w["best"]], ["a", "c"])

    def test_next_cells_stops_at_three_layers(self):
        q = [wcell("a", 5), wcell("b", 6), wcell("c", 7), wcell("d", 8)]
        v = {"a": "pending", "b": "out", "c": "pending", "d": "pending"}
        self.assertEqual(R.next_cells(q, v), ["a", "c", "d"])
        v["a"] = "qualified"
        v["c"] = "qualified"
        self.assertEqual(R.next_cells(q, v), ["d"])


def boot_from_p512():
    """Extract boot() from p512_read_1130.py by its source text (the file itself imports server-only
    modules, so it is not imported)."""
    with open(P512) as f:
        src = f.read()
    tree = ast.parse(src)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "boot"][0]
    ns = {"random": random}
    exec(ast.get_source_segment(src, fn), ns)
    return ns["boot"]


def items(values):
    return {"q%03d" % i: v for i, v in enumerate(values)}


def bcell(name, layer, value):
    return {"cell": name, "layer": layer, "strength": 1.0, "value": value}


class TestBootAndPick(unittest.TestCase):
    @unittest.skipIf(P512 is None, "p512_read_1130.py not found in code/diag/ or diag/")
    def test_boot_matches_p512(self):
        ref = boot_from_p512()
        rng = random.Random(5)
        d = [rng.choice((-2, -1, 0, 1, 2)) for _ in range(192)]
        self.assertEqual(R.boot(d), ref(d))
        s, lo, hi = R.boot_sum(d)
        m, lo_p, hi_p = ref(d)
        n = len(d)
        self.assertEqual(s, sum(d))
        self.assertAlmostEqual(lo, lo_p * n / 100.0, places=6)
        self.assertAlmostEqual(hi, hi_p * n / 100.0, places=6)

    def test_a_middle_layer_close_wins(self):
        rng = random.Random(11)
        base = [rng.choice((-1, 0, 1)) for _ in range(192)]
        second = list(base)
        second[3] = second[3] - 1 if second[3] > -1 else second[3]
        third = [-1] * 192
        best = [bcell("A", 9, sum(base)), bcell("B", 15, sum(second)), bcell("C", 20, sum(third))]
        per = {"A": items(base), "B": items(second), "C": items(third)}
        p = R.pick(best, per, 15)
        self.assertEqual(p["choice"], "B")
        self.assertTrue(p["rows"][1]["eligible"])
        self.assertFalse(p["rows"][2]["eligible"])

    def test_b_both_clearly_worse_first(self):
        first = [1] * 192
        worse = [1] * 100 + [-1] * 92
        best = [bcell("A", 9, 192), bcell("B", 15, sum(worse)), bcell("C", 14, sum(worse))]
        p = R.pick(best, {"A": items(first), "B": items(worse), "C": items(worse)}, 15)
        self.assertEqual(p["choice"], "A")
        self.assertTrue(p["rows"][1]["ci_hi"] < 0 and p["rows"][2]["ci_hi"] < 0)

    def test_c_equal_distance_earlier_in_queue(self):
        v = [1, 0, -1] * 64
        best = [bcell("A", 9, 0), bcell("B", 13, 0), bcell("C", 17, 0)]
        p = R.pick(best, {"A": items(v), "B": items(v), "C": items(v)}, 15)
        self.assertEqual(p["choice"], "B")
        self.assertEqual((p["rows"][1]["distance"], p["rows"][2]["distance"]), (2, 2))

    def test_d_identical_is_close(self):
        v = [1, 0, -1, 1] * 48
        p = R.pick([bcell("A", 9, 48), bcell("B", 10, 48)], {"A": items(v), "B": items(v)}, 15)
        self.assertEqual((p["rows"][1]["ci_lo"], p["rows"][1]["ci_hi"]), (0, 0))
        self.assertTrue(p["rows"][1]["eligible"])
        self.assertEqual(p["choice"], "B")

    def test_none_and_single(self):
        self.assertIsNone(R.pick([], {}, 15)["choice"])
        self.assertEqual(R.pick([bcell("A", 9, 1)], {"A": items([1])}, 15)["choice"], "A")

    def test_item_order_independent(self):
        rng = random.Random(3)
        a = items([rng.choice((-1, 0, 1)) for _ in range(192)])
        b = items([rng.choice((-1, 0, 1)) for _ in range(192)])
        best = [bcell("A", 9, 0), bcell("B", 12, 0)]
        r1 = R.pick(best, {"A": a, "B": b}, 15)
        keys = list(b)
        rng.shuffle(keys)
        b2 = {k: b[k] for k in keys}
        keys = list(a)
        rng.shuffle(keys)
        a2 = {k: a[k] for k in keys}
        r2 = R.pick(best, {"A": a2, "B": b2}, 15)
        self.assertEqual(r1, r2)

    def test_item_sets_must_match(self):
        with self.assertRaises(ValueError):
            R.paired_diff({"a": 1}, {"b": 1})


class TestIntegrationOrderPy(unittest.TestCase):
    """The main session's earlier ordering script (runlist_1203/order.py) must give the same top-20 as
    order_cells on the same judged E tune nets. order.py ranks by the HIGH bound of the net; for THIS
    CHECK ONLY the value given to order_cells is also the high bound (the rule itself uses the low bound,
    rule 7.3)."""

    MODELS = {"llama3.1-8b": 32, "qwen3.5-9b": 32, "qwen3.8-27b": 64}

    def setUp(self):
        if not SCRATCH:
            self.skipTest("SEL1203_SCRATCH not set; the integration check against the earlier ordering is skipped")
        self.script = os.path.join(SCRATCH, "runlist_1203", "order.py")
        self.outcomes = os.path.join(SCRATCH, "trivia_rule_1203", "efull_outcomes_1203.json")
        self.table = os.path.join(SCRATCH, "efull_tbl", "table.json")
        for p in (self.script, self.outcomes, self.table):
            if not os.path.exists(p):
                self.skipTest("scratchpad input missing (%s); set SEL1203_SCRATCH" % p)

    def reference_top20(self):
        out = subprocess.run([sys.executable, "-I", "-B", self.script, SCRATCH], capture_output=True, text=True,
                             check=True).stdout
        ref, model = {}, None
        for line in out.splitlines():
            m = re.match(r"===== (\S+) ", line)
            if m:
                model = m.group(1)
                ref[model] = []
                continue
            m = re.match(r"\s*(\d+) L(\d+) x(\S+)\s+net", line)
            if m and len(ref[model]) < 20:
                ref[model].append((int(m.group(2)), float(m.group(3))))
        return ref

    def our_top20(self, model, n_layers):
        """Same inputs as order.py (its merge of the two files reproduced), ordered by order_cells."""
        with open(self.outcomes) as f:
            out = json.load(f)
        with open(self.table) as f:
            tbl = json.load(f)
        high = {}
        for k, v in out[model].items():
            m = re.match(r"L(\d+)_(.+)$", k)
            pair = (int(m.group(1)), float(m.group(2).replace("-", ".")))
            if "target" in v:
                high[pair] = v["target"]["net_high"]
        if model == "llama3.1-8b":
            for r in tbl["all"]:
                high.setdefault((r["layer"], float(r["strength"])), r["net_high"])
        layers = set(R.candidate_layers(n_layers))
        cells = [{"cell": R.cell_id("E", l, s), "layer": l, "strength": s, "value": v}
                 for (l, s), v in high.items() if l in layers and s in R.GRID["E"]]
        q = R.order_cells(cells, R.middle_layer(n_layers))
        return [(c["layer"], c["strength"]) for c in q[:20]]

    def test_top20_matches(self):
        ref = self.reference_top20()
        for model, n in self.MODELS.items():
            self.assertEqual(len(ref[model]), 20, model)
            self.assertEqual(self.our_top20(model, n), ref[model], model)


if __name__ == "__main__":
    unittest.main()
