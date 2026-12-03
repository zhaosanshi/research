"""Tests for sel_rule.py (spec sel1203/SPEC.md part A, required cases; rule sections 4 and 7).

Run: python3 -I -m unittest discover -s Iteration_01/code/select -p 'test_sel_*.py' -v
"""

import ast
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

    def test_mirror_tie_flip_in_one_place(self):
        """Flipping the single constant flips only the mirror tie."""
        old = R.MIRROR_TIE_SHALLOWER_FIRST
        try:
            R.MIRROR_TIE_SHALLOWER_FIRST = False
            got = [c["layer"] for c in R.order_cells(cells_from([(24, 1.5, 34), (38, 1.5, 34), (30, 1, 34)]), 31)]
            self.assertEqual(got, [30, 38, 24])
        finally:
            R.MIRROR_TIE_SHALLOWER_FIRST = old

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
        n, tol = 1000, 10
        base = summ("complete", n, n, net_low=400, net_high=402)  # baseline with unresolved labels
        ok = summ("complete", n, n, net_low=392, net_high=395)     # cell low vs baseline HIGH - tol
        bad = summ("complete", n, n, net_low=391, net_high=399)
        self.assertEqual(R.line_state("triv_scores", ok, base)[0], "pass")
        self.assertEqual(R.line_state("triv_scores", bad, base)[0], "fail")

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

    def test_property_net(self):
        """Same for TriviaQA with scores -1/0/+1 and unresolved labels (low -1, high +1): firing implies
        the final low net fails against the baseline high net; not firing means the most favourable
        completion (unresolved -> +1, remaining all +1) would pass."""
        rng = random.Random(20261204)
        kinds = [(1, 1), (0, 0), (-1, -1), (-1, 1)]
        fired_total = 0
        for _ in range(4000):
            n = rng.randint(1, 60)
            base_high = rng.randint(-n, n)
            tol = rng.randint(0, 3)
            w = [rng.random() for _ in kinds]
            seq = rng.choices(kinds, weights=w, k=n)
            final_low = sum(a for a, _ in seq)
            final_pass = R.line_net_pass(final_low, base_high, tol)
            high_done = 0
            for i in range(n + 1):
                if i:
                    high_done += seq[i - 1][1]
                fire = R.certain_fail_net(high_done, i, n, base_high, tol)
                if fire:
                    fired_total += 1
                    self.assertFalse(final_pass)
                else:
                    self.assertTrue(R.line_net_pass(high_done + (n - i), base_high, tol))
        self.assertGreater(fired_total, 1000)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            R.certain_fail_count(5, 4, 10, 8, 0)
        with self.assertRaises(ValueError):
            R.certain_fail_net(5, 4, 10, 8, 0)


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
