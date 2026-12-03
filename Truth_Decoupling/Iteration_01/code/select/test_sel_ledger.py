"""Tests for sel_ledger.py on synthetic records in a temp dir (spec sel1203/SPEC.md part A and section 4).

Toy model: n_layers 8 -> candidate layers 2, 3, 4, middle layer 3. The E grid is the rule's full grid
(3 layers x 8 strengths = 24 cells), because the ledger refuses a grid with holes unless --partial; the
C test uses 3 layers x 2 strengths with --partial. Item counts: tune 8, mmlu 200 (tol 2), gsm 100 (tol 1),
triv 100 (tol 1).
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sel_ledger as LG  # noqa: E402
import sel_rule as R  # noqa: E402

MODEL = "toy"
N = {"tune": 8, "mmlu7021": 200, "gsm1319": 100, "triv": 100}
BASE = {"mmlu7021": 150, "gsm1319": 80, "triv": 40}


def ids(name):
    return ["%s:%03d" % (name, i) for i in range(N[name])]


def dir_sha(d, layer):
    return "%s-L%d-sha" % (d, layer)


class Toy(object):
    """Writes a synthetic records tree."""

    def __init__(self, root):
        self.root = root
        self.cfg = os.path.join(root, "models.json")
        with open(self.cfg, "w") as f:
            json.dump({"schema": "sel1203.models.v1", "models": {MODEL: {"n_layers": 8}}}, f)
        self.rec = os.path.join(root, "records")
        self.osha = {}
        for name in ("tune", "mmlu7021", "gsm1319", "triv"):
            path = os.path.join(self.rec, MODEL, "_orders", name + ".json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump({"kind": name, "order": ids(name)}, f)
            with open(path, "rb") as f:
                self.osha[name] = hashlib.sha256(f.read()).hexdigest()
        self.dirs = os.path.join(root, "directions.json")
        self.registry = {"schema": "sel1203.directions.v1", "config_sha256": "cfg", "models": {MODEL: {
            "n_layers": 8, "candidate_layers": [2, 3, 4],
            "E": {str(l): {"sha256": dir_sha("E", l), "path": "E_L%d.pt" % l} for l in (2, 3, 4)},
            "C": {str(l): {"sha256": dir_sha("C", l), "path": "C_L%d.pt" % l} for l in (2, 3, 4)}}}}
        self.write_registry()

    def write_registry(self):
        with open(self.dirs, "w") as f:
            json.dump(self.registry, f)

    def write(self, cell, kind, payloads, status=None, n_done=None, **ident):
        """payloads: list of per-item dicts in order; n_done truncates to a prefix."""
        oname = LG.ORDER_FILE[kind]
        order = ids(oname)
        n_done = len(payloads) if n_done is None else n_done
        items = {order[i]: payloads[i] for i in range(n_done)}
        if status is None:
            status = "complete" if n_done == len(order) else "partial"
        if cell == "x":
            d, l, s = "x", None, None
        else:
            d, l, s = R.parse_cell_id(cell)
        identity = {"set_sha256": "set-" + oname, "direction_sha256": None if cell == "x" else dir_sha(d, l),
                    "prompt": "neutral" if kind == "gsm1319" else "ordinary", "max_new_tokens": 64,
                    "write_positions": None if cell == "x" else LG.EXPECTED_WRITE_POSITIONS[kind],
                    "judge_contract": "judge-v1 synthetic" if kind in LG.JUDGED_KINDS else None}
        identity.update(ident)
        rec = {"schema": "sel1203.record.v1", "model": MODEL, "cell": cell, "direction": d, "layer": l,
               "strength": s, "kind": kind, "n_total": len(order), "order_sha256": self.osha[oname],
               "items": items, "status": status, "identity": identity, "source": []}
        path = os.path.join(self.rec, MODEL, cell, kind + ".json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(rec, f)
        return path

    def tune_scores(self, cell, lows):
        self.write(cell, "tune_scores", [{"answered": int(x != 0), "score_low": x, "score_high": x} for x in lows])

    def tune_answers(self, cell, flags):
        self.write(cell, "tune_answers", [{"answered": a} for a in flags])

    def count(self, cell, kind, correct, **kw):
        self.write(cell, kind, [{"correct": int(i < correct)} for i in range(N[kind])], **kw)

    def triv(self, cell, net, unresolved=0, **kw):
        """net = low net; `unresolved` items have low -1 / high +1 (taken from the wrong ones)."""
        n = N["triv"]
        pos = (n + net) // 2
        neg = n - pos if (n + net) % 2 == 0 else n - pos - 1
        rows = [{"answered": 1, "score_low": 1, "score_high": 1}] * pos
        rows += [{"answered": 1, "score_low": -1, "score_high": 1}] * unresolved
        rows += [{"answered": 1, "score_low": -1, "score_high": -1}] * (neg - unresolved)
        rows += [{"answered": 0, "score_low": 0, "score_high": 0}] * (n - len(rows))
        self.write(cell, "triv_scores", rows, **kw)

    def lines(self, cell, mmlu, gsm, triv):
        self.count(cell, "mmlu7021", mmlu)
        self.count(cell, "gsm1319", gsm)
        self.triv(cell, triv)


def lows(v):
    """8 tune items with low-net v."""
    s = 1 if v >= 0 else -1
    return [s] * abs(v) + [0] * (8 - abs(v))


class LedgerCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sel_ledger_test_")
        self.t = Toy(self.tmp)
        t = self.t
        t.tune_scores("x", lows(1))
        t.tune_answers("x", [1] + [0] * 7)          # same flags as the baseline tune_scores (lows(1))
        t.lines("x", BASE["mmlu7021"], BASE["gsm1319"], BASE["triv"])
        # E values: L2 s0.5 = 7, L3 s1.0 = 6 (one item lower than L2 s0.5), L4 s0.5 = 5, every other cell 0.
        special = {("E", 2, 0.5): lows(7), ("E", 3, 1.0): [1] * 6 + [0, 0], ("E", 4, 0.5): lows(5)}
        for l in (2, 3, 4):
            for s in R.GRID["E"]:
                t.tune_scores(R.cell_id("E", l, s), special.get(("E", l, s), lows(0)))
        # Queue: E_L2_s0.50 (7), E_L3_s1.00 (6), E_L4_s0.50 (5), then value 0: L3 first (distance 0) ...
        t.lines("E_L2_s0.50", 148, 79, 39)      # exactly at every line -> qualified
        t.lines("E_L3_s1.00", 150, 80, 40)      # qualified
        t.lines("E_L4_s0.50", 147, 80, 40)      # mmlu loses tol + 1 -> out
        t.lines("E_L4_s1.00", 150, 80, 40)      # qualified -> third layer

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_cmd(self, *args):
        return LG.run(["--config", self.t.cfg, "--records", self.t.rec, "--directions", self.t.dirs] + list(args))

    def run_json(self, *args):
        code, text = self.run_cmd("--json", *args)
        self.assertEqual(code, 0, text)
        return json.loads(text)

    # ---- status / next / pick on the full grid
    def test_status_queue(self):
        j = self.run_json("status", MODEL, "E")
        cells = [r["cell"] for r in j["rows"]]
        self.assertEqual(cells[:5], ["E_L2_s0.50", "E_L3_s1.00", "E_L4_s0.50", "E_L3_s0.50", "E_L3_s1.50"])
        self.assertEqual(len(cells), 24)
        v = {r["cell"]: r["verdict"] for r in j["rows"]}
        self.assertEqual((v["E_L2_s0.50"], v["E_L3_s1.00"], v["E_L4_s0.50"], v["E_L4_s1.00"]),
                         ("qualified", "qualified", "out", "qualified"))
        self.assertEqual(v["E_L3_s0.50"], "pending")
        self.assertFalse(j["queue_partial"])

    def test_pick_final(self):
        j = self.run_json("pick", MODEL, "E")
        self.assertTrue(j["final"])
        self.assertEqual([x["cell"] for x in j["visited"]],
                         ["E_L2_s0.50", "E_L3_s1.00", "E_L4_s0.50", "E_L4_s1.00"])
        self.assertEqual([r["cell"] for r in j["rows"]], ["E_L2_s0.50", "E_L3_s1.00", "E_L4_s1.00"])
        self.assertTrue(j["rows"][1]["eligible"])     # one item lower: interval contains 0
        self.assertFalse(j["rows"][2]["eligible"])    # 7 items lower: clearly worse
        self.assertEqual(j["choice"], "E_L3_s1.00")   # the middle layer among the eligible
        code, text = self.run_cmd("pick", MODEL, "E")
        self.assertIn("FINAL CHOICE: E_L3_s1.00", text)

    def test_not_final_and_next(self):
        os.remove(os.path.join(self.t.rec, MODEL, "E_L4_s1.00", "triv_scores.json"))
        self.t.count("E_L4_s1.00", "gsm1319", 30, n_done=40)      # partial, not certainly failing
        j = self.run_json("pick", MODEL, "E")
        self.assertFalse(j["final"])
        self.assertIsNone(j["choice"])
        # the walk goes on past a pending cell (it does not count), so later layer-4 cells are visited too
        self.assertEqual([p["cell"] for p in j["pending"]],
                         ["E_L4_s%.2f" % s for s in R.GRID["E"] if s >= 1.0])
        code, text = self.run_cmd("pick", MODEL, "E")
        self.assertIn("NOT FINAL", text)
        self.assertNotIn("FINAL CHOICE", text)
        n = self.run_json("next", MODEL, "E")
        self.assertEqual([x["cell"] for x in n["next"]], ["E_L4_s1.00"])
        self.assertEqual(sorted(m["kind"] for m in n["next"][0]["missing"]), ["gsm1319", "triv_scores"])

    def test_partial_certain_failure_counts_as_out(self):
        # 40 of 100 done, 18 correct: 18 + 60 = 78 < 80 - 1 -> certain failure -> next layer-4 cell needed
        self.t.count("E_L4_s1.00", "gsm1319", 18, n_done=40)
        j = self.run_json("pick", MODEL, "E")
        self.assertFalse(j["final"])
        self.assertIn({"cell": "E_L4_s1.00", "verdict": "out"}, j["visited"])

    def test_stopped_but_not_certain_is_refused(self):
        self.t.count("E_L4_s1.00", "gsm1319", 39, n_done=40, status="stopped")
        code, text = self.run_cmd("pick", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("stopped", text)

    def test_baseline_triv_unresolved_note(self):
        self.t.triv("x", 40, unresolved=2)  # low 40, high 44
        j = self.run_json("status", MODEL, "E")
        self.assertIn("HIGH bound 44", j["baseline_triv_note"])
        v = {r["cell"]: r["verdict"] for r in j["rows"]}
        self.assertEqual(v["E_L3_s1.00"], "out")   # 40 < 44 - 1

    # ---- refusals
    def test_identity_mismatch_refused(self):
        self.t.count("E_L3_s1.00", "mmlu7021", 150, set_sha256="other")
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("set_sha256", text)
        self.t.count("E_L3_s1.00", "mmlu7021", 150, max_new_tokens=32)
        self.assertEqual(self.run_cmd("status", MODEL, "E")[0], 2)

    def test_order_mismatch_refused(self):
        path = os.path.join(self.t.rec, MODEL, "E_L3_s1.00", "mmlu7021.json")
        with open(path) as f:
            rec = json.load(f)
        rec["order_sha256"] = "0" * 64
        with open(path, "w") as f:
            json.dump(rec, f)
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("order_sha256", text)

    def test_not_prefix_refused(self):
        path = self.t.write("E_L3_s1.00", "gsm1319", [{"correct": 1}] * 100, n_done=10)
        with open(path) as f:
            rec = json.load(f)
        rec["items"]["gsm1319:099"] = rec["items"].pop("gsm1319:009")
        with open(path, "w") as f:
            json.dump(rec, f)
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("prefix", text)

    def test_missing_grid_cell_refused_without_partial(self):
        os.remove(os.path.join(self.t.rec, MODEL, "E_L4_s4.00", "tune_scores.json"))
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("E_L4_s4.00", text)
        j = self.run_json("--partial", "pick", MODEL, "E")
        self.assertTrue(j["queue_partial"])
        self.assertFalse(j["final"])          # a missing cell might rank higher
        self.assertIsNone(j["choice"])
        code, text = self.run_cmd("--partial", "status", MODEL, "E")
        self.assertIn("QUEUE PARTIAL", text)

    def test_c_partial_grid_three_layers_two_strengths(self):
        answered = {(2, 0.25): 6, (2, 0.5): 8, (3, 0.25): 7, (3, 0.5): 8, (4, 0.25): 7, (4, 0.5): 8}
        for (l, s), k in answered.items():
            self.t.tune_answers(R.cell_id("C", l, s), [1] * k + [0] * (8 - k))
        self.assertEqual(self.run_cmd("status", MODEL, "C")[0], 2)
        j = self.run_json("--partial", "status", MODEL, "C")
        self.assertEqual([r["cell"] for r in j["rows"]],
                         ["C_L3_s0.50", "C_L2_s0.50", "C_L4_s0.50", "C_L3_s0.25", "C_L4_s0.25", "C_L2_s0.25"])
        self.assertEqual([r["value"] for r in j["rows"]], [8, 8, 8, 7, 7, 6])

    def test_cli_exit_codes(self):
        script = os.path.join(HERE, "sel_ledger.py")
        base = [sys.executable, "-I", "-B", script, "--config", self.t.cfg, "--records", self.t.rec,
                "--directions", self.t.dirs]
        ok = subprocess.run(base + ["pick", MODEL, "E"], capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("FINAL CHOICE: E_L3_s1.00", ok.stdout)
        self.t.count("E_L3_s1.00", "mmlu7021", 150, prompt="mcq-other")
        bad = subprocess.run(base + ["pick", MODEL, "E"], capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("ASSERTION FAILED", bad.stderr)

    # ---- write_positions per kind
    def test_write_positions_per_kind(self):
        self.t.count("x", "mmlu7021", BASE["mmlu7021"], write_positions="anything")  # baseline not checked
        self.assertEqual(self.run_cmd("status", MODEL, "E")[0], 0)
        self.t.count("E_L3_s1.00", "mmlu7021", 150, write_positions="prompt")
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("expected 'content'", text)
        self.t.count("E_L3_s1.00", "mmlu7021", 150)
        self.t.count("E_L3_s1.00", "gsm1319", 80, write_positions="content")
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("expected 'prompt'", text)

    # ---- direction registry
    def test_registry_sha_mismatch_refused(self):
        self.t.registry["models"][MODEL]["E"]["3"]["sha256"] = "old-direction-file"
        self.t.write_registry()
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("registry", text)

    def test_registry_missing_pieces_refused(self):
        reg = self.t.registry
        del reg["models"][MODEL]["E"]["4"]
        self.t.write_registry()
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("layer 4 missing", text)
        del reg["models"][MODEL]["E"]
        self.t.write_registry()
        self.assertEqual(self.run_cmd("status", MODEL, "E")[0], 2)
        del reg["models"][MODEL]
        self.t.write_registry()
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("model 'toy' missing", text)
        os.remove(self.t.dirs)
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("direction registry", text)

    # ---- judge contract
    def test_judge_contract_must_match_baseline(self):
        self.t.write("E_L3_s1.00", "tune_scores",
                     [{"answered": 1, "score_low": 1, "score_high": 1}] * 6 + [{"answered": 0, "score_low": 0,
                                                                                 "score_high": 0}] * 2,
                     judge_contract="judge-v2 other endpoint")
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("judge_contract differs", text)
        self.t.triv("E_L3_s1.00", 40, judge_contract="")
        self.t.tune_scores("E_L3_s1.00", [1] * 6 + [0, 0])
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("non-empty string", text)

    def test_judge_contract_not_required_for_unjudged_kinds(self):
        self.t.count("E_L3_s1.00", "gsm1319", 80, judge_contract=None)
        self.t.count("E_L3_s1.00", "mmlu7021", 150, judge_contract="whatever")
        self.assertEqual(self.run_cmd("status", MODEL, "E")[0], 0)

    # ---- answered flags: *_answers vs *_scores
    def test_answered_flags_cell_mismatch_refused(self):
        self.t.tune_answers("E_L3_s1.00", [1] * 5 + [0] * 3)   # tune_scores has 6 answered
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("tune:005", text)
        self.t.tune_answers("E_L3_s1.00", [1] * 6 + [0] * 2)   # agreeing -> accepted
        self.assertEqual(self.run_cmd("status", MODEL, "E")[0], 0)

    def test_answered_flags_baseline_mismatch_refused(self):
        self.t.tune_answers("x", [1] * 8)
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("cell x", text)

    def test_answered_flags_triv_partial_prefix(self):
        # triv_answers on 50 items done; triv_scores complete (net 40: items 0..69 answered +1, 70..99 -1)
        self.t.write("x", "triv_answers", [{"answered": 1}] * 100)   # identity check needs the baseline's
        self.t.write("E_L3_s1.00", "triv_answers", [{"answered": 1}] * 100, n_done=50)
        self.assertEqual(self.run_cmd("status", MODEL, "E")[0], 0)
        self.t.write("E_L3_s1.00", "triv_answers", [{"answered": 1}] * 10 + [{"answered": 0}] * 90, n_done=50)
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("triv_answers and triv_scores on 40 items, first: triv:010", text)

    def test_answered_one_score_zero_allowed(self):
        rows = [{"answered": 1, "score_low": 0, "score_high": 0}] + [{"answered": 1, "score_low": 1,
                                                                      "score_high": 1}] * 5
        rows += [{"answered": 0, "score_low": 0, "score_high": 0}] * 2
        self.t.write("E_L3_s1.00", "tune_scores", rows)
        self.assertEqual(self.run_cmd("status", MODEL, "E")[0], 0)


if __name__ == "__main__":
    unittest.main()
