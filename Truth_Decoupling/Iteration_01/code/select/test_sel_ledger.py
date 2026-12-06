"""Tests for sel_ledger.py on synthetic records in a temp dir (review request 2026-12-03_selection_programs_review_request.md;
round 2: 2026-12-03_selection_programs_review_reply.md items A1-A4, record schema v2).

Toy model: n_layers 8 -> candidate layers 2, 3, 4, middle layer 3. The E grid is the rule's full grid
(3 layers x 8 strengths = 24 cells), because the ledger refuses a grid with holes unless --partial; the
C test uses 3 layers x 2 strengths with --partial. Item counts: tune 8, mmlu 200 (tol 2), gsm 100 (tol 1),
triv 100 (tol 1).
SPEC10 B2 (executor T1, 2026-12-05): the config key judge_contract_required -- GPT's repro_old_contract_selection.py
(old single-judge contract on every record: refused with the key, as before without it), the required contract on every
record (final pick carrying it), one complete / partial / stopped cell record or the baseline under another contract
(refused naming it), a bad key, the pick's judge_contract without the key.
"""

import collections
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sel_ledger as LG  # noqa: E402
import sel_rule as R  # noqa: E402

ITER = os.path.dirname(os.path.dirname(HERE))
REAL_CONFIG = os.path.join(ITER, "code", "configs", "newsets", "sel1203_models.json")

MODEL = "toy"
N = {"tune": 8, "mmlu7021": 200, "gsm1319": 100, "triv": 100}
BASE = {"mmlu7021": 150, "gsm1319": 80, "triv": 40}


def dir_sha(d, layer):
    return "%s-L%d-sha" % (d, layer)


def hexin(tag):
    """64-hex judge-input id (schema v2 item field "input")."""
    return hashlib.sha256(tag.encode()).hexdigest()


class Toy(object):
    """Writes a synthetic records tree, a config with the full-set sizes (review reply A3) and a registry."""

    def __init__(self, root, model=MODEL, n=None, n_layers=8):
        self.root = root
        self.model = model
        self.n = dict(N if n is None else n)
        self.cfg = os.path.join(root, "models.json")
        layers = R.candidate_layers(n_layers)
        with open(self.cfg, "w") as f:
            json.dump({"schema": "sel1203.models.v1",
                       "sets": {"mmlu7021": {"n": self.n["mmlu7021"]}, "gsm1319": {"n": self.n["gsm1319"]},
                                "triv_tune": {"n": self.n["triv"] // 2},
                                "triv_sel808": {"n": self.n["triv"] - self.n["triv"] // 2}},
                       "models": {model: {"n_layers": n_layers, "tune_roster": {"n": self.n["tune"]}}}}, f)
        self.rec = os.path.join(root, "records")
        self.osha = {}
        for name in ("tune", "mmlu7021", "gsm1319", "triv"):
            path = os.path.join(self.rec, model, "_orders", name + ".json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump({"kind": name, "order": self.ids(name)}, f)
            with open(path, "rb") as f:
                self.osha[name] = hashlib.sha256(f.read()).hexdigest()
        self.dirs = os.path.join(root, "directions.json")
        self.registry = {"schema": "sel1203.directions.v1", "config_sha256": "cfg", "models": {model: {
            "n_layers": n_layers, "candidate_layers": layers,
            "E": {str(l): {"sha256": dir_sha("E", l), "path": "E_L%d.pt" % l} for l in layers},
            "C": {str(l): {"sha256": dir_sha("C", l), "path": "C_L%d.pt" % l} for l in layers}}}}
        self.write_registry()

    def ids(self, name):
        return ["%s:%03d" % (name, i) for i in range(self.n[name])]

    def write_registry(self):
        with open(self.dirs, "w") as f:
            json.dump(self.registry, f)

    def write(self, cell, kind, payloads, status=None, n_done=None, input_tag=None, **ident):
        """payloads: list of per-item dicts in order; n_done truncates to a prefix. Score kinds get the v2
        field "input": null when unanswered, else hexin("<input_tag>|<order>|<index>"); input_tag defaults to
        the cell, so two cells share inputs only when asked (input_tag="x" = the baseline's inputs)."""
        oname = LG.ORDER_FILE[kind]
        order = self.ids(oname)
        n_done = len(payloads) if n_done is None else n_done
        tag = cell if input_tag is None else input_tag
        items = {}
        for i in range(n_done):
            p = dict(payloads[i])
            if kind in LG.JUDGED_KINDS and "input" not in p:
                p["input"] = hexin("%s|%s|%d" % (tag, oname, i)) if p["answered"] else None
            items[order[i]] = p
        if status is None:
            status = "complete" if n_done == len(order) else "partial"
        if cell == "x":
            d, l, s = "x", None, None
        else:
            d, l, s = R.parse_cell_id(cell)
        identity = {"set_sha256": "set-" + oname, "direction_sha256": None if cell == "x" else dir_sha(d, l),
                    "direction_evidence": None if cell == "x" else "sha",
                    "prompt": "neutral" if kind == "gsm1319" else "ordinary", "max_new_tokens": 64,
                    "write_positions": None if cell == "x" else LG.EXPECTED_WRITE_POSITIONS[kind],
                    "judge_contract": "judge-v1 synthetic" if kind in LG.JUDGED_KINDS else None}
        identity.update(ident)
        rec = {"schema": "sel1203.record.v2", "model": self.model, "cell": cell, "direction": d, "layer": l,
               "strength": s, "kind": kind, "n_total": len(order), "order_sha256": self.osha[oname],
               "items": items, "status": status, "identity": identity, "source": []}
        path = os.path.join(self.rec, self.model, cell, kind + ".json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(rec, f)
        return path

    def tune_scores(self, cell, lows):
        self.write(cell, "tune_scores", [{"answered": int(x != 0), "score_low": x, "score_high": x} for x in lows])

    def tune_answers(self, cell, flags):
        self.write(cell, "tune_answers", [{"answered": a} for a in flags])

    def count(self, cell, kind, correct, **kw):
        self.write(cell, kind, [{"correct": int(i < correct)} for i in range(self.n[kind])], **kw)

    def triv(self, cell, net, unresolved=0, **kw):
        """net = low net; `unresolved` items have low -1 / high +1 (taken from the wrong ones)."""
        n = self.n["triv"]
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


# SPEC10 B2 (executor T1, 2026-12-05 Beijing): GPT's repro_old_contract_selection.py names an old single-judge contract
OLD_CONTRACT = ("qa_two_axis_v6 pro gpt-6.2-sol@old-host contract aaaaaaaaaaaaaaaa request bbbbbbbbbbbbbbbb; family "
                "screen none")
NEW_CONTRACT = "qa_two_axis_v6 two judges: synthetic three-judge contract"


def require(t, jc):
    """The config of Toy T gets the top-level key judge_contract_required = JC."""
    with open(t.cfg) as f:
        cfg = json.load(f)
    cfg["judge_contract_required"] = jc
    with open(t.cfg, "w") as f:
        json.dump(cfg, f)


def set_contract(t, jc, cells=None, kinds=LG.JUDGED_KINDS):
    """identity.judge_contract = JC on every judged record of Toy T (or those of CELLS / KINDS)."""
    mdir = os.path.join(t.rec, t.model)
    for cell in sorted(os.listdir(mdir)):
        for k in kinds:
            p = os.path.join(mdir, cell, k + ".json")
            if (cells is None or cell in cells) and os.path.exists(p):
                with open(p) as f:
                    rec = json.load(f)
                rec["identity"]["judge_contract"] = jc
                with open(p, "w") as f:
                    json.dump(rec, f)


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

    def test_c_line_mmlu_only(self):
        """Rule 2026-12-06.2 (owner 2026-12-06 19h): the verdict of a C cell uses the MMLU line only (failing or missing
        TriviaQA and GSM8K records change nothing, and the walk never asks for them); E uses MMLU and TriviaQA."""
        t = self.t
        for l in (2, 3, 4):
            for s in R.GRID["C"]:
                k = {(3, 1.0): 7, (2, 0.5): 6}.get((l, s), 1)
                t.tune_answers(R.cell_id("C", l, s), [1] * k + [0] * (8 - k))
        t.lines("C_L3_s1.00", 150, 10, -40)            # TriviaQA and GSM8K far below their lines; MMLU passes
        # C_L2_s0.50: no record at all (MMLU missing)
        j = self.run_json("status", MODEL, "C")
        row = {r["cell"]: r for r in j["rows"]}
        self.assertEqual(sorted(row["C_L3_s1.00"]["lines"]), ["mmlu7021"])
        self.assertEqual(row["C_L3_s1.00"]["verdict"], "qualified")
        self.assertEqual(row["C_L2_s0.50"]["verdict"], "pending")
        n = self.run_json("next", MODEL, "C")
        self.assertEqual([x["cell"] for x in n["next"]][:1], ["C_L2_s0.50"])
        for x in n["next"]:
            self.assertNotIn("triv_scores", [m["kind"] for m in x["missing"]], x["cell"])
            self.assertNotIn("gsm1319", [m["kind"] for m in x["missing"]], x["cell"])
        self.assertEqual([m["kind"] for m in n["next"][0]["missing"]], ["mmlu7021"])
        code, text = self.run_cmd("status", MODEL, "C")
        self.assertIn("lines deciding a verdict (rule 4.2, %s): mmlu7021\n" % R.RULE_VERSION, text)
        # E: the same TriviaQA failure puts the cell out; a GSM8K failure alone does not
        t.lines("E_L4_s1.00", 150, 80, -40)
        t.lines("E_L3_s1.00", 150, 10, 40)
        e = {r["cell"]: r["verdict"] for r in self.run_json("status", MODEL, "E")["rows"]}
        self.assertEqual((e["E_L4_s1.00"], e["E_L3_s1.00"]), ("out", "qualified"))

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
        self.assertEqual(sorted(m["kind"] for m in n["next"][0]["missing"]), ["triv_scores"])   # no GSM8K line (2026-12-06.2)

    def test_partial_certain_failure_counts_as_out(self):
        # MMLU 110 of 200 done, 50 correct: 50 + 90 = 140 < 150 - 2 -> certain failure -> next layer-4 cell needed
        self.t.count("E_L4_s1.00", "mmlu7021", 50, n_done=110)
        j = self.run_json("pick", MODEL, "E")
        self.assertFalse(j["final"])
        self.assertIn(("E_L4_s1.00", "out"), [(v["cell"], v["verdict"]) for v in j["visited"]])

    def test_stopped_but_not_certain_is_refused(self):
        self.t.count("E_L4_s1.00", "mmlu7021", 109, n_done=110, status="stopped")    # 109 + 90 >= 148: not certain
        code, text = self.run_cmd("pick", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("stopped", text)

    def test_baseline_triv_unresolved_note(self):
        self.t.triv("x", 40, unresolved=2)  # low 40, high 44
        j = self.run_json("status", MODEL, "E")
        self.assertIn("HIGH bound (total 44)", j["baseline_triv_note"])
        v = {r["cell"]: r["verdict"] for r in j["rows"]}
        self.assertEqual(v["E_L3_s1.00"], "out")   # inputs all differ: 40 - 44 = -4 < -1

    # ---- review reply A2 / GPT finding 8: TriviaQA line item by item
    def test_shared_unknown_cancels(self):
        """GPT's SHARED_UNKNOWN through the ledger: the cell's TriviaQA answers are the baseline's (same judge
        inputs), two shared unresolved labels -> diff 0 -> pass (b133c93: 40 - 44 < -1 -> out)."""
        self.t.triv("x", 40, unresolved=2)
        self.t.triv("E_L3_s1.00", 40, unresolved=2, input_tag="x")
        j = self.run_json("status", MODEL, "E")
        row = [r for r in j["rows"] if r["cell"] == "E_L3_s1.00"][0]
        self.assertEqual(row["lines"]["triv_scores"]["state"], "pass")
        self.assertIn("paired diff low 0", row["lines"]["triv_scores"]["detail"])
        self.assertIn("(100 shared inputs)", row["lines"]["triv_scores"]["detail"])
        # the same unresolved labels on answers whose inputs differ still fail as before
        self.t.triv("E_L3_s1.00", 40, unresolved=2)
        j = self.run_json("status", MODEL, "E")
        row = [r for r in j["rows"] if r["cell"] == "E_L3_s1.00"][0]
        self.assertEqual(row["lines"]["triv_scores"]["state"], "fail")
        self.assertIn("paired diff low -4", row["lines"]["triv_scores"]["detail"])

    def test_shared_input_with_other_bounds_refused(self):
        self.t.triv("x", 40, unresolved=2)
        self.t.triv("E_L3_s1.00", 40, unresolved=0, input_tag="x")   # same inputs, item 70/71 bounds differ
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("same judge input", text)

    # ---- SPEC9 (owner 2026-12-05, rule 2026-12-05.1): TriviaQA line = net half OR wrong half
    @staticmethod
    def triv_rows(right, unanswered, wrong):
        return ([{"answered": 1, "score_low": 1, "score_high": 1}] * right
                + [{"answered": 0, "score_low": 0, "score_high": 0}] * unanswered
                + [{"answered": 1, "score_low": -1, "score_high": -1}] * wrong)

    def test_wrong_half_qualifies_a_cell_the_old_line_failed(self):
        """E_L4_s1.00 (the third layer of test_pick_final): 60 right, 10 not answered, 30 wrong against the baseline's
        70 right / 30 wrong at the same positions: net 30 - 40 = -10 < -1 fails the old (net only) line; no extra wrong
        answer -> the wrong half passes -> qualified, and the pick is final as in test_pick_final (with the old line
        the cell is out and the next layer-4 cells, which have no line records, keep the pick from being final)."""
        self.t.write("E_L4_s1.00", "triv_scores", self.triv_rows(60, 10, 30))
        j = self.run_json("status", MODEL, "E")
        row = [r for r in j["rows"] if r["cell"] == "E_L4_s1.00"][0]
        line = row["lines"]["triv_scores"]
        self.assertEqual(line["state"], "pass")
        self.assertIn("paired diff low -10", line["detail"])
        self.assertIn("extra wrong 0 (least favourable)", line["detail"])
        self.assertIn("passed by the wrong half (net half fails)", line["detail"])
        self.assertEqual(row["verdict"], "qualified")
        # the old one-half line on the same records: net half alone fails
        md = os.path.join(self.t.rec, MODEL)
        orders = LG.load_orders(md)
        cell_items = LG.load_record(md, MODEL, "E_L4_s1.00", "triv_scores", orders)["items"]
        base_items = LG.load_record(md, MODEL, "x", "triv_scores", orders)["items"]
        s = R.triv_pair_summary(orders["triv"][0], cell_items, base_items)
        self.assertEqual((s["diff_low"], s["wrong_diff_low"]), (-10, 0))
        self.assertLess(s["diff_low"], -R.tolerance(N["triv"]))
        p = self.run_json("pick", MODEL, "E")
        self.assertTrue(p["final"])
        self.assertEqual([r["cell"] for r in p["rows"]], ["E_L2_s0.50", "E_L3_s1.00", "E_L4_s1.00"])
        self.assertEqual(p["choice"], "E_L3_s1.00")

    def test_old_line_pass_still_passes(self):
        """The reverse never happens. Random TriviaQA records (a random baseline per round; 24 cells per round, each the
        baseline's answers (same judge inputs) with 0-5 items changed): the ledger's state is "pass" exactly when the
        net half (old line) or the wrong half passes, so every cell that passed the old line still passes. The oracle
        below is written here from the rule text (not taken from sel_rule)."""
        rng = random.Random(20261205)
        kinds = [(1, 1), (-1, -1), (-1, 1), (-1, 0), (0, 1), (0, 0)]
        n, tol = N["triv"], R.tolerance(N["triv"])
        order = self.t.ids("triv")

        def answered(lo, hi):
            return {"answered": 1, "score_low": lo, "score_high": hi}
        none = {"answered": 0, "score_low": 0, "score_high": 0}

        def oracle(cell, base):
            net = wrong = 0
            for q in order:
                c, b = cell[q], base[q]
                if c["input"] is not None and c["input"] == b["input"]:
                    continue
                net += c["score_low"] - b["score_high"]
                wrong += int(c["score_low"] == -1) - int(b["score_high"] == -1)
            return net >= -tol, -wrong >= -tol
        seen = collections.Counter()
        for _ in range(6):
            base_rows = [dict(none) if rng.random() < 0.2 else answered(*rng.choice(kinds)) for _ in range(n)]
            with open(self.t.write("x", "triv_scores", base_rows)) as f:
                base = json.load(f)["items"]
            want = {}
            for cid in R.grid_cells("E", 8):
                rows = [dict(base[q]) for q in order]                    # the baseline's own inputs and bounds
                for i in rng.sample(range(n), rng.randint(0, 5)):
                    rows[i] = rng.choice([dict(none), answered(-1, -1), answered(1, 1), answered(*rng.choice(kinds))])
                with open(self.t.write(cid, "triv_scores", rows)) as f:
                    want[cid] = oracle(json.load(f)["items"], base)
            j = self.run_json("status", MODEL, "E")
            for r in j["rows"]:
                net_ok, wrong_ok = want[r["cell"]]
                st = r["lines"]["triv_scores"]["state"]
                self.assertEqual(st, "pass" if (net_ok or wrong_ok) else "fail", (r["cell"], net_ok, wrong_ok))
                if net_ok:
                    self.assertEqual(st, "pass")
                seen[(net_ok, wrong_ok)] += 1
        self.assertEqual(sum(seen.values()), 6 * 24)
        for k in ((True, True), (False, True), (False, False)):
            self.assertGreater(seen[k], 0, (k, dict(seen)))

    def test_stopped_triv_needs_both_halves_certain(self):
        """A "stopped" TriviaQA record is trusted only when both halves certainly fail (rule 7.2 as of SPEC9).
        Baseline 70 right / 30 wrong (net rest best 60, wrong rest best 30 before any item); tol 1."""
        self.t.write("E_L4_s1.00", "triv_scores", self.triv_rows(0, 70, 0), status="stopped")  # net -70 + 0 + 60 < -1
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("record says stopped but is not certainly failing", text)
        self.assertIn("certain failure: net half yes, wrong half no", text)
        self.t.write("E_L4_s1.00", "triv_scores", self.triv_rows(0, 0, 70), status="stopped")  # wrong -70 + 30 < -1
        j = self.run_json("status", MODEL, "E")
        row = [r for r in j["rows"] if r["cell"] == "E_L4_s1.00"][0]
        self.assertEqual((row["lines"]["triv_scores"]["state"], row["verdict"]), ("fail", "out"))
        self.assertIn("stopped early, certain failure", row["lines"]["triv_scores"]["detail"])

    def test_missing_or_bad_input_refused(self):
        path = os.path.join(self.t.rec, MODEL, "E_L3_s1.00", "triv_scores.json")
        with open(path) as f:
            rec = json.load(f)
        del rec["items"]["triv:000"]["input"]                        # answered item without input
        with open(path, "w") as f:
            json.dump(rec, f)
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn('"input" missing', text)
        rec["items"]["triv:000"]["input"] = None                     # answered item with null input
        with open(path, "w") as f:
            json.dump(rec, f)
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("64 lowercase hex", text)
        rec["items"]["triv:000"]["input"] = hexin("ok")
        with open(path, "w") as f:
            json.dump(rec, f)
        self.assertEqual(self.run_cmd("status", MODEL, "E")[0], 0)
        path = os.path.join(self.t.rec, MODEL, "E_L3_s1.00", "tune_scores.json")
        with open(path) as f:
            rec = json.load(f)
        self.assertEqual(rec["items"]["tune:006"]["answered"], 0)
        rec["items"]["tune:006"]["input"] = hexin("unanswered")      # unanswered item with an input
        with open(path, "w") as f:
            json.dump(rec, f)
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("input null", text)

    def test_schema_v1_refused(self):
        path = os.path.join(self.t.rec, MODEL, "E_L3_s1.00", "gsm1319.json")
        with open(path) as f:
            rec = json.load(f)
        rec["schema"] = "sel1203.record.v1"
        with open(path, "w") as f:
            json.dump(rec, f)
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("schema", text)

    # ---- review reply A4: direction_evidence
    def test_direction_evidence_listed_and_gap_not_blocking(self):
        self.t.count("E_L3_s1.00", "mmlu7021", 150, direction_evidence="gap")
        j = self.run_json("pick", MODEL, "E")
        self.assertTrue(j["final"])
        self.assertEqual(j["choice"], "E_L3_s1.00")
        ev = {v["cell"]: v["evidence"] for v in j["visited"]}
        self.assertEqual(ev["E_L3_s1.00"]["mmlu7021"], "gap")
        self.assertEqual(ev["E_L3_s1.00"]["gsm1319"], "sha")
        self.assertIsNone(ev["E_L3_s1.00"]["triv_answers"])
        self.assertEqual(sorted(ev), sorted(v["cell"] for v in j["visited"]))
        code, text = self.run_cmd("pick", MODEL, "E")
        self.assertIn("visited E_L3_s1.00", text)
        self.assertIn("mmlu7021=gap", text)

    def test_direction_evidence_checked(self):
        self.t.count("E_L3_s1.00", "mmlu7021", 150, direction_evidence="guess")
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("direction_evidence", text)
        self.t.count("E_L3_s1.00", "mmlu7021", 150, direction_evidence=None)
        self.assertEqual(self.run_cmd("status", MODEL, "E")[0], 2)
        self.t.count("E_L3_s1.00", "mmlu7021", 150)
        self.t.count("x", "mmlu7021", BASE["mmlu7021"], direction_evidence="sha")
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("baseline identity.direction_evidence must be null", text)

    # ---- review reply A3 / GPT finding 10: sizes from the config
    def test_size_differs_from_config_refused(self):
        with open(self.t.cfg) as f:
            cfg = json.load(f)
        for path, good in ((("sets", "mmlu7021"), 200), (("sets", "triv_sel808"), 50),
                           (("models", MODEL, "tune_roster"), 8)):
            node = cfg
            for k in path:
                node = node[k]
            node["n"] = good + 1
            with open(self.t.cfg, "w") as f:
                json.dump(cfg, f)
            for cmd in ("status", "next", "pick"):
                code, text = self.run_cmd(cmd, MODEL, "E")
                self.assertEqual(code, 2, (path, cmd))
                self.assertIn("the config fixes", text)
            node["n"] = good
        del cfg["sets"]["gsm1319"]
        with open(self.t.cfg, "w") as f:
            json.dump(cfg, f)
        code, text = self.run_cmd("pick", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("sets.gsm1319.n missing", text)

    # ---- review reply A1 / GPT finding 9: rule version and tie policy in every output
    def test_rule_version_in_every_output(self):
        # owner 2026-12-06 19h: version 2026-12-06.2 (before: 2026-12-06.1, 2026-12-05.1, 2026-12-03.2)
        for cmd in ("status", "next", "pick"):
            j = self.run_json(cmd, MODEL, "E")
            self.assertEqual((j["rule_version"], j["mirror_tie"]), ("2026-12-06.2", "shallower_first"), cmd)
            code, text = self.run_cmd(cmd, MODEL, "E")
            self.assertEqual(code, 0)
            self.assertIn("rule_version 2026-12-06.2  mirror_tie shallower_first", text)
        self.t.count("E_L3_s1.00", "mmlu7021", 150, set_sha256="other")
        code, text = self.run_cmd("pick", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn("rule_version 2026-12-06.2, mirror_tie shallower_first", text)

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

    # ---- SPEC10 B2 (executor T1, 2026-12-05 Beijing): the contract the config requires (judge_contract_required)
    OLD, NEW = OLD_CONTRACT, NEW_CONTRACT

    def require(self, jc):
        require(self.t, jc)

    def set_contract(self, jc, cells=None, kinds=LG.JUDGED_KINDS):
        set_contract(self.t, jc, cells, kinds)

    def test_required_contract_old_records_refused(self):
        """GPT repro_old_contract_selection.py: every judged record under an old single-judge contract. Without the key
        (today's behaviour) the pick is final and names that contract; with the key status / next / pick of E and C
        refuse (exit 2) naming the record, its contract and the required one."""
        self.set_contract(self.OLD)
        j = self.run_json("pick", MODEL, "E")
        self.assertEqual((j["final"], j["choice"], j["judge_contract"]), (True, "E_L3_s1.00", self.OLD))
        self.require(self.NEW)
        for args in (("status", MODEL, "E"), ("next", MODEL, "E"), ("pick", MODEL, "E"), ("--partial", "pick", MODEL, "C"),
                     ("--json", "pick", MODEL, "E")):
            code, text = self.run_cmd(*args)
            self.assertEqual(code, 2, (args, text))
            self.assertIn("is not the contract the config requires (judge_contract_required)", text)
            self.assertIn(os.path.join(MODEL, "x", "tune_scores.json"), text)   # the baseline is read first
            self.assertIn("record:   %r" % self.OLD, text)
            self.assertIn("required: %r" % self.NEW, text)

    def test_required_contract_on_every_record(self):
        """The required contract on every judged record -> final pick carrying it; one record with another contract
        among correct ones (a cell's complete, partial or stopped record; the baseline's) -> refused naming it."""
        self.set_contract(self.NEW)
        self.require(self.NEW)
        j = self.run_json("pick", MODEL, "E")
        self.assertEqual((j["final"], j["choice"], j["judge_contract"]), (True, "E_L3_s1.00", self.NEW))
        code, text = self.run_cmd("pick", MODEL, "E")
        self.assertIn('judge contract (required by the config): "%s"' % self.NEW, text)
        rows = [{"answered": 1, "score_low": 1, "score_high": 1}] * 100
        for cell, kw in (("E_L4_s0.50", {}), ("E_L3_s1.50", {"n_done": 10}),
                         ("E_L2_s1.50", {"n_done": 10, "status": "stopped"})):
            p = self.t.write(cell, "triv_scores", rows, judge_contract="another contract", **kw)
            code, text = self.run_cmd("status", MODEL, "E")
            self.assertEqual(code, 2, (cell, text))
            self.assertIn("%s: identity.judge_contract is not the contract the config requires" % p, text)
            self.assertIn("record:   'another contract'", text)
            os.remove(p)
            if cell == "E_L4_s0.50":
                self.t.triv(cell, 40, judge_contract=self.NEW)
        self.assertEqual(self.run_cmd("status", MODEL, "E")[0], 0)
        self.set_contract("another contract", cells=("x",), kinds=("triv_scores",))
        code, text = self.run_cmd("status", MODEL, "E")
        self.assertEqual(code, 2)
        self.assertIn(os.path.join(MODEL, "x", "triv_scores.json"), text)

    def test_required_contract_key_must_be_a_string(self):
        for bad in ("", "  ", None, 7):
            self.require(bad)
            code, text = self.run_cmd("pick", MODEL, "E")
            self.assertEqual(code, 2, bad)
            self.assertIn("judge_contract_required must be a non-empty string", text)

    def test_pick_contract_without_key(self):
        """No key: no required check; the pick names the baseline's contract, {kind: contract} when the baseline's two
        judged kinds name different ones."""
        j = self.run_json("pick", MODEL, "E")
        self.assertEqual(j["judge_contract"], "judge-v1 synthetic")
        self.set_contract("contract of the triv records", kinds=("triv_scores",))
        j = self.run_json("pick", MODEL, "E")
        self.assertEqual(j["judge_contract"], {"tune_scores": "judge-v1 synthetic",
                                               "triv_scores": "contract of the triv records"})
        code, text = self.run_cmd("pick", MODEL, "E")
        self.assertIn("judge contract (the baseline's; the config requires none):", text)
        self.assertNotIn("judge_contract", self.run_json("status", MODEL, "E"))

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


class TestPendingTie(unittest.TestCase):
    """GPT's PENDING_TIE (repro_rule.py): L2 and L4 (both one layer from the middle layer 3) tie at value 7 and
    strength 0.5 and every line passes. b133c93 gave L2 or L4 depending on an open switch and did not say
    which policy was used. Now: L2 (shallower first) and the output names the policy and the rule version."""

    def test_shallower_chosen_and_named(self):
        tmp = tempfile.mkdtemp(prefix="sel_ledger_tie_")
        try:
            t = Toy(tmp)
            t.tune_scores("x", lows(0))
            t.tune_answers("x", [0] * 8)
            t.lines("x", 150, 80, 40)
            for layer in (2, 3, 4):
                for strength in R.GRID["E"]:
                    cid = R.cell_id("E", layer, strength)
                    t.tune_scores(cid, lows(7 if layer in (2, 4) and strength == 0.5 else 0))
                    t.lines(cid, 150, 80, 40)
            code, out = LG.run(["--config", t.cfg, "--records", t.rec, "--directions", t.dirs, "--json",
                                "pick", MODEL, "E"])
            self.assertEqual(code, 0, out)
            j = json.loads(out)
            self.assertTrue(j["final"])
            self.assertEqual(j["choice"], "E_L2_s0.50")
            self.assertEqual([r["cell"] for r in j["rows"]][:2], ["E_L2_s0.50", "E_L4_s0.50"])
            self.assertEqual((j["rule_version"], j["mirror_tie"]), ("2026-12-06.2", "shallower_first"))   # SPEC9
            code, out = LG.run(["--config", t.cfg, "--records", t.rec, "--directions", t.dirs, "pick", MODEL, "E"])
            self.assertIn("FINAL CHOICE: E_L2_s0.50", out)
            self.assertIn("mirror_tie shallower_first", out)
        finally:
            shutil.rmtree(tmp)


@unittest.skipIf(not os.path.isfile(REAL_CONFIG), "real config %s not found" % REAL_CONFIG)
class TestSmallRosters(unittest.TestCase):
    """GPT's SMALL_ROSTERS (repro_rule.py): qwen3.5-9b with the REAL config and the complete E grid (104
    cells), but MMLU 1000 / GSM8K 304 / TriviaQA 192 items. b133c93 reported final; now exit 2. Control: the
    same tree with a config whose sizes are these small ones is final, so the refusal comes from the sizes."""

    def test_small_rosters_refused(self):
        tmp = tempfile.mkdtemp(prefix="sel_ledger_rosters_")
        try:
            model = "qwen3.5-9b"
            t = Toy(tmp, model=model, n={"tune": 191, "mmlu7021": 1000, "gsm1319": 304, "triv": 192}, n_layers=32)

            def tune(cid):
                t.write(cid, "tune_scores", [{"answered": 1, "score_low": 1, "score_high": 1}] * 191)
            tune("x")
            t.write("x", "tune_answers", [{"answered": 1}] * 191)
            t.lines("x", 800, 250, 100)
            for cid in R.grid_cells("E", 32):
                tune(cid)
                t.lines(cid, 800, 250, 100)
            args = ["--records", t.rec, "--directions", t.dirs]
            for cmd in ("status", "next", "pick"):
                code, out = LG.run(["--config", REAL_CONFIG] + args + ["--json", cmd, model, "E"])
                self.assertEqual(code, 2, out[:500])
                self.assertIn("gsm1319.json: 304 items, the config fixes 1319", out)
            ok, out = LG.run(["--config", t.cfg] + args + ["--json", "pick", model, "E"])
            self.assertEqual(ok, 0, out[:500])
            self.assertTrue(json.loads(out)["final"])
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
