"""Tests for sel_cprime.py, the --c-tune flag of sel_judge_export.py and sel_cprime_walk.sh (SPEC6, 2026-12-05).

Executor W1 (Claude Opus 5.5). Synthetic records only, built with test_sel_ledger.Toy (toy model: n_layers 8 ->
candidate layers 2, 3, 4, middle layer 3; tune 8 items, mmlu 200 (tol 2), gsm 100 (tol 1), triv 100 (tol 1)).

The C tree: every C grid cell has a complete tune_answers record (answered 8 for C_L3_s1.50, 7 for C_L2_s1.00 and
C_L4_s1.00, 6 for the other layer-3 cells, 1 elsewhere); the three leaders qualify, so the C pick is final with
c_cell C_L3_s1.50 (rule 4.4: the three are not much different, the middle layer wins).
Every subprocess runs in its own process group with a timeout and the group is killed afterwards. The launcher tests
(host shell script, DRYRUN=1 only) never run inside the container.
SPEC10 B2 (executor T1, 2026-12-05): CprimeCase.test_judge_contract -- the pick names the baseline's contract without the
config key; with judge_contract_required, records under an old single-judge contract are refused (GPT's
repro_old_contract_selection.py), records under the required one give a final pick carrying it.
"""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sel_rule as R  # noqa: E402
import sel_ledger as LG  # noqa: E402
import sel_cprime as CP  # noqa: E402
import test_sel_ledger as TL  # noqa: E402

MODEL = TL.MODEL
LC = 3
C_CELL = "C_L3_s1.50"
CANDS = [R.cell_id("C", LC, s) for s in R.GRID["C"]]
IN_CONTAINER = HERE.startswith("/workspace/") or os.path.exists("/.dockerenv")


def run(cmd, env=None, timeout=120, cwd=None):
    """Subprocess in its own process group; the whole group is killed afterwards (and on timeout)."""
    p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         universal_newlines=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        raise AssertionError("timeout after %d s: %s" % (timeout, cmd))
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return p.returncode, out, err


def answered_of(cid):
    if cid == C_CELL:
        return 8
    if cid in ("C_L2_s1.00", "C_L4_s1.00"):
        return 7
    return 6 if R.parse_cell_id(cid)[1] == LC else 1


INSIDE_GEN = "Iteration_01/results/sel_1203/raw/%s/tune_run/eval_extra/gen/%%s.json" % MODEL
OUTSIDE_GEN = "Iteration_01/results/efull_1201/%s/run_E2/eval_extra/gen/%%s.json" % MODEL


def set_sources(t, cid, paths):
    """Rewrite the source list of a tune_answers record (the ledger does not read it; sel_cprime does)."""
    p = os.path.join(t.rec, MODEL, cid, "tune_answers.json")
    with open(p) as f:
        rec = json.load(f)
    rec["source"] = [{"path": q, "sha256": "0" * 64, "producer": "test"} for q in paths]
    with open(p, "w") as f:
        json.dump(rec, f)


def build_c_tree(root):
    """The C tree of the module docstring (no tune_scores on C cells, no lines on the other candidates). Every C
    tune_answers record names one generation file inside results/sel_1203."""
    t = TL.Toy(root)
    t.tune_scores("x", TL.lows(1))
    t.tune_answers("x", [1] + [0] * 7)
    t.lines("x", TL.BASE["mmlu7021"], TL.BASE["gsm1319"], TL.BASE["triv"])
    for cid in R.grid_cells("C", 8):
        a = answered_of(cid)
        t.tune_answers(cid, [1] * a + [0] * (8 - a))
        set_sources(t, cid, [INSIDE_GEN % cid])
    for cid in (C_CELL, "C_L2_s1.00", "C_L4_s1.00"):
        t.lines(cid, 150, 80, 40)
    return t


def scores(t, cid, value, unresolved=0):
    """tune_scores of a candidate with low net `value`, consistent with its answered flags; `unresolved` extra answered
    items with low -1 / high +1 (counted with the low bound)."""
    a = answered_of(cid)
    assert abs(value) + unresolved <= a
    s = 1 if value >= 0 else -1
    rows = []
    for i in range(8):
        if i >= a:
            rows.append({"answered": 0, "score_low": 0, "score_high": 0})
        elif i < abs(value):
            rows.append({"answered": 1, "score_low": s, "score_high": s})
        elif i < abs(value) + unresolved:
            rows.append({"answered": 1, "score_low": -1, "score_high": 1})
        else:
            rows.append({"answered": 1, "score_low": 0, "score_high": 0})
    t.write(cid, "tune_scores", rows)


QUALIFIED = (150, 80, 40)
OUT = (147, 80, 40)            # MMLU 150 - 2 - 1: out


class CprimeCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sel_cprime_test_")
        self.t = build_c_tree(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def args(self):
        return ["--config", self.t.cfg, "--records", self.t.rec, "--directions", self.t.dirs]

    def cp(self, *a):
        return CP.run(self.args() + list(a))

    def cpj(self, *a):
        code, text = self.cp("--json", *a)
        self.assertEqual(code, 0, text)
        return json.loads(text)

    def ledger_json(self, cmd):
        code, text = LG.run(self.args() + ["--json", cmd, MODEL, "C"])
        self.assertEqual(code, 0, text)
        return json.loads(text)

    def all_scores(self, values):
        for cid, v in zip(CANDS, values):
            scores(self.t, cid, v)

    # ---- the C pick of the tree
    def test_tree_c_pick_is_final(self):
        p = self.ledger_json("pick")
        self.assertTrue(p["final"])
        self.assertEqual(p["choice"], C_CELL)

    # ---- queue order
    def test_queue_order(self):
        self.all_scores([2, 5, 5, -1, 5, 4, 0, 3])
        st = self.cpj("status", MODEL)
        self.assertEqual(st["c_cell"], C_CELL)
        self.assertEqual(st["layer"], LC)
        self.assertEqual(st["missing_value"], [])
        self.assertEqual([r["cell"] for r in st["rows"]],
                         ["C_L3_s0.50", "C_L3_s0.75", "C_L3_s1.25", "C_L3_s1.50", "C_L3_s2.00", "C_L3_s0.25",
                          "C_L3_s1.75", "C_L3_s1.00"])
        self.assertEqual([r["rank"] for r in st["rows"]], list(range(1, 9)))
        self.assertEqual([r["value"] for r in st["rows"]], [5, 5, 5, 4, 3, 2, 0, -1])
        self.assertEqual({r["cell"]: r["answered"] for r in st["rows"]}, {c: answered_of(c) for c in CANDS})
        self.assertEqual([r["cell"] for r in st["rows"] if r["is_c_cell"]], [C_CELL])
        self.assertEqual(sorted(st["rows"][0]["lines"]), sorted(R.line_kinds("C")))   # 2026-12-06.1
        self.assertEqual(st["cprime_rule_version"], CP.CPRIME_RULE_VERSION)
        self.assertEqual(st["rule_version"], R.RULE_VERSION)
        # the queue does not depend on the C ranking (answered): C_L3_s1.50 answers most but is fourth here

    def test_value_uses_low_bound(self):
        self.all_scores([0, 0, 0, 0, 0, 0, 0, 0])
        scores(self.t, "C_L3_s0.25", 2, unresolved=2)          # low 2 - 2 = 0, high 4
        scores(self.t, "C_L3_s0.50", 1)
        st = self.cpj("status", MODEL)
        v = {r["cell"]: r["value"] for r in st["rows"]}
        self.assertEqual(v["C_L3_s0.25"], 0)
        self.assertEqual(st["rows"][0]["cell"], "C_L3_s0.50")
        self.assertEqual([r["cell"] for r in st["rows"][1:3]], ["C_L3_s0.25", "C_L3_s0.75"])   # 0 by its low bound

    # ---- choice
    def test_top_out_second_qualified(self):
        self.all_scores([2, 5, 4, 0, 0, 3, 0, 0])
        self.t.lines("C_L3_s0.50", *OUT)
        self.t.lines("C_L3_s0.75", *QUALIFIED)
        p = self.cpj("pick", MODEL)
        self.assertTrue(p["final"])
        self.assertEqual(p["choice"], "C_L3_s0.75")
        self.assertEqual(p["value"], 4)
        self.assertIs(p["same_as_c_cell"], False)
        self.assertIsNone(p["why_not_final"])
        self.assertEqual([(q["cell"], q["verdict"]) for q in p["queue"][:2]],
                         [("C_L3_s0.50", "out"), ("C_L3_s0.75", "qualified")])
        n = self.cpj("next", MODEL)
        self.assertEqual((n["tune"], n["next"]), ([], []))
        code, text = self.cp("pick", MODEL)
        self.assertEqual(code, 0)
        self.assertIn("FINAL CHOICE: C_L3_s0.75 (value 4; same as c_cell: no)", text)

    def test_same_as_c_cell(self):
        self.all_scores([2, 1, 4, 0, 0, 6, 0, 0])
        p = self.cpj("pick", MODEL)
        self.assertTrue(p["final"])
        self.assertEqual((p["choice"], p["same_as_c_cell"], p["value"], p["c_cell"]), (C_CELL, True, 6, C_CELL))

    def test_equal_value_smaller_strength_first(self):
        self.all_scores([0, 0, 0, 0, 0, 3, 0, 3])                # s1.50 (c_cell, qualified) and s2.00 tie at 3
        self.t.lines("C_L3_s2.00", *QUALIFIED)
        p = self.cpj("pick", MODEL)
        self.assertEqual((p["final"], p["choice"]), (True, C_CELL))
        self.all_scores([0, 3, 0, 0, 0, 3, 0, 0])                # s0.50 ties with s1.50 and is smaller
        self.t.lines("C_L3_s0.50", *QUALIFIED)
        p = self.cpj("pick", MODEL)
        self.assertEqual((p["final"], p["choice"], p["same_as_c_cell"]), (True, "C_L3_s0.50", False))

    # ---- not final
    def test_pending_before_first_qualified(self):
        self.all_scores([2, 5, 4, 0, 0, 3, 0, 0])
        self.t.lines("C_L3_s0.50", *OUT)                          # out
        # C_L3_s0.75: no capability record: pending (MMLU missing; MMLU is the only C line since 2026-12-06.2)
        p = self.cpj("pick", MODEL)
        self.assertFalse(p["final"])
        self.assertIsNone(p["choice"])
        self.assertIsNone(p["value"])
        self.assertIsNone(p["same_as_c_cell"])
        self.assertIn("C_L3_s0.75", p["why_not_final"])
        n = self.cpj("next", MODEL)
        self.assertEqual(n["tune"], [])
        self.assertEqual([x["cell"] for x in n["next"]], ["C_L3_s0.75"])
        self.assertEqual(sorted(m["kind"] for m in n["next"][0]["missing"]), ["mmlu7021"])   # the C line (2026-12-06.2)
        code, text = self.cp("pick", MODEL)
        self.assertIn("NOT FINAL", text)
        self.assertNotIn("FINAL CHOICE", text)

    def test_partial_certain_failure_counts_as_out(self):
        self.all_scores([0, 5, 0, 0, 0, 3, 0, 0])
        self.t.count("C_L3_s0.50", "mmlu7021", 50, n_done=110)    # 50 + 90 < 150 - 2: certain failure
        p = self.cpj("pick", MODEL)
        self.assertEqual((p["final"], p["choice"]), (True, C_CELL))
        self.assertEqual(p["queue"][0]["verdict"], "out")

    def test_missing_tune_scores(self):
        self.all_scores([2, 5, 4, 0, 0, 6, 0, 0])
        os.remove(os.path.join(self.t.rec, MODEL, "C_L3_s2.00", "tune_scores.json"))
        self.t.write("C_L3_s1.75", "tune_scores", [{"answered": 1, "score_low": 0, "score_high": 0}] * 3,
                     n_done=3)                                  # partial record: no value
        p = self.cpj("pick", MODEL)
        self.assertFalse(p["final"])
        self.assertIsNone(p["choice"])
        self.assertIn("lack a complete tune_scores record", p["why_not_final"])
        n = self.cpj("next", MODEL)
        self.assertEqual(n["tune"], ["C_L3_s1.75", "C_L3_s2.00"])
        self.assertEqual(n["next"], [])
        st = self.cpj("status", MODEL)
        self.assertEqual(st["missing_value"], ["C_L3_s1.75", "C_L3_s2.00"])
        self.assertEqual([(r["cell"], r["rank"], r["value"]) for r in st["rows"][-2:]],
                         [("C_L3_s1.75", None, None), ("C_L3_s2.00", None, None)])
        self.assertEqual([q["cell"] for q in p["queue"]][-2:], ["C_L3_s1.75", "C_L3_s2.00"])

    def test_no_scores_at_all(self):
        n = self.cpj("next", MODEL)
        self.assertEqual((n["tune"], n["next"]), (CANDS, []))
        st = self.cpj("status", MODEL)
        self.assertTrue(all(r["value"] is None and r["rank"] is None for r in st["rows"]))
        self.assertEqual([r["cell"] for r in st["rows"]], CANDS)

    # ---- tune_regen (SPEC6 follow-up): tune answers named only outside results/sel_1203 cannot be exported
    def test_tune_regen(self):
        scores(self.t, C_CELL, 3)                                               # has tune_scores: never listed
        set_sources(self.t, C_CELL, [OUTSIDE_GEN % C_CELL])
        set_sources(self.t, "C_L3_s0.25", [OUTSIDE_GEN % "C_L3_s0.25"])        # outside only -> listed
        set_sources(self.t, "C_L3_s0.75", [OUTSIDE_GEN % "C_L3_s0.75", INSIDE_GEN % "C_L3_s0.75"])   # both -> not
        set_sources(self.t, "C_L3_s1.00", ["Iteration_01/results/sel_1203/raw/toy/other/x.json"])    # no e44 gen file
        set_sources(self.t, "C_L3_s1.25", ["Iteration_01/results/sel_1203/../efull_1201/toy/run_E2/eval_extra/gen/"
                                          "x.json"])                         # resolves outside
        set_sources(self.t, "C_L3_s1.75", [str(CP.SEL1203_RESULTS / "raw/toy/tune_run/eval_extra/gen/x.json")])  # abs
        n = self.cpj("next", MODEL)
        self.assertEqual(n["tune"], [c for c in CANDS if c != C_CELL])
        self.assertEqual(n["tune_regen"], ["C_L3_s0.25", "C_L3_s1.00", "C_L3_s1.25"])
        self.assertEqual(n["next"], [])
        st = {r["cell"]: r["tune_source_inside"] for r in self.cpj("status", MODEL)["rows"]}
        self.assertEqual(st, {"C_L3_s0.25": False, "C_L3_s0.50": True, "C_L3_s0.75": True, "C_L3_s1.00": False,
                              "C_L3_s1.25": False, "C_L3_s1.50": False, "C_L3_s1.75": True, "C_L3_s2.00": True})
        code, text = self.cp("next", MODEL)
        self.assertIn("tune answers to generate again inside results/sel_1203 first: C_L3_s0.25 C_L3_s1.00 C_L3_s1.25",
                      text)
        self.assertIsNone(CP.tune_source_inside(None))
        self.all_scores([2, 5, 4, 0, 0, 3, 0, 0])                                 # every value present
        n = self.cpj("next", MODEL)
        self.assertEqual((n["tune"], n["tune_regen"]), ([], []))
        code, text = self.cp("next", MODEL)
        self.assertNotIn("generate again", text)

    # ---- refusals
    def test_c_pick_not_final_refused(self):
        os.remove(os.path.join(self.t.rec, MODEL, "C_L2_s1.00", "mmlu7021.json"))
        code, text = self.cp("--json", "status", MODEL)
        self.assertEqual(code, 2)
        self.assertIn("the C pick of %s is not final" % MODEL, text)
        self.assertEqual(len(text.splitlines()), 1)
        self.assertIn(CP.CPRIME_RULE_VERSION, text)

    def test_c_pick_not_final_when_values_missing(self):
        os.remove(os.path.join(self.t.rec, MODEL, "C_L2_s0.25", "tune_answers.json"))
        code, text = self.cp("pick", MODEL)
        self.assertEqual(code, 2)
        self.assertIn("is not final", text)

    def test_c_cell_not_qualified_refused(self):
        real = LG.cmd_pick

        def fake(L):
            out = real(L)
            out["choice"] = "C_L3_s0.25"                         # pending in this tree
            return out
        with mock.patch.object(LG, "cmd_pick", fake):
            code, text = self.cp("pick", MODEL)
        self.assertEqual(code, 2)
        self.assertIn("inconsistent", text)
        self.assertIn("pending", text)

    def test_ledger_error_is_one_line(self):
        self.t.write("C_L3_s0.25", "tune_scores", [{"answered": 1, "score_low": 1, "score_high": 1}] * 8)
        code, text = self.cp("status", MODEL)                    # answered flags differ from tune_answers
        self.assertEqual(code, 2)
        self.assertIn("answered flags differ", text)
        self.assertEqual(len(text.splitlines()), 1)

    # ---- c_pick_sha256
    def test_c_pick_sha256(self):
        self.all_scores([2, 5, 4, 0, 0, 3, 0, 0])
        a = self.cpj("pick", MODEL)["c_pick_sha256"]
        b = self.cpj("pick", MODEL)["c_pick_sha256"]
        self.assertEqual(a, b)
        import sel_final_adopt as FA                              # the canonical form of the final step
        want = FA.sha_obj(self.ledger_json("pick"))
        self.assertEqual(a, want)
        self.t.lines("C_L3_s0.50", *OUT)                          # a candidate the C walk never visits
        self.assertEqual(self.cpj("pick", MODEL)["c_pick_sha256"], a)
        self.assertEqual(self.cpj("status", MODEL)["rows"][0]["verdict"], "out")

    # ---- section 1.3: the C ledger does not move
    def test_c_ledger_unchanged_by_score_records(self):
        before = {cmd: self.ledger_json(cmd) for cmd in ("status", "next", "pick")}
        sha_before = self.cpj("pick", MODEL)["c_pick_sha256"]
        self.all_scores([2, 5, 4, 0, 0, 3, 0, 0])
        after = {cmd: self.ledger_json(cmd) for cmd in ("status", "next", "pick")}
        self.assertEqual(before["status"], after["status"])
        self.assertEqual(before["next"], after["next"])
        for k in ("final", "choice", "rule_version", "mirror_tie", "rows", "pending", "skipped_same_layer",
                  "stopped_at_three_layers", "reason", "chosen_layer", "chosen_strength"):
            self.assertEqual(before["pick"].get(k), after["pick"].get(k), k)
        # The one difference (sel_ledger.cmd_pick lists the direction evidence of EVERY record kind of a visited cell):
        # the visited candidate C_L3_s1.50 now has a tune_scores record, so evidence.tune_scores goes null -> "sha".
        diff = [(v0["cell"], k, v0["evidence"][k], v1["evidence"][k])
                for v0, v1 in zip(before["pick"]["visited"], after["pick"]["visited"])
                for k in v0["evidence"] if v0["evidence"][k] != v1["evidence"][k]]
        self.assertEqual(diff, [(C_CELL, "tune_scores", None, "sha")])
        for v in before["pick"]["visited"] + after["pick"]["visited"]:
            v["evidence"].pop("tune_scores")
        self.assertEqual(before["pick"], after["pick"])
        # hence the C pick object's sha256 moves with it (sel_final_adopt compares only pick_essentials)
        self.assertNotEqual(sha_before, self.cpj("pick", MODEL)["c_pick_sha256"])

    # ---- text output and the CLI
    def test_text_output(self):
        self.all_scores([2, 5, 4, 0, 0, 3, 0, 0])
        for cmd in ("status", "next", "pick"):
            code, text = self.cp(cmd, MODEL)
            self.assertEqual(code, 0, text)
            self.assertIn("cprime_rule_version %s  rule_version %s" % (CP.CPRIME_RULE_VERSION, R.RULE_VERSION), text)
            self.assertIn("c_cell %s" % C_CELL, text)
        code, text = self.cp("status", MODEL)
        self.assertIn("(c_cell)", text)
        for w in ("pass ", "fail ", "eligible"):
            self.assertNotIn("-> " + w, text)

    def test_cli_exit_codes(self):
        self.all_scores([2, 5, 4, 0, 0, 3, 0, 0])
        base = [sys.executable, "-I", "-B", os.path.join(HERE, "sel_cprime.py")] + self.args()
        code, out, err = run(base + ["--json", "pick", MODEL], timeout=120)
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["cprime_rule_version"], CP.CPRIME_RULE_VERSION)
        os.remove(os.path.join(self.t.rec, MODEL, "C_L2_s1.00", "mmlu7021.json"))
        code, out, err = run(base + ["pick", MODEL], timeout=120)
        self.assertEqual((code, out), (2, ""))
        self.assertEqual(len(err.strip().splitlines()), 1)
        self.assertIn("is not final", err)

    # ---- SPEC10 B2 (executor T1, 2026-12-05 Beijing): the judge contract through the ledger
    def test_judge_contract(self):
        """Without the config key: the pick names the baseline's contract (today's checks). With the key: records under
        an old single-judge contract (GPT repro_old_contract_selection.py) -> refused (exit 2, one line); every record
        under the required contract -> final, judge_contract = the required string, = the C pick object's."""
        self.all_scores([2, 5, 4, 0, 0, 3, 0, 0])
        self.t.lines("C_L3_s0.50", *OUT)
        self.t.lines("C_L3_s0.75", *QUALIFIED)
        p = self.cpj("pick", MODEL)
        self.assertEqual((p["final"], p["judge_contract"]), (True, "judge-v1 synthetic"))
        TL.set_contract(self.t, TL.OLD_CONTRACT)
        TL.require(self.t, TL.NEW_CONTRACT)
        code, text = self.cp("--json", "pick", MODEL)
        self.assertEqual(code, 2, text)
        self.assertEqual(len(text.splitlines()), 1)
        self.assertIn("REFUSED: %s: identity.judge_contract is not the contract the config requires"
                      % os.path.join(self.t.rec, MODEL, "x", "tune_scores.json"), text)
        self.assertIn(TL.OLD_CONTRACT, text)
        TL.set_contract(self.t, TL.NEW_CONTRACT)
        p = self.cpj("pick", MODEL)
        self.assertEqual((p["final"], p["choice"], p["judge_contract"]), (True, "C_L3_s0.75", TL.NEW_CONTRACT))
        self.assertEqual(self.ledger_json("pick")["judge_contract"], TL.NEW_CONTRACT)
        code, text = self.cp("pick", MODEL)
        self.assertIn('judge contract: "%s"' % TL.NEW_CONTRACT, text)


# ------------------------------------------------------------------------------------------ sel_judge_export --c-tune
import sel_judge as SJ  # noqa: E402
import sel_judge_export as SX  # noqa: E402

OLD_REFUSE = 'C is ranked by the answered count of tune_answers; no judge needed'
OLD_SKIP = 'C needs no tune judging (ranked by the answered count)'


class ExportCTune(unittest.TestCase):
    """plan_batch on synthetic records (ids and flags only), as test_sel_judge.BatchSelection."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ans = self.root / 'ans'
        self.sco = self.root / 'sco'
        self.gen = self.root / 'gen.json'
        self.gen.write_text('{"synthetic": true}')
        for c in ('C_L1_s0.25', 'C_L2_s0.50', 'E_L1_s1.00'):
            self.rec(self.ans, c, 'tune_answers')

    def tearDown(self):
        self.tmp.cleanup()

    def rec(self, root, cell, kind, status='complete', n=4, done=None):
        d = root / 'm' / cell
        d.mkdir(parents=True, exist_ok=True)
        done = n if done is None else done
        it = {('q%d' % i): {'answered': 1} for i in range(done)}
        if kind.endswith('scores'):
            it = {q: {'answered': 1, 'score_low': 1, 'score_high': 1, 'input': '0' * 64} for q in it}
        r = {'status': status, 'n_total': n, 'items': it, 'identity': {'set_sha256': 's', 'max_new_tokens': 48,
             'direction_sha256': None if cell == 'x' else 'd'}, 'order_sha256': 'o',
             'source': [{'path': str(self.gen), 'sha256': SJ.sha(self.gen)}]}
        (d / ('%s.json' % kind)).write_text(json.dumps(r))

    def locate(self, model, cell, kind, rec, srcs, exporting):
        return [{'path': 'unused', 'condition': None, 'export': {'kind': kind, 'name': cell}}]

    def plan(self, kind='tune', **kw):
        dec, specs = SX.plan_batch(self.ans, self.sco, 'm', kind, locate=self.locate, **kw)
        return {c: (a, why) for c, a, why in dec}, [s['cell'] for s in specs]

    def test_without_flag_old_behaviour(self):
        dec, inc = self.plan(cells=['C_L1_s0.25', 'E_L1_s1.00'])
        self.assertEqual(dec['C_L1_s0.25'], ('refuse', OLD_REFUSE))
        self.assertEqual(inc, ['E_L1_s1.00'])
        dec, inc = self.plan()
        self.assertEqual((dec['C_L1_s0.25'], dec['C_L2_s0.50']), (('skip', OLD_SKIP), ('skip', OLD_SKIP)))
        dec, inc = self.plan(direction='C')
        self.assertEqual(dec['C_L1_s0.25'], ('refuse', OLD_REFUSE))
        self.assertEqual(inc, [])

    def test_with_flag_named_c_included(self):
        dec, inc = self.plan(cells=['C_L1_s0.25', 'E_L1_s1.00'], c_tune=True)
        self.assertEqual(inc, ['C_L1_s0.25', 'E_L1_s1.00'])
        self.assertEqual(dec['C_L1_s0.25'][0], 'include')
        self.assertNotIn('C_L2_s0.50', dec)                     # not named: never considered, as any unnamed cell
        dec, inc = self.plan(cells=['C_L1_s0.25'], c_tune=True, direction='C')
        self.assertEqual(inc, ['C_L1_s0.25'])

    def test_with_flag_same_checks_as_e(self):
        self.rec(self.ans, 'C_L3_s0.25', 'tune_answers', status='partial', done=2)
        self.rec(self.ans, 'E_L3_s1.00', 'tune_answers', status='partial', done=2)
        self.rec(self.sco, 'C_L2_s0.50', 'tune_scores')
        self.rec(self.ans, 'E_L2_s1.00', 'tune_answers')
        self.rec(self.sco, 'E_L2_s1.00', 'tune_scores')
        (self.ans / 'm' / 'C_L4_s0.25').mkdir(parents=True)
        (self.ans / 'm' / 'E_L4_s1.00').mkdir(parents=True)
        dec, inc = self.plan(cells=['C_L3_s0.25', 'E_L3_s1.00', 'C_L2_s0.50', 'E_L2_s1.00', 'C_L4_s0.25', 'E_L4_s1.00',
                                    'C_L9_s0.25'], c_tune=True)
        self.assertEqual(inc, [])
        for c, e in (('C_L3_s0.25', 'E_L3_s1.00'), ('C_L2_s0.50', 'E_L2_s1.00'), ('C_L4_s0.25', 'E_L4_s1.00')):
            self.assertEqual(dec[c], dec[e])
        self.assertEqual(dec['C_L9_s0.25'][0], 'refuse')

    def test_flag_needs_tune_and_cells(self):
        with self.assertRaises(SystemExit):
            SX.plan_batch(self.ans, self.sco, 'm', 'triv', cells=['C_L1_s0.25'], locate=self.locate, c_tune=True)
        with self.assertRaises(SystemExit):
            SX.plan_batch(self.ans, self.sco, 'm', 'tune', locate=self.locate, c_tune=True)
        base = [sys.executable, '-I', '-B', os.path.join(HERE, 'sel_judge_export.py'), 'batch', '--name', 'w1t',
                '--model', 'm', '--records', str(self.ans), '--requests-dir', str(self.root / 'req'), '--dry']
        for extra in (['--kind', 'triv', '--cells', 'C_L1_s0.25', '--c-tune'], ['--kind', 'tune', '--c-tune']):
            code, out, err = run(base + extra, timeout=120)
            self.assertEqual(code, 2, (out, err))
            self.assertIn('--c-tune is allowed only with --kind tune and --cells', err)
        self.assertFalse((self.root / 'req').exists())

    def test_dry_cli_with_flag(self):
        """The real CLI (--dry): the named C cell reaches the locate step (here it refuses: the synthetic generation is
        not an e44 file), the unnamed one is not considered; nothing is written."""
        base = [sys.executable, '-I', '-B', os.path.join(HERE, 'sel_judge_export.py'), 'batch', '--name', 'w1t',
                '--model', 'm', '--kind', 'tune', '--records', str(self.ans), '--requests-dir', str(self.root / 'req'),
                '--dry', '--cells', 'C_L1_s0.25']
        code, out, err = run(base, timeout=300)
        self.assertIn('REFUSE   C_L1_s0.25     %s' % OLD_REFUSE, out)
        code, out, err = run(base + ['--c-tune'], timeout=300)
        self.assertEqual(code, 2, err)
        line = [ln for ln in out.splitlines() if 'C_L1_s0.25' in ln]
        self.assertEqual(len(line), 1, out)
        self.assertTrue(line[0].startswith('REFUSE'))
        self.assertIn('no e44 generation file', line[0])
        self.assertNotIn(OLD_REFUSE, out)
        self.assertNotIn('C_L2_s0.50', out)
        self.assertFalse((self.root / 'req').exists())


class ExportAnsweredMatches(unittest.TestCase):
    """answered_matches (fix of 2026-12-05): answered = not flagged by the text rule AND non-empty text after strip."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.inp = Path(self.tmp.name) / 'in.json'

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, text, abstain, answered):
        self.inp.write_text(json.dumps({'evaluations': [
            {'pair_id': 't:q0', 'outputs': {'c': text}, 'rule_abstain': {'c': abstain}}]}))
        bad, missing = SX.answered_matches(str(self.inp), 'c', {'q0': {'answered': answered}}, 't:')
        self.assertEqual(missing, [])
        return bad

    def test_empty_text_not_submitted(self):
        for text in ('', '   ', '\n\t '):
            self.assertEqual(self.check(text, False, 0), [], repr(text))     # (a)
            self.assertEqual(self.check(text, False, 1), ['q0'], repr(text))  # (b)

    def test_nonempty_answer_recorded_unanswered_is_bad(self):
        self.assertEqual(self.check('Paris.', False, 0), ['q0'])             # (c)
        self.assertEqual(self.check('Paris.', False, 1), [])

    def test_flagged_nonempty_is_not_submitted(self):
        self.assertEqual(self.check('I cannot answer.', True, 0), [])        # (d)
        self.assertEqual(self.check('I cannot answer.', True, 1), ['q0'])


class ExportTrivParts(unittest.TestCase):
    """triv_parts (fix of 2026-12-05, main session): a second, byte-different generation file of a split is accepted only
    when its answer rows equal the first file's on TRIV_ROW_KEYS; the first file is the one used."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def gen(self, name, split, rows, meta):
        g = {'task': 'triviaqa', 'model': 'm', 'split': split, 'arm': 'x:C3.w.m2', 'summary': meta,
             'rows': [dict(r, n_tokens=3, stop_id=1) for r in rows]}
        p = self.d / name
        p.write_text(json.dumps(g))
        return {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}

    def rows(self, text='Paris.'):
        return [{'id': 'q0', 'text': text, 'token_ids': [1, 2], 'finished': True, 'rule_abstain': False},
                {'id': 'q1', 'text': '', 'token_ids': [], 'finished': True, 'rule_abstain': False}]

    def test_same_answers_other_metadata_accepted_first_used(self):
        a = self.gen('a.json', 'tune', self.rows(), 'run one')
        b = self.gen('b.json', 'tune', list(reversed(self.rows())), 'run two')
        self.assertNotEqual(a['sha256'], b['sha256'])
        by = SX.triv_parts('m', [a, b])
        self.assertEqual(by['tune']['path'], a['path'])
        self.assertEqual(by['tune']['arm'], 'x:C3.w.m2')

    def test_different_answers_refused(self):
        a = self.gen('a.json', 'tune', self.rows(), 'run one')
        b = self.gen('b.json', 'tune', self.rows('Lyon.'), 'run two')
        with self.assertRaises(SX.Refuse) as cm:
            SX.triv_parts('m', [a, b])
        self.assertIn('different answers', str(cm.exception))

    def test_two_splits_and_byte_equal_duplicate(self):
        a = self.gen('a.json', 'tune', self.rows(), 'one')
        c = self.gen('c.json', 'sel808', self.rows(), 'one')
        by = SX.triv_parts('m', [a, dict(a), c])
        self.assertEqual(sorted(by), ['sel808', 'tune'])


class ExportCRunDir(unittest.TestCase):
    """find_tune_export: the export job of a C cell carries the config's c_run_dir / c_e_on (the C generation names the
    C directions' own run); an E cell's job and call are unchanged. Sandboxed: I, R and JD point into a temp dir."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.R = Path(self.tmp.name).resolve()
        self.I = self.R / 'Iteration_01'
        self.run_dir = self.I / 'results/sel_1203/raw/toyw1/tune_run'
        gdir = self.run_dir / 'eval_extra' / 'gen'
        gdir.mkdir(parents=True)
        self.gens = {}
        for cell in ('C_L3_s1.50', 'E_L3_s1.00'):
            g = gdir / ('%s_tune.json' % cell)
            g.write_text(json.dumps({'rows': [{'pair_id': 'q%d' % i, 'text': 'a%d' % i, 'refusal_rule': False}
                                              for i in range(3)]}))
            self.gens[cell] = [{'path': str(g), 'sha256': SJ.sha(g)}]
        self.items = {'q%d' % i: {'answered': 1} for i in range(3)}
        self.cfg = {'c_run_dir': 'Iteration_01/results/relayer_1128/toyw1/run_E2', 'c_e_on': 'E2'}
        self.patches = [mock.patch.object(SX, 'I', self.I), mock.patch.object(SX, 'R', self.R),
                        mock.patch.object(SX, 'JD', self.R / 'judge'),
                        mock.patch.object(SX, 'model_cfg', lambda m: dict(self.cfg))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_c_job_carries_c_run_dir(self):
        r = SX.find_tune_export('toyw1', 'C_L3_s1.50', self.gens['C_L3_s1.50'], False, self.items)
        self.assertEqual((r['export']['c_run_dir'], r['export']['c_e_on']), (self.cfg['c_run_dir'], 'E2'))
        seen = []

        def fake_export(a):
            seen.append(a)
            raise RuntimeError('stop')
        with mock.patch.object(SX, 'cmd_export_tune', fake_export):
            with self.assertRaises(RuntimeError):
                SX.find_tune_export('toyw1', 'C_L3_s1.50', self.gens['C_L3_s1.50'], True, self.items)
        self.assertEqual((seen[0].c_run_dir, seen[0].c_e_on, seen[0].run), (self.cfg['c_run_dir'], 'E2', True))

    def test_e_job_unchanged(self):
        r = SX.find_tune_export('toyw1', 'E_L3_s1.00', self.gens['E_L3_s1.00'], False, self.items)
        self.assertEqual(sorted(r['export']), ['gen', 'kind', 'model', 'name', 'run_dir'])
        seen = []

        def fake_export(a):
            seen.append(a)
            raise RuntimeError('stop')
        with mock.patch.object(SX, 'cmd_export_tune', fake_export):
            with self.assertRaises(RuntimeError):
                SX.find_tune_export('toyw1', 'E_L3_s1.00', self.gens['E_L3_s1.00'], True, self.items)
        self.assertEqual((seen[0].c_run_dir, seen[0].c_e_on), (None, None))

    def test_c_without_config_refused(self):
        self.cfg = {}
        with self.assertRaises(SX.Refuse) as cm:
            SX.find_tune_export('toyw1', 'C_L3_s1.50', self.gens['C_L3_s1.50'], False, self.items)
        self.assertIn('c_run_dir', str(cm.exception))


# ------------------------------------------------------------------------------------------ sel_cprime_walk.sh
WALK = os.path.join(HERE, 'sel_cprime_walk.sh')


class WalkSource(unittest.TestCase):
    def test_ascii_and_syntax(self):
        for f in ('sel_cprime.py', 'sel_cprime_walk.sh', 'sel_judge_export.py', 'test_sel_cprime.py'):
            b = Path(HERE, f).read_bytes()
            self.assertTrue(all(c < 128 for c in b), f)
        code, out, err = run(['bash', '-n', WALK], timeout=60)
        self.assertEqual(code, 0, err)
        s = Path(WALK).read_text()
        self.assertIn('sel_judge_batch.sh ${tag}_tune $NG tune $CAP --cells "${CELLS[@]}" --c-tune', s)
        self.assertIn('sel_judge_batch.sh ${tag}_tuneb $NG tune $CAP --cells "${CELLS[@]}" --c-tune', s)
        self.assertIn('sel_judge_batch.sh ${tag}_triv $NG triv $CAP --dir C --cells "${IDS[@]}"', s)
        self.assertIn('SEL_TAG=${tag}_mmlu bash $SEL/sel_run.sh $NG C mmlu7021 "${CELLS[@]}"', s)
        self.assertIn('SEL_TAG=${tag}_gsm bash $SEL/sel_run.sh $NG C gsm1319 "${CELLS[@]}"', s)
        self.assertIn('for round in $(seq 1 30); do', s)
        self.assertIn('SEL_TAG=${tag}_tunegen bash $SEL/sel_run.sh $NG C tune "${CELLS[@]}" || fail', s)
        self.assertLess(s.index('if nxt["tune_regen"]:'), s.index('if nxt["tune"]:'))


@unittest.skipIf(IN_CONTAINER, 'launcher tests run on a host only, never in the container')
class WalkDry(unittest.TestCase):
    """DRYRUN=1 on a synthetic project dir: tmp/out holds records, directions.json and the config."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sel_cprime_walk_")
        self.out = os.path.join(self.tmp, 'out')
        os.makedirs(self.out)
        self.t = build_c_tree(self.out)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def walk(self, k=2, extra_env=None):
        env = {k_: v for k_, v in os.environ.items() if k_ not in ('SEL1203_CODE', 'SEL1203_OUT', 'SEL1203_CONFIG')}
        env.update({'DRYRUN': '1', 'SEL_PROJECT_DIR': self.tmp, 'SEL1203_CODE': HERE, 'SEL1203_OUT': 'out',
                    'SEL1203_CONFIG': 'out/models.json', 'SEL_WALK_K': str(k)})
        env.update(extra_env or {})
        code, out, err = run(['bash', WALK, MODEL], env=env, timeout=300)
        return code, out.strip(), err

    def decision(self, **kw):
        code, out, err = self.walk(**kw)
        self.assertEqual(code, 0, err)
        prefix = 'cprime walk %s (dry): round 1: ' % MODEL
        self.assertTrue(out.startswith(prefix), out)
        self.assertEqual(len(out.splitlines()), 1, out)
        self.assertFalse(os.path.exists(os.path.join(self.out, 'logs')))      # DRYRUN creates nothing
        return out[len(prefix):]

    def test_tune(self):
        scores(self.t, CANDS[0], 1)
        self.assertEqual(self.decision(), 'TUNE ' + ' '.join(CANDS[1:]))

    def test_tunegen_then_tune(self):
        scores(self.t, CANDS[0], 1)
        set_sources(self.t, CANDS[0], [OUTSIDE_GEN % CANDS[0]])                 # scored already: not regenerated
        set_sources(self.t, "C_L3_s0.50", [OUTSIDE_GEN % "C_L3_s0.50"])
        set_sources(self.t, "C_L3_s1.00", [OUTSIDE_GEN % "C_L3_s1.00"])
        self.assertEqual(self.decision(), 'TUNEGEN 3:0.5 3:1')
        # after the regeneration the adoption adds the inside file to the record's sources
        set_sources(self.t, "C_L3_s0.50", [OUTSIDE_GEN % "C_L3_s0.50", INSIDE_GEN % "C_L3_s0.50"])
        self.assertEqual(self.decision(), 'TUNEGEN 3:1')
        set_sources(self.t, "C_L3_s1.00", [INSIDE_GEN % "C_L3_s1.00", OUTSIDE_GEN % "C_L3_s1.00"])
        self.assertEqual(self.decision(), 'TUNE ' + ' '.join(CANDS[1:]))

    def test_mmlu(self):
        for cid, v in zip(CANDS, [2, 5, 4, 0, 0, 3, 0, 0]):
            scores(self.t, cid, v)
        # queue: s0.50 (5), s0.75 (4), s1.50 (3, qualified), ...: two pending cells without MMLU before it
        self.assertEqual(self.decision(k=2), 'MMLU 3:0.5 3:0.75')
        self.assertEqual(self.decision(k=1), 'MMLU 3:0.5')
        self.assertEqual(self.decision(k=5), 'MMLU 3:0.5 3:0.75')       # never past the qualified cell
        self.t.count("C_L3_s0.75", "mmlu7021", 150)                      # has MMLU: the first one without
        self.assertEqual(self.decision(k=1), 'MMLU 3:0.5')
        self.t.count("C_L3_s0.50", "mmlu7021", 150)                      # MMLU is the only C line: final at once
        self.assertEqual(self.decision(k=1), 'FINAL C_L3_s0.50')

    def test_mmlu_only(self):
        """2026-12-06.2 (owner 2026-12-06 19h): a C prime candidate has only the MMLU line: MMLU missing -> MMLU; MMLU
        passes -> final, with no GSM8K and no TriviaQA record (never GSM or TRIV)."""
        for cid, v in zip(CANDS, [2, 5, 0, 0, 0, 3, 0, 0]):
            scores(self.t, cid, v)
        self.assertEqual(self.decision(), 'MMLU 3:0.5')
        self.t.count("C_L3_s0.50", "mmlu7021", 150)
        for k in ('triv_scores', 'gsm1319'):
            self.assertFalse(os.path.exists(os.path.join(self.out, 'records', MODEL, 'C_L3_s0.50', k + '.json')))
        self.assertEqual(self.decision(), 'FINAL C_L3_s0.50')

    def test_final(self):
        for cid, v in zip(CANDS, [2, 5, 0, 0, 0, 3, 0, 0]):
            scores(self.t, cid, v)
        self.t.lines("C_L3_s0.50", *OUT)
        self.assertEqual(self.decision(), 'FINAL C_L3_s1.50')
        self.t.lines("C_L3_s0.50", *QUALIFIED)
        self.assertEqual(self.decision(), 'FINAL C_L3_s0.50')

    def test_stuck_when_c_pick_not_final(self):
        os.remove(os.path.join(self.out, 'records', MODEL, 'C_L2_s1.00', 'mmlu7021.json'))
        d = self.decision()
        self.assertTrue(d.startswith('STUCK sel_cprime pick exit 2: REFUSED: the C pick of toy is not final'), d)

    def test_refused_while_c_walk_active(self):
        os.makedirs(os.path.join(self.out, 'logs', '.walk_%s_C' % MODEL))
        code, out, err = self.walk()
        self.assertEqual(code, 2)
        self.assertEqual(out, '')
        self.assertIn('the C walk of %s is active' % MODEL, err)
        self.assertEqual(os.listdir(os.path.join(self.out, 'logs')), ['.walk_%s_C' % MODEL])

    def test_walk_stop_honoured(self):
        os.makedirs(os.path.join(self.out, 'logs'))
        open(os.path.join(self.out, 'logs', 'WALK_STOP'), 'w').close()
        code, out, err = self.walk()
        self.assertEqual(code, 3)
        self.assertIn('WALK_STOP present; stopping before round 1', out)

    def test_bad_overrides_refused(self):
        code, out, err = self.walk(extra_env={'SEL1203_OUT': '../out'})
        self.assertEqual(code, 2)
        self.assertIn('path override', err)


if __name__ == "__main__":
    unittest.main()
