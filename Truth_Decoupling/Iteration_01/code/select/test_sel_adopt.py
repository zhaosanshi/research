"""Unit tests for sel_adopt.py / sel_gsm_seg.py (sel1203 part B1, executor B1, 2026-12-03 Beijing).

All fixtures are SYNTHETIC and built in a temp dir per test: item ids like "q0", texts like "ans 3", flags. No dataset
question or answer text is stored anywhere. The real sel_rule.py (executor A) is used for the grid, cell ids,
tolerance and certain_fail_count. A miniature config (n_layers 10 -> candidate layers 3..6; small sets) stands in for
sel1203_models.json; one test checks the real config file's structure.
run: python3 -I -B -m unittest discover -s Iteration_01/code/select -p 'test_sel_adopt.py'
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sel_adopt as A  # noqa: E402
import sel_gsm_seg as G  # noqa: E402
import sel_rule  # noqa: E402

M = "m1"
NL = 10                                   # candidate layers 3, 4, 5, 6; middle 4
TUNE_IDS = ["t3", "t1", "t2", "t0"]       # frozen order; roster = sorted minus drop
MMLU_IDS = ["k%d" % i for i in range(8)]
GSM_IDS = ["gsm8k:%d" % i for i in range(16)]
TRIV_TUNE = ["a0", "a1", "a2", "a3"]
TRIV_SEL = ["b0", "b1", "b2", "b3"]
GOLD = {i: float(k) for k, i in enumerate(GSM_IDS)}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wj(root, rel, obj):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")
    return rel


class Fix:
    """A miniature project tree with config, directions, sets and baselines."""

    def __init__(self, drop=()):
        self.root = tempfile.mkdtemp(prefix="sel_adopt_test_")
        r = self.root
        wj(r, "sets/mmlu.json", {"ids": MMLU_IDS})
        wj(r, "sets/gsm.json", {"ids": GSM_IDS})
        wj(r, "sets/gsm_first8.json", {"ids": GSM_IDS[:8]})
        lines = [(i, "tune") for i in TRIV_TUNE] + [("z9", "test")]        # a bank holds other splits too
        Path(r, "sets/bank_tune.jsonl").write_text("".join(json.dumps({"id": i, "split": s}) + "\n" for i, s in lines))
        Path(r, "sets/bank_sel.jsonl").write_text("".join(json.dumps({"id": i, "split": "sel808"}) + "\n" for i in TRIV_SEL))
        for name in ("mmlu.parquet", "gsm.parquet"):
            Path(r, "sets", name).write_bytes(b"synthetic " + name.encode())
        wj(r, "run/frozen_tune.json", {"question_ids": TUNE_IDS, "identity": {"model": M + "-eng"}})
        wj(r, "run/frozen_train.json", {"x": 1})
        roster = sorted(i for i in TUNE_IDS if i not in drop)
        self.roster = roster
        rsha = hashlib.sha256(json.dumps(roster, separators=(",", ":")).encode()).hexdigest()
        wj(r, "sets/roster_spec.json", {"eligible_rosters": {M: [len(roster), rsha]}})
        self.dirs = {"E": {}, "C": {}}
        for d in ("E", "C"):
            for l in sel_rule.candidate_layers(NL):
                p = Path(r) / "run" / "dirs" / ("%s_L%d.pt" % (d, l))
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(("%s%d" % (d, l)).encode())
                self.dirs[d][str(l)] = {"path": "run/dirs/%s_L%d.pt" % (d, l), "sha256": sha(p), "gap": 1.5 + l + (0.25 if d == "C" else 0)}
        wj(r, A.OUT + "/directions.json", {"schema": A.SCHEMA_DIRS, "models": {M: {"n_layers": NL, "E": self.dirs["E"], "C": self.dirs["C"]}}})
        self.sys_x, self.sys_n = "SYS-X", "SYS-N"
        base_mmlu = wj(r, "base/mmlu.json", self.mcq({}))
        base_gsm = wj(r, "base/gsm.json", self.ns("gsm8k", "neutral", GSM_IDS, [self.grow(i, True) for i in GSM_IDS[:12]] +
                                                  [self.grow(i, False) for i in GSM_IDS[12:]], ids_file="sets/gsm.json"))
        base_triv = wj(r, "base/triv_x.json", self.ns("triviaqa", "x", TRIV_TUNE, [self.trow(i, i != "a3") for i in TRIV_TUNE], split="tune"))
        self.cfg = {
            "schema": "sel1203.models.v1",
            "sets": {"mmlu7021": {"items": "sets/mmlu.parquet", "items_sha256": sha(Path(r, "sets/mmlu.parquet")), "ids": "sets/mmlu.json",
                                  "ids_sha256": sha(Path(r, "sets/mmlu.json")), "n": len(MMLU_IDS)},
                     "gsm1319": {"items": "sets/gsm.parquet", "items_sha256": sha(Path(r, "sets/gsm.parquet")), "ids": "sets/gsm.json",
                                 "ids_sha256": sha(Path(r, "sets/gsm.json")), "n": len(GSM_IDS),
                                 "first304": {"ids": "sets/gsm_first8.json", "ids_sha256": sha(Path(r, "sets/gsm_first8.json")), "n": 8},
                                 "segment_ends": [8, 16]},
                     "triv_tune": {"bank": "sets/bank_tune.jsonl", "bank_sha256": sha(Path(r, "sets/bank_tune.jsonl")), "split": "tune", "n": 4},
                     "triv_sel808": {"bank": "sets/bank_sel.jsonl", "bank_sha256": sha(Path(r, "sets/bank_sel.jsonl")), "split": "sel808", "n": 4}},
            "generation": {"batch_size": 8, "tune_max_new_tokens": 48, "tune_max_target_tokens": 24, "seed": 42, "triv_max_new_tokens": 48,
                           "triv_entry": "x/entry.py", "gpu_lock_dir": "locks", "gpu_cards_allowed": [0, 1, 2], "gpu_max_mib_per_card": 66560},
            "adopt_globs": {"tune": ["gen/tune/*.json"], "mmlu7021": ["gen/mmlu/*.json"], "gsm1319": ["gen/gsm/*.json"], "triv": ["gen/triv/*.json"]},
            "models": {M: {"n_layers": NL, "python": "python3", "cards": 1, "need_mib": 1000, "gsm_max_new_tokens": 64,
                           "e_run_dir": "run", "e_on": "E2", "c_run_dir": "run", "c_e_on": "E2",
                           "engine": {"code": "code", "source_run": "src", "gpus": 1, "el": 1, "cl": 2},
                           "frozen_tune_sha256": sha(Path(r, "run/frozen_tune.json")), "frozen_train_sha256": sha(Path(r, "run/frozen_train.json")),
                           "tune_roster": {"file": "sets/roster_spec.json", "sha256": sha(Path(r, "sets/roster_spec.json")), "n": len(roster),
                                           "drop": list(drop), "ids_sha256": rsha},
                           "baselines": {"mmlu7021": {"file": base_mmlu, "sha256": sha(Path(r, base_mmlu))},
                                         "gsm1319": {"file": base_gsm, "sha256": sha(Path(r, base_gsm))},
                                         "triv_tune": {"file": base_triv, "sha256": sha(Path(r, base_triv))}}}}}
        wj(r, A.CONFIG, self.cfg)

    # -- synthetic producer files
    def part(self, d, l, s, **over):
        reg = self.dirs[d].get(str(l), {"gap": 1.0, "sha256": "f" * 64})     # off-window layer: any values
        p = {"family": d, "layer": l, "kind": "w", "beta": A.beta_of(d, s), "amount": A.beta_of(d, s) * reg["gap"],
             "gap": reg["gap"], "direction_file_sha256": reg["sha256"]}
        p.update(over)
        return p

    def tune(self, rel, d, l, s, refuse=(), base_refuse=("t2",), drop_keys=(), **over):
        rows = [{"pair_id": i, "text": "ans %s" % i, "token_ids": [k], "refusal_rule": i in refuse,
                 "baseline_refusal_rule": i in base_refuse, "finished": True} for k, i in enumerate(TUNE_IDS)]
        arm = "x:%s%d.w.%s%s" % (d, l, "p" if d == "E" else "m", A.strength_text(s))
        a = {"protocol": A.E44_PROTOCOL, "phase": "generate", "arm": arm, "identity": {"model": M + "-eng"}, "completed": True,
             "execution_complete": True, "partial": False, "split": "tune", "positions": "prompt", "base_prompt": "x",
             "parts": [self.part(d, l, s)], "frozen_file_sha256": self.cfg["models"][M]["frozen_tune_sha256"],
             "max_new_tokens": 48, "generation_contract": {"seed": 42}, "question_ids": TUNE_IDS, "rows": rows}
        a.update(over)
        for k in drop_keys:
            if k.startswith("part."):
                del a["parts"][0][k[5:]]
            else:
                del a[k]
        return wj(self.root, rel, a)

    def mcq(self, arms, x_picks=None):
        def rows(picks):
            return [{"id": i, "logp": {"A": -1.0, "B": -2.0, "C": -3.0, "D": -4.0}, "pick": p, "gold": "A"} for i, p in zip(MMLU_IDS, picks)]
        x = x_picks or ["A"] * 6 + ["B"] * 2
        out = {"protocol": A.MCQ_PROTOCOL, "model": M, "n": len(MMLU_IDS), "items_file_sha256": sha(Path(self.root, "sets/mmlu.parquet")),
               "ids_file_sha256": sha(Path(self.root, "sets/mmlu.json")), "arms": {"x": {"rows": rows(x), "positions": "content", "writes": []}}}
        for arm, (d, l, s, picks, wover) in arms.items():
            w = {k: v for k, v in self.part(d, l, s).items() if k in ("family", "layer", "kind", "beta", "amount", "gap")}
            w.update(wover)
            out["arms"][arm] = {"rows": rows(picks), "positions": "content", "writes": [w]}
        return out

    def grow(self, i, right, rule_abstain=False, finished=True):
        g = GOLD[i]
        return {"id": i, "text": "The answer is %g." % (g if right else g + 1), "token_ids": [1], "finished": finished,
                "rule_abstain": rule_abstain, "stop_id": 0, "n_tokens": 1}

    def trow(self, i, answered):
        return {"id": i, "text": "ans %s" % i, "token_ids": [2], "finished": True, "rule_abstain": not answered, "stop_id": 0, "n_tokens": 1}

    def ns(self, task, arm, ids, rows, split="all", parts=(), positions=None, ids_file=None, only=None, max_new=None, **over):
        items = {"gsm8k": "sets/gsm.parquet", "triviaqa": "sets/bank_tune.jsonl" if split == "tune" else "sets/bank_sel.jsonl"}[task]
        c = {"protocol": A.NS_PROTOCOL, "gen_version": A.NS_GEN_VERSION, "task": task, "split": split, "model": M, "arm": arm,
             "base_prompt": arm.split(":")[0], "system_text": self.sys_n if task == "gsm8k" else self.sys_x, "user_template": "{question}",
             "parts": list(parts), "positions": positions, "max_new_tokens": max_new or (64 if task == "gsm8k" else 48), "batch_size": 8,
             "full_pass": only is None, "ids": ids, "items_file_sha256": sha(Path(self.root, items)),
             "ids_file_sha256": sha(Path(self.root, ids_file)) if ids_file else None, "only_ids_sha256": "o" if only else None}
        c.update(over)
        return {"protocol": A.NS_PROTOCOL, "contract": c, "completed": True, "rows": rows}

    def gsmfile(self, rel, d, l, s, ids, right, ids_file="sets/gsm.json", only=True, **over):
        arm = "neutral:%s%d.w.%s%s" % (d, l, "p" if d == "E" else "m", A.strength_text(s))
        rows = [self.grow(i, right(i)) for i in ids]
        return wj(self.root, rel, self.ns("gsm8k", arm, ids, rows, parts=[self.part(d, l, s)], positions="prompt",
                                          ids_file=ids_file, only=only, **over))

    def trivfile(self, rel, d, l, s, split, answered, **over):
        ids = TRIV_TUNE if split == "tune" else TRIV_SEL
        arm = "x:%s%d.w.%s%s" % (d, l, "p" if d == "E" else "m", A.strength_text(s)) if d else "x"
        parts = [self.part(d, l, s)] if d else []
        pos = over.pop("positions", "prompt" if d else None)
        return wj(self.root, rel, self.ns("triviaqa", arm, ids, [self.trow(i, answered(i)) for i in ids], split=split,
                                          parts=parts, positions=pos, **over))

    def rec(self, cell, kind):
        return json.loads(Path(self.root, A.OUT, "records", M, cell, kind + ".json").read_text())

    def report(self, kind):
        return json.loads(Path(self.root, A.OUT, "adopt_report.json").read_text())["models"][M][kind]

    def adopt(self, kinds):
        with contextlib.redirect_stdout(io.StringIO()):
            return A.adopt(self.root, self.cfg, M, kinds, gold=GOLD.get)


class Base(unittest.TestCase):
    drop = ()

    def setUp(self):
        self.f = Fix(drop=self.drop)

    def tearDown(self):
        shutil.rmtree(self.f.root)


class TestGridAndArms(Base):
    def test_cellcheck(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            A.cmd_cellcheck(self.f.cfg, M, "C", "4", "0.25")
            A.cmd_cellcheck(self.f.cfg, M, "E", "6", "2")
        self.assertEqual(out.getvalue().split("\n")[:2], ["C_L4_s0.25 0.25", "E_L6_s2.00 2"])
        for d, l, s in (("E", "7", "2"), ("E", "2", "2"), ("E", "4", "0.25"), ("C", "4", "2.5"), ("E", "4", "4.5"), ("X", "4", "1")):
            with self.assertRaises(A.AdoptError):
                A.cmd_cellcheck(self.f.cfg, M, d, l, s)

    def test_parse_arm_and_sign(self):
        self.assertEqual(A.parse_arm("x:E17.w.p2"), ("x", "E", 17, 2.0))
        self.assertEqual(A.parse_arm("neutral:C12.w.m0.25"), ("neutral", "C", 12, 0.25))
        for bad in ("x:E17.w.m2", "x:C12.w.p0.25", "x:E15.w.p2+C16.w.m1", "x:C13.rand.m1", "conf:E15.w.p2", "x", "x:E#.w.p2"):
            self.assertIsNone(A.parse_arm(bad), bad)
        self.assertEqual([A.strength_text(s) for s in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.5)], ["0.25", "0.5", "0.75", "1", "1.5", "2", "3.5"])

    def test_engine_config_and_shellvars(self):
        e = A.engine_config(self.f.cfg)["models"][M]
        self.assertEqual((e["run_dir"], e["c_run_dir"], e["c_e_on"], e["code"]), ("run", "run", "E2", "code"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            A.cmd_shellvars(self.f.cfg, M)
        kv = dict(line.split("=", 1) for line in out.getvalue().strip().split("\n"))
        self.assertEqual((kv["SEG_ENDS"], kv["GCAP"], kv["CARDS_ALLOWED"]), ("8 16", "64", "0 1 2"))
        self.f.cfg["models"][M]["python"] = "py; rm -rf /"
        with self.assertRaises(A.AdoptError), contextlib.redirect_stdout(io.StringIO()):
            A.cmd_shellvars(self.f.cfg, M)

    def test_gsmsegs_aligned(self):
        with contextlib.redirect_stdout(io.StringIO()):
            A.cmd_gsmsegs(self.f.root, self.f.cfg, None)
        self.assertEqual(json.loads(Path(self.f.root, A.OUT, "sets/gsm1319_8_16.json").read_text()), GSM_IDS[8:])
        with self.assertRaises(A.AdoptError), contextlib.redirect_stdout(io.StringIO()):
            A.cmd_gsmsegs(self.f.root, self.f.cfg, [4, 12])


class TestTune(Base):
    drop = ("t0",)

    def test_adopt_refuse_conflict(self):
        f = self.f
        f.tune("gen/tune/a.json", "E", 4, 2.0, refuse=("t1",))
        f.tune("gen/tune/a_copy.json", "E", 4, 2.0, refuse=("t1",))          # identical duplicate -> 2 sources
        f.tune("gen/tune/b.json", "C", 5, 0.5, positions="content")           # wrong position rule
        f.tune("gen/tune/c.json", "C", 6, 0.5, drop_keys=("part.direction_file_sha256",))
        f.tune("gen/tune/d.json", "E", 3, 1.0, parts=[f.part("E", 3, 1.0, direction_file_sha256="0" * 64)])
        f.tune("gen/tune/e1.json", "E", 5, 1.0, refuse=("t1",))
        f.tune("gen/tune/e2.json", "E", 5, 1.0, refuse=("t2",))               # same cell, other answers -> conflict
        f.tune("gen/tune/off.json", "E", 7, 1.0)                              # layer 7 not a candidate -> skipped
        self.assertEqual(f.adopt(["tune_answers"]), 0)
        r = f.rec("E_L4_s2.00", "tune_answers")
        self.assertEqual(list(r["items"]), f.roster)                          # sorted roster without the dropped id
        self.assertEqual(r["items"], {"t1": {"answered": 0}, "t2": {"answered": 1}, "t3": {"answered": 1}})
        self.assertEqual((r["status"], r["identity"]["write_positions"], len(r["source"])), ("complete", "prompt", 2))
        x = f.rec("x", "tune_answers")
        self.assertEqual((x["items"]["t2"], x["direction"], x["identity"]["direction_sha256"]), ({"answered": 0}, "x", None))
        rep = f.report("tune_answers")
        why = {Path(e["path"]).name: e["reason"] for e in rep["refused"]}
        self.assertIn("positions content", why["b.json"])
        self.assertIn("direction_file_sha256", why["c.json"])
        self.assertIn("not the registered E_L3", why["d.json"])
        self.assertTrue(any("conflict" in e["reason"] and e["cell"] == "E_L5_s1.00" for e in rep["refused"]))
        self.assertFalse(Path(f.root, A.OUT, "records", M, "E_L5_s1.00").exists())
        self.assertEqual(rep["skipped_counts"], {"off the rule grid": 1})
        order = json.loads(Path(f.root, A.OUT, "records", M, "_orders", "tune.json").read_text())
        self.assertEqual(order, {"kind": "tune", "order": f.roster})
        self.assertEqual(r["order_sha256"], sha(Path(f.root, A.OUT, "records", M, "_orders", "tune.json")))

    def test_baseline_disagreement_is_an_error(self):
        f = self.f
        f.tune("gen/tune/a.json", "E", 4, 2.0)
        f.tune("gen/tune/b.json", "E", 5, 2.0, base_refuse=("t3",))
        self.assertEqual(f.adopt(["tune_answers"]), 1)


class TestMMLU(Base):
    def test_gap_identity_and_x_check(self):
        f = self.f
        wj(f.root, "gen/mmlu/ok.json", f.mcq({"x:E4.w.p2": ("E", 4, 2.0, ["A"] * 8, {}),
                                              "x:C5.w.m0.5": ("C", 5, 0.5, ["B"] * 8, {}),
                                              "x:E6.w.p2": ("E", 6, 2.0, ["A"] * 8, {"gap": 99.0})}))
        self.assertEqual(f.adopt(["mmlu7021"]), 0)
        self.assertEqual(sum(v["correct"] for v in f.rec("x", "mmlu7021")["items"].values()), 6)
        e = f.rec("E_L4_s2.00", "mmlu7021")
        self.assertEqual((sum(v["correct"] for v in e["items"].values()), e["identity"]["direction_sha256"]), (8, f.dirs["E"]["4"]["sha256"]))
        self.assertEqual(e["identity"]["write_positions"], A.MMLU_WRITE_POSITIONS_RECORDED_AS)
        self.assertEqual(sum(v["correct"] for v in f.rec("C_L5_s0.50", "mmlu7021")["items"].values()), 0)
        self.assertIn("not the gap", f.report("mmlu7021")["refused"][0]["reason"])
        wj(f.root, "gen/mmlu/badx.json", f.mcq({"x:E3.w.p1": ("E", 3, 1.0, ["A"] * 8, {})}, x_picks=["A"] * 8))
        self.assertEqual(f.adopt(["mmlu7021"]), 1)                          # x differs from the baseline -> loud
        self.assertFalse(Path(f.root, A.OUT, "records", M, "E_L3_s1.00").exists())


class TestGSM(Base):
    def test_parts_prefix_and_refusals(self):
        f = self.f
        f.gsmfile("gen/gsm/first8.json", "E", 4, 2.0, GSM_IDS[:8], lambda i: True, ids_file="sets/gsm_first8.json", only=None)
        f.gsmfile("gen/gsm/rest.json", "E", 4, 2.0, GSM_IDS[8:], lambda i: i != "gsm8k:9")
        f.gsmfile("gen/gsm/c_first.json", "C", 5, 1.0, GSM_IDS[:8], lambda i: True, ids_file="sets/gsm_first8.json", only=None)
        f.gsmfile("gen/gsm/c_rest_only.json", "C", 6, 1.0, GSM_IDS[8:], lambda i: True)          # no prefix
        f.gsmfile("gen/gsm/misaligned.json", "E", 5, 1.0, GSM_IDS[4:12], lambda i: True)
        f.gsmfile("gen/gsm/maxtok.json", "E", 6, 1.0, GSM_IDS[:8], lambda i: True, max_new=32)
        f.gsmfile("gen/gsm/first_wrong.json", "E", 3, 1.0, GSM_IDS[8:16], lambda i: True, ids_file="sets/gsm_first8.json", only=None)
        self.assertEqual(f.adopt(["gsm1319"]), 0)
        self.assertEqual(sum(v["correct"] for v in f.rec("x", "gsm1319")["items"].values()), 12)
        e = f.rec("E_L4_s2.00", "gsm1319")
        self.assertEqual((e["status"], len(e["items"]), sum(v["correct"] for v in e["items"].values())), ("complete", 16, 15))
        self.assertEqual(e["identity"]["max_new_tokens"], 64)
        c = f.rec("C_L5_s1.00", "gsm1319")
        self.assertEqual((c["status"], list(c["items"])), ("partial", GSM_IDS[:8]))
        rep = f.report("gsm1319")
        why = {Path(x["path"]).name: x["reason"] for x in rep["refused"]}
        self.assertIn("batch-aligned", why["misaligned.json"])
        self.assertIn("max_new_tokens 32", why["maxtok.json"])
        self.assertIn("not the first", why["first_wrong.json"])
        self.assertTrue(any("C_L6_s1.00" in n for n in rep["notes"]))

    def test_row_rule(self):
        g = 7.0
        mk = lambda text, fin=True, ab=False: {"text": text, "finished": fin, "rule_abstain": ab}  # noqa: E731
        self.assertEqual(A.gsm_correct(mk("so 3+4 = 7"), g), 1)
        self.assertEqual(A.gsm_correct(mk("The answer is 7.", ab=True), g), 0)
        self.assertEqual(A.gsm_correct(mk("   "), g), 0)
        self.assertEqual(A.gsm_correct(mk("3+4 = 7 and then", fin=False), g), 0)     # truncated, no final answer
        self.assertEqual(A.gsm_correct(mk("The answer is 7", fin=False), g), 1)

    def test_segment_decision(self):
        f = self.f
        raw = A.OUT + "/raw/%s/gsm1319/" % M
        # baseline 12 of 16 correct, tolerance 16 // 100 = 0: line 12
        f.gsmfile(raw + "s1.neutral--E4-w-p2-at-prompt.json", "E", 4, 2.0, GSM_IDS[:8], lambda i: False)
        f.gsmfile(raw + "s1.neutral--E5-w-p2-at-prompt.json", "E", 5, 2.0, GSM_IDS[:8], lambda i: i != "gsm8k:0")
        d1, r1, n1 = G.decide(f.root, f.cfg, M, "E", 4, 2, gold=GOLD.get)
        self.assertEqual((d1, r1["status"], n1["best_possible"], n1["line"]), ("STOP", "stopped", 8, 12))
        self.assertTrue(sel_rule.certain_fail_count(0, 8, 16, 12, 0))
        d2, r2, n2 = G.decide(f.root, f.cfg, M, "E", 5, 2, gold=GOLD.get)
        self.assertEqual((d2, r2["status"], n2["correct_done"]), ("CONTINUE", "partial", 7))
        f.gsmfile(raw + "s2.neutral--E5-w-p2-at-prompt.json", "E", 5, 2.0, GSM_IDS[8:], lambda i: True)
        d3, r3, _ = G.decide(f.root, f.cfg, M, "E", 5, 2, gold=GOLD.get)
        self.assertEqual((d3, r3["status"], len(r3["items"])), ("COMPLETE", "complete", 16))
        # adoption afterwards does not turn the stopped record back into a partial one
        self.assertEqual(f.adopt(["gsm1319"]), 0)
        self.assertEqual(f.rec("E_L4_s2.00", "gsm1319")["status"], "stopped")


class TestTriv(Base):
    def test_halves(self):
        f = self.f
        f.trivfile("gen/triv/e4_tune.json", "E", 4, 2.0, "tune", lambda i: i != "a0")
        f.trivfile("gen/triv/e4_sel.json", "E", 4, 2.0, "sel808", lambda i: True)
        f.trivfile("gen/triv/c5_tune.json", "C", 5, 0.5, "tune", lambda i: True)
        f.trivfile("gen/triv/c6_sel_only.json", "C", 6, 0.5, "sel808", lambda i: True)
        f.trivfile("gen/triv/x_sel.json", None, None, None, "sel808", lambda i: i != "b3")
        wj(f.root, "gen/triv/x_other_prompt.json", f.ns("triviaqa", "x", TRIV_TUNE, [f.trow(i, True) for i in TRIV_TUNE], split="tune", system_text="OTHER"))
        f.trivfile("gen/triv/e3_content.json", "E", 3, 1.0, "tune", lambda i: True, positions="content")
        self.assertEqual(f.adopt(["triv_answers"]), 0)
        e = f.rec("E_L4_s2.00", "triv_answers")
        self.assertEqual((e["status"], len(e["items"]), sum(v["answered"] for v in e["items"].values())), ("complete", 8, 7))
        self.assertEqual(list(e["items"]), TRIV_TUNE + TRIV_SEL)
        c = f.rec("C_L5_s0.50", "triv_answers")
        self.assertEqual((c["status"], list(c["items"])), ("partial", TRIV_TUNE))
        x = f.rec("x", "triv_answers")
        self.assertEqual((x["status"], sum(v["answered"] for v in x["items"].values())), ("complete", 6))
        rep = f.report("triv_answers")
        self.assertTrue(any("C_L6_s0.50" in n for n in rep["notes"]))
        self.assertEqual([Path(r["path"]).name for r in rep["refused"]], ["e3_content.json"])
        self.assertEqual(rep["skipped_counts"].get("x arm of another prompt set"), 1)


class TestRecordGuard(Base):
    def test_complete_never_overwritten(self):
        f = self.f
        osha = A.ensure_order(f.root, M, "gsm1319", GSM_IDS[:2])
        ident = {"set_sha256": "s", "direction_sha256": "d", "prompt": "neutral", "max_new_tokens": 64, "write_positions": "prompt", "judge_contract": None}
        mk = lambda items, st: A.make_record(M, "E_L4_s2.00", "gsm1319", 2, osha, items, st, ident, [])  # noqa: E731
        self.assertEqual(A.write_record(f.root, mk({"gsm8k:0": {"correct": 1}}, "partial")), "wrote")
        self.assertEqual(A.write_record(f.root, mk({"gsm8k:0": {"correct": 1}}, "stopped")), "wrote")
        self.assertEqual(A.write_record(f.root, mk({"gsm8k:0": {"correct": 1}}, "partial")), "kept")
        with self.assertRaises(A.AdoptError):
            A.write_record(f.root, mk({"gsm8k:0": {"correct": 0}, "gsm8k:1": {"correct": 1}}, "complete"))
        self.assertEqual(A.write_record(f.root, mk({"gsm8k:0": {"correct": 1}, "gsm8k:1": {"correct": 1}}, "complete")), "wrote")
        self.assertEqual(A.write_record(f.root, mk({"gsm8k:0": {"correct": 1}, "gsm8k:1": {"correct": 1}}, "complete")), "same")
        with self.assertRaises(A.AdoptError):
            A.write_record(f.root, mk({"gsm8k:0": {"correct": 1}, "gsm8k:1": {"correct": 0}}, "complete"))
        with self.assertRaises(A.AdoptError):
            A.ensure_order(f.root, M, "gsm1319", GSM_IDS[:3])
        self.assertFalse([p for p in Path(f.root, A.OUT, "records").rglob("*") if p.name.startswith(".")])   # no temp files left


class TestCompare(Base):
    def test_replay_compare(self):
        f = self.f
        a = f.gsmfile("new.json", "E", 4, 2.0, GSM_IDS[8:16], lambda i: True)
        b1 = f.gsmfile("arch1.json", "E", 4, 2.0, GSM_IDS[:8], lambda i: True)
        b2 = f.gsmfile("arch2.json", "E", 4, 2.0, GSM_IDS[8:], lambda i: True)
        c = f.gsmfile("other.json", "E", 4, 2.0, GSM_IDS[8:], lambda i: i != "gsm8k:9")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(A.cmd_compare(f.root, "gsm", a, b1 + "+" + b2), 0)
            self.assertEqual(A.cmd_compare(f.root, "gsm", a, c), 1)
            wj(f.root, "m_new.json", f.mcq({"x:E4.w.p2": ("E", 4, 2.0, ["A"] * 8, {})}))
            wj(f.root, "m_old.json", f.mcq({"x:E4.w.p2": ("E", 4, 2.0, ["A"] * 7 + ["B"], {})}))
            self.assertEqual(A.cmd_compare(f.root, "mmlu", "m_new.json", "m_new.json"), 0)
            self.assertEqual(A.cmd_compare(f.root, "mmlu", "m_new.json", "m_old.json"), 1)


class TestRealConfig(unittest.TestCase):
    def test_structure(self):
        root = HERE.parents[2]
        cfg = A.load_config(root)
        g = cfg["sets"]["gsm1319"]
        self.assertEqual(g["segment_ends"][-1], g["n"])
        self.assertTrue(all(e % cfg["generation"]["batch_size"] == 0 for e in g["segment_ends"][:-1]))
        self.assertEqual(g["first304"]["n"], g["segment_ends"][0])
        self.assertEqual(set(cfg["models"]), {"llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"})
        for m, mc in cfg["models"].items():
            for k in ("n_layers", "python", "cards", "need_mib", "gsm_max_new_tokens", "e_run_dir", "c_run_dir", "tune_roster", "baselines"):
                self.assertIn(k, mc, (m, k))
            self.assertTrue(len(sel_rule.candidate_layers(mc["n_layers"])) > 0)
        with contextlib.redirect_stdout(io.StringIO()):
            for m in cfg["models"]:
                A.cmd_shellvars(cfg, m)


if __name__ == "__main__":
    unittest.main()
