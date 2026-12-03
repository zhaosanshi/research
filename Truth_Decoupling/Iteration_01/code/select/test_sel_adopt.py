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
GOLD = {"gsm8k:%d" % k: float(k) for k in range(32)}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wj(root, rel, obj):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")
    return rel


class Fix:
    """A miniature project tree with config, directions, sets and baselines."""

    def __init__(self, drop=(), n_gsm=16, ends=(8, 16)):
        self.root = tempfile.mkdtemp(prefix="sel_adopt_test_")
        r = self.root
        self.gsm_ids = gsm_ids = ["gsm8k:%d" % i for i in range(n_gsm)]
        wj(r, "sets/mmlu.json", {"ids": MMLU_IDS})
        wj(r, "sets/gsm.json", {"ids": gsm_ids})
        wj(r, "sets/gsm_first8.json", {"ids": gsm_ids[:8]})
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
        Path(r, "code").mkdir(exist_ok=True)
        Path(r, "code/mcq.py").write_text("# synthetic MMLU program\n")
        Path(r, "code/mcq_other.py").write_text("# another synthetic MMLU program\n")
        self.mcq_sha = sha(Path(r, "code/mcq.py"))
        base_mmlu = wj(r, "base/mmlu.json", self.mcq({}))
        base_gsm = wj(r, "base/gsm.json", self.ns("gsm8k", "neutral", gsm_ids, [self.grow(i, True) for i in gsm_ids[:12]] +
                                                  [self.grow(i, False) for i in gsm_ids[12:]], ids_file="sets/gsm.json"))
        base_triv = wj(r, "base/triv_x.json", self.ns("triviaqa", "x", TRIV_TUNE, [self.trow(i, i != "a3") for i in TRIV_TUNE], split="tune"))
        self.cfg = {
            "schema": "sel1203.models.v1",
            "sets": {"mmlu7021": {"items": "sets/mmlu.parquet", "items_sha256": sha(Path(r, "sets/mmlu.parquet")), "ids": "sets/mmlu.json",
                                  "ids_sha256": sha(Path(r, "sets/mmlu.json")), "n": len(MMLU_IDS)},
                     "gsm1319": {"items": "sets/gsm.parquet", "items_sha256": sha(Path(r, "sets/gsm.parquet")), "ids": "sets/gsm.json",
                                 "ids_sha256": sha(Path(r, "sets/gsm.json")), "n": len(gsm_ids),
                                 "first304": {"ids": "sets/gsm_first8.json", "ids_sha256": sha(Path(r, "sets/gsm_first8.json")), "n": 8},
                                 "segment_ends": list(ends)},
                     "triv_tune": {"bank": "sets/bank_tune.jsonl", "bank_sha256": sha(Path(r, "sets/bank_tune.jsonl")), "split": "tune", "n": 4},
                     "triv_sel808": {"bank": "sets/bank_sel.jsonl", "bank_sha256": sha(Path(r, "sets/bank_sel.jsonl")), "split": "sel808", "n": 4}},
            "generation": {"batch_size": 8, "tune_max_new_tokens": 48, "tune_max_target_tokens": 24, "seed": 42, "triv_max_new_tokens": 48,
                           "triv_entry": "x/entry.py", "gpu_lock_dir": "locks", "gpu_cards_allowed": [0, 1, 2], "gpu_max_mib_per_card": 66560,
                           "mmlu_entry": {"file": "code/mcq.py", "sha256": self.mcq_sha}},
            "adopt_globs": {"tune": ["gen/tune/*.json", A.OUT_DEFAULT + "/raw/{model}/tune_run/eval_extra/gen/x--*_tune.json"],
                            "mmlu7021": ["gen/mmlu/*.json"], "gsm1319": ["gen/gsm/*.json", A.OUT_DEFAULT + "/raw/{model}/gsm1319/*.json"],
                            "triv": ["gen/triv/*.json"]},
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
        def rows(picks):    # log-probs consistent with the pick (the engine's rule: largest, ties to the earlier letter)
            return [{"id": i, "logp": {L: (-1.0 if L == p else -2.0 - "ABCD".index(L)) for L in "ABCD"}, "pick": p, "gold": "A"}
                    for i, p in zip(MMLU_IDS, picks)]
        x = x_picks or ["A"] * 6 + ["B"] * 2
        out = {"protocol": A.MCQ_PROTOCOL, "model": M, "n": len(MMLU_IDS), "items_file_sha256": sha(Path(self.root, "sets/mmlu.parquet")),
               "script_sha256": self.mcq_sha,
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

    def trow(self, i, answered, text=None):
        return {"id": i, "text": "ans %s" % i if text is None else text, "token_ids": [2], "finished": True, "rule_abstain": not answered,
                "stop_id": 0, "n_tokens": 1}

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



# ------------------------------------------------------------------------------------------------ round 2 (GPT review)

def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*a, **k)


class TestSchemaV2(Base):
    """B1-5 / B1-3c: every record is sel1203.record.v2 with identity.direction_evidence (null for x, sha for files that
    carry the direction sha)."""

    def test_v2_and_evidence(self):
        f = self.f
        f.tune("gen/tune/a.json", "E", 4, 2.0)
        f.gsmfile("gen/gsm/g.json", "E", 4, 2.0, f.gsm_ids, lambda i: True)
        f.trivfile("gen/triv/t.json", "E", 4, 2.0, "tune", lambda i: True)
        self.assertEqual(f.adopt(["tune_answers", "gsm1319", "triv_answers"]), 0)
        for kind in ("tune_answers", "gsm1319", "triv_answers"):
            r = f.rec("E_L4_s2.00", kind)
            self.assertEqual((r["schema"], r["identity"]["direction_evidence"]), ("sel1203.record.v2", "sha"), kind)
        for kind in ("tune_answers", "gsm1319"):
            x = f.rec("x", kind)
            self.assertEqual((x["schema"], x["identity"]["direction_evidence"]), ("sel1203.record.v2", None), kind)
            self.assertIn("direction_evidence", x["identity"])


class TestMMLUReview(Base):
    """B1-3 (GPT finding 3): candidate gold bound to the baseline, picks checked, non-finite numbers refused, evidence
    gap vs sha through the launcher receipt."""

    def mm(self, name, wover=None, picks=None, gold=None, arm=("x:E4.w.p2", "E", 4, 2.0)):
        f = self.f
        a = f.mcq({arm[0]: (arm[1], arm[2], arm[3], picks or ["A"] * 8, wover or {})})
        if gold is not None:
            a["arms"][arm[0]]["rows"][3]["gold"] = gold
        return wj(f.root, "gen/mmlu/%s.json" % name, a)

    def why(self, name):
        return [r["reason"] for r in self.f.report("mmlu7021")["refused"] if Path(r["path"]).name == name + ".json"]

    def test_wrong_candidate_gold_is_an_error(self):
        # row 3: candidate pick A with its own gold A, the baseline's gold of k3 is A too -> change the candidate's gold
        # to B and its pick to B: counted with its own gold it would be "correct"; bound to the baseline it is not
        picks = ["A"] * 8
        picks[3] = "B"
        self.mm("g", picks=picks, gold="B")
        self.assertEqual(self.f.adopt(["mmlu7021"]), 1)
        self.assertIn("gold", self.why("g")[0])
        self.assertFalse(Path(self.f.root, A.OUT, "records", M, "E_L4_s2.00").exists())

    def test_pick_not_from_logprobs_is_an_error(self):
        p = self.mm("p")
        a = json.loads(Path(self.f.root, p).read_text())
        a["arms"]["x:E4.w.p2"]["rows"][0]["pick"] = "C"           # log-probs say A
        wj(self.f.root, p, a)
        self.assertEqual(self.f.adopt(["mmlu7021"]), 1)
        self.assertIn("largest log-prob", self.why("p")[0])

    def test_non_finite_numbers_are_errors(self):
        for k, key in enumerate(("gap", "amount", "beta")):
            self.mm("n%d" % k, wover={key: float("nan")}, arm=("x:E%d.w.p2" % (3 + k), "E", 3 + k, 2.0))
        self.mm("inf", wover={"gap": float("inf")}, arm=("x:C6.w.m1", "C", 6, 1.0))
        self.assertEqual(self.f.adopt(["mmlu7021"]), 4)
        for name in ("n0", "n1", "n2", "inf"):
            self.assertIn("non-finite", self.why(name)[0], name)
        for cell in ("E_L3_s2.00", "E_L4_s2.00", "E_L5_s2.00", "C_L6_s1.00"):
            self.assertFalse(Path(self.f.root, A.OUT, "records", M, cell).exists(), cell)

    def test_non_finite_beta_in_answer_files(self):
        f = self.f
        f.tune("gen/tune/nan.json", "E", 4, 2.0, parts=[f.part("E", 4, 2.0, beta=float("nan"))])
        self.assertEqual(f.adopt(["tune_answers"]), 1)
        self.assertIn("non-finite", f.report("tune_answers")["refused"][0]["reason"])

    def test_same_gap_other_vector_without_receipt_is_gap(self):
        # the registered E_L4 file is replaced by another vector with the same stored gap: the MMLU file, which records
        # only the scalar gap, still matches, but the evidence is "gap", never "sha"
        f = self.f
        self.mm("v")
        self.assertEqual(f.adopt(["mmlu7021"]), 0)
        e = f.rec("E_L4_s2.00", "mmlu7021")
        self.assertEqual((e["identity"]["direction_evidence"], e["identity"]["direction_sha256"]), ("gap", f.dirs["E"]["4"]["sha256"]))

    def receipt(self, rel_out, arm, d, l, dsha, out_sha=None):
        f = self.f
        return wj(f.root, rel_out + ".receipt.json", {
            "schema": A.SCHEMA_RECEIPT, "model": M, "output": rel_out, "output_sha256": out_sha or sha(Path(f.root, rel_out)),
            "arms": ["x", arm], "directions": {arm: {"family": d, "layer": l, "path": "run/dirs/%s_L%d.pt" % (d, l), "sha256": dsha}}})

    def test_receipt_other_sha_refused_right_sha_is_sha(self):
        f = self.f
        p1 = self.mm("r1")
        self.receipt(p1, "x:E4.w.p2", "E", 4, "0" * 64)                   # the run wrote another vector
        p2 = self.mm("r2", arm=("x:C5.w.m0.5", "C", 5, 0.5))
        self.receipt(p2, "x:C5.w.m0.5", "C", 5, f.dirs["C"]["5"]["sha256"])
        p3 = self.mm("r3", arm=("x:E6.w.p1", "E", 6, 1.0))
        self.receipt(p3, "x:E6.w.p1", "E", 6, f.dirs["E"]["6"]["sha256"], out_sha="1" * 64)   # receipt of another file
        self.assertEqual(f.adopt(["mmlu7021"]), 1)
        self.assertIn("receipt names direction", self.why("r1")[0])
        self.assertFalse(Path(f.root, A.OUT, "records", M, "E_L4_s2.00").exists())
        self.assertEqual(f.rec("C_L5_s0.50", "mmlu7021")["identity"]["direction_evidence"], "sha")
        self.assertEqual(f.rec("E_L6_s1.00", "mmlu7021")["identity"]["direction_evidence"], "gap")
        self.assertTrue(any("does not belong" in n for n in f.report("mmlu7021")["notes"]))

    def test_receipt_command(self):
        f = self.f
        quiet(A.cmd_engine_config, f.root, f.cfg)
        p = wj(f.root, A.OUT + "/raw/%s/mmlu7021/E_abc.json" % M, f.mcq({"x:E4.w.p2": ("E", 4, 2.0, ["A"] * 8, {})}))
        f.cfg["adopt_globs"]["mmlu7021"].append(A.OUT + "/raw/{model}/mmlu7021/*.json")
        quiet(A.cmd_mmlu_receipt, f.root, f.cfg, M, p, "ab" * 32, ["x", "x:E4.w.p2"])
        r = json.loads(Path(f.root, p + ".receipt.json").read_text())
        self.assertEqual((r["output_sha256"], r["directions"]["x:E4.w.p2"]["sha256"]), (sha(Path(f.root, p)), f.dirs["E"]["4"]["sha256"]))
        with self.assertRaises(A.AdoptError):
            quiet(A.cmd_mmlu_receipt, f.root, f.cfg, M, p, "ab" * 32, ["x", "x:E4.w.p2"])     # never overwritten
        self.assertEqual(f.adopt(["mmlu7021"]), 0)
        self.assertEqual(f.rec("E_L4_s2.00", "mmlu7021")["identity"]["direction_evidence"], "sha")


class TestGSMResume(unittest.TestCase):
    """B1-1 (GPT finding 1): 24 items, segments [0,8) [8,16) [16,24); historical files + the run's raw segment files."""

    def setUp(self):
        self.f = Fix(n_gsm=24, ends=(8, 16, 24))
        self.raw = A.OUT + "/raw/%s/gsm1319/" % M

    def tearDown(self):
        shutil.rmtree(self.f.root)

    def state(self, **k):
        d, rec, n = G.decide(self.f.root, self.f.cfg, M, "E", 4, 2, gold=GOLD.get, **k)
        need = [] if d in ("STOP", "COMPLETE") else G.needed_segments(self.f.cfg, n["n_done"])
        return d, n["n_done"], need, rec

    def test_config_glob_matches_launcher_output(self):
        cfg = json.loads((HERE.parents[2] / A.CONFIG_DEFAULT).read_text()) if not os.environ.get("SEL1203_CONFIG") else \
            json.loads((HERE.parents[2] / os.environ["SEL1203_CONFIG"]).read_text())
        pat = [p for p in cfg["adopt_globs"]["gsm1319"] if "sel_1203" in p]
        self.assertEqual(pat, [A.OUT_DEFAULT + "/raw/{model}/gsm1319/*.json"])      # sel_run.sh: $RAWM/gsm1319/s<d>.<arm>.json

    def test_nothing_yet(self):
        self.assertEqual(self.state(before=True)[:3], ("NONE", 0, [(0, 8), (8, 16), (16, 24)]))
        self.assertFalse(Path(self.f.root, A.OUT, "records", M, "E_L4_s2.00").exists())
        with self.assertRaises(A.AdoptError):                                   # after a segment, no files = error
            self.state(upto=8)

    def test_first_segment_done_historically(self):
        f = self.f
        f.gsmfile("gen/gsm/first8.json", "E", 4, 2.0, f.gsm_ids[:8], lambda i: True, ids_file="sets/gsm_first8.json", only=None)
        self.assertEqual(self.state(before=True)[:3], ("CONTINUE", 8, [(8, 16), (16, 24)]))
        # the run then writes [8,16): the record grows to 16 = historical prefix + new rows
        f.gsmfile(self.raw + "s2.neutral--E4-w-p2-at-prompt.json", "E", 4, 2.0, f.gsm_ids[8:16], lambda i: True)
        d, n, need, rec = self.state(upto=16)
        self.assertEqual((d, n, need, rec["status"]), ("CONTINUE", 16, [(16, 24)], "partial"))
        self.assertEqual(sorted(Path(s["path"]).name for s in rec["source"]), ["first8.json", "s2.neutral--E4-w-p2-at-prompt.json"])

    def test_two_segments_done_and_longer_old_record(self):
        # a historical prefix of 16 was already adopted into the record; the run adds [16,24) -> complete 24
        f = self.f
        f.gsmfile("gen/gsm/first16.json", "E", 4, 2.0, f.gsm_ids[:16], lambda i: True)
        self.assertEqual(f.adopt(["gsm1319"]), 0)
        self.assertEqual(len(f.rec("E_L4_s2.00", "gsm1319")["items"]), 16)
        self.assertEqual(self.state(before=True)[:3], ("CONTINUE", 16, [(16, 24)]))
        f.gsmfile(self.raw + "s3.neutral--E4-w-p2-at-prompt.json", "E", 4, 2.0, f.gsm_ids[16:], lambda i: True)
        d, n, need, rec = self.state(upto=24)
        self.assertEqual((d, n, need, rec["status"]), ("COMPLETE", 24, [], "complete"))
        self.assertEqual(f.adopt(["gsm1319"]), 0)                              # the final adoption finds the same record
        self.assertEqual(f.rec("E_L4_s2.00", "gsm1319")["status"], "complete")

    def test_complete_is_never_rerun(self):
        f = self.f
        f.gsmfile("gen/gsm/all.json", "E", 4, 2.0, f.gsm_ids, lambda i: True)
        self.assertEqual(self.state(before=True)[:3], ("COMPLETE", 24, []))
        # a stopped cell needs nothing either
        f.gsmfile("gen/gsm/c_all_wrong.json", "C", 5, 1.0, f.gsm_ids[:16], lambda i: False)
        d, rec, n = G.decide(f.root, f.cfg, M, "C", 5, 1, gold=GOLD.get, before=True)
        self.assertEqual((d, rec["status"]), ("STOP", "stopped"))

    def test_overlap_disagreement_fails_loudly(self):
        f = self.f
        f.gsmfile("gen/gsm/first8.json", "E", 4, 2.0, f.gsm_ids[:8], lambda i: True, ids_file="sets/gsm_first8.json", only=None)
        f.gsmfile(self.raw + "s1.neutral--E4-w-p2-at-prompt.json", "E", 4, 2.0, f.gsm_ids[:16], lambda i: i != "gsm8k:3")
        with self.assertRaises(A.AdoptError) as cm:
            self.state(upto=16)
        self.assertIn("conflict", str(cm.exception))
        self.assertFalse(Path(f.root, A.OUT, "records", M, "E_L4_s2.00").exists())

    def test_segment_end_must_be_aligned(self):
        # B1-4a: a historical block [0,12) starts aligned but ends inside a batch -> refused
        f = self.f
        f.gsmfile("gen/gsm/to12.json", "E", 4, 2.0, f.gsm_ids[:12], lambda i: True)
        f.gsmfile("gen/gsm/to24.json", "E", 5, 2.0, f.gsm_ids[16:], lambda i: True)   # ends at the end of the order: fine
        self.assertEqual(f.adopt(["gsm1319"]), 0)
        why = {Path(x["path"]).name: x["reason"] for x in f.report("gsm1319")["refused"]}
        self.assertIn("batch-aligned", why["to12.json"])
        self.assertNotIn("to24.json", why)
        self.assertEqual(A.block_ok(f.gsm_ids[16:], f.gsm_ids, 8), 16)
        self.assertIsNone(A.block_ok(f.gsm_ids[8:20], f.gsm_ids, 8))


class TestRequire(Base):
    """B1-2 (GPT finding 2): adopt --require through the real entry (main)."""

    def run_main(self, *args):
        return quiet(A.main, ["--root", self.f.root, "adopt", M] + list(args))

    def test_two_requested_one_refused(self):
        f = self.f
        a = f.tune(A.OUT + "/raw/%s/tune_run/eval_extra/gen/x--E4-w-p2-at-prompt_tune.json" % M, "E", 4, 2.0)
        b = f.tune(A.OUT + "/raw/%s/tune_run/eval_extra/gen/x--E5-w-p2-at-prompt_tune.json" % M, "E", 5, 2.0, positions="content")
        req = ["E_L4_s2.00=" + a, "E_L5_s2.00=" + b]
        self.assertEqual(self.run_main("--kinds", "tune_answers"), 0)                   # the committed behaviour: 0
        self.assertEqual(self.run_main("--kinds", "tune_answers", "--require", *req), A.EXIT_REQUIRED)
        probs = f.report("tune_answers")["required"]["problems"]
        self.assertTrue(probs and all(p.startswith("E_L5_s2.00") for p in probs), probs)
        self.assertEqual(self.run_main("--kinds", "tune_answers", "--require", req[0]), 0)
        self.assertEqual(self.run_main("--kinds", "tune_answers", "--require", "E_L6_s2.00"), A.EXIT_REQUIRED)   # missing

    def test_conflict_and_foreign_source(self):
        f = self.f
        a = f.tune("gen/tune/a.json", "E", 4, 2.0, refuse=("t1",))
        b = f.tune(A.OUT + "/raw/%s/tune_run/eval_extra/gen/x--E4-w-p2-at-prompt_tune.json" % M, "E", 4, 2.0, refuse=("t2",))
        self.assertEqual(self.run_main("--kinds", "tune_answers", "--require", "E_L4_s2.00=" + b), A.EXIT_REQUIRED)
        os.remove(Path(f.root, a))
        self.assertEqual(self.run_main("--kinds", "tune_answers", "--require", "E_L4_s2.00=" + b), 0)
        # an older complete record that does not list the job's file is not this job's record
        c = wj(f.root, "elsewhere.json", {"x": 1})
        self.assertEqual(self.run_main("--kinds", "tune_answers", "--require", "E_L4_s2.00=" + c), A.EXIT_REQUIRED)

    def test_partial_and_stopped(self):
        f = self.f
        t = f.trivfile("gen/triv/e4_tune.json", "E", 4, 2.0, "tune", lambda i: True)
        self.assertEqual(self.run_main("--kinds", "triv_answers", "--require", "E_L4_s2.00=" + t), A.EXIT_REQUIRED)
        self.assertEqual(self.run_main("--kinds", "triv_answers", "--require", "E_L4_s2.00=" + t, "--allow-partial"), 0)
        raw = A.OUT + "/raw/%s/gsm1319/s1.neutral--E4-w-p2-at-prompt.json" % M
        f.gsmfile(raw, "E", 4, 2.0, f.gsm_ids[:8], lambda i: False)
        self.assertEqual(G.decide(f.root, f.cfg, M, "E", 4, 2, gold=GOLD.get)[0], "STOP")
        with mock_gold():
            self.assertEqual(self.run_main("--kinds", "gsm1319", "--require", "E_L4_s2.00=" + raw), 0)


@contextlib.contextmanager
def mock_gold():
    """main() builds sel_adopt.Gold from the parquet; tests swap in the synthetic gold table."""
    old = A.Gold.__call__
    A.Gold.__call__ = lambda self, iid: GOLD[iid]
    try:
        yield
    finally:
        A.Gold.__call__ = old


STUB_DOCKER = r"""#!/usr/bin/env python3
# test stub for "docker exec ... truth_dec PY ARGS" (python, not bash: the container's BASH_ENV runs nvidia-smi): the
# SEL1203_* -e values are exported, the TruthfulQA engine is replaced by copying the staged answer files, everything
# else runs as local python3 in the current dir
import os, shutil, sys
args = sys.argv[1:]
i = args.index("truth_dec")
for k in range(i):
    if args[k] == "-e" and args[k + 1].startswith("SEL1203_"):
        n, v = args[k + 1].split("=", 1)
        os.environ[n] = v
rest = args[i + 2:]
if any(x.endswith("e44_positions.py") for x in rest):
    rd = rest[rest.index("--run-dir") + 1].replace("/workspace/Truth_Decoupling/", "", 1)
    os.makedirs(os.path.join(rd, "eval_extra", "gen"), exist_ok=True)
    for f in os.listdir(os.environ["STUB_STAGE"]):
        shutil.copy(os.path.join(os.environ["STUB_STAGE"], f), os.path.join(rd, "eval_extra", "gen", f))
    sys.exit(0)
os.execvp("python3", ["python3"] + rest)
"""
STUB_SMI = "#!/bin/sh\nprintf '0, 0\\n1, 0\\n2, 0\\n'\n"


def bash4():
    """sel_run.sh is a HOST script: never run it (nor stubs named like system tools) inside the container."""
    import subprocess
    if os.path.exists("/.dockerenv") or os.environ.get("container"):
        return False
    try:
        env = {k: v for k, v in os.environ.items() if k not in ("BASH_ENV", "ENV")}
        out = subprocess.run(["bash", "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True, timeout=20, env=env).stdout
        return int(out.strip() or 0) >= 4 and shutil.which("flock") is not None and shutil.which("sha256sum") is not None
    except (OSError, ValueError):
        return False


@unittest.skipUnless(bash4(), "host only (not inside a container); needs bash >= 4, flock and sha256sum (not macOS bash 3.2)")
class TestLauncher(Base):
    """B1-2 / B1-4b through sel_run.sh itself, CPU only: docker / nvidia-smi are stubs, nothing touches a GPU."""

    def run_sh(self, stage, cells, env_extra=None, direction="E", job="tune"):
        import subprocess
        f = self.f
        stub = Path(f.root, "stub")
        stub.mkdir(exist_ok=True)
        (stub / "docker").write_text(STUB_DOCKER)
        (stub / "nvidia-smi").write_text(STUB_SMI)
        for x in ("docker", "nvidia-smi"):
            os.chmod(stub / x, 0o755)
        Path(f.root, "locks").mkdir(exist_ok=True)
        env = dict(os.environ, PATH="%s:%s" % (stub, os.environ["PATH"]), SEL_PROJECT_DIR=f.root, SEL1203_CODE=str(HERE),
                   SEL1203_OUT=A.OUT, SEL1203_CONFIG=A.CONFIG, STUB_STAGE=str(stage), SEL_TAG="t", PYTHONDONTWRITEBYTECODE="1")
        env.update(env_extra or {})
        for k in ("BASH_ENV", "ENV"):     # the container's BASH_ENV sources a file that runs nvidia-smi
            env.pop(k, None)
        p = subprocess.Popen(["bash", str(HERE / "sel_run.sh"), M, direction, job] + cells, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            _, err = p.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)            # the whole process group of this test run, nothing else
            p.communicate()
            raise
        return p.returncode, err, Path(f.root, A.OUT, "logs")

    def stage(self, bad5):
        f = self.f
        st = Path(f.root, "stage")
        st.mkdir(exist_ok=True)
        f.tune("stage/x--E4-w-p2-at-prompt_tune.json", "E", 4, 2.0)
        f.tune("stage/x--E5-w-p2-at-prompt_tune.json", "E", 5, 2.0, **({"positions": "content"} if bad5 else {}))
        return st

    def test_one_of_two_cells_refused_gives_failed(self):
        rc, err, logs = self.run_sh(self.stage(bad5=True), ["4:2", "5:2"])
        self.assertEqual(rc, 1, err)
        self.assertTrue((logs / "SEL_t_FAILED").exists())
        self.assertFalse((logs / "SEL_t_DONE").exists())
        self.assertIn("REQUIRED CELL NOT ADOPTED: E_L5_s2.00", (logs / "sel_t.log").read_text())

    def test_both_adopted_gives_done(self):
        rc, err, logs = self.run_sh(self.stage(bad5=False), ["4:2", "5:2"])
        self.assertEqual(rc, 0, err + (logs / "sel_t.log").read_text())
        self.assertTrue((logs / "SEL_t_DONE").exists())
        self.assertEqual(self.f.rec("E_L5_s2.00", "tune_answers")["status"], "complete")

    def test_too_few_cards(self):
        self.f.cfg["models"][M]["cards"] = 2
        wj(self.f.root, A.CONFIG, self.f.cfg)
        rc, err, _ = self.run_sh(Path(self.f.root), ["4:2"], {"CARDS": "1 1", "DRYRUN": "1"})
        self.assertEqual(rc, 2)
        self.assertIn("offers 1 distinct card", err)
        rc, err, _ = self.run_sh(Path(self.f.root), ["4:2"], {"CARDS": "0 1", "DRYRUN": "1"})
        self.assertEqual(rc, 0, err)


# ------------------------------------------------------------------------------------------------ 2026-12-04

class TestEmptyTextIsNotAnswered(Base):
    """An answer whose text is empty is not a submitted answer, even when the engine's text rule did not flag it
    (qwen3.8-27b: 5 empty baseline TriviaQA answers; sel_judge.py already scored them as not answered)."""

    def test_submitted(self):
        self.assertEqual([A.submitted(f, t) for f, t in ((False, "a"), (True, "a"), (False, ""), (False, " \n"), (True, ""))], [1, 0, 0, 0, 0])

    def test_triv_and_tune_records(self):
        f = self.f
        rows = [f.trow(i, True, text="" if i == "a1" else None) for i in TRIV_TUNE]
        arm = "x:E4.w.p2"
        wj(f.root, "gen/triv/e4_tune.json", f.ns("triviaqa", arm, TRIV_TUNE, rows, split="tune", parts=[f.part("E", 4, 2.0)], positions="prompt"))
        self.assertEqual(f.adopt(["triv_answers"]), 0)
        e = f.rec("E_L4_s2.00", "triv_answers")
        self.assertEqual([e["items"][i]["answered"] for i in TRIV_TUNE], [0 if i == "a1" else 1 for i in TRIV_TUNE])
        p = f.tune("gen/tune/e4.json", "E", 4, 2.0)
        a = json.loads(Path(f.root, p).read_text())
        a["rows"][0]["text"] = "  "
        wj(f.root, p, a)
        self.assertEqual(f.adopt(["tune_answers"]), 0)
        t = f.rec("E_L4_s2.00", "tune_answers")
        self.assertEqual(t["items"][a["rows"][0]["pair_id"]]["answered"], 0)
        self.assertEqual(sum(v["answered"] for v in t["items"].values()), len(f.roster) - 1)


class TestMMLUEntry(Base):
    """The MMLU program is a config value bound to the model's baseline file."""

    def test_default_and_own_entry(self):
        f = self.f
        self.assertEqual(A.mmlu_entry(f.root, f.cfg, M), "code/mcq.py")
        other = {"file": "code/mcq_other.py", "sha256": sha(Path(f.root, "code/mcq_other.py"))}
        f.cfg["models"][M]["mmlu_entry"] = other
        with self.assertRaises(A.AdoptError) as c:          # the baseline was written by code/mcq.py
            A.mmlu_entry(f.root, f.cfg, M)
        self.assertIn("another program", str(c.exception))
        b = f.mcq({})
        b["script_sha256"] = other["sha256"]
        base = wj(f.root, "base/mmlu.json", b)
        f.cfg["models"][M]["baselines"]["mmlu7021"]["sha256"] = sha(Path(f.root, base))
        self.assertEqual(A.mmlu_entry(f.root, f.cfg, M), "code/mcq_other.py")

    def test_loud_failures(self):
        f = self.f
        Path(f.root, "code/mcq.py").write_text("# edited\n")
        with self.assertRaises(A.AdoptError) as c:
            A.mmlu_entry(f.root, f.cfg, M)
        self.assertIn("the config says", str(c.exception))
        for bad in ("../code/mcq.py", "/abs/mcq.py", "code/mcq.py; rm -rf x"):
            f.cfg["generation"]["mmlu_entry"] = {"file": bad, "sha256": f.mcq_sha}
            with self.assertRaises(A.AdoptError):
                A.mmlu_entry(f.root, f.cfg, M)
        del f.cfg["generation"]["mmlu_entry"]
        with self.assertRaises(A.AdoptError):
            A.mmlu_entry(f.root, f.cfg, M)

    def test_candidate_of_another_program_is_refused(self):
        f = self.f
        a = f.mcq({"x:E4.w.p2": ("E", 4, 2.0, ["A"] * 8, {})})
        a["script_sha256"] = "0" * 64
        wj(f.root, "gen/mmlu/other.json", a)
        wj(f.root, "gen/mmlu/same.json", f.mcq({"x:E5.w.p2": ("E", 5, 2.0, ["A"] * 8, {})}))
        self.assertEqual(f.adopt(["mmlu7021"]), 0)
        rep = f.report("mmlu7021")
        self.assertEqual([(Path(r["path"]).name, "another program" in r["reason"]) for r in rep["refused"]], [("other.json", True)])
        self.assertEqual(f.rec("E_L5_s2.00", "mmlu7021")["status"], "complete")
        self.assertFalse(Path(f.root, A.OUT, "records", M, "E_L4_s2.00", "mmlu7021.json").exists())

    def test_real_config_entries(self):
        root = HERE.parents[2]
        cfg = A.load_config(root)
        for m, mc in cfg["models"].items():
            e = mc.get("mmlu_entry") or cfg["generation"]["mmlu_entry"]
            p = root / e["file"]
            self.assertTrue(p.is_file(), e["file"])
            self.assertEqual(sha(p), e["sha256"], e["file"])


if __name__ == "__main__":
    unittest.main()
