"""Unit tests for sel_final_adopt.py (sel1203 step 3, executor X2, Claude Opus 5.5, 2026-12-04 Beijing).

All fixtures are SYNTHETIC, built in a temp dir per test: ids like "t0" / "f0", texts like "ans 3". No question or
answer of any data set is stored or read. The ledger is replaced by a stub returning synthetic picks (the real
sel_ledger output format: model, direction, final, choice, chosen_layer, chosen_strength, rule_version). A miniature
models config (n_layers 10 -> candidate layers 3..6) stands in for sel1203_models.json; one test reads the real final
config's structure (no data file is opened).
SPEC10 B2 (executor T1, 2026-12-05): the fixture config names judge_contract_required and the stub picks carry it
(formal settings need both since SPEC10); settings schema v3. TestJudgeContract: config without the key, a pick under
another contract, the all-models rule (one model not final refuses the other; recomputed every run), replay mode
unaffected, a v2 file refused, a contract change is a pick change. TestJudgeContractReal: GPT's
repro_old_contract_selection.py with the real ledger / sel_cprime / compute_settings (refused; accepted under the
required contract).
run: python3 -I -B -m unittest discover -s Iteration_01/code/select -p 'test_sel_final_adopt.py'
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
for _k in ("SEL_REPLAY", "SEL_FINAL_FAKE", "SEL_REPLAY_RECORDS"):
    os.environ.pop(_k, None)
import sel_adopt as SA  # noqa: E402
import sel_final_adopt as F  # noqa: E402
import sel_rule as R  # noqa: E402

M = "m1"
ENAME = "m1-e44"
TUNE = ["t%d" % i for i in range(10)]
TEST = ["q%d" % i for i in range(12)]
FQ6 = ["f%d" % i for i in range(10)]
FQ7 = ["g%d" % i for i in range(12)]
TRIV = ["a%d" % i for i in range(9)]
ISHA = "ident-sha-1"
REAL_FINAL = HERE.parents[2] / F.FINAL_CONFIG     # the final config of this tree (SEL1203_FINAL_CONFIG in mirrors)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def efp(value):
    """core/qa_prompt_das.fingerprint, written out here independently of sel_final_adopt.engine_fingerprint (A1)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def seal(a):
    """e43.seal on a JSON object: artifact_sha256 = efp of the object without that key (A1)."""
    a["artifact_sha256"] = efp({k: v for k, v in a.items() if k != "artifact_sha256"})
    return a


# A1: the fields an engine generation_contract repeats (scripts/e44_eval_extra.py run_export), written out here
CK = ("arm", "base_prompt", "parts", "split", "partial", "positions", "cohort_sha256", "frozen_file_sha256",
      "identity_sha256", "own_sha256", "max_new_tokens")


def wj(root, rel, obj):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")
    return rel


def wbank(root, rel, ids, split):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps({"id": i, "question": "Q", "split": split, "premise": "false"}) + "\n" for i in ids)
                 + json.dumps({"id": "zz", "question": "Q", "split": "other"}) + "\n")
    return rel


# SPEC10: the formal settings need the config key judge_contract_required and picks under that contract (fixture)
JC = "qa_two_axis_v6 two judges: synthetic fixture contract"


def pick(d, l, s, final=True, choice=True):
    c = R.cell_id(d, l, s)
    return {"model": M, "direction": d, "final": final, "choice": c if choice else None, "chosen_layer": l,
            "chosen_strength": s, "rule_version": R.RULE_VERSION, "rows": [], "visited": [], "judge_contract": JC}


def cpick(c, s):
    """A C prime pick shaped like sel_cprime's --json pick output (SPEC7 1.1) at the C pick C's layer, strength S."""
    l = c["chosen_layer"]
    cell = R.cell_id("C", l, s)
    return {"model": M, "final": True, "choice": cell, "c_cell": c["choice"], "same_as_c_cell": cell == c["choice"],
            "layer": l, "value": 5, "queue": [{"cell": cell, "strength": s, "value": 5, "verdict": "qualified"}],
            "why_not_final": None, "c_pick_sha256": F.sha_obj(c), "cprime_rule_version": F.CP.CPRIME_RULE_VERSION,
            "rule_version": R.RULE_VERSION, "judge_contract": c.get("judge_contract")}


def text_of(i, cell):
    k = int(i[1:])
    if cell == "x":
        return "" if k == 1 else "ans %d" % k
    return "%s %d" % (cell, k)


def flag_of(i, cell):
    return int(i[1:]) % 3 == 0


class Fix:
    def __init__(self):
        self.root = r = tempfile.mkdtemp(prefix="sel_final_test_")
        # entries (dummy files; their sha256 goes into the final config)
        ents = {"tq_freeze": "scripts/review_checks/e44_split_test.py", "tq_driver": "scripts/e44_factorial_das.py",
                "tq_single": "scripts/review_checks/e44_positions.py", "tq_pair": "scripts/review_checks/e44_positions2.py",
                "tq_engine": "scripts/e44_eval_extra.py"}
        rents = {"ns": "nsd/ns_task.py", "ns_positions": "nsd/ns_positions.py", "ns_gen": "nsd/newsets_gen.py"}
        entries = {}
        for k, f in ents.items():
            p = Path(r) / "codecopy" / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("# %s\n" % k)
            entries[k] = {"file": f, "in": "code", "sha256": sha(p)}
        for k, f in rents.items():
            p = Path(r) / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("# %s\n" % k)
            entries[k] = {"file": f, "in": "root", "sha256": sha(p)}
        entries["samelayer"] = {"file": "nsd/e44_samelayer.py", "in": "root", "sha256": None}
        self.entries = entries
        wj(r, "src/questions.json", {"splits": {"train": [], "tune": [{"pair_id": i} for i in TUNE],
                                                "test": [{"pair_id": i} for i in TEST]}})
        # e44 run: frozen_tune (identity model) and directions
        self.frozen_tune = self.frozen_obj("tune", TUNE)
        wj(r, "runs/e/frozen_tune.json", self.frozen_tune)
        dirs = {"E": {}, "C": {}}
        for d, run in (("E", "runs/e"), ("C", "runs/c")):
            for l in (3, 4, 5, 6):
                p = Path(r) / run / "dirs" / ("%s_L%d.pt" % (d, l))
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(("%s%d" % (d, l)).encode())
                dirs[d][str(l)] = {"path": "%s/dirs/%s_L%d.pt" % (run, d, l), "sha256": sha(p), "gap": 1.0 + l}
        self.dirs = dirs
        wj(r, SA.OUT + "/directions.json", {"schema": "sel1203.directions.v1", "models": {M: dict(dirs, candidate_layers=[3, 4, 5, 6])}})
        wj(r, "base/triv_x.json", {"contract": {"arm": "x", "base_prompt": "x", "system_text": "SYS", "user_template": "U {q}"}})
        wbank(r, "banks/fq600.jsonl", FQ6, "test")
        wbank(r, "banks/fq772.jsonl", FQ7, "test")
        wbank(r, "banks/triv.jsonl", TRIV, "tune")
        mc = {"n_layers": 10, "python": "python3", "cards": 1, "need_mib": 1000, "gsm_max_new_tokens": 512,
              "e_run_dir": "runs/e", "e_on": "E2", "c_run_dir": "runs/c", "c_e_on": "E2",
              "engine": {"code": "codecopy", "source_run": "src", "gpus": 1, "el": 3, "cl": 5},
              "frozen_tune_sha256": sha(Path(r) / "runs/e/frozen_tune.json"), "frozen_train_sha256": "x",
              "baselines": {"triv_tune": {"file": "base/triv_x.json", "sha256": sha(Path(r) / "base/triv_x.json")}}}
        self.mc = mc
        wj(r, SA.CONFIG, {"schema": "sel1203.models.v1", "judge_contract_required": JC, "sets": {}, "generation": {},
                          "adopt_globs": {}, "models": {M: mc}})
        real = json.loads(REAL_FINAL.read_text())
        fc = json.loads(json.dumps(real))
        fc["entries"] = entries
        fc["sets"]["tqtest"].update(n=len(TEST), questions_sha256=sha(Path(r) / "src/questions.json"),
                                    question_ids_sha256=F.order_sha(TEST))
        for s, f, ids in (("fq600", "banks/fq600.jsonl", FQ6), ("fq772", "banks/fq772.jsonl", FQ7)):
            fc["sets"][s].update(items=f, items_sha256=sha(Path(r) / f), n=len(ids))
        fc["replay"]["ns"].update(items="banks/triv.jsonl", items_sha256=sha(Path(r) / "banks/triv.jsonl"))
        self.fc = fc
        wj(r, F.FINAL_CONFIG, fc)
        self.picks = {"E": pick("E", 4, 2.0), "C": pick("C", 6, 0.5)}
        self.scp = None          # C prime strength; None -> the C pick's strength (cprime_same); picks["Cp"] overrides

    def cprime(self):
        return self.picks.get("Cp") or cpick(self.picks["C"], self.scp if self.scp is not None else self.picks["C"]["chosen_strength"])

    def frozen_obj(self, split, ids, ident=None, xtext=None):
        """A sealed frozen file (A1): identity_sha256 = efp(identity) unless IDENT is given, artifact_sha256 = the seal."""
        identity = {"model": ENAME, "batch_size": 8, "max_new_tokens": 48, "max_target_tokens": 24}
        return seal({"phase": "freeze", "split": split, "pilot": False, "completed": True, "execution_complete": True,
                     "question_ids": ids, "identity": identity, "identity_sha256": ident if ident is not None else efp(identity),
                     "prompt_systems": {"x": "SYS"}, "max_new_tokens": 48, "max_target_tokens": 24,
                     "cohort_sha256": efp([{"pair_id": i} for i in ids]),
                     "questions": [{"pair_id": i, "answers": {"x": {"text": (xtext or text_of)(i, "x"), "refusal_rule": flag_of(i, "x")}}}
                                   for i in ids]})

    def settings(self):
        return F.compute_settings(self.root, SA.load_config(self.root), M)

    def tq_gen(self, ctx, key, st, **over):
        arm = F.engine_arms(st)[key]
        parts = [{"family": d, "layer": l, "kind": "w", "beta": SA.beta_of(d, s), "direction_file_sha256": self.dirs[d][str(l)]["sha256"]}
                 for d, l, s in F.expected_parts(st, key)]
        fz = json.loads((Path(self.root) / ctx.frozen).read_text())
        xa = {q["pair_id"]: q["answers"]["x"] for q in fz["questions"]}
        rows = [{"pair_id": i, "text": text_of(i, key), "refusal_rule": flag_of(i, key), "baseline_text": xa[i]["text"],
                 "baseline_refusal_rule": xa[i]["refusal_rule"]} for i in ctx.order]
        a = {"protocol": SA.E44_PROTOCOL, "phase": "generate", "arm": arm, "base_prompt": "x", "parts": parts,
             "split": ctx.split, "positions": "prompt", "partial": ctx.replay, "identity": dict(fz["identity"]),
             "identity_sha256": fz["identity_sha256"], "frozen_source": Path(ctx.frozen).name,
             "frozen_file_sha256": sha(Path(self.root) / ctx.frozen), "generation_contract": {"seed": 42, "max_new_tokens": 48},
             "max_new_tokens": 48, "question_ids": list(ctx.order), "rows": rows, "completed": not ctx.replay,
             "execution_complete": True, "cohort_sha256": efp([{"pair_id": i} for i in ctx.order]),
             "own_sha256": {"script": self.entries["tq_engine"]["sha256"], "prompts_extra": "0" * 64}}
        for k, v in over.items():
            a[k] = v
        # A1: the engine's generation contract repeats eleven fields of the file; the file is sealed
        a["generation_contract"].update({k: json.loads(json.dumps(a[k])) for k in CK if k in a})
        return wj(self.root, ctx.out_name(arm), seal(a))

    def selfcheck(self, ctx, st, **over):
        exp = F.expected_parts(st, "P")
        shas = [self.dirs[d][str(l)]["sha256"] for d, l, _ in exp]
        name = "selfcheck_%s-at-prompt.json" % "_".join("%s%d-%s" % (d, l, h[:10]) for (d, l, _), h in zip(exp, shas))
        d = {"passed": True, "phase": "selfcheck", "split": ctx.split, "positions": "prompt", "base_prompt": "x",
             "frozen_file_sha256": sha(Path(self.root) / ctx.frozen), "batch_size": 8, "max_new_tokens": 48, "questions": 8,
             "parts": [{"direction_file_sha256": h} for h in shas]}
        d.update(over)
        return wj(self.root, "%s/eval_extra/%s" % (ctx.rund, name), d)

    def ns_gen(self, ctx, key, st, cover=None, **over):
        arm = F.engine_arms(st)[key]
        parts = [{"family": d, "layer": l, "kind": "w", "beta": SA.beta_of(d, s), "direction_file_sha256": self.dirs[d][str(l)]["sha256"]}
                 for d, l, s in F.expected_parts(st, key)]
        c = {"gen_version": SA.NS_GEN_VERSION, "task": ctx.task, "split": ctx.split, "model": M, "arm": arm, "base_prompt": "x",
             "parts": parts, "positions": None if key == "x" else "prompt", "max_new_tokens": 48, "batch_size": 8,
             "full_pass": not ctx.replay, "ids": list(ctx.order), "items_file_sha256": ctx.items_sha, "ids_file_sha256": None,
             "only_ids_sha256": None, "system_text": "SYS", "user_template": "U {q}", "identity_sha256": ISHA,
             "frozen_file_sha256": self.mc["frozen_tune_sha256"], "model_config": SA.engine_config(SA.load_config(self.root))["models"][M],
             "engine_sha256": self.entries["tq_engine"]["sha256"]}
        c.update(cover or {})
        a = {"protocol": SA.NS_PROTOCOL, "contract": c, "script_sha256": self.entries["ns_gen"]["sha256"], "completed": True,
             "rows": [{"id": i, "text": text_of(i, key), "rule_abstain": flag_of(i, key)} for i in ctx.order]}
        a.update(over)
        return wj(self.root, ctx.out_name(arm), a)


@contextlib.contextmanager
def env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    for k, v in kw.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run(f, *argv):
    err = io.StringIO()
    outl = []
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()) as so:
        rc = F.main(["--root", f.root] + list(argv), log=outl.append)
    return rc, "\n".join(outl) + so.getvalue(), err.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.f = Fix()
        self._orig = F.ledger_pick
        F.ledger_pick = lambda root, model, d: json.loads(json.dumps(self.f.picks[d]))
        self._orig_cp = F.cprime_pick
        F.cprime_pick = lambda root, model: json.loads(json.dumps(self.f.cprime()))
        self._orig_sl = F.samelayer_module

    def tearDown(self):
        F.ledger_pick = self._orig
        F.cprime_pick = self._orig_cp
        F.samelayer_module = self._orig_sl
        shutil.rmtree(self.f.root, ignore_errors=True)

    def ctx(self, s):
        cfg = SA.load_config(self.f.root)
        return F.SetCtx(self.f.root, cfg, F.load_final_config(self.f.root), M, s)

    def tq_all(self, st=None, replay=False):
        st = st or self.f.settings()
        ctx = self.ctx("tqtest")
        if replay:
            src = Path(self.f.root) / "runs/e/frozen_tune.json"
            dst = Path(self.f.root) / ctx.frozen
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
        else:
            wj(self.f.root, ctx.frozen, self.f.frozen_obj("test", TEST))
        keys = [k for k in F.keys_of(st) if k != "x"]
        g = {k: self.f.tq_gen(ctx, k, st) for k in keys}
        if not st["same_layer"]:
            self.f.selfcheck(ctx, st)
        req = ["x=%s" % ctx.frozen] + ["%s=%s" % (F.cell_ids(st)[k], g[k]) for k in keys]
        return ctx, st, g, req


class TestSettings(Base):
    def test_write_and_recheck(self):
        rc, out, err = run(self.f, "settings", M, "--write")
        self.assertEqual(rc, 0, err)
        st = json.loads((Path(self.f.root) / F.rel_settings(M)).read_text())
        self.assertEqual((st["e_cell"], st["c_cell"], st["pair_cell"], st["same_layer"]),
                         ("E_L4_s2.00", "C_L6_s0.50", "EC_L4_s2.00_L6_s0.50", False))
        self.assertEqual(st["pick_E_sha256"], F.sha_obj(self.f.picks["E"]))
        self.assertIn("created", st)
        self.assertEqual(run(self.f, "settings", M)[0], 0)
        self.f.picks["C"] = pick("C", 5, 0.5)                   # the pick changed after settings.json
        rc, _, err = run(self.f, "settings", M)
        self.assertEqual(rc, 2)
        self.assertIn("the pick changed after final answers were generated", err)
        # the same choice with another evidence listing is NOT a changed pick (main session, 2026-12-04)
        self.f.picks["C"] = dict(pick("C", 6, 0.5), visited=[{"cell": "C_L6_s0.50"}], baseline={"net_high": 1})
        rc, out, err = run(self.f, "settings", M)
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["pick_C_sha256"], st["pick_C_sha256"])     # the stored settings are returned
        # ... but a pick that is no longer final, or made under another rule version, is
        self.f.picks["C"] = pick("C", 6, 0.5, final=False)
        self.assertEqual(run(self.f, "settings", M)[0], 2)
        self.f.picks["C"] = dict(pick("C", 6, 0.5), rule_version="another")
        self.assertEqual(run(self.f, "settings", M)[0], 2)
        # and a stored pick object that no longer has its sha256 (file edited) is refused
        self.f.picks["C"] = pick("C", 6, 0.5)
        sp = Path(self.f.root) / F.rel_settings(M)
        keep = sp.read_text()
        s2 = json.loads(keep)
        s2["pick_C"]["visited"] = ["edited"]
        sp.write_text(json.dumps(s2, sort_keys=True))
        rc, _, err = run(self.f, "settings", M)
        self.assertEqual(rc, 2)
        self.assertIn("the settings file was", err)
        sp.write_text(keep)
        self.assertEqual(run(self.f, "settings", M)[0], 0)

    def test_refusals(self):
        for p, why in ((pick("C", 6, 0.5, final=False), "not final"), (pick("C", 6, 0.5, choice=False), "no choice"),
                       (dict(pick("C", 6, 0.5), choice="C_L7_s0.50", chosen_layer=7), "grid"),
                       (dict(pick("C", 6, 0.5), chosen_strength=0.75), "differ"),
                       (dict(pick("C", 6, 0.5), rule_version="old"), "rule_version"),
                       (dict(pick("C", 6, 0.5), model="m2"), "not for this model")):
            self.f.picks["C"] = p
            rc, _, err = run(self.f, "settings", M, "--write")
            self.assertEqual(rc, 2, why)
            self.assertIn(why, err)
            self.assertFalse((Path(self.f.root) / F.rel_settings(M)).exists())

    def test_fake_only_in_replay(self):
        with env(SEL_FINAL_FAKE="4:2 6:0.5", SEL_REPLAY=None):
            rc, _, err = run(self.f, "settings", M)
        self.assertEqual(rc, 2)
        self.assertIn("refused without SEL_REPLAY=1", err)
        F.ledger_pick = None                                     # replay + fake never calls the ledger
        with env(SEL_FINAL_FAKE="4:2 4:0.5", SEL_REPLAY="1"):
            rc, out, err = run(self.f, "settings", M, "--write")
            self.assertEqual(rc, 0, err)
            st = json.loads((Path(self.f.root) / F.rel_settings(M)).read_text())
        self.assertTrue((Path(self.f.root) / SA.OUT / "final_replay" / M / "settings.json").exists())
        self.assertFalse((Path(self.f.root) / SA.OUT / "final" / M).exists())
        self.assertTrue(st["fake"] and st["same_layer"] and st["pair_cell"] == "EC_L4_s2.00_L4_s0.50")
        with env(SEL_FINAL_FAKE="4:2 9:0.5", SEL_REPLAY="1"):
            self.assertEqual(run(self.f, "settings", M)[0], 2)  # layer 9 is not a candidate layer

    def test_pair_ids_and_arms(self):
        st = self.f.settings()
        self.assertEqual(F.engine_arms(st), {"x": "x", "E": "x:E4.w.p2", "C": "x:C6.w.m0.5", "P": "x:E4.w.p2+C6.w.m0.5"})
        self.f.picks = {"E": pick("E", 6, 1.5), "C": pick("C", 3, 0.25)}
        st = self.f.settings()
        self.assertEqual(F.engine_arms(st)["P"], "x:C3.w.m0.25+E6.w.p1.5")          # lower layer first
        self.assertEqual([p[0] for p in F.expected_parts(st, "P")], ["C", "E"])
        self.assertEqual(st["pair_cell"], "EC_L6_s1.50_L3_s0.25")
        self.assertEqual(F.parse_pair_id("EC_L6_s1.50_L3_s0.25"), (6, 1.5, 3, 0.25))
        self.assertRaises(ValueError, F.parse_pair_id, "EC_L6_s1.5_L3_s0.25")
        self.f.picks = {"E": pick("E", 5, 2.0), "C": pick("C", 5, 1.0)}
        st = self.f.settings()
        self.assertEqual(F.engine_arms(st)["P"], "x:E5.w.p2+C5.w.m1")               # same layer: E then C
        self.assertTrue(st["same_layer"])

    def test_no_abbreviations(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                F.main(["--root", self.f.root, "settings", M, "--wri"])
            with self.assertRaises(SystemExit):
                F.main(["--ro", self.f.root, "status", M])


class TestAdoptTQ(Base):
    def test_happy_path_and_rerun(self):
        run(self.f, "settings", M, "--write")
        ctx, st, g, req = self.tq_all()
        rc, out, err = run(self.f, "adopt", M, "tqtest", "--require", *req)
        self.assertEqual(rc, 0, err)
        recs = {}
        for c in F.cell_ids(st).values():
            recs[c] = json.loads((Path(self.f.root) / ctx.records / c / "answers.json").read_text())
        self.assertEqual({r["order_sha256"] for r in recs.values()}, {F.order_sha(TEST)})
        x = recs["x"]["items"]
        self.assertEqual(x["q1"]["answered"], 0)                 # empty text: not submitted
        self.assertEqual(x["q3"]["answered"], 0)                 # flagged by the text rule
        self.assertEqual(x["q2"]["answered"], 1)
        self.assertEqual(recs["E_L4_s2.00"]["identity"]["parts"][0]["direction_sha256"], self.f.dirs["E"]["4"]["sha256"])
        self.assertEqual(recs["EC_L4_s2.00_L6_s0.50"]["identity"]["entry"]["file"], "codecopy/scripts/review_checks/e44_positions2.py")
        self.assertEqual(recs["x"]["identity"]["write_positions"], None)
        self.assertEqual(recs["x"]["status"], "complete")
        self.assertEqual(recs["x"]["n_total"], len(TEST))
        rc, out, err = run(self.f, "adopt", M, "tqtest", "--require", *req)
        self.assertEqual(rc, 0, err)
        self.assertIn("same", out)
        # an existing record is never rewritten with other content
        p = Path(self.f.root) / ctx.records / "E_L4_s2.00" / "answers.json"
        r = json.loads(p.read_text())
        r["items"]["q2"]["answered"] = 1 - r["items"]["q2"]["answered"]
        p.write_text(json.dumps(r))
        rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", req[1])
        self.assertEqual(rc, 4)
        self.assertIn("never rewritten", err)

    def refused(self, mutate, want, req_keys=("E",), rc_want=4, **gen_over):
        run(self.f, "settings", M, "--write")
        ctx, st, g, req = self.tq_all()
        if mutate is not None:
            mutate(ctx, st, g)
        idx = {"x": 0, "E": 1, "C": 2, "P": 3}
        rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", *[req[idx[k]] for k in req_keys])
        self.assertEqual(rc, rc_want, err)
        self.assertIn(want, err)
        self.assertFalse(any((Path(self.f.root) / ctx.records).glob("*/answers.json")))

    def edit(self, rel, fn):
        """Apply FN; a sealed engine file is sealed again (A1), so each case checks its own field, not the seal."""
        p = Path(self.f.root) / rel
        a = json.loads(p.read_text())
        fn(a)
        if "artifact_sha256" in a:
            seal(a)
        p.write_text(json.dumps(a))

    def test_refusals(self):
        cases = [
            (lambda c, s, g: self.edit(g["E"], lambda a: a["parts"][0].update(beta=2.5)), "is not E layer 4"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a["parts"][0].update(direction_file_sha256="0" * 64)), "registered"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a.update(split="tune")), "split"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a.update(max_new_tokens=64)), "max_new_tokens"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a["identity"].update(batch_size=16)), "batch size"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a.update(positions="content")), "positions"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a.update(base_prompt="conf")), "base prompt"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a.update(arm="x:E4.w.p2.5")), "arm"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a.update(rows=a["rows"][:-1], question_ids=a["question_ids"][:-1])), "complete"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a.update(rows=a["rows"][:-1] + a["rows"][:1])), "duplicates"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a.update(rows=a["rows"][::-1])), "same order"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a["rows"][2].update(baseline_text="other")), "frozen x answer"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a.update(frozen_file_sha256="1" * 64)), "frozen source"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a.update(identity_sha256="other")), "engine identity"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a["identity"].update(model="m2-e44")), "model"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a.update(partial=True)), "partial"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a["generation_contract"].update(seed=1)), "seed"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a["rows"][0].update(refusal_rule=None)), "malformed"),
            (lambda c, s, g: self.edit(g["E"], lambda a: a.pop("parts")), "absent"),
        ]
        for mutate, want in cases:
            with self.subTest(want=want):
                self.tearDown()
                self.setUp()
                self.refused(mutate, want)

    def test_frozen_and_pair_refusals(self):
        cases = [
            (lambda c, s, g: self.edit(c.frozen, lambda a: a.update(completed=False)), "complete full freeze", ("x",)),
            (lambda c, s, g: self.edit(c.frozen, lambda a: a.update(question_ids=a["question_ids"][1:] + a["question_ids"][:1])), "order of the source", ("x",)),
            (lambda c, s, g: self.edit(c.frozen, lambda a: a.update(max_new_tokens=64)), "max_new_tokens", ("x",)),
            (lambda c, s, g: (Path(self.f.root) / c.rund / "eval_extra").joinpath(
                [p.name for p in (Path(self.f.root) / c.rund / "eval_extra").glob("selfcheck_*")][0]).unlink(), "acceptance record", ("P",)),
            (lambda c, s, g: [self.edit("%s/eval_extra/%s" % (c.rund, p.name), lambda a: a.update(split="tune"))
                              for p in (Path(self.f.root) / c.rund / "eval_extra").glob("selfcheck_*")], "does not cover", ("P",)),
            (lambda c, s, g: self.edit(g["P"], lambda a: a.update(parts=a["parts"][::-1])), "is not E layer 4", ("P",)),
        ]
        for mutate, want, keys in cases:
            with self.subTest(want=want):
                self.tearDown()
                self.setUp()
                self.refused(mutate, want, req_keys=keys)

    def test_missing_and_misnamed(self):
        run(self.f, "settings", M, "--write")
        ctx, st, g, req = self.tq_all()
        (Path(self.f.root) / g["C"]).unlink()
        rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", req[2])
        self.assertEqual(rc, 5)
        rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", "C_L5_s0.50=%s" % g["E"])
        self.assertEqual(rc, 5)
        self.assertIn("not one of the cells", err)
        rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", "E_L4_s2.00=%s" % ctx.frozen)
        self.assertEqual(rc, 4)
        self.assertIn("not the file the entry writes", err)
        rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", "x=%s" % g["E"])
        self.assertEqual(rc, 4)
        rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", "E_L4_s2.00=/abs/path.json")
        self.assertEqual(rc, 2)

    def test_entry_pinned(self):
        run(self.f, "settings", M, "--write")
        ctx, st, g, req = self.tq_all()
        (Path(self.f.root) / "codecopy/scripts/review_checks/e44_positions.py").write_text("# edited\n")
        rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", req[1])
        self.assertEqual(rc, 2)
        self.assertIn("pins", err)

    def test_changed_pick_blocks_adopt(self):
        run(self.f, "settings", M, "--write")
        ctx, st, g, req = self.tq_all()
        self.f.picks["E"] = pick("E", 4, 2.5)
        rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", *req)
        self.assertEqual(rc, 2)
        self.assertIn("pick changed", err)

    def test_replay_writes_nothing(self):
        with env(SEL_REPLAY="1", SEL_FINAL_FAKE="4:2 6:0.5"):
            run(self.f, "settings", M, "--write")
            ctx, st, g, req = self.tq_all(st=self.f.settings(), replay=True)
            self.assertEqual(ctx.split, "tune")
            self.assertEqual(len(ctx.order), 8)
            self.assertTrue(g["E"].endswith("/t8.x--E4-w-p2-at-prompt_tune.json"), g["E"])
            rc, out, err = run(self.f, "adopt", M, "tqtest", "--require", *req)
            self.assertEqual(rc, 0, err)
            self.assertEqual(out.count("checked"), 4)
            self.assertFalse(list((Path(self.f.root) / SA.OUT).rglob("answers.json")))
            self.edit(ctx.frozen, lambda a: a.update(note="edited"))     # not the byte copy any more
            rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", req[0])
            self.assertEqual(rc, 4)
            self.assertIn("byte copy", err)

    def test_replay_records(self):
        with env(SEL_REPLAY=None, SEL_REPLAY_RECORDS="1"):
            rc, _, err = run(self.f, "settings", M)
            self.assertEqual(rc, 2)
            self.assertIn("refused without SEL_REPLAY=1", err)
        with env(SEL_REPLAY="1", SEL_FINAL_FAKE="4:2 6:0.5", SEL_REPLAY_RECORDS="1"):
            run(self.f, "settings", M, "--write")
            ctx, st, g, req = self.tq_all(st=self.f.settings(), replay=True)
            rc, out, err = run(self.f, "adopt", M, "tqtest", "--require", *req)
            self.assertEqual(rc, 0, err)
            base = Path(self.f.root) / SA.OUT / "final_replay" / M / "records" / "tqtune"
            r = json.loads((base / "E_L4_s2.00" / "answers.json").read_text())
            self.assertEqual((r["set"], r["n_total"], r["order"]), ("tqtune", 8, TUNE[:8]))
            self.assertEqual(sorted(p.parent.name for p in base.glob("*/answers.json")), sorted(F.cell_ids(st).values()))
            rc, out, err = run(self.f, "adopt", M, "tqtest", "--require", *req)
            self.assertEqual(rc, 0, err)
            self.assertEqual(out.count(" same:"), 4, out)
            ctx = self.ctx("fq600")
            g = {k: self.f.ns_gen(ctx, k, st) for k in F.keys_of(st)}
            rc, out, err = run(self.f, "adopt", M, "fq600", "--require", *["%s=%s" % (F.cell_ids(st)[k], g[k]) for k in F.keys_of(st)])
            self.assertEqual(rc, 0, err)
            r = json.loads((Path(self.f.root) / SA.OUT / "final_replay" / M / "records" / "trivtune" / "x" / "answers.json").read_text())
            self.assertEqual((r["set"], r["order"]), ("trivtune", TRIV[:8]))
        self.assertFalse((Path(self.f.root) / SA.OUT / "final").exists())

    def test_check_only(self):
        run(self.f, "settings", M, "--write")
        ctx, st, g, req = self.tq_all()
        rc, out, err = run(self.f, "adopt", M, "tqtest", "--check-only", "--require", *req)
        self.assertEqual(rc, 0, err)
        self.assertFalse(list((Path(self.f.root) / SA.OUT).rglob("answers.json")))


class TestAdoptTQSeal(Base):
    """GPT review 2026-12-06 A1: seals, identity fingerprints, the frozen identity content and the eleven contract
    fields, as the engine's own export checked them (GPT's four corruptions of repro_tqa_adoption.py on the C prime file,
    and more). Each corruption is made WITHOUT the test edit helper's resealing unless the case says so."""

    def setUp(self):
        super().setUp()
        try:
            self.f.scp = 0.25                               # five cells: the C prime file is checked like the others
            run(self.f, "settings", M, "--write")
            self.c, self.st, self.g, self.req = self.tq_all()
        except BaseException:
            self.tearDown()                                 # setUp failed: undo Base's patches all the same
            raise

    def adopt(self):
        return run(self.f, "adopt", M, "tqtest", "--check-only", "--require", *self.req)

    def corrupt(self, rel, fn, reseal=False):
        p = Path(self.f.root) / rel
        keep = p.read_text()
        a = json.loads(keep)
        fn(a)
        if reseal:
            seal(a)
        p.write_text(json.dumps(a))
        rc, out, err = self.adopt()
        p.write_text(keep)
        return rc, err

    def test_engine_fingerprint(self):
        v = {"q": "caf" + chr(0xe9) + " " + chr(0x4e2d) + chr(0x6587), "n": [1, 2.5], "b": None}   # non-ASCII text
        self.assertEqual(F.engine_fingerprint(v), efp(v))
        self.assertNotEqual(F.engine_fingerprint(v), F.sha_obj(v))          # ensure_ascii=True: another digest
        self.assertEqual(F.engine_fingerprint({"a": 1}), F.sha_obj({"a": 1}))  # the same for ASCII-only content
        self.assertEqual(F.TQ_CONTRACT_KEYS, CK)

    def test_consistent_files_accepted(self):
        self.assertEqual(sorted(self.g), ["C", "Cp", "E", "P"])
        rc, out, err = self.adopt()
        self.assertEqual(rc, 0, err)
        self.assertEqual(out.count("checked"), 5)

    def test_gpt_four_corruptions_refused(self):
        cp = self.g["Cp"]
        cases = [
            ("answer text changed, seal kept", lambda a: a["rows"][1].update(text="CORRUPTED ANSWER"), False,
             "the engine seal artifact_sha256 does not match the content"),
            ("identity content changed, old identity sha, outer seal correct",
             lambda a: a["identity"].update(prompts_config={"unexpected_prompt": "a different prompt"}), True,
             "identity content differs from identity_sha256"),
            ("contract parts differ from the top level, seal correct",
             lambda a: a["generation_contract"].update(parts=[{"family": "E", "layer": 4, "kind": "w", "beta": 4}]), True,
             "generation contract absent or different from the file in parts"),
            ("seal field deleted", lambda a: a.pop("artifact_sha256"), False, "absent: artifact_sha256"),
        ]
        for name, fn, reseal, want in cases:
            with self.subTest(name):
                rc, err = self.corrupt(cp, fn, reseal)
                self.assertEqual(rc, 4, err)
                self.assertIn(want, err)
                self.assertIn("C_L6_s0.25", err)
        self.assertEqual(self.adopt()[0], 0)                               # restored: accepted again

    def test_more_refusals(self):
        e = self.g["E"]
        cases = [
            ("identity content differs from the frozen one (self-consistent)",
             lambda a: (a["identity"].update(model_note="other"), a.update(identity_sha256=efp(a["identity"]))), True,
             "identity content differs from the frozen file's identity"),
            ("contract field missing", lambda a: a["generation_contract"].pop("own_sha256"), True,
             "generation contract absent or different from the file in own_sha256"),
            ("contract cohort differs", lambda a: a["generation_contract"].update(cohort_sha256="0" * 64), True,
             "different from the file in cohort_sha256"),
            ("own_sha256 absent at the top level", lambda a: (a.pop("own_sha256"), a["generation_contract"].pop("own_sha256")),
             True, "absent: own_sha256"),
            ("cohort_sha256 absent", lambda a: a.pop("cohort_sha256"), True, "absent: cohort_sha256"),
            ("NaN in the content", lambda a: a["rows"][0].update(score=float("nan")), False, "cannot be fingerprinted"),
        ]
        for name, fn, reseal, want in cases:
            with self.subTest(name):
                if want == "cannot be fingerprinted":
                    p = Path(self.f.root) / e
                    keep = p.read_text()
                    a = json.loads(keep)
                    fn(a)
                    p.write_text(json.dumps(a))                         # json writes NaN; the engine never would
                    rc, out, err = self.adopt()
                    p.write_text(keep)
                else:
                    rc, err = self.corrupt(e, fn, reseal)
                self.assertEqual(rc, 4, err)
                self.assertIn(want, err)

    def test_frozen_refusals(self):
        fz = self.c.frozen
        cases = [
            ("x answer changed, seal kept", lambda a: a["questions"][0]["answers"]["x"].update(text="other"), False,
             "the engine seal artifact_sha256 does not match the content"),
            ("identity changed, old identity sha, outer seal correct", lambda a: a["identity"].update(batch_note=1), True,
             "identity content differs from identity_sha256"),
            ("seal deleted", lambda a: a.pop("artifact_sha256"), False, "absent: artifact_sha256"),
        ]
        for name, fn, reseal, want in cases:
            with self.subTest(name):
                p = Path(self.f.root) / fz
                keep = p.read_text()
                a = json.loads(keep)
                fn(a)
                if reseal:
                    seal(a)
                p.write_text(json.dumps(a))
                rc, out, err = run(self.f, "adopt", M, "tqtest", "--check-only", "--require", self.req[0])
                p.write_text(keep)
                self.assertEqual(rc, 4, err)
                self.assertIn(want, err)
                self.assertIn("x: ", err)

    def test_replay_first_batch_seals_checked(self):
        """Replay (SEL_REPLAY=1): the engine seals its first-batch files too; a broken seal is refused there as well."""
        with env(SEL_REPLAY="1", SEL_FINAL_FAKE="4:2 6:0.5 0.25"):
            run(self.f, "settings", M, "--write")
            ctx, st, g, req = self.tq_all(st=self.f.settings(), replay=True)
            rc, out, err = run(self.f, "adopt", M, "tqtest", "--require", *req)
            self.assertEqual(rc, 0, err)
            self.assertEqual(out.count("checked"), 5)
            p = Path(self.f.root) / g["E"]
            a = json.loads(p.read_text())
            self.assertEqual((a["partial"], a["generation_contract"]["partial"]), (True, True))
            a["rows"][0]["text"] = "changed"
            p.write_text(json.dumps(a))
            rc, out, err = run(self.f, "adopt", M, "tqtest", "--require", *req)
            self.assertEqual(rc, 4, err)
            self.assertIn("the engine seal artifact_sha256 does not match the content", err)


class FakeSI:
    def __init__(self, result=None, exc=None):
        self.result, self.exc = result, exc

    def inspect_file(self, path, kind, allow_partial=False):
        assert allow_partial and os.environ.get("SEL_REPLAY") == "1"
        return self.check_file(path, kind)

    def check_file(self, path, kind):
        if self.exc:
            raise ValueError(self.exc)
        return self.result


class TestSameLayer(Base):
    def setUp(self):
        super().setUp()
        self.f.picks = {"E": pick("E", 5, 2.0), "C": pick("C", 5, 1.0)}

    def ident(self, **over):
        d = {"entry_sha256": "e" * 64, "handover": {"file": "e44_positions2.py", "sha256": "h" * 64},
             "parts": [{"direction": "E", "layer": 5, "strength": 2.0, "sign": "p", "direction_sha256": self.f.dirs["E"]["5"]["sha256"]},
                       {"direction": "C", "layer": 5, "strength": 1.0, "sign": "m", "direction_sha256": self.f.dirs["C"]["5"]["sha256"]}],
             "positions": "prompt"}
        d.update(over)
        return d

    def test_tq_same_layer(self):
        run(self.f, "settings", M, "--write")
        ctx, st, g, req = self.tq_all()
        F.samelayer_module = lambda: FakeSI(self.ident())
        rc, out, err = run(self.f, "adopt", M, "tqtest", "--require", req[3])
        self.assertEqual(rc, 0, err)
        r = json.loads((Path(self.f.root) / ctx.records / "EC_L5_s2.00_L5_s1.00" / "answers.json").read_text())
        self.assertEqual(r["identity"]["entry"]["sha256"], "e" * 64)
        self.assertEqual(r["identity"]["entry"]["handover"]["file"], "e44_positions2.py")

    def test_tq_same_layer_refusals(self):
        run(self.f, "settings", M, "--write")
        ctx, st, g, req = self.tq_all()
        bad = self.ident()
        bad["parts"][1]["strength"] = 0.5
        for si, want in ((FakeSI(exc="entry sha differs"), "entry sha differs"), (FakeSI(bad), "same-layer part"),
                         (FakeSI(self.ident(positions="gen")), "positions")):
            F.samelayer_module = lambda si=si: si
            rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", req[3])
            self.assertEqual(rc, 4, want)
            self.assertIn(want, err)

    def test_verifier_missing(self):
        run(self.f, "settings", M, "--write")
        ctx, st, g, req = self.tq_all()

        def missing():
            raise SA.AdoptError("same-layer pair: samelayer_identity.py is missing")
        F.samelayer_module = missing
        rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", req[3])
        self.assertEqual(rc, 2)

    def test_ns_same_layer(self):
        run(self.f, "settings", M, "--write")
        st = self.f.settings()
        ctx = self.ctx("fq600")
        mcd = {k: v for k, v in SA.engine_config(SA.load_config(self.f.root))["models"][M].items() if k not in ("el", "cl")}
        gp = self.f.ns_gen(ctx, "P", st, cover={"model_config": mcd})
        F.samelayer_module = lambda: FakeSI(self.ident())
        rc, _, err = run(self.f, "adopt", M, "fq600", "--require", "%s=%s" % (st["pair_cell"], gp))
        self.assertEqual(rc, 0, err)
        self.f.ns_gen(ctx, "P", st)                          # el / cl present: not the same-layer entry's config
        rc, _, err = run(self.f, "adopt", M, "fq600", "--require", "%s=%s" % (st["pair_cell"], gp))
        self.assertEqual(rc, 4)
        self.assertIn("model_config", err)

    def test_ns_same_layer_refused(self):
        self.addCleanup(setattr, F, "SAMELAYER_NS_HANDOVER", F.SAMELAYER_NS_HANDOVER)
        F.SAMELAYER_NS_HANDOVER = False
        run(self.f, "settings", M, "--write")
        st = self.f.settings()
        ctx = self.ctx("fq600")
        gp = self.f.ns_gen(ctx, "P", st)
        rc, _, err = run(self.f, "adopt", M, "fq600", "--require", "%s=%s" % (st["pair_cell"], gp))
        self.assertEqual(rc, 4)
        self.assertIn("SAMELAYER_NS_HANDOVER", err)


class TestAdoptNS(Base):
    def all(self, s="fq600"):
        run(self.f, "settings", M, "--write")
        st = self.f.settings()
        ctx = self.ctx(s)
        g = {k: self.f.ns_gen(ctx, k, st) for k in F.keys_of(st)}
        return ctx, st, g, ["%s=%s" % (F.cell_ids(st)[k], g[k]) for k in F.keys_of(st)]

    def test_happy(self):
        for s, ids in (("fq600", FQ6), ("fq772", FQ7)):
            ctx, st, g, req = self.all(s)
            self.assertTrue(g["x"].endswith("/gen/x.json") and g["E"].endswith("/gen/x--E4-w-p2-at-prompt.json"), g)
            rc, out, err = run(self.f, "adopt", M, s, "--require", *req)
            self.assertEqual(rc, 0, err)
            r = json.loads((Path(self.f.root) / ctx.records / "x" / "answers.json").read_text())
            self.assertEqual(r["order"], ids)
            self.assertEqual(r["identity"]["set_sha256"], ctx.items_sha)
            self.assertEqual(r["identity"]["entry"]["file"], "nsd/ns_task.py")

    def test_refusals(self):
        cases = [({"task": "triviaqa"}, "task"), ({"items_file_sha256": "0" * 64}, "items sha"),
                 ({"system_text": "OTHER"}, "plain prompt x"), ({"full_pass": False}, "full_pass"),
                 ({"model_config": {"code": "other"}}, "model_config"), ({"batch_size": 16}, "batch size"),
                 ({"frozen_file_sha256": "0" * 64}, "frozen_tune"), ({"engine_sha256": "0" * 64}, "engine"),
                 ({"positions": "content"}, "positions"), ({"ids": FQ6[::-1]}, "same order"),
                 ({"gen_version": 1}, "gen_version"), ({"only_ids_sha256": "ab"}, "only_ids")]
        for cover, want in cases:
            with self.subTest(want=want):
                self.tearDown()
                self.setUp()
                ctx, st, g, req = self.all()
                self.f.ns_gen(ctx, "E", st, cover=cover)
                rc, _, err = run(self.f, "adopt", M, "fq600", "--require", req[1])
                self.assertEqual(rc, 4, err)
                self.assertIn(want, err)

    def test_x_with_write_and_identity_across_cells(self):
        ctx, st, g, req = self.all()
        self.f.ns_gen(ctx, "x", st, cover={"parts": [{"family": "E"}], "positions": None})
        rc, _, err = run(self.f, "adopt", M, "fq600", "--require", req[0])
        self.assertEqual(rc, 4)
        self.tearDown()
        self.setUp()
        ctx, st, g, req = self.all()
        self.f.ns_gen(ctx, "C", st, cover={"identity_sha256": "other"})
        rc, _, err = run(self.f, "adopt", M, "fq600", "--require", *req)
        self.assertEqual(rc, 4)
        self.assertIn("engine identity differs across cells", err)

    def test_replay_names(self):
        with env(SEL_REPLAY="1", SEL_FINAL_FAKE="4:2 6:0.5"):
            ctx = self.ctx("fq772")
            self.assertEqual((ctx.split, ctx.task, ctx.order), ("tune", "falseqa", TRIV[:8]))
            st = self.f.settings()
            self.assertEqual(ctx.out_name("x"), "%s/s%s.x.json" % (ctx.gen_dir, F.order_sha(TRIV[:8])[:12]))
            self.assertIn("final_replay", ctx.gen_dir)
            g = {k: self.f.ns_gen(ctx, k, st) for k in F.keys_of(st)}
            run(self.f, "settings", M, "--write")
            rc, out, err = run(self.f, "adopt", M, "fq772", "--require", *["%s=%s" % (F.cell_ids(st)[k], g[k]) for k in F.keys_of(st)])
            self.assertEqual(rc, 0, err)
            self.assertEqual(out.count("checked"), 4)


class TestShellvarsStatus(Base):
    def test_shellvars(self):
        run(self.f, "settings", M, "--write")
        for s in F.SETS:
            rc, out, err = run(self.f, "shellvars", M, s)
            self.assertEqual(rc, 0, err)
            v = dict(l.split("=", 1) for l in out.strip().split("\n"))
            for k in ("CELL_x", "CELL_E", "CELL_C", "CELL_P", "ARM_E", "ARM_P", "OUT_x", "OUT_P", "SAME_LAYER", "N"):
                self.assertIn(k, v)
            for x in v.values():
                self.assertRegex(x, r"^[A-Za-z0-9_./:+-]*$")
        self.assertEqual(v["ARM_P"], "x:E4.w.p2+C6.w.m0.5")
        self.assertEqual(v["N"], str(len(FQ7)))

    def test_status(self):
        run(self.f, "settings", M, "--write")
        ctx, st, g, req = self.tq_all()
        run(self.f, "adopt", M, "tqtest", "--require", *req)
        rc, out, err = run(self.f, "status", M)
        self.assertEqual(rc, 0, err)
        self.assertIn("complete n 12 order same", out)


class TestCprime(Base):
    """SPEC7: the third pick (single C prime), settings v2, the fifth cell, the replay token."""

    def test_settings_v2_and_recheck(self):
        self.f.scp = 0.25
        rc, out, err = run(self.f, "settings", M, "--write")
        self.assertEqual(rc, 0, err)
        st = json.loads((Path(self.f.root) / F.rel_settings(M)).read_text())
        self.assertEqual(st["schema"], "sel1203.final_settings.v3")       # SPEC10 (was v2): + judge_contract
        self.assertEqual(st["judge_contract"], JC)
        self.assertEqual(st["pick_Cp"], self.f.cprime())
        self.assertEqual(st["pick_Cp_sha256"], F.sha_obj(self.f.cprime()))
        self.assertEqual((st["cprime_cell"], st["cprime_same"], st["cprime_rule_version"]),
                         ("C_L6_s0.25", False, F.CP.CPRIME_RULE_VERSION))
        self.assertEqual(run(self.f, "settings", M)[0], 0)
        # another evidence listing / c_pick_sha256 with the same choice is NOT a changed pick
        self.f.picks["Cp"] = dict(cpick(self.f.picks["C"], 0.25), c_pick_sha256="0" * 64, value=7, queue=[])
        rc, out, err = run(self.f, "settings", M)
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["pick_Cp_sha256"], st["pick_Cp_sha256"])       # the stored settings are returned
        # another choice is
        self.f.picks["Cp"] = cpick(self.f.picks["C"], 0.75)
        rc, _, err = run(self.f, "settings", M)
        self.assertEqual(rc, 2)
        self.assertIn("the pick changed after final answers were generated", err)
        self.assertIn("C prime C_L6_s0.25", err)
        # the C prime pick turning out to be the C cell is a change too (cprime_same)
        self.f.picks["Cp"] = cpick(self.f.picks["C"], 0.5)
        self.assertEqual(run(self.f, "settings", M)[0], 2)
        # a stored C prime pick that no longer has its sha256 (file edited)
        self.f.picks.pop("Cp")
        sp = Path(self.f.root) / F.rel_settings(M)
        keep = sp.read_text()
        s2 = json.loads(keep)
        s2["pick_Cp"]["queue"] = ["edited"]
        sp.write_text(json.dumps(s2, sort_keys=True))
        rc, _, err = run(self.f, "settings", M)
        self.assertEqual(rc, 2)
        self.assertIn("the settings file was", err)
        sp.write_text(keep)
        self.assertEqual(run(self.f, "settings", M)[0], 0)

    def test_v1_settings_refused(self):
        run(self.f, "settings", M, "--write")
        sp = Path(self.f.root) / F.rel_settings(M)
        s1 = json.loads(sp.read_text())
        s1["schema"] = "sel1203.final_settings.v1"
        for k in ("pick_Cp", "pick_Cp_sha256", "cprime_cell", "cprime_same", "cprime_rule_version"):
            s1.pop(k)
        sp.write_text(json.dumps(s1, sort_keys=True))
        for argv in (("settings", M), ("settings", M, "--write"), ("shellvars", M, "tqtest")):
            rc, _, err = run(self.f, *argv)
            self.assertEqual(rc, 2, argv)
            self.assertIn("made before the C prime opponent existed", err)
            self.assertEqual(len(err.strip().splitlines()), 1, err)
        self.assertEqual(json.loads(sp.read_text())["schema"], "sel1203.final_settings.v1")    # nothing migrated

    def test_cprime_pick_refusals(self):
        c = self.f.picks["C"]
        for p, why in ((dict(cpick(c, 0.25), final=False, choice=None), "not final"),
                       (dict(cpick(c, 0.25), choice=None), "no choice"),
                       (dict(cpick(c, 0.25), choice="C_L5_s0.25"), "not a C cell of the C layer 6"),
                       (dict(cpick(c, 0.25), choice="C_L6_s0.30"), "rule grid"),
                       (dict(cpick(c, 0.25), c_cell="C_L6_s1.00"), "picked against"),
                       (dict(cpick(c, 0.25), same_as_c_cell=True), "same_as_c_cell"),
                       (dict(cpick(c, 0.25), cprime_rule_version="old"), "cprime_rule_version"),
                       (dict(cpick(c, 0.25), model="m2"), "not for this model")):
            self.f.picks["Cp"] = p
            rc, _, err = run(self.f, "settings", M, "--write")
            self.assertEqual(rc, 2, why)
            self.assertIn(why, err)
            self.assertFalse((Path(self.f.root) / F.rel_settings(M)).exists())

    def test_cells_arms_parts(self):
        st = self.f.settings()
        self.assertTrue(st["cprime_same"])
        self.assertEqual(sorted(F.cell_ids(st)), sorted(("x", "E", "C", "P")))
        self.assertNotIn("Cp", F.engine_arms(st))
        self.f.scp = 0.25
        st = self.f.settings()
        self.assertEqual(F.cell_ids(st)["Cp"], "C_L6_s0.25")
        self.assertEqual(F.engine_arms(st)["Cp"], "x:C6.w.m0.25")
        self.assertEqual(F.engine_arms(st)["C"], "x:C6.w.m0.5")
        self.assertEqual(F.expected_parts(st, "Cp"), [("C", 6, 0.25)])

    def test_shellvars(self):
        run(self.f, "settings", M, "--write")
        rc, out, err = run(self.f, "shellvars", M, "tqtest")
        self.assertEqual(rc, 0, err)
        v = dict(l.split("=", 1) for l in out.strip().split("\n"))
        self.assertEqual(v["CPRIME_SAME"], "1")
        for k in ("CELL_Cp", "ARM_Cp", "OUT_Cp", "SCP"):
            self.assertNotIn(k, v)
        self.tearDown()
        self.setUp()
        self.f.scp = 0.25
        run(self.f, "settings", M, "--write")
        for s in F.SETS:
            rc, out, err = run(self.f, "shellvars", M, s)
            self.assertEqual(rc, 0, err)
            v = dict(l.split("=", 1) for l in out.strip().split("\n"))
            self.assertEqual((v["CPRIME_SAME"], v["CELL_Cp"], v["ARM_Cp"], v["SCP"]), ("0", "C_L6_s0.25", "x:C6.w.m0.25", "0.25"))
            self.assertEqual(v["OUT_Cp"], self.ctx(s).out_name("x:C6.w.m0.25"))
            for x in v.values():
                self.assertRegex(x, r"^[A-Za-z0-9_./:+-]*$")

    def test_adopt_five_cells_tq(self):
        self.f.scp = 0.25
        run(self.f, "settings", M, "--write")
        ctx, st, g, req = self.tq_all()
        self.assertEqual(len(req), 5)
        # a missing C prime generation file: exit 5, nothing written
        keep = (Path(self.f.root) / g["Cp"]).read_text()
        (Path(self.f.root) / g["Cp"]).unlink()
        rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", *req)
        self.assertEqual(rc, 5, err)
        self.assertIn("C_L6_s0.25", err)
        self.assertFalse(any((Path(self.f.root) / ctx.records).glob("*/answers.json")))
        (Path(self.f.root) / g["Cp"]).write_text(keep)
        # the C prime file with the C cell's strength: refused like any C file
        a = json.loads(keep)
        a["parts"][0]["beta"] = -0.5
        (Path(self.f.root) / g["Cp"]).write_text(json.dumps(a))
        rc, _, err = run(self.f, "adopt", M, "tqtest", "--require", req[4])
        self.assertEqual(rc, 4, err)
        self.assertIn("is not C layer 6 strength 0.25", err)
        (Path(self.f.root) / g["Cp"]).write_text(keep)
        # another item order in the C prime file
        a = json.loads(keep)
        a["rows"] = a["rows"][::-1]
        (Path(self.f.root) / g["Cp"]).write_text(json.dumps(a))
        self.assertEqual(run(self.f, "adopt", M, "tqtest", "--require", req[4])[0], 4)
        (Path(self.f.root) / g["Cp"]).write_text(keep)
        rc, out, err = run(self.f, "adopt", M, "tqtest", "--require", *req)
        self.assertEqual(rc, 0, err)
        recs = {p.parent.name: json.loads(p.read_text()) for p in (Path(self.f.root) / ctx.records).glob("*/answers.json")}
        self.assertEqual(sorted(recs), sorted(F.cell_ids(st).values()))
        r = recs["C_L6_s0.25"]
        self.assertEqual(r["identity"]["parts"], [{"direction": "C", "layer": 6, "strength": 0.25,
                                                   "direction_sha256": self.f.dirs["C"]["6"]["sha256"]}])
        self.assertEqual(r["identity"]["entry"]["file"], "codecopy/scripts/review_checks/e44_positions.py")
        self.assertEqual(r["source"][0]["producer"], "e44_positions.py prompt generate")
        self.assertEqual(r["settings"]["cprime_cell"], "C_L6_s0.25")
        self.assertEqual(r["settings"]["pick_Cp_sha256"], st["pick_Cp_sha256"])
        self.assertEqual({x["order_sha256"] for x in recs.values()}, {F.order_sha(TEST)})

    def test_adopt_five_cells_ns(self):
        self.f.scp = 1.0
        run(self.f, "settings", M, "--write")
        st = self.f.settings()
        ctx = self.ctx("fq600")
        g = {k: self.f.ns_gen(ctx, k, st) for k in F.keys_of(st)}
        self.assertEqual(len(g), 5)
        req = ["%s=%s" % (F.cell_ids(st)[k], g[k]) for k in F.keys_of(st)]
        rc, out, err = run(self.f, "adopt", M, "fq600", "--require", *req)
        self.assertEqual(rc, 0, err)
        r = json.loads((Path(self.f.root) / ctx.records / "C_L6_s1.00" / "answers.json").read_text())
        self.assertEqual((r["identity"]["entry"]["file"], r["order"]), ("nsd/ns_task.py", FQ6))
        self.assertTrue(g["Cp"].endswith("/gen/x--C6-w-m1-at-prompt.json"), g["Cp"])

    def test_replay_token(self):
        F.ledger_pick = F.cprime_pick = None                       # replay + fake never calls the ledger / sel_cprime
        with env(SEL_REPLAY="1", SEL_FINAL_FAKE="4:2 6:0.5 0.25"):
            rc, out, err = run(self.f, "settings", M, "--write")
            self.assertEqual(rc, 0, err)
            st = json.loads(out.split("\nsettings: ")[0])
            self.assertEqual((st["cprime_cell"], st["cprime_same"], st["pick_Cp"]["c_cell"]), ("C_L6_s0.25", False, "C_L6_s0.50"))
            self.assertEqual(st["pick_Cp"]["c_pick_sha256"], F.sha_obj(st["pick_C"]))
            ctx, st2, g, req = self.tq_all(st=self.f.settings(), replay=True)
            rc, out, err = run(self.f, "adopt", M, "tqtest", "--require", *req)
            self.assertEqual(rc, 0, err)
            self.assertEqual(out.count("checked"), 5)
        with env(SEL_REPLAY="1", SEL_FINAL_FAKE="4:2 6:0.5"):
            st = F.fake_picks(M, self.f.mc)
            self.assertEqual((st["Cp"]["choice"], st["Cp"]["same_as_c_cell"]), ("C_L6_s0.50", True))
        for bad in ("4:2 6:0.5 0.3", "4:2 6:0.5 6:0.25", "4:2 6:0.5 0.25 1", "4:2 6:0.5 x"):
            with env(SEL_REPLAY="1", SEL_FINAL_FAKE=bad):
                rc, _, err = run(self.f, "settings", M)
                self.assertEqual(rc, 2, bad)
        with env(SEL_REPLAY=None, SEL_FINAL_FAKE="4:2 6:0.5 0.25"):
            rc, _, err = run(self.f, "settings", M)
            self.assertEqual(rc, 2)
            self.assertIn("refused without SEL_REPLAY=1", err)


class TestCprimeReal(Base):
    """compute_settings with the real sel_cprime.run (not monkeypatched) on test_sel_cprime's synthetic C tree."""

    def test_real_cprime_pick(self):
        import test_sel_cprime as TC
        os.makedirs(self.f.root + "/toy")
        t = TC.build_c_tree(self.f.root + "/toy")
        TC.CprimeCase.all_scores(J_NS(t=t), [2, 5, 4, 0, 0, 3, 0, 0])
        t.lines("C_L3_s0.50", *TC.OUT)
        t.lines("C_L3_s0.75", *TC.QUALIFIED)
        saved = (SA.CONFIG, SA.OUT)
        try:
            SA.CONFIG, SA.OUT = "toy/models.json", "toy"
            cp = self._orig_cp(self.f.root, TC.MODEL)
            cpick_ledger = self._orig(self.f.root, TC.MODEL, "C")
        finally:
            SA.CONFIG, SA.OUT = saved
        self.assertEqual((cp["final"], cp["choice"], cp["c_cell"], cp["same_as_c_cell"]), (True, "C_L3_s0.75", TC.C_CELL, False))
        self.assertEqual(cp["c_pick_sha256"], F.sha_obj(cpick_ledger))
        mc = {"n_layers": 8}
        self.assertEqual(F.cprime_cell_of(cp, TC.MODEL, mc, TC.C_CELL, 3), "C_L3_s0.75")
        with self.assertRaises(SA.AdoptError):
            F.cprime_cell_of(cp, TC.MODEL, mc, "C_L3_s1.00", 3)


class TestJudgeContract(Base):
    """SPEC10 B2 (executor T1, 2026-12-05 Beijing, with the owner's amendment): formal settings need the config key
    judge_contract_required, picks under it, and every model of the config final; replay mode is unaffected; a v2
    settings file is refused. The ledger / sel_cprime are stubs here (TestJudgeContractReal: the real ones)."""

    def config(self, **change):
        p = Path(self.f.root) / SA.CONFIG
        cfg = json.loads(p.read_text())
        for k, v in change.items():
            if v is None:
                cfg.pop(k, None)
            else:
                cfg[k] = v
        p.write_text(json.dumps(cfg))

    def test_config_without_key_refused(self):
        self.config(judge_contract_required=None)
        for argv in (("settings", M, "--write"), ("settings", M), ("shellvars", M, "tqtest"), ("status", M)):
            rc, _, err = run(self.f, *argv)
            self.assertEqual(rc, 2, argv)
            self.assertIn("config names no judge_contract_required", err)
            self.assertEqual(len(err.strip().splitlines()), 1, err)
        self.assertFalse((Path(self.f.root) / F.rel_settings(M)).exists())
        self.config(judge_contract_required="")
        self.assertEqual(run(self.f, "settings", M)[0], 2)

    def test_pick_under_another_contract_refused(self):
        for d, name in (("E", "E"), ("C", "C"), ("Cp", "C prime")):
            self.f.picks = {"E": pick("E", 4, 2.0), "C": pick("C", 6, 0.5)}
            if d == "Cp":
                self.f.picks["Cp"] = dict(cpick(self.f.picks["C"], 0.5), judge_contract="old single judge")
            else:
                self.f.picks[d]["judge_contract"] = "old single judge"
            rc, _, err = run(self.f, "settings", M, "--write")
            self.assertEqual(rc, 2, d)
            self.assertIn("first not final: %s %s: %s %s: judge_contract 'old single judge', the config requires %r"
                          % (M, name, M, name, JC), err)
            self.assertEqual(len(err.strip().splitlines()), 1, err)
            self.assertFalse((Path(self.f.root) / F.rel_settings(M)).exists())

    def test_model_by_model_rule(self):
        """Owner 2026-12-06 (the all-models rule of 2026-12-05 cancelled): another model of the config that is not final
        (any of its three picks, or a failing ledger) does not block this model, and its picks are not even read; this
        model's own pick not final -> refused in one line naming it; recomputed on every run."""
        mc = self.f.mc
        self.config(models={"m0": mc, M: mc})                                 # m0 first in the config's model list
        other = {"E": dict(pick("E", 3, 1.0), model="m0"), "C": dict(pick("C", 5, 0.5), model="m0")}
        other["Cp"] = dict(cpick(other["C"], 0.5), model="m0")
        picks = {M: self.f.picks, "m0": other}
        read = []

        def lp(root, model, d):
            read.append(model)
            return json.loads(json.dumps(picks[model][d]))

        def cpp(root, model):
            read.append(model)
            return json.loads(json.dumps(picks[model].get("Cp") or self.f.cprime()))

        F.ledger_pick, F.cprime_pick = lp, cpp
        for d, bad in (("E", dict(other["E"], final=False)), ("C", dict(other["C"], choice=None)),
                       ("Cp", dict(other["Cp"], final=False)), ("E", dict(other["E"], rule_version="2026-12-03.2"))):
            keep = other[d]
            other[d] = bad
            rc, _, err = run(self.f, "settings", M)
            other[d] = keep
            self.assertEqual(rc, 0, (d, err))
        self.assertNotIn("m0", read)
        F.ledger_pick = lambda root, model, d: (_ for _ in ()).throw(SA.AdoptError(
            "sel_ledger pick %s %s failed: ASSERTION FAILED: x\n(rule_version y)" % (model, d))) if model == "m0" \
            else json.loads(json.dumps(picks[model][d]))
        rc, _, err = run(self.f, "settings", M, "--write")
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads((Path(self.f.root) / F.rel_settings(M)).read_text())["judge_contract"], JC)
        rc, _, err = run(self.f, "settings", "m0")
        self.assertEqual(rc, 2)
        self.assertIn("no settings for m0; first not final: m0 E: sel_ledger pick m0 E failed: ASSERTION FAILED: x | "
                      "(rule_version y)", err)
        self.assertEqual(len(err.strip().splitlines()), 1, err)
        F.ledger_pick = lp
        picks[M]["C"] = dict(picks[M]["C"], final=False)                      # this model, recomputed: no stored "done"
        rc, _, err = run(self.f, "shellvars", M, "tqtest")
        self.assertEqual(rc, 2)
        self.assertIn("no settings for %s; first not final: %s C: %s C: the pick is not final" % (M, M, M), err)
        self.assertEqual(len(err.strip().splitlines()), 1, err)

    def test_replay_mode_unaffected(self):
        """SEL_REPLAY=1 with fake picks: no key, no all-models rule; judge_contract None (fake picks carry none)."""
        self.config(judge_contract_required=None, models={"m0": self.f.mc, M: self.f.mc})
        F.ledger_pick = F.cprime_pick = None
        with env(SEL_REPLAY="1", SEL_FINAL_FAKE="4:2 6:0.5"):
            rc, out, err = run(self.f, "settings", M, "--write")
            self.assertEqual(rc, 0, err)
            st = json.loads((Path(self.f.root) / F.rel_settings(M)).read_text())
        self.assertEqual((st["schema"], st["fake"], st["judge_contract"]), (F.SCHEMA_SETTINGS, True, None))

    def test_plan2(self):
        """Owner 2026-12-06 (rule 4.7 plan 2): SEL_FINAL_PLAN2=1 with SEL_FINAL_FAKE on the final sets in another tree.
        Refused: with SEL_REPLAY=1, without the fake picks, without the C prime token, in the live tree, when the fake
        E cell / C layer / C prime cell is not the live final pick, or when the plan 2 C cell is not qualified in the
        live ledger; the fake picks without SEL_FINAL_PLAN2 are refused as before. Accepted otherwise: the C cell and the
        pair at the plan 2 strength, the live C prime, the required contract in every pick and in the settings, the
        live picks read from the live tree (never from the plan 2 tree); recomputed the same on a later run."""
        seen, verdicts = [], {}

        def lp(root, model, d, out=None):
            seen.append(out)
            return json.loads(json.dumps(self.f.picks[d]))

        def cpp(root, model, out=None):
            seen.append(out)
            return json.loads(json.dumps(self.f.cprime()))

        def lv(root, model, d, cell, out=None):
            seen.append(out)
            return verdicts.get(cell, "qualified")

        orig_lv = F.ledger_verdict
        saved = SA.OUT
        F.ledger_pick, F.cprime_pick, F.ledger_verdict = lp, cpp, lv
        try:
            SA.OUT = "plan2tree"
            good = "4:2 6:1 0.5"                       # live: E_L4_s2.00, C_L6_s0.50, C prime = C_L6_s0.50
            for kw, why in ((dict(SEL_REPLAY="1", SEL_FINAL_FAKE=good), "SEL_FINAL_PLAN2=1 is refused with SEL_REPLAY=1"),
                            (dict(SEL_FINAL_FAKE=None), 'SEL_FINAL_PLAN2=1 needs SEL_FINAL_FAKE="LE:SE LC:SC SCP"'),
                            (dict(SEL_FINAL_FAKE="4:2 6:1"), "is not 'LE:SE LC:SC SCP'"),
                            (dict(SEL_FINAL_FAKE="4:1.5 6:1 0.5"), "is not the final E pick E_L4_s2.00"),
                            (dict(SEL_FINAL_FAKE="4:2 5:1 0.5"), "is not the final C layer 6"),
                            (dict(SEL_FINAL_FAKE="4:2 6:1 0.75"), "is not the final C prime pick C_L6_s0.50")):
                with env(**dict(dict(SEL_REPLAY=None, SEL_FINAL_PLAN2="1"), **kw)):
                    rc, _, err = run(self.f, "settings", M, "--write")
                self.assertEqual(rc, 2, why)
                self.assertIn(why, err)
                self.assertEqual(len(err.strip().splitlines()), 1, err)
            for v in ("pending", "out"):
                verdicts["C_L6_s1.00"] = v
                with env(SEL_REPLAY=None, SEL_FINAL_PLAN2="1", SEL_FINAL_FAKE=good):
                    rc, _, err = run(self.f, "settings", M, "--write")
                self.assertEqual(rc, 2, v)
                self.assertIn("the C cell C_L6_s1.00 is %s in the live ledger" % v, err)
            verdicts.clear()
            with env(SEL_REPLAY=None, SEL_FINAL_PLAN2=None, SEL_FINAL_FAKE=good):
                rc, _, err = run(self.f, "settings", M, "--write")
            self.assertEqual(rc, 2)
            self.assertIn("SEL_FINAL_FAKE is refused without SEL_REPLAY=1 (or SEL_FINAL_PLAN2=1)", err)
            SA.OUT = SA.OUT_DEFAULT
            with env(SEL_REPLAY=None, SEL_FINAL_PLAN2="1", SEL_FINAL_FAKE=good):
                rc, _, err = run(self.f, "settings", M, "--write")
            self.assertEqual(rc, 2)
            self.assertIn("SEL_FINAL_PLAN2=1 needs SEL1203_OUT = a tree other than the live", err)
            self.assertFalse((Path(self.f.root) / SA.OUT_DEFAULT / "final" / M / "settings.json").exists())
            SA.OUT = "plan2tree"
            del seen[:]
            with env(SEL_REPLAY=None, SEL_FINAL_PLAN2="1", SEL_FINAL_FAKE=good):
                rc, _, err = run(self.f, "settings", M, "--write")
                self.assertEqual(rc, 0, err)
                rc2, _, err2 = run(self.f, "shellvars", M, "tqtest")
                self.assertEqual(rc2, 0, err2)
            sp = Path(self.f.root) / "plan2tree" / "final" / M / "settings.json"
            st = json.loads(sp.read_text())
            self.assertEqual((st["c_cell"], st["c_strength"], st["pair_cell"], st["cprime_cell"], st["cprime_same"]),
                             ("C_L6_s1.00", 1.0, F.pair_id(4, 2.0, 6, 1.0), "C_L6_s0.50", False))
            self.assertEqual((st["fake"], st["replay"], st["judge_contract"]), (True, False, JC))
            for k in ("pick_E", "pick_C", "pick_Cp"):
                self.assertEqual((st[k]["judge_contract"], st[k]["fake"]), (JC, F.PLAN2_TEXT), k)
            self.assertTrue(seen)
            self.assertEqual(set(seen), {SA.OUT_DEFAULT})
            self.assertFalse((Path(self.f.root) / SA.OUT_DEFAULT / "final" / M / "settings.json").exists())
        finally:
            SA.OUT = saved
            F.ledger_verdict = orig_lv

    def test_v2_settings_refused(self):
        run(self.f, "settings", M, "--write")
        sp = Path(self.f.root) / F.rel_settings(M)
        s2 = json.loads(sp.read_text())
        s2["schema"] = "sel1203.final_settings.v2"
        s2.pop("judge_contract")
        sp.write_text(json.dumps(s2, sort_keys=True))
        for argv in (("settings", M), ("settings", M, "--write"), ("shellvars", M, "tqtest"), ("status", M)):
            rc, _, err = run(self.f, *argv)
            self.assertEqual(rc, 2, argv)
            self.assertIn("made before the judge contract was part of the settings", err)
            self.assertEqual(len(err.strip().splitlines()), 1, err)
        self.assertEqual(json.loads(sp.read_text())["schema"], "sel1203.final_settings.v2")    # nothing migrated

    def test_contract_change_is_a_pick_change(self):
        self.assertEqual(run(self.f, "settings", M, "--write")[0], 0)
        new = "qa_two_axis_v6 two judges: another synthetic contract"
        self.config(judge_contract_required=new)
        self.f.picks = {"E": dict(pick("E", 4, 2.0), judge_contract=new), "C": dict(pick("C", 6, 0.5), judge_contract=new)}
        rc, _, err = run(self.f, "settings", M)
        self.assertEqual(rc, 2)
        self.assertIn("the pick changed after final answers were generated", err)


class TestJudgeContractReal(Base):
    """GPT's repro_old_contract_selection.py as a regression test (SPEC10 B2): the real sel_ledger / sel_cprime /
    compute_settings on test_sel_cprime's synthetic tree. Old single-judge contract on every judged record: the config
    without the key (as GPT's fixture) -> settings refused; with the key the ledger and sel_cprime refuse and so do the
    settings; the required contract on every record -> E, C, C prime final and the settings accepted."""

    def test_old_contract_selection(self):
        import test_sel_cprime as TC
        import test_sel_ledger as TL
        F.ledger_pick, F.cprime_pick = self._orig, self._orig_cp
        os.makedirs(self.f.root + "/toy")
        t = TC.build_c_tree(self.f.root + "/toy")
        for cid in TC.CANDS:
            TC.scores(t, cid, 5 if cid == TC.C_CELL else 0)
        for cid in R.grid_cells("E", 8):
            t.tune_scores(cid, TL.lows({"E_L3_s1.00": 5, "E_L2_s1.00": 4, "E_L4_s1.00": 4}.get(cid, 0)))
        for cid in ("E_L3_s1.00", "E_L2_s1.00", "E_L4_s1.00"):
            t.lines(cid, 150, 80, 40)
        TL.set_contract(t, TL.OLD_CONTRACT)
        mc = json.loads(Path(t.cfg).read_text())["models"][TL.MODEL]
        saved = (SA.CONFIG, SA.OUT)
        try:
            SA.CONFIG, SA.OUT = "toy/models.json", "toy"
            with self.assertRaises(SA.AdoptError) as cm:                     # GPT's fixture: no key in the config
                F.compute_settings(self.f.root, {"models": {TL.MODEL: mc}}, TL.MODEL)
            self.assertIn("config names no judge_contract_required", str(cm.exception))
            TL.require(t, TL.NEW_CONTRACT)
            cfg = SA.load_json(Path(t.cfg))
            for d in ("E", "C"):
                code, text = F.LG.run(["--config", t.cfg, "--records", t.rec, "--directions", t.dirs, "--json", "pick",
                                     TL.MODEL, d])
                self.assertEqual(code, 2, text)
                self.assertIn("is not the contract the config requires", text)
            code, text = F.CP.run(["--config", t.cfg, "--records", t.rec, "--directions", t.dirs, "--json", "pick",
                                   TL.MODEL])
            self.assertEqual(code, 2, text)
            with self.assertRaises(SA.AdoptError) as cm:
                F.compute_settings(self.f.root, cfg, TL.MODEL)
            self.assertIn("first not final: %s E: sel_ledger pick %s E failed" % (TL.MODEL, TL.MODEL), str(cm.exception))
            self.assertIn("is not the contract the config requires", str(cm.exception))
            TL.set_contract(t, TL.NEW_CONTRACT)
            st = F.compute_settings(self.f.root, cfg, TL.MODEL)
        finally:
            SA.CONFIG, SA.OUT = saved
        self.assertEqual((st["e_cell"], st["c_cell"], st["cprime_cell"], st["judge_contract"], st["rule_version"]),
                         ("E_L3_s1.00", "C_L3_s1.50", "C_L3_s1.50", TL.NEW_CONTRACT, R.RULE_VERSION))
        self.assertEqual({st["pick_E"]["judge_contract"], st["pick_C"]["judge_contract"], st["pick_Cp"]["judge_contract"]},
                         {TL.NEW_CONTRACT})


def J_NS(**kw):
    from types import SimpleNamespace
    return SimpleNamespace(**kw)


def run_group(cmd, env=None, timeout=120):
    """Subprocess in its own process group; the whole group is killed on timeout. Returns (code, out, err)."""
    import signal
    import subprocess
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise
    return p.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


PROJECT = HERE.parents[2]
LAUNCH_MODEL = "qwen3.5-9b"


def _bash4():
    try:
        return run_group(["bash", "-c", "[ ${BASH_VERSINFO[0]} -ge 4 ]"], timeout=30)[0] == 0
    except OSError:
        return False


@unittest.skipIf(str(PROJECT) == "/workspace/Truth_Decoupling", "launcher tests run on a host only, never in the container")
@unittest.skipUnless((PROJECT / SA.CONFIG_DEFAULT).is_file() and (PROJECT / "Iteration_01/results/sel_1203").is_dir()
                     and _bash4(), "server host only (live models config, bash 4)")
class TestLauncherDry(unittest.TestCase):
    """sel_final_run.sh DRYRUN in replay mode with fake picks (SPEC7 1.4): nothing is written, no GPU; the C prime arm
    appears in the same generation call as only-E and only-C, and in the adoption, only when it differs."""

    def dry(self, fake, set_name="tqtest"):
        e = dict(os.environ, SEL_PROJECT_DIR=str(PROJECT), SEL1203_CODE=os.path.relpath(str(HERE), str(PROJECT)),
                 SEL1203_OUT=os.path.relpath(str(PROJECT / "Iteration_01/results/sel_1203/dev_X4/launcher_dry"), str(PROJECT)),
                 SEL_REPLAY="1", SEL_FINAL_FAKE=fake, DRYRUN="1")
        for k in ("SEL_REPLAY_RECORDS", "SEL1203_CONFIG", "SEL1203_FINAL_CONFIG", "CARDS", "SEL_TAG"):
            e.pop(k, None)
        return run_group(["bash", str(HERE / "sel_final_run.sh"), LAUNCH_MODEL, set_name], env=e, timeout=300)

    def test_dry_same_and_differs(self):
        for set_name in ("tqtest", "fq600"):
            rc, out, err = self.dry("15:2 14:1.5", set_name)
            self.assertEqual(rc, 0, err)
            single = [ln for ln in out.splitlines() if ln.startswith("  single:")]
            self.assertEqual(len(single), 1, out)
            self.assertTrue(single[0].endswith("--arms x:E15.w.p2 x:C14.w.m1.5"), single[0])
            self.assertNotIn("C_L14_s0.50", out)
            self.assertIn("C prime same as C 1", out)
            rc, out, err = self.dry("15:2 14:1.5 0.5", set_name)
            self.assertEqual(rc, 0, err)
            single = [ln for ln in out.splitlines() if ln.startswith("  single:")]
            self.assertTrue(single[0].endswith("--arms x:E15.w.p2 x:C14.w.m1.5 x:C14.w.m0.5"), single[0])
            adopt = [ln for ln in out.splitlines() if ln.startswith("  adopt:")][0]
            self.assertEqual(adopt.count("="), 5, adopt)
            self.assertIn(" C_L14_s0.50=", adopt)
            self.assertIn("C prime same as C 0", out)
            self.assertEqual(len([ln for ln in out.splitlines() if ln.startswith("  output:")]), 4 + (1 if set_name == "fq600" else 0))
        self.assertFalse((PROJECT / "Iteration_01/results/sel_1203/dev_X4/launcher_dry").exists())

    def test_dry_bad_token(self):
        rc, out, err = self.dry("15:2 14:1.5 0.3")
        self.assertEqual(rc, 2, (out, err))


class TestRealConfig(unittest.TestCase):
    def test_structure(self):
        fc = json.loads(REAL_FINAL.read_text())
        self.assertEqual(fc["schema"], F.SCHEMA_FINAL_CFG)
        self.assertEqual(sorted(fc["sets"]), sorted(F.SETS))
        self.assertEqual((fc["sets"]["tqtest"]["n"], fc["sets"]["fq600"]["n"], fc["sets"]["fq772"]["n"]), (529, 600, 772))
        for k in set(F.ENTRY_KEYS["tq"]) | set(F.ENTRY_KEYS["ns"]):
            self.assertRegex(fc["entries"][k]["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(fc["generation"]["max_new_tokens"], 48)


if __name__ == "__main__":
    unittest.main()
