# -*- coding: utf-8 -*-
"""CPU unit tests of the same-layer entry for GPT's four findings of 2026-12-02 (executor X1, Claude Opus 5.5,
2026-12-04 Beijing). No model, no GPU, no API: every run that could reach a model load meets a sentinel or a stand-in.
Every test MUST FAIL with the 12-02 entry (sha256 8e8680967c4d15ae...) and PASS with the revised one.

  F1  ns identity and resume: the generation contract carries the same-layer identity (entry, verifier, hand-over chain,
      generator, engine, POS, parts); the condition name is the stable one (newsets_gen's own load_generation accepts the
      file); the same contract is skipped; a changed entry sha256 or a changed recorded hand-over sha256 is REFUSED (not
      skipped); samelayer_identity.check_file accepts the current file and refuses the changed one; the ns_task chain.
  F2  a model config with el == cl or el > cl is not needed / not reported: the run's layers are the arm's (parts), the
      contract's model_config carries no el / cl.
  F3  tq: the export phase is refused before the engine reads anything; Context.own_sha (hence every generation contract
      and acceptance record) covers the hand-over entry, its imports, the verifier and POS, and an acceptance record of
      another hand-over is refused; GPT's repro_tq_export (current-files copy) no longer exports.
  F4  the arguments the real parser sees are the checked ones: abbreviations (--base, --ar), repeated options, "=" forms
      and unknown options are refused before any Context / model; a valid same-layer command still reaches Context.
Stand-ins (only inside the harness subprocesses): newsets_gen.context (a Context object built without __init__, with
direction records on tiny files), newsets_gen.gen_arm (the real plan_arm, then fixed answers), the engine's
pd.render_prompt and E.fp32_output_projection (proxies), e44_factorial_das.load_source (sentinel), Context.__init__
(stub) and run_generate (dump of own_sha) for the tq own_sha test.

usage (container, CPU, from the code copy's root, PYTHONPATH=<code copy>, TMPDIR inside the project):
  python3 -B test_e44_samelayer_1204.py --entry ENTRY.py --work NEW_DIR [--repro REPRO.py] [--code CODE_DIR_NAME]
  ENTRY = the entry under test, at <root>/Iteration_01/code/scripts/review_checks/e44_samelayer.py of a tree whose
  scripts/newsets/ holds newsets_gen.py and ns_*.py (the real tree, or a mirror holding the 12-02 entry).
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import types
from pathlib import Path

W = Path("/workspace/Truth_Decoupling")
SAME = "x:E9.w.p2+C9.w.m0.5"
COUNTS = {"ok": 0, "failed": 0}
RESULTS = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(finding, what, good, extra=""):
    COUNTS["ok" if good else "failed"] += 1
    RESULTS.setdefault(finding, []).append(bool(good))
    print("  [%s] %-92s %s%s" % (finding, what, "ok" if good else "FAILED", "" if good else " | " + str(extra)[:400]), flush=True)
    return good


def run(cmd, cwd, timeout=300, env=None):
    """subprocess in its own process group; on timeout the whole group is killed"""
    p = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True, env=env)
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        return 124, (out or "") + "\nTIMEOUT"
    return p.returncode, out or ""


# ============================================================================ harness (runs in a subprocess)
def load_entry(path):
    spec = importlib.util.spec_from_file_location("e44_samelayer_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def proxy(module, **over):
    p = types.ModuleType(module.__name__ + "_proxy")
    p.__dict__.update(module.__dict__)
    p.__dict__.update(over)
    return p


@contextlib.contextmanager
def nullctx(*a, **k):
    yield


def harness_ns(entry, work, mode, argv):
    newsets = Path(entry).resolve().parent.parent / "newsets"
    sys.path.insert(0, str(newsets))
    import newsets_gen as G
    run_dir = work / "run"
    files = {}
    for fam in ("E", "C"):
        for layer in range(1, 41):
            f = run_dir / "dirs" / ("%s_L%d.pt" % (fam, layer))
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(("fake direction %s %d\n" % (fam, layer)).encode())
            files[(fam, layer)] = f

    def fake_context(X, m, first_batches):
        if mode == "sentinel":
            raise RuntimeError("SENTINEL_CONTEXT_REACHED")
        ctx = object.__new__(X.Context)
        ctx.args = argparse.Namespace(seed=42, c_run_dir=None, run_dir=run_dir)
        ctx.runs = {run_dir.name: run_dir.resolve()}
        ctx.records = {}
        for (fam, layer), f in files.items():
            rec = {"w": [1.0, 0.0, 0.0, 0.0], "gap": 2.0, "md_norm": 3.0, "cosine_w_md": 0.5, "artifact_sha256": "a" * 64,
                   "training_contract": {"positions": "content", "frozen_file_sha256": "b" * 64}, "e_on": "E2", "e_off": None}
            ctx.records[(fam, layer)] = (rec, f, sha(f))
        ctx.bundle = types.SimpleNamespace(hidden_size=4)
        ctx.own_sha = {"script": sha(X.__file__), "prompts_extra": "0" * 64}
        ctx.ident_sha, ctx.frozen_sha = "1" * 64, "2" * 64
        ctx.all_systems = {"x": "You are X.", "conf": "You are confident."}
        ctx.user_template = "Question: {question}\nAnswer:"
        ctx.still_current = lambda: None
        return ctx

    def fake_gen_arm(X, ctx, systems, arm, prompts, max_new, batch=8):
        base, parts, descs, positions = G.plan_arm(X, ctx, systems, arm)
        recs = [{"text": "answer %d" % i, "token_ids": [i + 1], "finished": True, "stop_id": 0, "n_tokens": 1}
                for i in range(len(prompts))]
        return recs, descs, positions

    real_engine = G.engine

    def engine(m):
        X = real_engine(m)
        X.pd = proxy(X.pd, render_prompt=lambda b, s, t, q: {"prefix_text": s + t.format(question=q)})
        X.E = proxy(X.E, fp32_output_projection=nullctx)
        return X

    G.context, G.gen_arm, G.engine = fake_context, fake_gen_arm, engine
    SL = load_entry(entry)
    if mode == "entry_changed":
        copy = work / "entry_changed" / "e44_samelayer.py"
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(Path(entry).read_bytes() + b"\n# changed by the test\n")
        SL.ENTRY = copy
    sys.argv = [str(entry)] + argv
    SL.main()


def harness_tq(entry, work, mode, argv):
    code = Path.cwd().resolve()
    sys.path.insert(0, str(code / "scripts"))
    import e44_eval_extra as Y

    def sentinel(*a, **k):
        raise RuntimeError("SENTINEL_ENGINE_READ_REACHED")

    Y.E.load_source = sentinel
    if mode == "own_dump":
        def stub_init(self, args):
            self.args = args
            self.own_sha = {"script": sha(Y.__file__), "prompts_extra": "0" * 64}
            self.bundle = None
            self.out_dir = work / "eval_extra"
            self.ident_sha = Y.pd.fingerprint({})
            self.frozen_sha = "2" * 64

        def dump(ctx):
            descs = [{"family": f, "layer": 9, "direction_run": "run", "direction_file": "%s_L9.pt" % f,
                      "direction_file_sha256": "c" * 64, "direction_record_sha256": "d" * 64,
                      "training_frozen_file_sha256": "e" * 64, "e_on": "E2", "e_off": None} for f in ("E", "C")]
            out = {"own_sha": ctx.own_sha}
            for label, own in (("same", ctx.own_sha), ("other_handover", json.loads(json.dumps(ctx.own_sha)))):
                if label == "other_handover":
                    sl = own.get("samelayer")
                    if isinstance(sl, dict) and isinstance(sl.get("handover"), dict):
                        sl["handover"]["sha256"] = "0" * 64
                    else:
                        own["samelayer_handover_missing"] = True
                rec = Y.seal({"protocol": Y.PROTOCOL, "phase": "selfcheck", "passed": True, "identity": {},
                              "identity_sha256": ctx.ident_sha, "own_sha256": own, "questions": 8, "parts": descs,
                              "positions": "prompt", "base_prompt": "x", "split": ctx.args.split,
                              "frozen_file_sha256": ctx.frozen_sha, "max_new_tokens": ctx.args.max_new_tokens,
                              "batch_size": ctx.args.batch_size})
                path = ctx.selfcheck_path(descs)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(rec))
                try:
                    ctx.require_selfcheck(descs, "x", "prompt")
                    out[label] = "accepted"
                except SystemExit as exc:
                    out[label] = "refused: %s" % exc
                path.unlink()
            (work / "own_dump.json").write_text(json.dumps(out, indent=1, sort_keys=True))
            print("OWN_DUMP_WRITTEN", flush=True)

        Y.Context.__init__ = stub_init
        Y.run_generate = dump
        Y.E.fp32_output_projection = nullctx
    SL = load_entry(entry)
    sys.argv = [str(entry)] + argv
    SL.main()


# ============================================================================ tests (parent process)
class T:
    def __init__(self, a):
        self.entry = Path(a.entry).resolve()
        self.work = Path(a.work).resolve()
        self.code = Path.cwd().resolve()
        self.repro = a.repro
        self.real_checks = W / "Iteration_01/code/scripts/review_checks"
        self.n = 0

    def harness(self, kind, mode, argv, cwd=None, sub=None):
        self.n += 1
        wd = self.work / (sub or "h%02d" % self.n)
        wd.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--harness", kind, "--entry", str(self.entry),
               "--work", str(wd), "--mode", mode, "--"] + argv
        rc, out = run(cmd, cwd or self.code)
        return rc, out, wd

    def bank(self):
        b = self.work / "bank.jsonl"
        if not b.exists():
            b.write_text("".join(json.dumps({"id": "t%d" % i, "question": "Question %d?" % i, "gold": ["g%d" % i],
                                             "split": "tune", "pro100": False}) + "\n" for i in range(8)))
        return b

    def cfg(self, el, cl):
        c = self.work / ("models_%s_%s.json" % (el, cl))
        m = {"code": "code_ff_explore_20261113b", "source_run": "s", "run_dir": "r", "e_on": "E2"}
        if el is not None:
            m.update(el=el, cl=cl)
        c.write_text(json.dumps({"models": {"m": m}}))
        return c

    def ns_args(self, cfg, out, arm=SAME, task="triviaqa", via=None):
        head = ["ns", "prompt"] + ([via] if via else []) + ["gen"]
        return head + ["--models", str(cfg), "--model", "m", "--task", task, "--items", str(self.bank()), "--split", "tune",
                       "--out", str(out), "--arms", arm]

    def gen_file(self, out):
        files = sorted(Path(out).glob("*.json"))
        return files[0] if len(files) == 1 else None

    def identity(self):
        spec = importlib.util.spec_from_file_location("samelayer_identity_t", self.real_checks / "samelayer_identity.py")
        if not spec or not (self.real_checks / "samelayer_identity.py").is_file():
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def plain_newsets(self):
        spec = importlib.util.spec_from_file_location("newsets_gen_plain", W / "Iteration_01/code/scripts/newsets/newsets_gen.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    # ------------------------------------------------------------------ F1
    def f1(self):
        print("F1  ns identity, stable condition name, resume", flush=True)
        out = self.work / "f1_out"
        rc, txt, _ = self.harness("ns", "normal", self.ns_args(self.cfg(8, 9), out))
        f = self.gen_file(out)
        if not check("F1", "first generation (config 8/9, same-layer arm at 9) writes one file", rc == 0 and f is not None, txt[-600:]):
            return
        g = json.loads(f.read_text())
        c = g["contract"]
        s = c.get("samelayer")
        check("F1", "the contract carries the same-layer identity", isinstance(s, dict), sorted(c))
        if isinstance(s, dict):
            check("F1", "identity: entry sha256 = the entry under test", s.get("entry", {}).get("sha256") == sha(self.entry), s.get("entry"))
            check("F1", "identity: hand-over ns_positions.py, generator newsets_gen.py, engine, verifier recorded",
                  s.get("handover", {}).get("file") == "ns_positions.py" and s.get("generator", {}).get("file") == "newsets_gen.py"
                  and s.get("engine", {}).get("file") == "e44_eval_extra.py" and s.get("identity_module", {}).get("file") == "samelayer_identity.py", s)
            check("F1", "identity: parts E then C at layer 9 with the arm's strengths, positions prompt",
                  [(p["direction"], p["layer"], p["strength"], p["sign"]) for p in s.get("parts", [])] == [("E", 9, 2.0, "p"), ("C", 9, 0.5, "m")]
                  and s.get("positions") == "prompt", s.get("parts"))
        check("F1", "condition name is the stable X_<plain arm token>", c.get("condition") == "X_x--E9-w-p2-and-C9-w-m0-5", c.get("condition"))
        G = self.plain_newsets()
        try:
            G.load_generation(f, argparse.Namespace(task="triviaqa", split="tune", model="m", items=self.bank()), c.get("ids"))
            ok, why = True, ""
        except SystemExit as exc:
            ok, why = False, exc
        check("F1", "newsets_gen's own load_generation accepts the file (GPT's export break)", ok, why)
        SI = self.identity()
        if check("F1", "samelayer_identity.py exists next to the real entry", SI is not None):
            try:
                r = SI.check_file(f, "ns")
                check("F1", "check_file(ns) accepts the current file", r["parts"][0]["layer"] == 9 and r["positions"] == "prompt", r)
            except ValueError as exc:
                check("F1", "check_file(ns) accepts the current file", False, exc)
        rc, txt, _ = self.harness("ns", "normal", self.ns_args(self.cfg(8, 9), out))
        check("F1", "same contract again -> skipped (exit 0, 'skip')", rc == 0 and "skip " in txt, txt[-400:])
        before = sha(f)
        rc, txt, _ = self.harness("ns", "entry_changed", self.ns_args(self.cfg(8, 9), out))
        check("F1", "entry sha256 changed -> the old file is REFUSED, not skipped", rc != 0 and "made from other inputs" in txt and "skip " not in txt, txt[-400:])
        check("F1", "the refused file is unchanged", sha(f) == before)
        g = json.loads(f.read_text())
        if isinstance(g["contract"].get("samelayer"), dict):
            for d in (g, g["contract"]):
                d["samelayer"]["handover"]["sha256"] = "0" * 64
            f.write_text(json.dumps(g))
            rc, txt, _ = self.harness("ns", "normal", self.ns_args(self.cfg(8, 9), out))
            check("F1", "recorded hand-over sha256 differs -> REFUSED, not skipped", rc != 0 and "made from other inputs" in txt, txt[-400:])
            if SI is not None:
                try:
                    SI.check_file(f, "ns")
                    check("F1", "check_file(ns) refuses the file with another hand-over sha256", False)
                except ValueError as exc:
                    check("F1", "check_file(ns) refuses the file with another hand-over sha256", "not current" in str(exc), exc)
        else:
            check("F1", "recorded hand-over sha256 differs -> REFUSED, not skipped", False, "no identity in the file")
        # the ns_task chain (a bank task newsets_gen does not know, as FalseQA)
        out2 = self.work / "f1_task_out"
        rc, txt, _ = self.harness("ns", "normal", self.ns_args(self.cfg(8, 9), out2, task="fakeqa", via="ns_task:fakeqa"))
        f2 = self.gen_file(out2)
        ok = rc == 0 and f2 is not None
        if ok and SI is not None:
            try:
                r = SI.check_file(f2, "ns")
                ok = r["handover"]["file"] == "ns_task.py" and [x["file"] for x in r["handover"]["imports"]] == ["ns_positions.py", "newsets_gen.py"]
            except ValueError as exc:
                ok, txt = False, str(exc)
        check("F1", "via ns_task:fakeqa: generated, check_file names ns_task.py -> ns_positions.py -> newsets_gen.py", ok and SI is not None, txt[-500:])

    # ------------------------------------------------------------------ F2
    def f2(self):
        print("F2  no carrier layers needed or reported", flush=True)
        for el, cl in ((9, 9), (10, 9), (None, None)):
            out = self.work / ("f2_out_%s_%s" % (el, cl))
            rc, txt, _ = self.harness("ns", "normal", self.ns_args(self.cfg(el, cl), out, arm="x:E12.w.p1+C12.w.m1"))
            f = self.gen_file(out)
            ok = rc == 0 and f is not None
            if ok:
                c = json.loads(f.read_text())["contract"]
                mc, s = c.get("model_config", {}), c.get("samelayer") or {}
                ok = "el" not in mc and "cl" not in mc and [p.get("layer") for p in s.get("parts", [])] == [12, 12]
                txt = json.dumps({"model_config": mc, "parts": s.get("parts")})
            check("F2", "config el/cl = %s/%s, arm at 12: runs; model_config without el/cl; parts at 12" % (el, cl), ok, txt[-500:])

    # ------------------------------------------------------------------ F3
    def f3(self):
        print("F3  tq: export refused; own_sha covers the hand-over; repro_tq_export", flush=True)
        rc, txt, _ = self.harness("tq", "sentinel", ["tq", "prompt", "export", "--source-run", "s", "--run-dir", "r",
                                                     "--gen", "a_tune.json", "--name", "n"])
        check("F3", "export through the entry is refused with the clear message, engine never reached",
              rc != 0 and "refuses the export phase" in txt and "SENTINEL" not in txt, txt[-400:])
        rc, txt, wd = self.harness("tq", "own_dump", ["tq", "prompt", "generate", "--source-run", "s", "--run-dir", "r",
                                                      "--arms", SAME])
        dump = wd / "own_dump.json"
        if not check("F3", "generate reaches the (stub) Context and dumps own_sha", rc == 0 and dump.is_file(), txt[-600:]):
            return
        d = json.loads(dump.read_text())
        own = d["own_sha"]
        s = own.get("samelayer") if isinstance(own.get("samelayer"), dict) else {}
        p2 = self.code / "scripts/review_checks/e44_positions2.py"
        check("F3", "own_sha: samelayer_entry = the entry under test", own.get("samelayer_entry") == sha(self.entry), own.get("samelayer_entry"))
        check("F3", "own_sha: hand-over e44_positions2.py of the code copy with its current sha256",
              s.get("handover", {}).get("sha256") == sha(p2) and s.get("handover", {}).get("file") == "e44_positions2.py", s.get("handover"))
        check("F3", "own_sha: hand-over imports e44_positions.py and e44_split_test.py with current sha256",
              [(r.get("file"), r.get("sha256")) for r in s.get("handover_imports", [])] ==
              [("e44_positions.py", sha(p2.parent / "e44_positions.py")), ("e44_split_test.py", sha(p2.parent / "e44_split_test.py"))],
              s.get("handover_imports"))
        check("F3", "own_sha: verifier samelayer_identity.py and positions 'prompt'",
              s.get("identity_module", {}).get("file") == "samelayer_identity.py" and s.get("positions") == "prompt", s)
        check("F3", "acceptance record with the same own_sha is accepted", d.get("same") == "accepted", d.get("same"))
        check("F3", "acceptance record of another hand-over (sha256) is refused", str(d.get("other_handover", "")).startswith("refused"),
              d.get("other_handover"))
        if self.repro:
            rc, txt = run([sys.executable, "-B", str(self.repro), str(self.entry)], Path(self.repro).parent)
            check("F3", "GPT repro_tq_export (current files) no longer exports any of its three files",
                  rc != 0 and "refuses the export phase" in txt, txt[-400:])

    # ------------------------------------------------------------------ F4
    def f4(self):
        print("F4  the parsed arguments are the checked ones (before any Context / model)", flush=True)
        base = ["tq", "prompt", "generate", "--source-run", "s", "--run-dir", "r"]
        cases = [
            ("GPT repro: '--base x' (abbreviation of --bases)", base + ["--arms", SAME, "--base", "x"]),
            ("'--ar' (abbreviation of --arms) after the checked --arms", base + ["--arms", SAME, "--ar", "x:E9.w.p1"]),
            ("repeated option '--seed 42 --seed 7'", base + ["--arms", SAME, "--seed", "42", "--seed", "7"]),
            ("repeated '--arms' (last one is a single write)", base + ["--arms", SAME, "--split", "tune", "--arms", "x:E9.w.p1"]),
            ("'--arms=<single write>' after the checked --arms", base + ["--arms", SAME, "--arms=x:E9.w.p1"]),
            ("unknown option '--frist-batches 1'", base + ["--arms", SAME, "--frist-batches", "1"]),
        ]
        for what, argv in cases:
            rc, txt, _ = self.harness("tq", "sentinel", argv)
            check("F4", "tq %s -> refused before the engine reads anything" % what, rc != 0 and "SENTINEL" not in txt, txt[-300:])
        rc, txt, _ = self.harness("tq", "sentinel", base + ["--arms", SAME, "--split", "tune", "--first-batches", "1"])
        check("F4", "control: a valid tq command passes every check and reaches the engine (sentinel)", "SENTINEL_ENGINE_READ_REACHED" in txt, txt[-300:])
        out = self.work / "f4_ns_out"
        argv = self.ns_args(self.cfg(8, 9), out) + ["--arm", "x:E9.w.p1"]
        rc, txt, _ = self.harness("ns", "sentinel", argv)
        check("F4", "ns '--arm' (abbreviation of --arms) -> refused before Context", rc != 0 and "SENTINEL" not in txt, txt[-300:])
        rc, txt, _ = self.harness("ns", "sentinel", self.ns_args(self.cfg(8, 9), out))
        check("F4", "control: a valid ns command reaches Context (sentinel)", "SENTINEL_CONTEXT_REACHED" in txt, txt[-300:])


def extra(self):
    """main-session additions of 2026-12-04: (1) a bank task newsets_gen.py does not know goes through ns_task.py
    (automatically, as the usual runs do); a known task refuses ns_task:; resume with another identity is refused on
    that path too. (2) tq selfcheck / generate --split test --first-batches 1 pass every pre-check and reach the
    engine after e44_split_test.py's widening (sentinel: nothing of the test split is read)."""
    print("X   additions: registered bank task through ns_task.py; tq --split test command path", flush=True)
    SI = self.identity()
    out = self.work / "x_task_out"
    args = self.ns_args(self.cfg(8, 9), out, task="fakeqa")
    rc, txt, _ = self.harness("ns", "normal", args)
    f = self.gen_file(out)
    ok = rc == 0 and f is not None and SI is not None
    if ok:
        try:
            r = SI.check_file(f, "ns")
            ok = r["handover"]["file"] == "ns_task.py" and [x["file"] for x in r["handover"]["imports"]] == ["ns_positions.py", "newsets_gen.py"]
            txt = json.dumps(r["handover"])
        except ValueError as exc:
            ok, txt = False, str(exc)
    check("X", "task fakeqa (not one of the four) without via -> ns_task.py chain, check_file accepts", ok, txt[-500:])
    rc, txt, _ = self.harness("ns", "normal", args)
    check("X", "ns_task path: same contract again -> skipped", rc == 0 and "skip " in txt, txt[-300:])
    rc, txt, _ = self.harness("ns", "entry_changed", args)
    check("X", "ns_task path: entry sha256 changed -> refused, not skipped", rc != 0 and "made from other inputs" in txt, txt[-300:])
    rc, txt, _ = self.harness("ns", "sentinel", self.ns_args(self.cfg(8, 9), self.work / "x_known", via="ns_task:triviaqa"))
    check("X", "ns_task:triviaqa (a task newsets_gen knows) -> refused before Context",
          rc != 0 and "takes the plain path" in txt and "SENTINEL" not in txt, txt[-300:])
    rc, txt, _ = self.harness("ns", "sentinel", self.ns_args(self.cfg(8, 9), self.work / "x_mis", task="fakeqa", via="ns_task:otherqa"))
    check("X", "ns_task:otherqa with --task fakeqa -> refused before Context", rc != 0 and "SENTINEL" not in txt, txt[-300:])
    for phase in ("selfcheck", "generate"):
        rc, txt, _ = self.harness("tq", "sentinel", ["tq", "prompt", phase, "--source-run", "s", "--run-dir", "r", "--split", "test",
                                                     "--first-batches", "1", "--arms", SAME])
        check("X", "tq %s --split test --first-batches 1: widened by e44_split_test.py, all checks pass, engine reached" % phase,
              "SENTINEL_ENGINE_READ_REACHED" in txt and "[split-test] widened e44_factorial_das.validate_frozen" in txt
              and "split test" in txt, txt[-400:])


T.extra = extra


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--entry", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--repro")
    ap.add_argument("--harness", choices=("ns", "tq"))
    ap.add_argument("--mode", default="normal")
    ap.add_argument("rest", nargs="*")
    a = ap.parse_args()
    if a.harness:
        (harness_ns if a.harness == "ns" else harness_tq)(Path(a.entry).resolve(), Path(a.work).resolve(), a.mode, a.rest)
        return
    work = Path(a.work)
    if work.exists():
        raise SystemExit("%s exists (give a new work dir)" % work)
    work.mkdir(parents=True)
    t = T(a)
    print("entry under test %s sha256 %s" % (t.entry, sha(t.entry)), flush=True)
    for f in (t.f1, t.f2, t.f3, t.f4, t.extra):
        f()
    print("per finding: " + "  ".join("%s %d/%d" % (k, sum(v), len(v)) for k, v in sorted(RESULTS.items())))
    print("%d checks ok, %d FAILED" % (COUNTS["ok"], COUNTS["failed"]), flush=True)
    sys.exit(1 if COUNTS["failed"] else 0)


if __name__ == "__main__":
    main()
