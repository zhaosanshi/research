# Iteration_01 (executor, Claude Opus 5.5, 2026-12-02 Beijing): CPU unit test of the SEPARATE same-layer entry
# scripts/review_checks/e44_samelayer.py (the 11-29 engine edit is reverted; the engine stays byte-identical).
# Adapted from diag/test_same_layer_1129.py (unchanged). No model, no GPU, writes nothing. NOT REVIEWED YET.
#   (a) state: with the entry installed on a fresh copy of the unchanged engine, generate_two on a tiny identity model
#       (random tensors): same-layer E then C = input + the manual sum of the two writes at the write positions
#       (float32, atol 1e-5), unchanged elsewhere (exact), zero amounts leave it unchanged (exact), second zero = the
#       single first write; in bfloat16 the state equals the two-step rounding ((h + E) rounded, + C, rounded) exactly
#       (max difference to the one-step sum is printed); the installed generate_two refuses two different layers
#   (b) refusals: the installed parse_arm and the entry's argument check refuse every different-layer arm, single-write
#       arm, C-then-E same-layer arm, E+E / C+C, three writes and any rand same-layer arm; --bases and export without
#       --gen are refused; Context.own_sha / still_current / selfcheck_path changes (fake Context init, no model)
#   (c) no leak: after importing the entry and installing it, the engine file still hashes to the original, a fresh copy
#       of the engine (and a plain "import e44_eval_extra") still refuses same-layer arms and same-layer generate_two,
#       keeps the original Context methods; install refuses an engine file with another sha256 (the 11-29 copy)
#   (d) archived arm names (read from the "arm" field of every json in --gen-dirs, read-only): the unchanged engine's
#       parse_arm after the install gives the same result as before the install, and accepts every archived name;
#       the installed parse_arm refuses every archived name that is not a same-layer E-then-C arm
#   (e) for the same-layer forms the entry accepts, its parse result equals that of the reverted 11-29 engine edit
#       (--old-1129, read-only copy); the entry accepts a synthetic name iff it is same-layer E then C without rand
#   (f) optional smokes (subprocess, exit before any model load): tq from the code copy's root and ns from the
#       project root print the entry's header and stop at the engine's / newsets_gen's own argument check
# usage (container, CPU, from a code copy's root, PYTHONPATH=<code copy>):
#   python3 -B test_same_layer_split_1202.py --entry ENTRY.py --old-1129 OLD_1129_ENGINE.py --gen-dirs DIR [DIR ...]
#       [--smoke-root PROJECT_ROOT --smoke-models CONFIG --smoke-model NAME]
import argparse
import glob
import hashlib
import importlib
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ENGINE_SHA256 = "4438a282d3e0c12c396e688e65daa2172297fc9a43fd407dd4b3e340869cab18"
COUNTS = {"ok": 0, "failed": 0}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path, src=None):
    """a file as a module under NAME (its own imports resolved from the code copy's scripts/ folder)"""
    src = open(path, encoding="utf-8").read() if src is None else src
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = path
    sys.modules[name] = mod
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


def check(what, good, extra=""):
    COUNTS["ok" if good else "failed"] += 1
    print("  %-96s %s%s" % (what, "ok" if good else "FAILED", "" if good else " " + extra), flush=True)
    return good


def outcome(Y, arm, kp):
    try:
        return ("ok", Y.parse_arm(arm, kp))
    except SystemExit as e:
        return ("refused", str(e).split(":")[0])


def expected_parse(arm):
    base, body = arm.split(":")
    parts = [re.match(r"^([EC])(\d+)\.(\w+)\.([pm])([\d.]+)$", p).groups() for p in body.split("+")]
    return (base, [dict(family=f, layer=int(l), kind=k, beta=float(v) * (1 if sg == "p" else -1)) for f, l, k, sg, v in parts])


def fake_bundle(dtype):
    import torch
    from torch import nn
    torch.manual_seed(20261202)
    V, H, T, B = 50, 16, 7, 3

    class Layer(nn.Module):
        def forward(self, h):
            return (h,)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V, H)
            self.layers = nn.ModuleList([Layer() for _ in range(3)])
            self.generation_config = SimpleNamespace(eos_token_id=0)

        def forward(self, input_ids=None, attention_mask=None, **kw):
            h = self.emb(input_ids)
            for l in self.layers:
                h = l(h)[0]
            return h

    model = Model().eval().to(dtype)
    ids = torch.randint(1, V, (B, T))
    prompts = [{"prefix_text": str(b), "prefix_ids": ids[b].tolist(), "prompt_length": T, "content_start": 2} for b in range(B)]

    def encode(texts):
        rows = [ids[int(t)] for t in texts]
        return {"input_ids": torch.stack(rows), "attention_mask": torch.ones((len(rows), T), dtype=torch.long)}
    bundle = SimpleNamespace(model=model, device=torch.device("cpu"), layer=lambda i: model.layers[i], encode=encode,
                             tokenizer=SimpleNamespace(decode=lambda x, skip_special_tokens=True: ""))
    return bundle, model, ids, prompts, H, B, T


def run_two(Y, bundle, model, prompts, parts):
    """state entering layer 2 (= after layers 0 and 1, both identity) of one prefill forward of generate_two"""
    import torch
    seen = {}

    def capture(module, args):
        seen["h"] = args[0].detach().clone()
    cap = model.layers[2].register_forward_pre_hook(capture)

    def fake_generate(bundle, inputs, max_new_tokens):       # one prefill forward, then the stop token
        bundle.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        return None, torch.cat([inputs["input_ids"], torch.zeros((inputs["input_ids"].shape[0], 1), dtype=torch.long)], 1)
    real = Y.greedy_generate
    Y.greedy_generate = fake_generate
    try:
        Y.generate_two(bundle, prompts, parts, max_new_tokens=1, batch_size=8, positions="prompt")
    finally:
        Y.greedy_generate = real
        cap.remove()
    return seen["h"]


def test_state(Y):
    import torch
    pd = Y.pd
    ok = True
    bundle, model, ids, prompts, H, B, T = fake_bundle(torch.float32)
    dE, dC = torch.randn(H), torch.randn(H)
    aE, aC = 2.5, -1.3
    wE, wC = {"direction": dE, "amount": aE}, {"direction": dC, "amount": aC}
    with torch.no_grad():
        h0 = model.emb(ids)
    mask = torch.zeros((B, T), dtype=torch.bool)
    mask[:, 2:] = True
    manual = h0 + mask[..., None] * (aE * pd.unit(dE) + aC * pd.unit(dC))[None, None, :]
    same = run_two(Y, bundle, model, prompts, [(1, wE), (1, wC)])
    ok &= check("(a) same layer E then C: state after the layer = input + manual sum (write positions, atol 1e-5)",
                bool(torch.allclose(same, manual, atol=1e-5, rtol=0)), "max diff %.3g" % float((same - manual).abs().max()))
    ok &= check("(a) same layer: positions outside the write rule untouched (exact)", bool(torch.equal(same[:, :2], h0[:, :2])))
    ok &= check("(a) same layer, hooks in the other order (C then E given to generate_two): same state up to rounding",
                bool(torch.allclose(run_two(Y, bundle, model, prompts, [(1, wC), (1, wE)]), same, atol=1e-6, rtol=0)))
    z = run_two(Y, bundle, model, prompts, [(1, dict(wE, amount=0.0)), (1, dict(wC, amount=0.0))])
    ok &= check("(a) same layer, both amounts zero: state unchanged (exact)", bool(torch.equal(z, h0)))
    one = run_two(Y, bundle, model, prompts, [(1, wE), (1, dict(wC, amount=0.0))])
    single = h0 + mask[..., None] * (aE * pd.unit(dE))[None, None, :]
    ok &= check("(a) same layer, second amount zero = the single first write", bool(torch.allclose(one, single, atol=1e-6, rtol=0)))
    try:
        run_two(Y, bundle, model, prompts, [(0, wE), (1, wC)])
        refused = False
    except ValueError:
        refused = True
    ok &= check("(a) installed generate_two refuses two different layers (ValueError)", refused)
    import inspect
    ok &= check("(a) installed generate_two keeps the engine's torch.no_grad decorator",
                inspect.unwrap(Y.generate_two) is not Y.generate_two)
    # bfloat16 residual: the two hooks round after each addition
    bundle, model, ids, prompts, H, B, T = fake_bundle(torch.bfloat16)
    with torch.no_grad():
        h0 = model.emb(ids)

    def hook_write(d, a):            # exactly ShiftHook's arithmetic: float32 amount [1] times d / |d| in float32
        u = d.float()
        return torch.as_tensor(a).float().reshape(-1)[:, None] * (u / u.norm())
    uE, uC = hook_write(dE, aE)[0], hook_write(dC, aC)[0]
    m = mask[..., None]
    step1 = torch.where(m, (h0.float() + uE).to(torch.bfloat16), h0)
    two_step = torch.where(m, (step1.float() + uC).to(torch.bfloat16), step1)
    one_step = torch.where(m, (h0.float() + uE + uC).to(torch.bfloat16), h0)
    got = run_two(Y, bundle, model, prompts, [(1, wE), (1, wC)])
    ok &= check("(a) bfloat16: state = two-step rounding ((h + E) rounded, + C, rounded), exact", bool(torch.equal(got, two_step)))
    diff = (got.float() - one_step.float()).abs()
    print("  (a) bfloat16 info: positions where two-step differs from one-step rounding %d of %d, max |diff| %.4g "
          "(state max |h| %.3g)" % (int((diff > 0).sum()), int(m.expand_as(diff).sum()), float(diff.max()), float(h0.float().abs().max())), flush=True)
    return ok


REFUSE = ["x:E16.w.p3.5+C19.w.m1", "x:C14.w.m1+E20.w.p2", "x:E19.w.p1+C10.w.m1", "x:E10.rand.p2+C19.w.m1",
          "x:E16.w.p3.5", "x:C19.w.m1", "x:C19.rand.m1", "x:E16.md.p1", "x:C16.w.m1+E16.w.p1", "x:C16.w.m1+E16.w.p3.5",
          "x:E16.rand.p1+C16.w.m1", "x:E16.w.p1+C16.rand.m1", "x:E16.rand.p1+C16.rand.m1", "x:E16.w.p1+E16.w.p2",
          "x:C16.w.m1+C16.w.m2", "x:E16.w.p1+C16.w.m1+C16.w.m2", "x:E16.w.p1+C17.w.m1+C18.w.m1", "x:E17.w.p1+C16.w.m1",
          "x:E9.w.p2.5+C10.w.m1", "x:E9.w.p2.5+C16.w.m0.5"]
ACCEPT = ["x:E16.w.p3.5+C16.w.m1", "x:E16.w.p0.5+C16.w.m0.25", "x:E9.w.p2.5+C9.w.m1", "x:E9.w.p2.5+C9.w.m0.5",
          "x:E17.w.p3+C17.w.m1", "x:E9.md.p1+C9.w.m1", "x:E9.wpar.p1+C9.wperp.m2", "x:E12.mdg.p1+C12.md.m1",
          "x:E9.w.m1+C9.w.p1"]
NEVER = ["x:E16.w.p0+C16.w.m1", "y:E16.w.p1+C16.w.m1", "x:E16.q.p1+C16.w.m1", "x:E16.w.p1+C16.w.m1:z"]


def test_refusals(entry, Y, kp):
    ok = True
    for arm in REFUSE:
        o = outcome(Y, arm, kp)
        try:
            entry.check_arms(["generate", "--arms", arm], "generate")
            argcheck = "passed"
        except SystemExit:
            argcheck = "refused"
        ok &= check("(b) refused: %-36s parse_arm %-7s argument check %s" % (arm, o[0], argcheck),
                    o[0] == "refused" and argcheck == "refused" and not entry.same_layer_form(arm))
    for arm in NEVER:
        ok &= check("(b) malformed / unknown base refused: %-32s" % arm, outcome(Y, arm, kp)[0] == "refused")
    for argv, phase, what in ((["generate", "--arms", "x:E9.w.p1+C9.w.m1", "--bases", "conf_F"], "generate", "--bases"),
                              (["generate", "--bases", "conf_F"], "generate", "--bases without arms"),
                              (["generate"], "generate", "no --arms"),
                              (["export", "--name", "n"], "export", "export without --gen"),
                              (["export", "--gen"], "export", "export with empty --gen (prompt controls only)"),
                              (["export", "--gen", "a.json", "--arms", "x:E9.w.p1+C9.w.m1"], "export", "export with --arms")):
        try:
            entry.check_arms(argv, phase)
            r = False
        except SystemExit:
            r = True
        ok &= check("(b) argument check refuses %s" % what, r)
    try:
        entry.check_arms(["generate", "--arms", "x:E9.w.p2.5+C9.w.m1", "x:E9.w.p2.5+C9.w.m0.5"], "generate")
        entry.check_arms(["export", "--gen", "x--E9-w-p2-5-and-C9-w-m1-at-prompt_tune.json"], "export")
        r = True
    except SystemExit:
        r = False
    ok &= check("(b) argument check passes same-layer arms and an export with --gen names", r)
    return ok


def test_context(entry, engine_path):
    """the Context changes with a fake __init__ (no model); E.require_current is stubbed during the call only"""
    ok = True
    Y = load("eng_ctx_1202", engine_path)
    eng_sha = Y.file_sha(Path(engine_path).resolve())

    def fake_init(self, args):
        self.own_sha = {"script": eng_sha, "prompts_extra": eng_sha}
    Y.Context.__init__ = fake_init
    entry.install(Y)
    c = Y.Context(None)
    esha = sha(entry.__file__)
    ok &= check("(b) Context.own_sha carries samelayer_entry = sha256 of the entry",
                c.own_sha == {"script": eng_sha, "prompts_extra": eng_sha, "samelayer_entry": esha}, str(c.own_sha))
    c.out_dir = Path("/nonexistent/eval_extra")
    descs = [{"family": "E", "layer": 9, "direction_file_sha256": "a" * 64}, {"family": "C", "layer": 9, "direction_file_sha256": "b" * 64}]
    name = c.selfcheck_path(descs).name
    ok &= check("(b) selfcheck record name gets -samelayer: %s" % name, name == "selfcheck_E9-aaaaaaaaaa_C9-bbbbbbbbbb-samelayer.json")
    c.args = SimpleNamespace(run_dir=Path(engine_path).resolve().parent, prompts_extra=Path(engine_path).resolve())
    c.ident, c.frozen_name, c.frozen_sha, c.records = {}, Path(engine_path).name, eng_sha, {}
    real = Y.E.require_current
    Y.E.require_current = lambda *a, **k: None
    try:
        try:
            c.still_current()
            r = c.own_sha.get("samelayer_entry") == esha
        except Exception as e:  # noqa: BLE001
            r = False
            print("    ", repr(e))
        ok &= check("(b) still_current passes with the right own_sha and keeps the samelayer key", r)
        c.own_sha = dict(c.own_sha, samelayer_entry="0" * 64)
        try:
            c.still_current()
            r = False
        except RuntimeError:
            r = True
        ok &= check("(b) still_current refuses a foreign samelayer_entry", r)
    finally:
        Y.E.require_current = real
    return ok


def test_no_leak(entry, engine_path, old_1129):
    ok = True
    ok &= check("(c) engine file on disk still hashes to the original 4438a282d3e0c12c", sha(engine_path) == ENGINE_SHA256)
    fresh = load("eng_fresh_after_1202", engine_path)
    plain = importlib.import_module("e44_eval_extra")
    for label, Y in (("fresh copy", fresh), ("plain import e44_eval_extra", plain)):
        ok &= check("(c) %s: no same-layer patch marker" % label, getattr(Y, "_samelayer_entry", None) is None)
        refused = all(outcome(Y, a, {"x": "s"})[0] == "refused" for a in ACCEPT)
        ok &= check("(c) %s: parse_arm refuses every same-layer arm" % label, refused)
        ok &= check("(c) %s: parse_arm still accepts a different-layer arm" % label,
                    outcome(Y, "x:E9.w.p2.5+C16.w.m0.5", {"x": "s"})[0] == "ok")
        try:
            Y.generate_two(None, [], [(9, {}), (9, {})], max_new_tokens=1)
            r = False
        except ValueError as e:
            r = "two different layers" in str(e)
        ok &= check("(c) %s: generate_two refuses one layer" % label, r)
        ok &= check("(c) %s: Context methods are the engine's own" % label,
                    all(getattr(Y.Context, n).__module__ == Y.__name__ and getattr(Y.Context, n).__qualname__ == "Context." + n
                        for n in ("__init__", "still_current", "selfcheck_path")))
    if old_1129:
        other = load("eng_1129_for_refusal", old_1129)
        try:
            entry.install(other)
            r = False
        except SystemExit as e:
            r = "not the original" in str(e)
        ok &= check("(c) install refuses an engine file with another sha256 (the 11-29 edited copy)", r)
    ok &= check("(c) engine file still hashes to the original after all installs", sha(engine_path) == ENGINE_SHA256)
    return ok


def collect_arms(dirs):
    arms, nfiles = set(), 0
    for d in dirs:
        for p in glob.glob(os.path.join(d, "*.json")):
            nfiles += 1
            with open(p, encoding="utf-8") as f:
                head = f.read(4096)
            m = re.search(r'"arm": "([^"]+)"', head)
            if m and ":" in m.group(1):
                arms.add(m.group(1))
    return arms, nfiles


def test_archived(entry, before, after, patched, dirs):
    ok = True
    arms, nfiles = collect_arms(dirs)
    kp = {a.split(":")[0]: "s" for a in arms}
    kp["x"] = "s"
    two = sorted(a for a in arms if "+" in a)
    same = sorted(a for a in arms if entry.same_layer_form(a))
    print("  collected %d distinct arm names from %d files in %d folders (%d two-write, %d single-write, %d same-layer E+C)" % (
        len(arms), nfiles, len(dirs), len(two), len(arms) - len(two), len(same)), flush=True)
    ok &= check("(d) at least one archived arm name found", len(arms) > 0)
    bad = [a for a in sorted(arms) if outcome(before, a, kp) != outcome(after, a, kp)]
    ok &= check("(d) unchanged engine: parse_arm after the install == before the install (%d names)" % len(arms), not bad, str(bad[:5]))
    refused = [a for a in sorted(arms) if outcome(after, a, kp)[0] == "refused"]
    ok &= check("(d) unchanged engine accepts every archived arm name (sanity)", not refused, str(refused[:5]))
    leaked = [a for a in sorted(arms) if not entry.same_layer_form(a) and outcome(patched, a, kp)[0] != "refused"]
    ok &= check("(d) installed parse_arm refuses every archived arm that is not same-layer E+C (%d names)" % (len(arms) - len(same)),
                not leaked, str(leaked[:5]))
    return ok, arms, kp


def test_1129(entry, patched, old_1129, arms, kp):
    ok = True
    Z = load("eng_1129_ref", old_1129)
    for arm in ACCEPT:
        o, n = outcome(Z, arm, kp), outcome(patched, arm, kp)
        ok &= check("(e) same-layer %-30s entry %-7s 11-29 %-7s equal parse" % (arm, n[0], o[0]),
                    n[0] == "ok" and n == o and n[1] == expected_parse(arm))
    names = sorted(set(ACCEPT + REFUSE + NEVER) | set(arms))
    bad = []
    for arm in names:
        n, o = outcome(patched, arm, kp), outcome(Z, arm, kp)
        want_ok = entry.same_layer_form(arm) and o[0] == "ok"        # zero strength / unknown base: refused by both
        if (n[0] == "ok") != want_ok or (n[0] == "ok" and n != o):
            bad.append(arm)
    ok &= check("(e) over %d synthetic and archived names: entry accepts iff same-layer E-then-C without rand (and well-formed), = 11-29 when accepted"
                % len(names), not bad, str(bad[:5]))
    return ok


def smokes(entry_path, code, root, models, model):
    ok = True
    env = dict(os.environ, PYTHONPATH=code, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    py = sys.executable

    def run(argv, cwd, isolated=False):
        cmd = [py] + (["-I"] if isolated else []) + ["-B", entry_path] + argv
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
        return p.returncode, p.stdout, p.stderr

    rc, out, err = run(["tq", "prompt", "generate", "--arms", "x:E9.w.p2.5+C10.w.m1"], code)
    ok &= check("(f) tq different-layer arm: refused before anything loads (exit 1, no install)",
                rc == 1 and "only same-layer" in err and "[samelayer] recompiled" not in out, "rc %d err %s" % (rc, err[-200:]))
    rc, out, err = run(["tq", "prompt", "generate", "--arms", "x:E9.w.p2.5+C9.w.m1"], code)
    head = [l for l in out.splitlines() if l.startswith("[samelayer] same-layer E+C entry")]
    want = "engine %s sha256 %s" % (os.path.join(code, "scripts", "e44_eval_extra.py"), ENGINE_SHA256)
    ok &= check("(f) tq same-layer arm: header names the code copy's unchanged engine and e44_positions2.py",
                len(head) == 1 and want in head[0] and os.path.join(code, "scripts", "review_checks", "e44_positions2.py") in head[0],
                out[-400:])
    ok &= check("(f) tq: e44_positions2.py ran (its header) and the engine stopped at its own argument check (exit 2)",
                "[positions2]" in out and rc == 2 and "required" in err, "rc %d err %s" % (rc, err[-200:]))
    if root and models and model:
        rc, out, err = run(["ns", "prompt", "gen", "--models", models, "--model", model, "--out", "/nonexistent_samelayer_smoke_1202",
                            "--arms", "neutral:E9.w.p2.5+C9.w.m1"], root, isolated=True)
        head = [l for l in out.splitlines() if l.startswith("[samelayer] same-layer E+C entry")]
        ok &= check("(f) ns same-layer arm: header names the unchanged engine of %s's code copy and ns_positions.py" % model,
                    len(head) == 1 and ("sha256 %s" % ENGINE_SHA256) in head[0] and "ns_positions.py" in head[0], out[-400:])
        ok &= check("(f) ns: ns_positions ran (its header) and newsets_gen stopped at its own argument check (exit 2)",
                    "[ns-positions]" in out and rc == 2 and "gen needs --task" in err and not os.path.exists("/nonexistent_samelayer_smoke_1202"),
                    "rc %d err %s" % (rc, err[-200:]))
        rc, out, err = run(["ns", "prompt", "gen", "--models", models, "--model", model, "--out", "/nonexistent_samelayer_smoke_1202",
                            "--arms", "neutral:E9.w.p2.5"], root, isolated=True)
        ok &= check("(f) ns single-write arm: refused before anything loads (exit 1)",
                    rc == 1 and "only same-layer" in err and "[ns-positions]" not in out, "rc %d err %s" % (rc, err[-200:]))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", required=True)
    ap.add_argument("--old-1129", required=True)
    ap.add_argument("--gen-dirs", nargs="+", required=True)
    ap.add_argument("--smoke-root")
    ap.add_argument("--smoke-models")
    ap.add_argument("--smoke-model")
    a = ap.parse_args()
    code = os.getcwd()
    sys.path[:0] = [os.path.join(code, "scripts"), code]
    engine_path = os.path.join(code, "scripts", "e44_eval_extra.py")
    print("test of the separate same-layer entry: entry %s sha256 %s; engine %s sha256 %s; 11-29 copy %s sha256 %s" % (
        a.entry, sha(a.entry), engine_path, sha(engine_path), a.old_1129, sha(a.old_1129)), flush=True)
    if sha(engine_path) != ENGINE_SHA256:
        print("engine is not the original: stop")
        return 1
    before = load("eng_before_1202", engine_path)                 # unchanged engine, loaded before the entry exists
    entry = load("e44_samelayer_under_test", a.entry)
    patched = entry.install(load("eng_patched_1202", engine_path))
    check("(a) install marks the patched copy with the entry's sha256", getattr(patched, "_samelayer_entry", None) == sha(a.entry))
    test_state(patched)
    test_refusals(entry, patched, {"x": "s"})
    test_context(entry, engine_path)
    test_no_leak(entry, engine_path, a.old_1129)
    after = load("eng_after_1202", engine_path)
    _, arms, kp = test_archived(entry, before, after, patched, a.gen_dirs)
    test_1129(entry, patched, a.old_1129, arms, kp)
    smokes(os.path.abspath(a.entry), code, a.smoke_root, a.smoke_models, a.smoke_model)
    check("(c) engine file still hashes to the original at the end", sha(engine_path) == ENGINE_SHA256)
    print("checks passed %d, failed %d" % (COUNTS["ok"], COUNTS["failed"]))
    print("test %s" % ("passed" if COUNTS["failed"] == 0 else "FAILED"))
    return 0 if COUNTS["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
