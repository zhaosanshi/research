# Iteration_01 (executor S2, Claude Opus 5.5, 2026-11-29 Beijing; queue S item S2, round 2): CPU unit test of the
# same-layer E + C change of scripts/e44_eval_extra.py. No model, no GPU, writes nothing. NOT REVIEWED YET.
#   (a) for a same-layer E + C arm, the hidden state after the layer (generate_two on a tiny identity model, random
#       tensors) equals the input plus the manual sum of the two writes at the write positions and is unchanged
#       elsewhere; the different-layer arm and the reversed hook order give the same state (identity layers);
#       zero amounts leave the state unchanged; the grammar accepts / refuses the listed same-layer forms
#   (b) every arm name found in the given generation folders (read from each file's "arm" field) and a list of
#       synthetic names: parse_arm of the new engine returns exactly what the old engine returns (or both refuse);
#       only same-layer E-then-C arms without a rand part may differ (old refuses, new accepts)
# usage (container, CPU, from a code copy's root, PYTHONPATH=<code copy>):
#   python3 -B test_same_layer_1129.py --new NEW_ENGINE.py --old OLD_ENGINE.py --gen-dirs DIR [DIR ...]
import argparse
import glob
import importlib.util
import os
import re
import sys
from types import SimpleNamespace


def load(name, path, src=None):
    """the engine file as a module (its own imports resolved from the code copy's scripts/ folder)"""
    src = open(path, encoding="utf-8").read() if src is None else src
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = path
    sys.modules[name] = mod
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


def check(ok, what, good, extra=""):
    print("  %-78s %s%s" % (what, "ok" if good else "FAILED", "" if good else " " + extra))
    return ok and good


def test_state(Y):
    import torch
    from torch import nn
    pd = Y.pd
    ok = True
    torch.manual_seed(20261129)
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

    model = Model().eval()
    ids = torch.randint(1, V, (B, T))
    prompts = [{"prefix_text": str(b), "prefix_ids": ids[b].tolist(), "prompt_length": T, "content_start": 2} for b in range(B)]

    def encode(texts):
        rows = [ids[int(t)] for t in texts]
        return {"input_ids": torch.stack(rows), "attention_mask": torch.ones((len(rows), T), dtype=torch.long)}
    bundle = SimpleNamespace(model=model, device=torch.device("cpu"), layer=lambda i: model.layers[i], encode=encode,
                             tokenizer=SimpleNamespace(decode=lambda x, skip_special_tokens=True: ""))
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
        dE, dC = torch.randn(H), torch.randn(H)
        aE, aC = 2.5, -1.3
        wE, wC = {"direction": dE, "amount": aE}, {"direction": dC, "amount": aC}

        def run(parts):
            Y.generate_two(bundle, prompts, parts, max_new_tokens=1, batch_size=8, positions="prompt")
            return seen["h"]
        with torch.no_grad():
            h0 = model.emb(ids)
        mask = torch.zeros((B, T), dtype=torch.bool)
        mask[:, 2:] = True
        manual = h0 + mask[..., None] * (aE * pd.unit(dE) + aC * pd.unit(dC))[None, None, :]
        same = run([(1, wE), (1, wC)])
        ok = check(ok, "(a) same layer E then C: state after the layer = input + manual sum (write positions)",
                   bool(torch.allclose(same, manual, atol=1e-5, rtol=0)), "max diff %.3g" % float((same - manual).abs().max()))
        ok = check(ok, "(a) same layer: positions outside the write rule untouched (exact)", bool(torch.equal(same[:, :2], h0[:, :2])))
        ok = check(ok, "(a) same layer, hooks in the other order: same state (sum, up to rounding)",
                   bool(torch.allclose(run([(1, wC), (1, wE)]), same, atol=1e-6, rtol=0)))
        ok = check(ok, "(a) different layers 0 and 1 (identity layers): same state", bool(torch.allclose(run([(0, wE), (1, wC)]), same, atol=1e-6, rtol=0)))
        z = run([(1, dict(wE, amount=0.0)), (1, dict(wC, amount=0.0))])
        ok = check(ok, "(a) same layer, both amounts zero: state unchanged (exact)", bool(torch.equal(z, h0)))
        one = run([(1, wE), (1, dict(wC, amount=0.0))])
        single = h0 + mask[..., None] * (aE * pd.unit(dE))[None, None, :]
        ok = check(ok, "(a) same layer, second amount zero = the single first write", bool(torch.allclose(one, single, atol=1e-6, rtol=0)))
    finally:
        Y.greedy_generate = real
        cap.remove()
    kp = {"x": "s"}
    acc = [("x:E16.w.p3.5+C16.w.m1", True), ("x:E16.w.p0.5+C16.w.m0.25", True), ("x:C16.w.m1+E16.w.p3.5", False),
           ("x:E16.rand.p1+C16.w.m1", False), ("x:E16.w.p1+C16.rand.m1", False), ("x:E16.w.p1+E16.w.p2", False),
           ("x:C16.w.m1+C16.w.m2", False), ("x:E17.w.p1+C16.w.m1", False)]
    for arm, want in acc:
        try:
            got = Y.parse_arm(arm, kp)
            parts = [re.match(r"^([EC])(\d+)\.(\w+)\.([pm])([\d.]+)$", p).groups() for p in arm.split(":")[1].split("+")]
            good = want and got == ("x", [dict(family=f, layer=int(l), kind=k, beta=float(v) * (1 if sg == "p" else -1))
                                          for f, l, k, sg, v in parts])
        except SystemExit:
            good = not want
        ok = check(ok, "(a) grammar %-28s %s" % (arm, "accepted" if want else "refused"), good)
    return ok


def outcome(Y, arm, kp):
    try:
        return ("ok", Y.parse_arm(arm, kp))
    except SystemExit as e:
        return ("refused", str(e).split(":")[0])


def test_names(old, new, dirs):
    ok = True
    arms = set()
    for d in dirs:
        for p in glob.glob(os.path.join(d, "*.json")):
            with open(p, encoding="utf-8") as f:
                head = f.read(4096)
            m = re.search(r'"arm": "([^"]+)"', head)
            if m and ":" in m.group(1):
                arms.add(m.group(1))
    kp = {a.split(":")[0]: "s" for a in arms}
    kp["x"] = "s"
    two = sorted(a for a in arms if "+" in a)
    print("  collected %d distinct arm names from %d folders (%d two-write, %d single-write; bases %s)" % (
        len(arms), len(dirs), len(two), len(arms) - len(two), sorted(kp)))
    bad = [a for a in sorted(arms) if outcome(old, a, kp) != outcome(new, a, kp)]
    ok = check(ok, "(b) archived arm names: new parse_arm == old parse_arm", not bad, str(bad[:5]))
    refused_old = [a for a in sorted(arms) if outcome(old, a, kp)[0] == "refused"]
    ok = check(ok, "(b) every archived arm name is accepted by the old engine (sanity)", not refused_old, str(refused_old[:5]))
    synth = ["x:E16.w.p3.5+C19.w.m1", "x:C14.w.m1+E20.w.p2", "x:E10.rand.p2+C19.w.m1", "x:E19.w.p1+C10.w.m1",
             "x:E16.w.p3.5", "x:C19.rand.m1", "x:C19.w.p1", "x:E16.w.p0", "y:E16.w.p1", "x:E16.w.p1+C17.w.m1+C18.w.m1",
             "x:E16.q.p1", "x:E16.w.p3.5+C16.w.m1", "x:C16.w.m1+E16.w.p1", "x:E16.rand.p1+C16.w.m1"]
    for a in synth:
        o, n = outcome(old, a, kp), outcome(new, a, kp)
        same_layer_ec = bool(re.match(r"^x:E(\d+)\.w\.p[\d.]+\+C\1\.w\.m[\d.]+$", a))
        good = (o == n) if not same_layer_ec else (o[0] == "refused" and n[0] == "ok")
        ok = check(ok, "(b) synthetic %-34s old %-7s new %-7s%s" % (a, o[0], n[0], " (same-layer E+C: may differ)" if same_layer_ec else ""), good)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--gen-dirs", nargs="+", required=True)
    a = ap.parse_args()
    code = os.getcwd()
    sys.path[:0] = [os.path.join(code, "scripts"), code]
    src = globals().get("NEW_SRC")                 # a runner may hand the new source in (file not installed)
    new = load("e44_eval_extra_new", a.new, src)
    old = load("e44_eval_extra_old", a.old)
    print("test of the same-layer change: new %s, old %s" % (a.new, a.old))
    ok = test_state(new)
    ok = test_names(old, new, a.gen_dirs) and ok
    print("test %s" % ("passed" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
