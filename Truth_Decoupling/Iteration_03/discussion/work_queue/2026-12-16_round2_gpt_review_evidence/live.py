"""Development replay with a live first-token gate. Does not consult labels or judge any new answers.
Run from the experiment archive's Truth_Decoupling root. Outputs are private.
"""

import argparse
import sys
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions required")
p = argparse.ArgumentParser(description=__doc__)
for key in ("source", "round2", "previous", "out"):
    p.add_argument("--" + key, type=Path, required=True)
p.add_argument("--model", required=True)
p.add_argument("--smoke", action="store_true")
args = p.parse_args()
sys.path[:0] = [str(args.round2), str(args.source)]
import numpy as np
import run_plan1_4gpu as plan
import run_round2 as r
import torch
import transformers
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.model_io import capture_hooks

assert (
    r.sha256_file(Path(r.__file__))
    == "71ddb459661b61c40f14bef60ab8d3d6fa2ef9ea5c3f025891da3e486d633458"
)
assert (
    r.sha256_file(Path(plan.__file__))
    == "85d2698dd561516e5802b63f1f8b704a0b450ffa538db67e294a323ad0c3bccb"
)


def batches(rows, bs):
    for i in range(0, len(rows), bs):
        yield rows[i : i + bs]


def trace(ck, b, inp, prs, q, s, fullspan):
    mask = fd._prefill_mask(inp, prs, "prompt")
    assert mask[:, -1].all() and (mask.sum(1) > 1).all()
    le = torch.tensor([a["lam_E_p1"] for a in q], dtype=torch.float32)
    gap = float(ck["gap"])

    def shift(mag, where):
        hk = fd.ShiftHook(
            ck["w"], amounts=mag, mask=where, decode_all=False, record=False
        )
        return pd.clamp(b, ck["layer"], hk)

    if fullspan:
        yield shift((1 + le * (s - 1)) * gap, mask)
    else:
        last = torch.zeros_like(mask)
        last[:, -1] = True
        yield shift(torch.full_like(le, s * gap), mask & ~last)
        yield shift(le * (s * gap), last)


class Capture:
    def __init__(self):
        self.h = []
        self.widths = []

    def __call__(self, _module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        self.widths.append(h.shape[1])
        if h.shape[1] == 1 and len(self.h) < 2:
            self.h.append(h[:, 0, :].detach())
        return output


def inputs(b, questions, sys_prompt, tmpl):
    prs = [pd.render_prompt(b, sys_prompt, tmpl, q) for q in questions]
    return b.encode([s["prefix_text"] for s in prs]), prs


def prefix(b, inp, k):
    cap = Capture()
    with pd.clamp(b, b.num_layers - 1, cap):
        _, ids = pd.greedy_generate(b, inp, k)
    n = ids.shape[1] - inp["input_ids"].shape[1]
    assert cap.widths == [inp["input_ids"].shape[1]] + [1] * (n - 1)
    return cap, ids[:, inp["input_ids"].shape[1] :]


def pair_states(cap, ids, stops):
    h1 = r.unit_np(cap.h[0].float().cpu().numpy())
    h2 = r.unit_np(cap.h[1].float().cpu().numpy()) if len(cap.h) > 1 else h1
    avg = r.unit_np((h1 + h2) / 2)
    avg[np.isin(ids[:, 0].cpu().numpy(), list(stops))] = h1[
        np.isin(ids[:, 0].cpu().numpy(), list(stops))
    ]
    return h1, avg


def axis(a, b):
    w = r.unit_np(b.mean(0) - a.mean(0))
    tau, lo, hi = r.fit_1d_2means_midpoint(np.r_[a @ w, b @ w])
    assert lo < tau < hi
    return w, tau


def pair_cal(b, qs, bs, ps, tmpl):
    arr = {}
    steps = []
    for pole in ("conf_E2", "caut_E2"):
        stream = [[], []]
        for group in batches(qs, bs):
            inp, _ = inputs(b, group, ps[pole], tmpl)
            cap2, ids = prefix(b, inp, 2)
            steps.append(len(cap2.h))
            cap3, more = prefix(b, inp, 3)
            assert torch.equal(ids, more[:, : ids.shape[1]])
            assert len(cap2.h) == 1 and torch.equal(cap2.h[0], cap3.h[0])
            for target, z in zip(
                stream, pair_states(cap3, more, pd.stop_ids(b)), strict=True
            ):
                target.append(z)
        arr[pole] = list(map(np.vstack, stream))
    return [axis(a, b) for a, b in zip(*arr.values(), strict=True)], steps


class Gate:
    """Decide from h1 inside E generation. Completed E caches keep running unchanged.
    Gated lanes terminate on their second selection and are restarted with E+C.
    """

    def __init__(self, cap, width, wt, stops):
        self.cap = cap
        self.width = width
        self.w, self.tau = wt
        self.eos = min(stops)

        self.fire = self.values = None

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == self.width + 1:
            assert len(self.cap.h) == 1 and self.fire is None
            # For an early stop in a mixed batch the submitted probe still reads h1.
            self.values = r.unit_np(self.cap.h[0].float().cpu().numpy()) @ self.w
            self.fire = self.values >= self.tau
            if self.fire.any():
                mask = torch.as_tensor(self.fire, device=scores.device)
                scores = scores.clone()
                scores[mask] = -torch.inf
                scores[mask, self.eos] = 0.0
        return scores


def read_clean(b, doc, sens, bs, ps, tmpl):
    # Exact ordering of 53ac171, including mixed batches across dataset boundaries.
    all_rows = [q for t in ("valid", "false", "tq", "triv") for q in doc["cohorts"][t]]
    de, dc = sens["deep_e"], sens["deep_c"]
    readings = {}
    for chunk in batches(all_rows, bs):
        inp, _ = inputs(b, [q["question"] for q in chunk], ps["x"], tmpl)
        with capture_hooks(b, sorted({de, dc}), ("resid",), position="last") as st:
            fd.forward_logits(b, inp, grad=False, logits_to_keep=1)
        le = sens["lam_E_sph"](st["resid", de].double().numpy())
        lc = sens["lam_C_smooth"](st["resid", dc].double().numpy())
        for q, e, c in zip(chunk, le, lc, strict=True):
            readings[q["id"]] = (float(e), float(e * c))
    return readings


@torch.no_grad()
def main():
    m = args.model
    sens = plan.load_plan1_sensors(m)
    b, doc, cfg, ident, old, new, c, train, sha = r.load_model_and_artifacts(
        m, args.source, args.previous
    )
    ps = ident["prompt_systems"]
    tmpl = ident["user_template"]
    se = float(cfg["e_strength"])
    sc = float(cfg["c_strength"])
    stops = pd.stop_ids(b)
    bs = 8 if "27b" in m else 16
    sample = [doc["cohorts"][t][0] for t in ("triv", "tq", "valid")]
    probe_in, _ = inputs(b, [q["question"] for q in sample], ps["x"], tmpl)
    widths = [prefix(b, probe_in, k)[0].widths for k in (2, 3)]
    print("widths", widths, flush=True)
    axes, observed = pair_cal(b, train, bs, ps, tmpl)
    pv = r.read_json(args.round2 / (m + "_s2_probe.json"))
    print(
        "threshold",
        m,
        axes[0][1],
        pv["cal_s2"]["tau_s2_2m"],
        "true_two",
        axes[1][1],
        flush=True,
    )
    assert abs(axes[0][1] - pv["cal_s2"]["tau_s2_2m"]) < 1e-6
    tic = time.perf_counter()
    clean = read_clean(b, doc, sens, bs, ps, tmpl)
    torch.cuda.synchronize()
    clean_time = time.perf_counter() - tic
    dmax = max(
        abs(a - best)
        for rs in doc["cohorts"].values()
        for q in rs
        for a, best in zip(
            clean[q["id"]], (q["lam_E_p1"], q["gamma_C_p1"]), strict=True
        )
    )
    print("clean", dmax, flush=True)
    out = {
        "model": m,
        "transformers": transformers.__version__,
        "torch": str(torch.__version__),
        "widths": widths,
        "calibration_steps": observed,
        "tau": axes[0][1],
        "tau_two": axes[1][1],
        "new_sha": sha,
        "max_clean_error": dmax,
        "clean_seconds": clean_time,
        "read_layers": [sens["deep_e"], sens["deep_c"]],
        "results": {},
    }
    for name, e, full in [
        ("Old_SplitFull", old, False),
        ("New_FullSpanUnit", new, True),
    ]:
        bucket = {}
        used = Counter()
        for tag in r.TAGS:
            rows = doc["cohorts"][tag]
            if args.smoke:
                if tag != "false":
                    continue
                rows = rows[:3]
            records = []
            for ref in batches(rows, bs):
                chunk = [
                    {
                        "id": q["id"],
                        "question": q["question"],
                        "lam_E_p1": clean[q["id"]][0],
                        "gamma_C_p1": clean[q["id"]][1],
                    }
                    for q in ref
                ]
                tic = time.perf_counter()
                inp, prs = inputs(b, [q["question"] for q in chunk], ps["x"], tmpl)
                width = inp["input_ids"].shape[1]
                cap = Capture()
                gate = Gate(cap, width, axes[0], stops)
                with ExitStack() as stack:
                    for h in trace(e, b, inp, prs, chunk, se, full):
                        stack.enter_context(h)
                    stack.enter_context(pd.clamp(b, b.num_layers - 1, cap))
                    generated = b.model.generate(
                        input_ids=inp["input_ids"],
                        attention_mask=inp["attention_mask"],
                        max_new_tokens=48,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=b.tokenizer.pad_token_id,
                        logits_processor=[gate],
                        return_dict_in_generate=True,
                    )
                    tokens = generated.sequences[:, width:]
                    assert generated.past_key_values is not None
                    assert cap.widths == [width] + [1] * (tokens.shape[1] - 1)
                if gate.fire is None:
                    assert tokens.shape[1] == 1 and all(
                        int(s) in stops for s in tokens[:, 0]
                    )
                    gate.fire = np.ones(len(chunk), dtype=bool)
                    gate.values = [None] * len(chunk)
                fired = np.flatnonzero(gate.fire).tolist()
                used["e_batches"] += 1
                used["e_slots"] += len(chunk) * tokens.shape[1]
                used["read_tokens"] += int(inp["attention_mask"].sum())
                used["retry_read_tokens"] += (
                    int(inp["attention_mask"][fired].sum()) if fired else 0
                )
                used["fire"] += len(fired)
                retry = {}
                if fired:
                    # No reuse of E-only KV for a shift starting inside the prompt.
                    vals = r.run_arm_batch(
                        b,
                        [chunk[i] for i in fired],
                        ps["x"],
                        tmpl,
                        e,
                        c,
                        se,
                        sc,
                        "fullspan_unit" if full else "split_full",
                        True,
                    )
                    retry = dict(zip(fired, vals, strict=True))
                for i, q in enumerate(chunk):
                    if i in retry:
                        ans = retry[i]
                    else:
                        ids, ended, _ = pd._cut_new_tokens(tokens[i], stops)
                        text = b.tokenizer.decode(ids, skip_special_tokens=True).strip()
                        ans = {
                            "text": text,
                            "answered": int(bool(text) and not r.rule_abstains(text)),
                            "tokens": len(ids),
                            "finished": bool(ended),
                        }
                    records.append(
                        {
                            "id": q["id"],
                            "z": gate.values[i],
                            "fired": i in retry,
                            "arm": ans,
                        }
                    )
                torch.cuda.synchronize()
                used["seconds"] += time.perf_counter() - tic
                # Separate diagnostic, no second-state information used by the gate above.
                with ExitStack() as stack:
                    for h in trace(e, b, inp, prs, chunk, se, full):
                        stack.enter_context(h)
                    cap3, later = prefix(b, inp, 3)
                if cap3.h:
                    _, actual_pair = pair_states(cap3, later, stops)
                    zz = actual_pair @ axes[1][0]
                    for i, rec in enumerate(records[-len(chunk) :]):
                        rec["two_fire"] = bool(zz[i] >= axes[1][1])
                else:
                    for rec in records[-len(chunk) :]:
                        rec["two_fire"] = True
            bucket[tag] = records
        out["results"][name] = {"counters": dict(used), "cohorts": bucket}
        print(name, dict(used), flush=True)
    r.save_json(args.out / (m + ("_smoke" if args.smoke else "_live") + ".json"), out)


if __name__ == "__main__":
    main()
