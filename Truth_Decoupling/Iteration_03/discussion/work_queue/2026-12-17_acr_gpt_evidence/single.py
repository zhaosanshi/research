"""Matched write ablations, using the exact development roster and native batches.
E: use ACR's selected E amount, delete C. C: no E, hence x-abstention alone
triggers C. Matched C instead keeps the logged C mask (reconstructed from C and X).
"""

from contextlib import ExitStack

import numpy as np
import torch
from trial import ac, args, fd, pd, r2, read, sha


def amounts(rows, rec, lam, ck, c, cfg, mode):
    xx = [0.0] * len(rows)
    e_amt = []
    c_amt = []
    for q, r, a in zip(rows, rec, lam, strict=True):
        assert r["id"] == q["id"]
        s = float(cfg["e_strength"])
        b = 1.0 if mode == "nat" else 1.0 + a * (s - 1)
        e_amt.append(
            a * s * float(ck["gap"])
            if r["abx"]
            else b * float(ck["gap"])
            if r["decision"] == "B_e"
            else 0.0
        )
        c_amt.append(
            -a * float(q["lam_C_p1"]) * float(cfg["c_strength"]) * float(c["gap"])
            if r["abx"]
            else 0.0
        )
    return {"x": (xx, xx), "e": (e_amt, xx), "c": (xx, c_amt)}


@torch.no_grad()
def decode(bundle, inp, mask, ck, c, vals):
    with ExitStack() as stack:
        for target, strength in zip([ck, c], vals, strict=True):
            if not any(strength):
                continue
            u = torch.tensor(strength, dtype=torch.float32)
            hook = fd.ShiftHook(
                target["w"], amounts=u, mask=mask, decode_all=False, record=False
            )
            stack.enter_context(pd.clamp(bundle, target["layer"], hook))
        _, seq = pd.greedy_generate(bundle, inp, 48)
    output = []
    for tokens in seq[:, mask.shape[1] :]:
        ids, done, _ = pd._cut_new_tokens(tokens, pd.stop_ids(bundle))
        s = bundle.tokenizer.decode(ids, skip_special_tokens=True).strip()
        output.append(
            {
                "text": s,
                "answered": int(bool(s) and not ac.rule_abstains(s)),
                "tokens": len(ids),
                "finished": bool(done),
            }
        )
    return output


@torch.no_grad()
def main():
    m = args.model
    bundle, src, cfg, ident, _, ck, c, _, digest = r2.load_model_and_artifacts(
        m, args.source, args.prev
    )
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]
    nd = read(args.r2 / (m + "_native_deep.json"))
    bs = 8 if "27b" in m else 16
    arms = {
        "nat": args.acr / f"{m}_acr_pure1x.json",
        "w": args.out / f"{m}_acr_w.json",
        "md": args.out / f"{m}_acr_md.json",
    }
    records = {k: read(f) for k, f in arms.items()}
    assert all(
        d["complete"] and d["retrained_e_sha256"] == digest for d in records.values()
    )
    out = {
        "model": m,
        "batch": bs,
        "complete": not args.smoke,
        "input_sha": {k: sha(f) for k, f in arms.items()},
        "cohorts": {},
    }
    for tag in ac.BANKS:
        if args.smoke and tag != "false":
            continue
        qs = src["cohorts"][tag][:3] if args.smoke else src["cohorts"][tag]
        out["cohorts"][tag] = [{"id": q["id"], "arms": {}} for q in qs]
        for mode, doc in records.items():
            rec = doc["cohorts"][tag][: len(qs)]
            if mode == "nat":
                lam = [z["lam_nat"] for z in nd["scores"][tag]][: len(qs)]
            else:
                with np.load(
                    args.out / f"{m}_{mode}_{tag}.npz", allow_pickle=False
                ) as a:
                    lam = a["lam"].tolist()[: len(qs)]
            assert all(
                abs(expected - r["lam_nat"]) < 5.01e-7
                for expected, r in zip(lam, rec, strict=True)
            )
            actions = amounts(qs, rec, lam, ck, c, cfg, mode)
            for start in range(0, len(qs), bs):
                chunk = qs[start : start + bs]
                prs = [
                    pd.render_prompt(bundle, sys_x, tmpl, q["question"]) for q in chunk
                ]
                inp = bundle.encode([q["prefix_text"] for q in prs])
                mask = fd._prefill_mask(inp, prs, "prompt")
                for key, pair in actions.items():
                    if key == "x" and mode != "nat":
                        continue
                    label = key if key == "x" else key + "_" + mode
                    vals = [v[start : start + bs] for v in pair]
                    if key != "x" and not any(map(any, vals)):
                        answers = [
                            r["arms"]["x"]
                            for r in out["cohorts"][tag][start : start + bs]
                        ]
                    else:
                        answers = decode(bundle, inp, mask, ck, c, vals)
                    assert len(answers) == len(chunk)
                    for j, answer in enumerate(answers):
                        out["cohorts"][tag][start + j]["arms"][label] = answer
        print("control", m, tag, len(qs), flush=True)
    if args.smoke:
        for r in out["cohorts"]["false"]:
            print(
                "sample", [(k, v["answered"]) for k, v in r["arms"].items()], flush=True
            )
    suffix = "trial" if args.smoke else "single"
    r2.save_json(args.out / f"{m}_{suffix}.json", out)


if __name__ == "__main__":
    main()
