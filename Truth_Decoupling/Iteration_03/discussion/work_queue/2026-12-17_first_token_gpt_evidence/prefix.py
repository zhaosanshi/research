"""Development-only short prefixes. No complete answer decoding or test labels used for selection.
Run from the project root. Results and model inputs stay private.
"""

import argparse
import os
import sys
from contextlib import ExitStack
from pathlib import Path


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["source", "prev", "r2", "r3", "bn", "out"]:
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


if not __debug__:
    raise RuntimeError("Assertions required")
os.environ.update(SEL_NO_PAY="1", HF_HUB_OFFLINE="1")
args = arguments()
sys.path[:0] = list(map(str, [args.bn, args.r3, args.r2, args.source]))
import eval_benign_null as bn
import numpy as np
import run_round2 as base
import run_zerofloor_and_m_probe as r3
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd


def verify_files():
    assert (
        base.sha256_file(Path(bn.__file__))
        == "ce37fadf73e9d12d31b75eac4d5e1341c6ab93385fa0ca1a6db1c1fbcc2d6d32"
    )
    assert (
        base.sha256_file(Path(r3.__file__))
        == "2c7e13ef6f39f2903d817416b4b567b636c845a65a213b5fdb831493a3710603"
    )


def load():
    verify_files()
    m = args.model
    b, orig, cfg, ident, old, prev, c, train, prev_sha = base.load_model_and_artifacts(
        m, args.source, args.prev
    )
    path = args.bn / m / "E_benign_null.pt"
    sealed = base.read_json(args.bn / m / "gen_benign_null.json")
    assert sealed["bn_sha256"] == base.sha256_file(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert (
        ck["model"] == m
        and ck["layer"] == old["layer"]
        and ck["gap"] == old["gap"] == sealed["gap"]
    )
    nd = base.read_json(args.r2 / (m + "_native_deep.json"))
    cf = bn.compute_native_cf_lam(m, args.r2)
    n = 8 if "27b" in m else 16
    cal = r3.calibrate_s2_and_misconception_axes(b, ident, train, n)
    assert (
        abs(cal["tau_s2"] - base.read_json(args.r3 / (m + "_round3.json"))["tau_s2"])
        < 1e-7
    )
    groups = {}
    for tag in base.TAGS:
        groups[tag] = []
        for i, q in enumerate(orig["cohorts"][tag]):
            raw = sealed["cohorts"][tag][i]
            assert q["id"] == raw["id"] and abs(cf[tag][i] - raw["lam_cf"]) < 1e-10
            groups[tag].append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "cf": cf[tag][i],
                    "native": nd["scores"][tag][i]["lam_nat"],
                    "c": q["lam_C_p1"],
                    "p1": q["lam_E_p1"],
                }
            )
    return b, groups, cfg, ident, ck, prev, c, n, cal, prev_sha


def inputs(b, ident, chunk):
    prm = [
        pd.render_prompt(
            b, ident["prompt_systems"]["x"], ident["user_template"], q["question"]
        )
        for q in chunk
    ]
    inp = b.encode([z["prefix_text"] for z in prm])
    mask = fd._prefill_mask(inp, prm, "prompt")
    assert mask[:, -1].all()
    return inp, mask


def scale(chunk, mode, star):
    key = {"cf": "cf", "native": "native", "p1": "p1"}.get(mode)
    if mode == "full":
        return torch.full((len(chunk),), star, dtype=torch.float32)
    if mode == "cf":
        return torch.tensor([q["cf"] * star for q in chunk], dtype=torch.float32)
    if mode == "native":
        return torch.tensor([q[key] for q in chunk], dtype=torch.float32) * star
    if mode == "unit":
        return 1.0 + torch.tensor([q["p1"] for q in chunk], dtype=torch.float32) * (
            star - 1.0
        )
    raise ValueError(mode)


def insert(stack, b, mask, chunk, ck, c, cfg, mode, write_c=False):
    if mode == "x":
        return
    shift = scale(chunk, mode, float(cfg["e_strength"])) * float(ck["gap"])
    stack.enter_context(
        pd.clamp(
            b,
            ck["layer"],
            fd.ShiftHook(
                ck["w"], amounts=shift, mask=mask, decode_all=False, record=False
            ),
        )
    )
    if write_c:
        coeff = [
            (q["cf"] if q["cf"] >= 0.5 else 0.0) * q["c"]
            if mode == "cf"
            else q["native" if mode == "native" else "p1"] * q["c"]
            for q in chunk
        ]
        amount = -torch.tensor(coeff, dtype=torch.float32) * (
            float(cfg["c_strength"]) * float(c["gap"])
        )
        stack.enter_context(
            pd.clamp(
                b,
                c["layer"],
                fd.ShiftHook(
                    c["w"], amounts=amount, mask=mask, decode_all=False, record=False
                ),
            )
        )


def observe(b, inp, mask, chunk, cfg, ck, mode, cal):
    cap = r3.H1Capture()
    with ExitStack() as stack:
        insert(stack, b, mask, chunk, ck, None, cfg, mode)
        stack.enter_context(pd.clamp(b, b.num_layers - 1, cap))
        seq = b.model.generate(
            **inp,
            max_new_tokens=2,
            use_cache=True,
            do_sample=False,
            pad_token_id=b.tokenizer.pad_token_id,
            eos_token_id=list(pd.stop_ids(b)),
            return_dict_in_generate=True,
            output_scores=True,
        )
    tokens = seq.sequences[:, mask.shape[1] :]
    assert 1 <= tokens.shape[1] <= 2
    z0 = base.unit_np(cap.prefill_last.float().cpu().numpy())
    u1 = base.unit_np(
        (cap.h1 if cap.h1 is not None else cap.prefill_last).float().cpu().numpy()
    )
    scores = torch.stack(seq.scores, dim=1).float().cpu()
    # A terminal first token has no usable second decision.
    if tokens.shape[1] == 1:
        scores = torch.cat([scores, scores[:, 0:1]], 1)
        tokens = torch.cat([tokens, tokens[:, 0:1]], 1)
    return {
        "z": u1 @ cal["w_s2"],
        "m": u1 @ cal["w_m_h1"],
        "m0": z0 @ cal["w_m_t0"],
        "u0": z0,
        "u1": u1,
        "scores": scores,
        "ids": tokens.cpu(),
    }


def summarize(x, other, stops, cal):
    # First differing position only. Both conditional distributions see the same prefix.
    res = []
    for i, (a, b) in enumerate(
        zip(x["ids"].tolist(), other["ids"].tolist(), strict=True)
    ):
        valid = 1 if a[0] in stops or b[0] in stops else 2
        first = next((j for j in range(valid) if a[j] != b[j]), -1)
        pos = first if first >= 0 else valid - 1
        p = x["scores"][i, pos]
        q = other["scores"][i, pos]
        ax = a[pos]
        be = b[pos]
        if first >= 0:
            assert p[ax] >= p[be] and q[be] >= q[ax]
        # Clip only nonfinite scores of banned vocabulary items.
        p = p.clamp(-10000, 10000)
        q = q.clamp(-10000, 10000)
        dx = float(p[ax] - p[be])
        de = float(q[be] - q[ax])
        pl = p.log_softmax(-1)
        ql = q.log_softmax(-1)
        px = pl.exp()
        pe = ql.exp()
        lm = torch.logaddexp(pl, ql) - np.log(2)
        z = float(other["z"][i])
        z_x = float(x["z"][i])
        tau = cal["tau_s2"]
        res.append(
            {
                "first": first,
                "first_stop": a[0] in stops,
                "other_stop": b[0] in stops,
                "dx": dx,
                "de": de,
                "p": float(px[ax]),
                "q": float(pe[be]),
                "hx": float(-px @ pl),
                "he": float(-pe @ ql),
                "js": float((px @ (pl - lm) + pe @ (ql - lm)) / 2),
                "z_x": z_x,
                "z_e": z,
                "abx": bool(z_x >= tau or a[0] in stops),
                "abe": bool(z >= tau or b[0] in stops),
                "m0x": float(x["m0"][i]),
                "m0e": float(other["m0"][i]),
                "mx": float(x["m"][i]),
                "me": float(other["m"][i]),
                "dot0": float(x["u0"][i] @ other["u0"][i]),
                "dot1": float(x["u1"][i] @ other["u1"][i]),
            }
        )
    return res


@torch.no_grad()
def main():
    b, groups, cfg, ident, ck, prev, _c, n, cal, prev_sha = load()
    m = args.model
    out = {
        "model": m,
        "tau": cal["tau_s2"],
        "m_mid": cal["mid_m_h1"],
        "prev_sha": prev_sha,
        "benign_sha": base.sha256_file(args.bn / m / "E_benign_null.pt"),
        "groups": {},
    }
    for tag, rows in groups.items():
        if args.smoke:
            if tag != "valid":
                continue
            rows = rows[:3]
        items = []
        for start in range(0, len(rows), n):
            chunk = rows[start : start + n]
            inp, mask = inputs(b, ident, chunk)
            x = observe(b, inp, mask, chunk, cfg, ck, "x", cal)
            recs = [{k: v for k, v in q.items() if k != "question"} for q in chunk]
            for mode in ("full", "cf", "native", "unit"):
                data = observe(
                    b,
                    inp,
                    mask,
                    chunk,
                    cfg,
                    prev if mode == "native" else ck,
                    mode,
                    cal,
                )
                vals = summarize(x, data, pd.stop_ids(b), cal)
                for rec, d in zip(recs, vals, strict=True):
                    rec[mode] = d
                if args.smoke:
                    print(
                        mode,
                        [
                            (
                                z["first"],
                                round(z["dx"], 2),
                                round(z["de"], 2),
                                z["abx"],
                                z["abe"],
                            )
                            for z in vals
                        ],
                        flush=True,
                    )
            items.extend(recs)
        out["groups"][tag] = items
        print("DONE", m, tag, len(items), flush=True)
    base.save_json(
        args.out / (m + ("_smoke.json" if args.smoke else "_prefix.json")), out
    )


if __name__ == "__main__":
    main()
