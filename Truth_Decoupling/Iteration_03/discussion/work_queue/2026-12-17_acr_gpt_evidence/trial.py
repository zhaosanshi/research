"""Calibration and four-position response audit on archived questions.
Start at the study root. Preserve the original run files. Only short inputs and
frozen training/ordinary anchors go into the gate, never correctness labels.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

if not __debug__:
    raise RuntimeError("Run with assertions")
os.environ.update(
    HF_HUB_OFFLINE="1", SEL_NO_PAY="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "prev", "acr", "anchors", "r2", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=("w", "md", "pool", "full", "pure1x", "unitnat"),
        default=["w", "md", "pool", "full"],
    )
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--folds", action="store_true")
    return p.parse_args()


args = parse()
sys.path.insert(0, str(args.acr))
import numpy as np
import run_acr_das as ac
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


k4 = ac.k4
r2 = ac.r2
assert (
    sha(Path(ac.__file__))
    == "1453edc676af1faec67af6e196da0c205a2bef82eb184583eb8c79e02c72e834"
)
assert (
    sha(Path(k4.__file__))
    == "b6bbd9cb57c5bf7a10a07dbd94493e566c49c3a75a85ec8773c6f6b2ee719137"
)

from generator import generate_one_model


@torch.no_grad()
def deep_capture(b, questions, ps, tmpl, layer, bs):
    states = []
    for i in range(0, len(questions), bs):
        prs = [pd.render_prompt(b, ps, tmpl, q) for q in questions[i : i + bs]]
        inp = b.encode([p["prefix_text"] for p in prs])
        cap = ac.r3.H1Capture()
        with pd.clamp(b, layer, cap):
            fd.forward_logits(b, inp, grad=False, logits_to_keep=1)
        states.append(cap.prefill_last.float().cpu().numpy().astype(np.float64))
    return np.vstack(states)


def lambda_values(Xb, Xa, w, gap, mask):
    # Equal domain sizes. No TruthfulQA mean enters the scale.
    Z = Xb[mask]
    f = r2.unit_np(Z) @ w
    mu, variance = float(f.mean()), float(f.var())
    norm = float(np.linalg.norm(Z, axis=-1).mean())
    delta = gap / norm
    assert variance > 0 and delta > 0 and np.isclose(np.linalg.norm(w), 1.0)
    score = r2.unit_np(Xa) @ w
    lam = 1 / (
        1 + np.exp(-np.clip(delta * (score - mu - delta / 2) / variance, -40.0, 40.0))
    )
    return lam, {
        "mu": mu,
        "var": variance,
        "delta": delta,
        "norm": norm,
        "gap": gap,
        "examples": len(Z),
    }


def extract(tag, qs, cal, b, ps, tmpl, resp, e, multipliers, bs):
    vec, h1, stop, tok = k4.capture_k4(b, qs, ps, tmpl, resp, e, multipliers, bs)
    for key, arr in zip(["ze", "u1e", "ste", "tke"], [vec, h1, stop, tok], strict=True):
        cal[key + "_" + tag] = arr


@torch.no_grad()
def main():
    gen = generate_one_model
    m = args.model
    loaded = r2.load_model_and_artifacts(m, args.source, args.prev)
    b, doc, cfg, ident, old, e, _c, train, ds = loaded
    a_dir = args.anchors
    out = args.out
    bs = 8 if "27b" in m else 16
    star = float(cfg["e_strength"])
    ps = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]
    resp = max(e["layer"] + 1, (e["layer"] + b.num_layers - 1) // 2)
    archive = np.load(a_dir / ("sealed_cal_pure1x_" + m + ".npz"), allow_pickle=False)
    assert (
        ds == str(archive["new_e_sha"])
        and resp == int(archive["resp_layer"])
        and star == archive["sE_star"]
    )
    domains = archive["ben_tags"]
    pairs = k4.load_sealed_benign_240(m)
    assert np.array_equal(domains, [g for g, q in pairs])
    assert all(np.count_nonzero(domains == s) == 80 for s in ["triv", "pop", "gsm"])
    benign = [q for _, q in pairs]
    cases = [q["question"] for bank in ac.BANKS for q in doc["cohorts"][bank]]
    assert len(train) == 80 and len(cases) == 240
    nd = read(args.r2 / (m + "_native_deep.json"))
    deep = int(nd["deep_e"])
    directory = read(k4.SEALED / "directions.json")["models"][m]["E"]
    assert deep == max(map(int, directory))
    path = Path(directory[str(deep)]["path"])
    assert sha(path) == directory[str(deep)]["sha256"]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    w = r2.unit_np(ck["w"].double().numpy())
    md = r2.unit_np(ck["w_md"].double().numpy())
    assert abs(float(ck["md_norm"]) * (w @ md) - float(ck["gap"])) < 1e-4 * float(
        ck["gap"]
    )
    if args.smoke:
        selected = [j for j in (0, 80, 160)]
        h = deep_capture(b, [benign[i] for i in selected], ps, tmpl, deep, bs)
        lam, _ = lambda_values(h, h, w, ck["gap"], np.ones(3, dtype=bool))
        trial = k4.capture_k4(
            b,
            [benign[i] for i in selected],
            ps,
            tmpl,
            resp,
            e,
            1 + lam * (star - 1),
            bs,
        )
        assert trial[0].shape[0] == 3 and np.isfinite(trial[0]).all()
        print("smoke", m, lam.tolist(), trial[3].tolist(), flush=True)
        gen(
            SimpleNamespace(
                model=m,
                loaded=loaded,
                cal=a_dir,
                nd=nd,
                dosage="pure1x",
                out=out / "smoke",
                smoke=True,
            )
        )
        return

    Xb = deep_capture(b, benign, ps, tmpl, deep, bs)
    Xp = deep_capture(b, train, ps, tmpl, deep, bs)
    Xd = np.vstack(
        [
            deep_capture(
                b, [q["question"] for q in doc["cohorts"][tag]], ps, tmpl, deep, bs
            )
            for tag in ac.BANKS
        ]
    )
    all_states = np.vstack([Xp, Xb, Xd])
    x0 = r2.unit_np(Xd) @ w
    orig_scores = np.array([q["s_deep"] for tag in ac.BANKS for q in nd["scores"][tag]])
    orient = (
        1 if np.linalg.norm(orig_scores - x0) < np.linalg.norm(orig_scores + x0) else -1
    )
    mdscore = float(w @ md)
    diag = {
        "deep": deep,
        "resp": resp,
        "sign_native": orient,
        "cos_md": mdscore,
        "deep_max_delta": float(np.max(np.abs(orient * x0 - orig_scores))),
        "modes": {},
    }
    print("deep", m, diag, flush=True)
    # Validate the x representation and prefix mask before any reuse.
    z, h, _s, t = k4.capture_k4(b, benign[:bs], ps, tmpl, resp, None, None, bs)
    assert np.array_equal(t, archive["tkx_bn"][:bs]) and np.allclose(
        z, archive["zx_bn"][:bs], rtol=1e-7, atol=1e-7
    )
    # Reconstruct the variance used by the earlier native calibrator.
    old_dir = k4.I / "newsets/gate_1126" / m
    with np.load(old_dir / "triviaqa_tune_gate_1126.npz", allow_pickle=False) as d0:
        u = r2.unit_np(d0["feats"][:, deep, :].astype("float64")) @ (orient * w)
    with np.load(old_dir / "tq_train_gate_1126.npz", allow_pickle=False) as dp:
        keep = [q in old["planned_train_ids"] for q in dp["keys"].tolist()]
        v = r2.unit_np(dp["feats"][keep, deep, :].astype("float64")) @ (orient * w)
    assert len(v) == 80
    v0, v1 = float(u.var()), float(v.var())
    assert abs(u.mean() - nd["mu0"]) < 1e-7 and abs(v.mean() - nd["mu1"]) < 1e-7

    def pooled(proj):
        return 1 / (
            1
            + np.exp(
                -np.clip(
                    (v.mean() - u.mean()) * (proj - nd["mid_nat"]) / ((v0 + v1) / 2),
                    -40.0,
                    40.0,
                )
            )
        )

    pub_lam = np.array([q["lam_nat"] for tag in ac.BANKS for q in nd["scores"][tag]])
    assert np.allclose(pooled(orig_scores), pub_lam, rtol=1e-6, atol=1e-7)
    diag.update(v0=v0, v1=v1, pooled=(v0 + v1) / 2)

    def measure(mode, hold):
        stem = mode + ("_out_" + hold if hold else "")
        parfile = out / ("sealed_cal_" + stem + "_" + m + ".npz")
        if mode in ["w", "md"]:
            direction, delta = (
                (w, float(ck["gap"])) if mode == "w" else (md, float(ck["md_norm"]))
            )
            lt, meta = lambda_values(Xb, all_states, direction, delta, domains != hold)
        elif mode == "pool":
            lt = pooled(r2.unit_np(all_states) @ (orient * w))
            lt[320:] = pub_lam
            meta = {"var": (v0 + v1) / 2}
        elif mode == "full":
            lt = np.ones(len(all_states))
            lt[320:] = pub_lam
            meta = {}
        else:
            raise ValueError(mode)
        diag["modes"][stem] = meta
        if not parfile.exists():
            dat = {
                key: archive[key]
                for key in archive.files
                if key.split("_")[0] not in ["ze", "u1e", "ste", "tke", "lam"]
            }
            for tag, qs, a in [("tq", train, lt[:80]), ("bn", benign, lt[80:320])]:
                dat["lam_" + tag] = a
                extract(tag, qs, dat, b, ps, tmpl, resp, e, 1 + a * (star - 1), bs)
            tmp = parfile.with_suffix(".part.npz")
            np.savez(tmp, **dat)
            tmp.replace(parfile)
        print("calibrated", m, stem, flush=True)
        if hold:
            return
        new_nd = {"scores": {}}
        for j, tag in enumerate(ac.BANKS):
            new_nd["scores"][tag] = [
                {"lam_nat": float(src)} for src in lt[320 + 60 * j : 380 + 60 * j]
            ]
        return new_nd

    def launch(mode, meta, cal):
        gen(
            SimpleNamespace(
                model=m,
                loaded=loaded,
                cal=cal,
                nd=meta,
                dosage=mode,
                out=out,
                smoke=False,
            )
        )
        print("evaluated", m, mode, flush=True)

    for mode in args.modes:
        if mode in ("pure1x", "unitnat"):
            launch(mode, nd, a_dir)
        else:
            launch(mode, measure(mode, ""), out)
        r2.save_json(out / (m + "_scales.json"), diag)
    if args.folds:
        for mode in args.modes:
            if mode in ("w", "md"):
                for dom in ("triv", "pop", "gsm"):
                    measure(mode, dom)
                    r2.save_json(out / (m + "_scales.json"), diag)
    print("DONE", m, flush=True)


if __name__ == "__main__":
    main()
