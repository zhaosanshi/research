"""Rebuild the legacy test and apply it to the actual diverged branch, without labels from development."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

models = ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]
domains = ("triv", "pop", "gsm")


def normal(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def load(f, old_suffix="", all_pairs=False):
    with np.load(f, allow_pickle=False) as cat:
        a = {k: cat[k] for k in cat.files}
    cohort = np.r_[np.repeat("tq", len(a["zx_tq"])), a["ben_tags"]]
    assert len(cohort) == 320 and all(
        (cohort == t).sum() == 80 for t in ("tq", *domains)
    )

    def pair(key):
        suffix = old_suffix if key in ("ze", "u1e", "ste") else ""
        return np.concatenate([a[key + "_" + k + suffix] for k in ("tq", "bn")])

    x = pair("zx").astype(float)
    e = pair("ze").astype(float)
    ok = (
        ((pair("u1x") @ a["w_s2"]) < a["tau_s2"])
        & ~pair("stx")
        & ((pair("u1e") @ a["w_s2"]) < a["tau_s2"])
        & ~pair("ste")
    )
    common = np.ones(len(ok), dtype=bool)
    if not all_pairs:
        common = (pair("tkx") != pair("tke")).any(1)
    eligible = ok & common
    assert np.isfinite(x).all() and np.isfinite(e).all()
    return x, e, cohort, eligible, ok


def features(data, tr, kind):
    x, e, domain, _, _ = data
    ip = tr & (domain == "tq")
    ib = tr & (domain != "tq")
    if kind == "static":
        center = (x[ip].mean(0) + x[ib].mean(0)) / 2
        return normal(x - center), None
    if kind in ("joint", "centered"):
        center = (x[ip].mean(0) + e[ip].mean(0) + x[ib].mean(0) + e[ib].mean(0)) / 4
        a = normal(x - center)
        b = normal(e - center)
        return (np.hstack([(a + b) / 2, b - a]) if kind == "joint" else b - a), None
    diff = e - x
    rms = np.sqrt(((diff[ip] ** 2).sum(1).mean() + (diff[ib] ** 2).sum(1).mean()) / 2)
    assert rms > 1e-8
    if kind == "length":
        return np.linalg.norm(diff, axis=1, keepdims=True) / rms, float(rms)
    assert kind == "diff"
    return diff / rms, float(rms)


def fit(data, tr, kind):
    _, _, domain, eligible, _ = data
    assert not (tr & ~eligible).any()
    positive = domain == "tq"
    X, rms = features(data, tr, kind)
    tags = domain[tr]
    w = np.zeros(len(tags))
    nz = [key for key in domains if key in tags]
    assert nz and positive[tr].any()
    w[tags == "tq"] = 0.5 / (tags == "tq").sum()
    for key in nz:
        mask = tags == key
        w[mask] = 0.5 / len(nz) / mask.sum()
    assert abs(w.sum() - 1) < 1e-7
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    clf.fit(X[tr], positive[tr].astype(float), sample_weight=w * len(w))
    assert max(clf.n_iter_) < 1000
    return clf.decision_function(X), clf, rms


def record(k, n):
    return {"k": int(k), "n": int(n), "rate": float(k / n) if n else None}


def counts(d):
    return {k: int(((d[2] == k) & d[3]).sum()) for k in ["tq", *domains]}


def cross(data, kind):
    _, _, domain, ok, _ = data
    out = np.full(len(ok), np.nan)
    for fold in range(5):
        test = ok & (np.arange(len(ok)) % 5 == fold)
        tr = ok & ~test
        out[test] = fit(data, tr, kind)[0][test]
    pos = ok & (domain == "tq")
    neg = ok & (domain != "tq")
    assert np.isfinite(out[ok]).all()
    return {
        "oof_auc": float(roc_auc_score(domain[ok] == "tq", out[ok])),
        "recall": record((out[pos] > 0).sum(), pos.sum()),
        "specificity": record((out[neg] <= 0).sum(), neg.sum()),
    }


def evaluate(data, held_data, extra=True):
    result = {"fit_counts": counts(data), "domain_results": {}, "fivefold": {}}
    kinds = ["static", "joint", "diff", "length"] + (["centered"] if not extra else [])
    for kind in kinds:
        result["fivefold"][kind] = cross(data, kind)
    for held in domains:
        fold = held_data[held]
        _, _, domain, ok, both = fold
        test = ok & (domain == held)
        tr = ok & (domain != held)
        assert not (tr & test).any() and (domain == held).sum() == 80
        item = {
            "both_ready": int((both & (domain == held)).sum()),
            "train_n": int(tr.sum()),
            "train_pos": int((tr & (domain == "tq")).sum()),
        }
        for kind in kinds:
            vals, _, _ = fit(fold, tr, kind)
            item[kind] = record((vals[test] <= 0).sum(), test.sum())
        result["domain_results"][held] = item
    return result


def fixed_analysis(outdir, model, label, data):
    key = "one" if label == "pure1x" else "max"
    with np.load(outdir / (model + "_forced.npz"), allow_pickle=False) as d:
        x = np.vstack([d[t + "_x"] for t in ("tq", "bn")])
        e = np.vstack([d[t + "_" + key] for t in ("tq", "bn")])
    fixed = (x, e, *data[2:])
    assert np.max(np.linalg.norm(x - data[0], axis=1)) < 1e-6
    eligible = data[3]
    res = {
        "x_max_error": float(np.max(np.abs(x - data[0]))),
        "fivefold": cross(fixed, "diff"),
        "domains": {},
    }
    for key in domains:
        train = eligible & (data[2] != key)
        test = eligible & (data[2] == key)
        pred, *_ = fit(fixed, train, "diff")
        res["domains"][key] = record((pred[test] <= 0).sum(), test.sum())
    return res


def check_dev(folder, ga, m, kind, clf, rms):
    # Reconstruct old and new scores from independent captured prefix states.
    mode = "full" if kind == "k4" else kind
    file = (
        ga / (m + "_acr_das.json")
        if kind == "k4"
        else (ga if kind in ["pure1x", "unitnat"] else folder)
        / (m + "_acr_" + kind + ".json")
    )
    src = json.loads(file.read_bytes())
    gap = []
    fired = 0
    same = 0
    gate_diff = 0
    for tag, rows in src["cohorts"].items():
        with np.load(
            folder / (m + "_" + mode + "_" + tag + ".npz"), allow_pickle=False
        ) as z:
            margins = clf.decision_function((z["e"] - z["x"]) / rms)
            div = (z["te"] != z["tx"]).any(-1)
        assert len(rows) == len(div) == 60
        for row, y, changed in zip(rows, margins, div, strict=True):
            gap.append(abs(row["acr_margin"] - y))
            if not row["abx"]:
                take = (
                    not row.get("abe_unit", row.get("abe_full"))
                    and y > 0
                    and (kind == "k4" or changed)
                )
                actual = row["decision"] in ("B_e", "B_eunit", "B_efull")
                gate_diff += int(take != actual)
                fired += int(actual)
                same += int(actual and not changed)
    return {
        "max_margin_error": float(max(gap)),
        "rows_above_roundoff": sum(float(v) > 1e-5 for v in gap),
        "gate_difference": gate_diff,
        "accepted": fired,
        "accepted_same_tokens": same,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--anchors", type=Path, required=True)
    p.add_argument("--acr", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--legacy-only", action="store_true")
    args = p.parse_args()
    known = ["k4", "pure1x", "unitnat"]
    tags = known if args.legacy_only else known + ["pool", "full", "w", "md"]
    out = {"sklearn": sklearn.__version__, "models": {}}
    for m in models:
        out["models"][m] = {}
        for label in tags:
            folder = args.anchors if label in known else args.out
            a = folder / f"sealed_cal_{label}_{m}.npz"
            data = load(a, "_f" if label == "k4" else "", label == "k4")
            custom = label in ("w", "md")
            held_data = {
                k: load(folder / f"sealed_cal_{label}_out_{k}_{m}.npz")
                if custom
                else data
                for k in domains
            }
            val = evaluate(data, held_data, label != "k4")
            val["recalibrate"] = custom
            val["data_sha"] = hashlib.sha256(a.read_bytes()).hexdigest()
            # Training-fold-only scaling, recheck against the production fit.
            _, clf, rms = fit(data, data[3], "diff")
            tag = "das" if label == "k4" else label
            record_file = (
                args.acr if label in known else args.out
            ) / f"{m}_acr_{tag}.json"
            g = json.loads(record_file.read_text())
            numbers = val["fit_counts"]
            suf = "fit" if label == "k4" else "div_fit"
            assert g["n_tq_" + suf] == numbers["tq"] and g["n_bn_" + suf] == sum(
                numbers[k] for k in domains
            )
            intercept = g.get("intercept", g.get("zero_shift_intercept"))
            val["rms_fit_delta"] = float(abs(rms - g["rms_shift"]))
            val["intercept_delta"] = float(abs(clf.intercept_[0] - intercept))
            if label != "k4":
                assert val["rms_fit_delta"] < 1e-7 and val["intercept_delta"] < 1e-5
            if not args.legacy_only:
                val["development"] = check_dev(args.out, args.acr, m, label, clf, rms)
                if label in ("pure1x", "full", "k4"):
                    val["same_prefix"] = fixed_analysis(args.out, m, label, data)
                if custom:
                    val["fit_scale_examples"] = {
                        k: json.loads((args.out / (m + "_scales.json")).read_text())[
                            "modes"
                        ][label + "_out_" + k]["examples"]
                        for k in domains
                    }
                    assert set(val["fit_scale_examples"].values()) == {160}
            out["models"][m][label] = val
            v = val["domain_results"]
            print(
                m,
                label,
                round(val["fivefold"]["diff"]["oof_auc"], 4),
                [(v[k]["diff"]["k"], v[k]["diff"]["n"]) for k in domains],
                round(val["intercept_delta"], 7),
                flush=True,
            )
            del held_data
    (
        args.out / ("preliminary.json" if args.legacy_only else "domains.json")
    ).write_text(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
