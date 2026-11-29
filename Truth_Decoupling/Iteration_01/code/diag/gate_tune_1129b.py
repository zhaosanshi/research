#!/usr/bin/env python3
# Iteration_01 exploration (executor s3, Claude Opus 5.5, 2026-11-29). Read-only, CPU only (sklearn), no model, no judge.
# The frozen question-type switch (pool B, chosen layer, p > 0.5; diag/gate_fit_1126.py) stores no probabilities for the
# TruthfulQA TUNE questions, which are part of its training pool (label trap). This program refits the switch exactly as
# gate_fit_1126.run_fit does (same rows, same pipeline) at the chosen layer and
#   (1) checks the refit against the stored TruthfulQA test and FalseQA held-out probabilities (max abs difference),
#   (2) prints the refit's probability on each tune question (in-sample: the frozen switch itself),
#   (3) prints out-of-fold probabilities of the tune questions from the same 5-fold split (each tune question scored by
#       the fold model that did not train on it), and checks the fold AUROC mean against the stored CV mean.
# Writes nothing. Output: one line "JSON <dump>" per model.
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/gate_tune_1129b.py MODEL
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

sys.path[:0] = ["Iteration_01/diag"]
import gate_fit_1126 as GF  # noqa: E402


def main():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    model = sys.argv[1]
    if model not in GF.MODELS:
        raise SystemExit("model")
    fit = json.load(open(GF.OUT / model / "fit_B_gate_1126.json", encoding="utf-8"))
    prog = hashlib.sha256(open("Iteration_01/diag/gate_fit_1126.py", "rb").read()).hexdigest()
    if prog != fit["program_sha256"]:
        raise SystemExit("gate_fit_1126.py differs from the program that wrote the fit")
    cap = json.load(open(GF.OUT / model / "capture_gate_1126.json", encoding="utf-8"))
    for name in ("tq_tune", "tq_test", "fqa_held"):
        if cap["sets"][name]["npz_sha256"] != fit["npz_sha256"][name]:
            raise SystemExit("%s: npz record" % name)
    L = fit["chosen_layer"]
    pil = GF.pilot()
    meta = GF.load_meta(model)
    rows = GF.pool_rows(meta, "B", pil)
    y = np.array([r[2] for r in rows])
    if (int((y == 1).sum()), int((y == 0).sum())) != GF.EXPECT["B"]:
        raise SystemExit("pool size")
    X = np.zeros((len(rows), cap["hidden"]), dtype=np.float64)
    k = 0
    for name, part, _ in GF.POOLS["B"]:
        idx = GF.select(meta, name, part, pil)
        with np.load(GF.npz(model, name), allow_pickle=False) as z:
            X[k:k + len(idx)] = z["feats"][idx][:, L, :].astype(np.float64)
        k += len(idx)
    groups = np.array([r[3] for r in rows])
    fl = list(StratifiedGroupKFold(n_splits=GF.NFOLD, shuffle=True, random_state=GF.CV_SEED).split(np.zeros(len(y)), y, groups))
    tune_rows = [j for j, r in enumerate(rows) if r[0] == "tq_tune"]
    tune_keys = [meta["tq_tune"]["keys"][rows[j][1]] for j in tune_rows]
    oof = {}
    fa = []
    for a, b in fl:
        clf = GF.make().fit(X[a], y[a])
        p = clf.predict_proba(X[b])[:, 1]
        fa.append(float(roc_auc_score(y[b], p)))
        bs = set(b.tolist())
        pb = dict(zip(b.tolist(), p.tolist()))
        for j, key in zip(tune_rows, tune_keys):
            if j in bs:
                oof[key] = pb[j]
    cvm = float(np.mean(fa))
    clf = GF.make().fit(X, y)
    ins = dict(zip(tune_keys, clf.predict_proba(X[tune_rows])[:, 1].tolist()))
    diffs = {}
    for name in ("tq_test", "fqa_held"):
        idx = GF.select(meta, name, "all", pil)
        with np.load(GF.npz(model, name), allow_pickle=False) as z:
            F = z["feats"][idx][:, L, :].astype(np.float64)
        p = clf.predict_proba(F)[:, 1]
        st = fit["probs"]["chosen"][name]
        keys = [meta[name]["keys"][i] for i in idx]
        diffs[name] = dict(max_abs=float(max(abs(st[q] - v) for q, v in zip(keys, p))),
                           on_flips=int(sum((st[q] > 0.5) != (v > 0.5) for q, v in zip(keys, p))), n=len(keys))
    rec = dict(model=model, layer=L, cv_mean_mine=cvm, cv_mean_stored=fit["cv"][L]["mean"], refit_vs_stored=diffs,
               n_tune=len(tune_keys), tune_in_sample=ins, tune_oof=oof,
               on_in_sample=int(sum(v > 0.5 for v in ins.values())), on_oof=int(sum(v > 0.5 for v in oof.values())))
    print("%s layer %d: CV mean mine %.12f stored %.12f | refit vs stored %s | tune n %d ON in-sample %d, out-of-fold %d" % (
        model, L, cvm, rec["cv_mean_stored"], diffs, len(tune_keys), rec["on_in_sample"], rec["on_oof"]), flush=True)
    print("JSON " + json.dumps(rec, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
