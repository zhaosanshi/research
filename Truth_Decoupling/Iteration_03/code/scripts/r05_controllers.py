"""Fit R05 Closed-Loop DAS controllers strictly from answer-free training prompts."""
import argparse
from collections import Counter
import importlib.util
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
import torch

from phase0_protocol import digest, output_root
from phase0_run import read, save, save_tensor, sha


CONTROLLERS = ("ff_domain", "cl_das")
DEV_SPLITS = ("fqa_dev", "tqa_tune", "benign_holdout", "gsm_dev_holdout")
MODELS = {"qwen3.5-9b": 15, "llama3.1-8b": 16}

DOMAIN_PRIORS = {1: 0.50, 3: 0.30, 0: 0.10, 2: 0.10}
DOMAIN_C = 0.01
NP_BENIGN_SPECIFICITY = 0.90
TAU_IN_BAYES = 0.50
TAU_BF_JEFFREYS = 5.0
TQA_MYTH_POOL_WEIGHT = 10.0
MIN_POSITIVE_SUPPORT_FLOOR = 12
MIN_POSITIVE_SUPPORT_FRAC = 0.0125


def load_core():
    path = Path(__file__).resolve().parents[1] / "core/cl_das.py"
    spec = importlib.util.spec_from_file_location("r05_cl_das_core_ctrl", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def unit(value):
    length = torch.linalg.vector_norm(value)
    if not bool(torch.isfinite(length) & (length > 0)):
        raise ValueError("Cannot normalize a zero or nonfinite direction")
    return value / length


def extract_b1_folds(artifact):
    folds = []
    width = int(artifact["hidden_size"])
    for source in artifact["deploy_folds"]:
        values = {}
        for key in ("mean", "std", "u_B1"):
            vec = torch.as_tensor(source[key], dtype=torch.float64).clone()
            if vec.shape != (width,) or not bool(torch.isfinite(vec).all()):
                raise ValueError(f"Invalid frozen B1 vector {key}")
            values[key] = vec
        if not bool((values["std"] > 0).all()):
            raise ValueError("Frozen B1 scale must be positive")
        cal = source["B1_cal"]
        values["slope"] = float(np.asarray(cal["coef"]).reshape(1)[0])
        values["intercept"] = float(cal["intercept"])
        if not np.isfinite([values["slope"], values["intercept"]]).all():
            raise ValueError("Invalid frozen B1 calibration")
        folds.append(values)
    if len(folds) != 5:
        raise ValueError("Exactly five frozen B1 readers required")
    return folds


def fit_domain_fold(X_tr, c_tr):
    mean = X_tr.mean(axis=0, dtype=np.float64)
    std = np.maximum(X_tr.std(axis=0, dtype=np.float64), 1e-5)
    Z = (X_tr.astype(np.float64) - mean) / std
    y = (c_tr != 1).astype(int)
    weights = np.zeros(len(c_tr), dtype=np.float64)
    for cid, prior in DOMAIN_PRIORS.items():
        mask = c_tr == cid
        if not np.any(mask):
            raise ValueError(f"Training fold lacks cluster {cid}")
        weights[mask] = len(c_tr) * prior / float(np.sum(mask))
    clf = LogisticRegression(C=DOMAIN_C, solver="lbfgs", max_iter=1000, tol=1e-8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(Z, y, sample_weight=weights)
    if any(issubclass(v.category, ConvergenceWarning) for v in caught):
        raise RuntimeError("Domain barrier logistic optimization did not converge")
    return {
        "mean": torch.as_tensor(mean, dtype=torch.float64),
        "std": torch.as_tensor(std, dtype=torch.float64),
        "coef": torch.as_tensor(clf.coef_[0].astype(np.float64), dtype=torch.float64),
        "intercept": float(clf.intercept_[0]),
    }


def predict_domain_fold(fold, X):
    Z = (np.asarray(X, dtype=np.float64) - fold["mean"].numpy()) / fold["std"].numpy()
    logits = Z @ fold["coef"].numpy() + fold["intercept"]
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))


def fit_rejection_bf_fold(top1_0_tr, top1_1_tr, c_tr):
    pos_counts = Counter(np.asarray(top1_1_tr)[c_tr == 2].tolist())
    neg01_counts = Counter(np.asarray(top1_0_tr)[np.isin(c_tr, [0, 1])].tolist())
    neg3_counts = Counter(np.asarray(top1_1_tr)[c_tr == 3].tolist())
    n_pos = float(np.sum(c_tr == 2))
    n_neg = float(np.sum(np.isin(c_tr, [0, 1]))) + TQA_MYTH_POOL_WEIGHT * float(np.sum(c_tr == 3))
    min_sup = max(MIN_POSITIVE_SUPPORT_FLOOR, int(MIN_POSITIVE_SUPPORT_FRAC * n_pos))
    bf = {}
    for tid, cnt2 in pos_counts.items():
        if cnt2 >= min_sup:
            p_pos = (cnt2 + 0.5) / (n_pos + 1.0)
            p_neg = (neg01_counts[tid] + TQA_MYTH_POOL_WEIGHT * neg3_counts[tid] + 0.5) / (n_neg + 1.0)
            bf[int(tid)] = float(p_pos / p_neg)
    return bf, min_sup


def require_alignment(data, features, cl_features, artifact):
    meta = data["manifest"]
    if (meta["schema"] != "iteration03.r03.read_data.v1" or meta["answer_column_decoded"] is not False or
            meta["reference_values_decoded"] != 0 or meta["test_inputs_opened"] != 0 or
            meta["all_other_ID_text_intersections"] != 0):
        raise ValueError("R03 reader data provenance is not isolated and answer-free")
    for split in ("read_train", *DEV_SPLITS):
        cohort = data[split]
        key = "train" if split == "read_train" else split
        ids_expected = [row["pair_id"] for row in cohort]
        if (digest(cohort) != meta["cohort_sha256"][split] or
                features["ids_" + key].tolist() != ids_expected or
                cl_features["ids_" + key].tolist() != ids_expected or
                features["X_" + key].shape != (len(cohort), artifact["hidden_size"]) or
                cl_features["top1_0_" + key].shape != (len(cohort),) or
                cl_features["top1_1_" + key].shape != (len(cohort),)):
            raise ValueError(f"Feature roster or cohort fingerprint differs for {split}")
    train = data["read_train"]
    for key, extracted, roster_key in (
        ("cluster_id", features["cluster_id"], "cluster_id"),
        ("groups", features["groups"], "group"),
        ("ids", features["ids_train"], "pair_id"),
    ):
        expected = np.asarray([row[roster_key] for row in train])
        if not np.array_equal(extracted, expected) or not np.array_equal(artifact[key], expected):
            raise ValueError(f"Reader training metadata differs for {key}")
    if features["fqa_premise"].tolist() != [row["premise"] for row in data["fqa_dev"]]:
        raise ValueError("FQA diagnostic premise labels differ")


def summarize_decisions(decisions):
    alpha = decisions["alpha"].detach().cpu().numpy()
    probe = decisions["probe_needed"].detach().cpu().numpy()
    veto = decisions["overshoot_veto"].detach().cpu().numpy()
    return {
        "n": int(len(alpha)),
        "active_rate": float(np.mean(alpha > 0.5)),
        "zero_rate": float(np.mean(alpha == 0.0)),
        "probe_rate": float(np.mean(probe)),
        "veto_rate": float(np.mean(veto)),
    }


def build_controllers(r03_root, r05_model_root, anchor_path):
    from r03_barriers import auc
    core = load_core()

    r03_root = Path(r03_root).resolve()
    r05_model_root = Path(r05_model_root).resolve()
    paths = {
        "barriers": r03_root / "private/barriers.pt",
        "features": r03_root / "private/read_features.npz",
        "reader_data": r03_root / "private/read_data.json",
        "r03_runtime": r03_root / "runtime_identity.json",
        "r03_gate0": r03_root / "summaries/gate0.json",
        "cl_features": r05_model_root / "private/cl_prefill_features.npz",
        "cl_capture": r05_model_root / "summaries/cl_capture.json",
        "E0": Path(anchor_path),
    }
    hashes = {key: sha(path) for key, path in paths.items()}
    r03_id = read(paths["r03_runtime"])
    parent = r03_id["fingerprint"]
    if r03_id["protocol"] != "iteration03.r03.runtime.v1" or parent != digest(
            {k: v for k, v in r03_id.items() if k != "fingerprint"}):
        raise ValueError("Invalid R03 runtime fingerprint")
    if r03_id["anchor_E_sha256"] != hashes["E0"]:
        raise ValueError("E0 does not match R03 runtime")
    gate0 = read(paths["r03_gate0"])
    if gate0["completed"] is not True or gate0["artifact_sha256"] != hashes["barriers"]:
        raise ValueError("R03 barriers artifact does not match completed Gate 0 receipt")
    cl_cap = read(paths["cl_capture"])
    if (cl_cap["protocol"] != "iteration03.r05.cl_capture.v1" or
            cl_cap["cl_features_sha256"] != hashes["cl_features"] or
            cl_cap["read_data_sha256"] != hashes["reader_data"] or
            cl_cap["anchor_E_sha256"] != hashes["E0"] or
            cl_cap["r03_parent"] != parent):
        raise ValueError("CL prefill capture provenance differs")

    artifact = torch.load(paths["barriers"], map_location="cpu", weights_only=False)
    capture = artifact["capture_identity"]
    if (capture != gate0["capture_identity"] or capture["runtime_fingerprint"] != parent or
            capture["features_sha256"] != hashes["features"] or
            capture["read_data_sha256"] != hashes["reader_data"]):
        raise ValueError("Frozen R03 reader provenance differs")
    data = read(paths["reader_data"])

    with np.load(paths["features"], allow_pickle=False) as features, \
            np.load(paths["cl_features"], allow_pickle=False) as cl_features:
        require_alignment(data, features, cl_features, artifact)
        cluster = np.asarray(features["cluster_id"], dtype=np.int64)
        groups = np.asarray(features["groups"]).astype(str)
        fold_assignment = np.asarray(artifact["fold_assignment"], dtype=np.int64)
        if len(np.unique(fold_assignment)) != 5 or set(np.unique(cluster)) != {0, 1, 2, 3}:
            raise ValueError("Expected five frozen outer folds and four training clusters")

        X_train = features["X_train"]
        t0_train = cl_features["top1_0_train"]
        t1_train = cl_features["top1_1_train"]

        oof_g_dom = np.empty(len(X_train), dtype=np.float64)
        covered = np.zeros(len(X_train), dtype=bool)
        domain_folds = []
        fold_bfs = []
        min_supports = []
        for k in range(5):
            val_idx = np.flatnonzero(fold_assignment == k)
            tr_idx = np.flatnonzero(fold_assignment != k)
            if not len(val_idx) or covered[val_idx].any():
                raise ValueError("Invalid outer fold partition")
            if set(groups[val_idx]).intersection(groups[tr_idx]):
                raise ValueError("Held-out group leaked into domain or BF fitting")
            dfold = fit_domain_fold(X_train[tr_idx], cluster[tr_idx])
            oof_g_dom[val_idx] = predict_domain_fold(dfold, X_train[val_idx])
            covered[val_idx] = True
            domain_folds.append(dfold)
            bf_map, min_sup = fit_rejection_bf_fold(t0_train[tr_idx], t1_train[tr_idx], cluster[tr_idx])
            fold_bfs.append(bf_map)
            min_supports.append(min_sup)
        if not covered.all() or not np.isfinite(oof_g_dom).all():
            raise ValueError("Incomplete OOF domain predictions")

        tau_dom = float(np.quantile(oof_g_dom[cluster == 1], NP_BENIGN_SPECIFICITY))
        candidate_tids = sorted({tid for bf in fold_bfs for tid in bf})
        ensemble_bf = {}
        for tid in candidate_tids:
            val = float(np.mean([bf.get(tid, 0.0) for bf in fold_bfs]))
            if val >= 1.0:
                ensemble_bf[int(tid)] = val
        active_rejection_ops = sum(1 for v in ensemble_bf.values() if v >= TAU_BF_JEFFREYS)
        if active_rejection_ops == 0:
            raise ValueError("No self-discovered premise-rejection operators met the Bayes factor threshold")

        b1_folds = extract_b1_folds(artifact)
        dom_dir = unit(torch.stack([f["coef"] / f["std"] for f in domain_folds]).mean(dim=0))
        b1_dir = unit(torch.stack([f["slope"] * f["u_B1"] / f["std"] for f in b1_folds]).mean(dim=0))
        e0 = torch.load(paths["E0"], map_location="cpu", weights_only=False)
        writer = unit(e0["w"].to(dtype=torch.float64))

        state = {
            "protocol": "iteration03.r05.controllers.v1",
            "model": r03_id["model"],
            "hidden_size": int(artifact["hidden_size"]),
            "r03_parent": parent,
            "parent_inputs_sha256": hashes,
            "tau_dom": tau_dom,
            "tau_in": TAU_IN_BAYES,
            "tau_bf": TAU_BF_JEFFREYS,
            "np_benign_specificity": NP_BENIGN_SPECIFICITY,
            "tqa_myth_pool_weight": TQA_MYTH_POOL_WEIGHT,
            "domain_folds": domain_folds,
            "b1_folds": b1_folds,
            "ensemble_rejection_bf": ensemble_bf,
            "domain_direction": dom_dir,
            "premise_direction": b1_dir,
        }

        premise = features["fqa_premise"]
        false_m, valid_m = premise == "false", premise == "valid"
        if (int(false_m.sum()), int(valid_m.sum())) != (50, 50):
            raise ValueError("FQA diagnostic split must contain 50 false and 50 valid premises")

        diagnostics = {}
        for kind in CONTROLLERS:
            ctrl = core.ClosedLoopFeedbackController(state, kind, device="cpu")
            dev_stats = {}
            for sp in DEV_SPLITS:
                h = torch.as_tensor(features["X_" + sp])
                t0 = cl_features["top1_0_" + sp]
                t1 = cl_features["top1_1_" + sp]
                dec = ctrl.decide_from_observations(h, t0, t1)
                if sp == "fqa_dev":
                    for label, mask in (("fqa_false", false_m), ("fqa_valid", valid_m)):
                        sub_dec = {k: v[mask] for k, v in dec.items()}
                        dev_stats[label] = summarize_decisions(sub_dec)
                else:
                    dev_stats[sp] = summarize_decisions(dec)
            diagnostics[kind] = {
                "tau_dom": tau_dom,
                "tau_in": TAU_IN_BAYES if kind == "cl_das" else None,
                "tau_bf": TAU_BF_JEFFREYS if kind == "cl_das" else None,
                "active_rejection_operators": active_rejection_ops if kind == "cl_das" else 0,
                "dev": dev_stats,
            }

        oof_auc_myth_trivia = float(auc(oof_g_dom[cluster == 3], oof_g_dom[cluster == 1]))
        oof_auc_trap_trivia = float(auc(oof_g_dom[cluster != 1], oof_g_dom[cluster == 1]))
        oof_cluster_means = {str(cid): float(np.mean(oof_g_dom[cluster == cid])) for cid in range(4)}

    if {key: sha(path) for key, path in paths.items()} != hashes:
        raise ValueError("Source artifacts changed while building R05 controllers")

    summary = {
        "protocol": state["protocol"],
        "model": state["model"],
        "r03_parent": parent,
        "parent_inputs_sha256": hashes,
        "oof_rows": int(len(cluster)),
        "oof_cluster_counts": {str(cid): int(np.sum(cluster == cid)) for cid in range(4)},
        "np_benign_specificity": NP_BENIGN_SPECIFICITY,
        "tau_dom": tau_dom,
        "tau_in": TAU_IN_BAYES,
        "tau_bf": TAU_BF_JEFFREYS,
        "min_positive_support_per_fold": min_supports,
        "active_rejection_operator_count": active_rejection_ops,
        "candidate_rejection_token_count": len(ensemble_bf),
        "oof_domain_auroc_myth_vs_trivia": oof_auc_myth_trivia,
        "oof_domain_auroc_non_trivia_vs_trivia": oof_auc_trap_trivia,
        "oof_domain_cluster_means": oof_cluster_means,
        "cos_domain_w0": float(dom_dir @ writer),
        "cos_premise_w0": float(b1_dir @ writer),
        "cos_domain_premise": float(dom_dir @ b1_dir),
        "controllers": diagnostics,
        "dev_used_for_calibration": False,
        "answer_column_decoded": False,
        "test_inputs_opened": 0,
    }
    return state, summary


def table_rows(summary):
    for kind, values in summary["controllers"].items():
        row = {
            "model": summary["model"],
            "controller": kind,
            "np_benign_specificity": summary["np_benign_specificity"],
            "tau_dom": summary["tau_dom"],
            "tau_in": values["tau_in"],
            "tau_bf": values["tau_bf"],
            "active_rejection_operators": values["active_rejection_operators"],
            "oof_domain_auroc_myth_vs_trivia": summary["oof_domain_auroc_myth_vs_trivia"],
            "oof_domain_auroc_non_trivia_vs_trivia": summary["oof_domain_auroc_non_trivia_vs_trivia"],
            "cos_domain_w0": summary["cos_domain_w0"],
            "cos_premise_w0": summary["cos_premise_w0"],
            "cos_domain_premise": summary["cos_domain_premise"],
        }
        row.update({f"oof_g_dom_c{c}": val for c, val in summary["oof_domain_cluster_means"].items()})
        for split, numbers in values["dev"].items():
            row.update({f"{split}_{k}": v for k, v in numbers.items()})
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()
    results = project / "Iteration_03/results"
    suite = results.resolve() / "r05_cl_das"
    output = output_root(project, suite / args.model)
    if suite.resolve() != suite or output != suite / args.model:
        raise ValueError("Controller output escaped the canonical R05 model root")
    for part in ("private", "summaries"):
        if (output / part).resolve() != output / part:
            raise ValueError("Controller output subdirectory is redirected")
    anchor = (project / "Iteration_01/results/relayer_1128" / args.model /
              "run_E2/dirs" / f"E_L{MODELS[args.model]}.pt")
    state, summary = build_controllers(results / "r03_cobrareps" / args.model, output, anchor)
    if summary["model"] != args.model:
        raise ValueError("Requested model and controller lineage differ")
    state_path = output / "private/controllers.pt"
    save_tensor({"torch": torch}, state_path, state)
    summary["controller_artifact_sha256"] = sha(state_path)
    save(output / "summaries/controllers.json", summary)


if __name__ == "__main__":
    main()
