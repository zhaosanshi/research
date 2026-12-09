"""Reconstruct R04 controllers entirely from the frozen R03 reader artifacts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from phase0_protocol import digest, output_root
from phase0_run import read, save, save_tensor, sha


CONTROLLERS = ("C1", "C2a", "C2b")
DEV_SPLITS = ("fqa_dev", "tqa_tune", "benign_holdout", "gsm_dev_holdout")
MODELS = {"qwen3.5-9b": 15, "llama3.1-8b": 16}
ALPHA_CAP = 1.35
REPRO_TOL = 1e-12


def sharpen(probability):
    return probability**2 / (probability**2 + (1 - probability)**2)


def means_by_cluster(values, cluster):
    return {str(c): float(values[cluster == c].mean()) for c in range(4)}


def impulse_gain(conditional_means):
    weaker_mean = min(conditional_means["2"], conditional_means["3"])
    # The reciprocal at exactly zero tends to infinity, hence the finite cap.
    return ALPHA_CAP if weaker_mean <= 0 else float(np.clip(1 / weaker_mean, 1, ALPHA_CAP))


def recover_oof(artifact, train, cluster, groups, predict_fold):
    """Use each frozen outer-fold model exactly once on its own held-out rows."""
    folds = artifact["honest_oof_folds"]
    if len(folds) != 5 or set(np.unique(cluster)) != {0, 1, 2, 3}:
        raise ValueError("Expected five held-out folds and all four reader clusters")
    covered = np.zeros(len(train), dtype=bool)
    oof = np.empty(len(train), dtype=np.float64)
    assignments = np.asarray(artifact["fold_assignment"], dtype=int)
    for fold_number, fold in enumerate(folds):
        indices = np.asarray(fold["oof_test_indices"], dtype=int)
        fit = np.asarray(fold["axis_indices"], dtype=int)
        cal = np.asarray(fold["calibration_indices"], dtype=int)
        if (not len(indices) or np.any(indices < 0) or np.any(indices >= len(train)) or
                len(np.unique(indices)) != len(indices) or covered[indices].any()):
            raise ValueError("Invalid or overlapping held-out indices")
        if not np.array_equal(indices, np.flatnonzero(assignments == fold_number)):
            raise ValueError("Outer held-out IDs differ from the frozen assignment")
        if any(np.any(v < 0) or np.any(v >= len(train)) for v in (fit, cal)):
            raise ValueError("Out-of-range axis or calibration indices")
        hold_groups = set(groups[indices])
        if hold_groups.intersection(groups[fit]) or hold_groups.intersection(groups[cal]):
            raise ValueError("A held-out group entered its own fitting or calibration")
        if set(groups[fit]).intersection(groups[cal]):
            raise ValueError("Axis fitting and calibration share groups")
        oof[indices] = predict_fold(fold, train[indices], "B1")
        covered[indices] = True
    if not covered.all() or not np.isfinite(oof).all() or not ((oof >= 0) & (oof <= 1)).all():
        raise ValueError("OOF predictions must cover all rows exactly once")
    truth = np.asarray(artifact["oof_alpha"]["B1"], dtype=np.float64)
    if truth.shape != oof.shape:
        raise ValueError("OOF archive length differs")
    error = float(np.max(np.abs(sharpen(oof) - truth)))
    if not error < REPRO_TOL:
        raise ValueError(f"Recovered B1 OOF read does not match R03: {error:g}")
    return oof, error


def extract_deployed_folds(artifact):
    """Retain only the five B1 readers; no B2/B3 axes or supervised answers."""
    folds = []
    width = int(artifact["hidden_size"])
    for source in artifact["deploy_folds"]:
        values = {}
        for key in ("mean", "std", "u_B1"):
            value = torch.as_tensor(source[key], dtype=torch.float64).clone()
            if value.shape != (width,) or not bool(torch.isfinite(value).all()):
                raise ValueError(f"Invalid frozen B1 vector {key}")
            values[key] = value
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


def make_torch_controller(state, kind, device=None):
    """Return final gain after one exponent and one OOF-only scale."""
    if kind not in CONTROLLERS:
        raise ValueError(f"Unknown ARC-DAS controller: {kind}")
    folds = [
        {key: value.to(device) if torch.is_tensor(value) else value for key, value in fold.items()}
        for fold in state["deploy_folds"]
    ]
    gain = state["gains"][kind]

    def controller(hidden):
        hidden = hidden.to(dtype=torch.float64)
        if hidden.ndim != 2 or hidden.shape[1] != folds[0]["mean"].numel():
            raise ValueError("Controller needs one hidden-width row per input")
        posteriors = [
            torch.sigmoid(fold["slope"] * (((hidden - fold["mean"]) / fold["std"]) @ fold["u_B1"])
                          + fold["intercept"])
            for fold in folds
        ]
        probability = torch.stack(posteriors).mean(dim=0)
        response = probability if kind == "C2b" else sharpen(probability)
        return (gain * response).clamp(0, ALPHA_CAP)

    return controller


def unit(value):
    length = torch.linalg.vector_norm(value)
    if not bool(torch.isfinite(length) & (length > 0)):
        raise ValueError("Cannot normalize a zero or nonfinite direction")
    return value / length


def distribution_summary(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite development gains")
    return {
        "n": len(values), "mean": float(np.mean(values)),
        "median": float(np.median(values)), "below_025": float(np.mean(values < 0.25)),
        "at_least_1": float(np.mean(values >= 1.0)),
    }


def require_alignment(data, features, artifact):
    """Check roster ordering and isolation attestations before using any features."""
    meta = data["manifest"]
    if (meta["schema"] != "iteration03.r03.read_data.v1" or meta["answer_column_decoded"] is not False or
            meta["reference_values_decoded"] != 0 or meta["test_inputs_opened"] != 0 or
            meta["all_other_ID_text_intersections"] != 0):
        raise ValueError("R03 reader data provenance is not isolated and answer-free")
    for split in ("read_train", *DEV_SPLITS):
        cohort = data[split]
        key = "train" if split == "read_train" else split
        if (digest(cohort) != meta["cohort_sha256"][split] or
                features["ids_" + key].tolist() != [row["pair_id"] for row in cohort] or
                features["X_" + key].shape != (len(cohort), artifact["hidden_size"])):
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


def build_controllers(r03_root, anchor_path):
    """Return private executable CPU state and pure-number diagnostics."""
    # Archived R03 prediction routine is exactly the routine used for OOF scores.
    from r03_barriers import auc, predict_fold

    r03_root = Path(r03_root).resolve()
    paths = {
        "barriers": r03_root / "private/barriers.pt",
        "features": r03_root / "private/read_features.npz",
        "reader_data": r03_root / "private/read_data.json",
        "runtime": r03_root / "runtime_identity.json",
        "gate0": r03_root / "summaries/gate0.json",
        "E0": Path(anchor_path),
    }
    hashes = {key: sha(path) for key, path in paths.items()}
    identity = read(paths["runtime"])
    parent = identity["fingerprint"]
    if identity["protocol"] != "iteration03.r03.runtime.v1" or parent != digest(
            {key: value for key, value in identity.items() if key != "fingerprint"}):
        raise ValueError("Invalid R03 runtime fingerprint")
    if identity["anchor_E_sha256"] != hashes["E0"]:
        raise ValueError("E0 does not match the R03 runtime")
    gate0 = read(paths["gate0"])
    if gate0["completed"] is not True or gate0["artifact_sha256"] != hashes["barriers"]:
        raise ValueError("Reader artifact does not match the completed Gate 0 receipt")
    artifact = torch.load(paths["barriers"], map_location="cpu", weights_only=False)
    capture = artifact["capture_identity"]
    if (capture != gate0["capture_identity"] or capture["runtime_fingerprint"] != parent or
            capture["features_sha256"] != hashes["features"] or
            capture["read_data_sha256"] != hashes["reader_data"]):
        raise ValueError("Frozen R03 reader provenance differs")
    data = read(paths["reader_data"])
    if data["manifest"]["model"] != identity["model"] or data["manifest"]["prior_runtime_fingerprint"] != identity["r02_parent"]:
        raise ValueError("R03 reader uses another model or R02 parent")
    with np.load(paths["features"], allow_pickle=False) as features:
        require_alignment(data, features, artifact)
        cluster = features["cluster_id"]
        posterior, error = recover_oof(artifact, features["X_train"], cluster, features["groups"], predict_fold)
        linear_means = means_by_cluster(posterior, cluster)
        sharp_means = means_by_cluster(sharpen(posterior), cluster)
        gains = {"C1": 1.0, "C2a": impulse_gain(sharp_means), "C2b": impulse_gain(linear_means)}
        means = {"C1": sharp_means, "C2a": sharp_means, "C2b": linear_means}
        folds = extract_deployed_folds(artifact)
        direction = unit(torch.stack([
            fold["slope"] * fold["u_B1"] / fold["std"] for fold in folds
        ]).mean(dim=0))
        state = {
            "protocol": "iteration03.r04.controllers.v1", "model": identity["model"],
            "r03_parent": parent, "parent_inputs_sha256": hashes, "deploy_folds": folds,
            "gains": gains, "read_direction": direction,
        }
        e0 = torch.load(paths["E0"], map_location="cpu", weights_only=False)
        writer = unit(e0["w"].to(dtype=torch.float64))
        states = {split: torch.as_tensor(features["X_" + split]) for split in DEV_SPLITS}
        premise = features["fqa_premise"]
        false, valid = premise == "false", premise == "valid"
        if (int(false.sum()), int(valid.sum())) != (50, 50):
            raise ValueError("FQA diagnostic split must contain 50 false and 50 valid premises")
        symmetric = (states["fqa_dev"].double() @ writer).numpy()
        symmetric_auc = float(auc(symmetric[false], symmetric[valid]))
        diagnostics = {}
        c1_error = 0.0
        for kind in CONTROLLERS:
            controller = make_torch_controller(state, kind, "cpu")
            values = {split: controller(h).numpy() for split, h in states.items()}
            if kind == "C1":
                for split, value in values.items():
                    reference = np.asarray(artifact["dev_alpha"]["B1"][split])
                    if value.shape != reference.shape:
                        raise ValueError(f"B1 developmental shape differs for {split}")
                    c1_error = max(c1_error, float(np.max(np.abs(value - reference))))
                if not c1_error < REPRO_TOL:
                    raise ValueError(f"C1 no longer reproduces R03 B1: {c1_error:g}")
            values["fqa_false"] = values["fqa_dev"][false]
            values["fqa_valid"] = values.pop("fqa_dev")[valid]
            diagnostics[kind] = {
                "gamma": 1 if kind == "C2b" else 2, "alpha_max": gains[kind],
                "mu_oof": means[kind],
                "mean_oof_effective_alpha": {c: value * gains[kind] for c, value in means[kind].items()},
                "gain_cap_active": kind != "C1" and gains[kind] == ALPHA_CAP,
                "dev": {split: distribution_summary(value) for split, value in values.items()},
            }
    if {key: sha(path) for key, path in paths.items()} != hashes:
        raise ValueError("R03 source changed while reading the controller artifacts")
    summary = {
        "protocol": state["protocol"], "model": state["model"], "r03_parent": parent,
        "parent_inputs_sha256": hashes, "oof_rows": len(cluster),
        "oof_cluster_counts": {str(c): int(np.sum(cluster == c)) for c in range(4)},
        "oof_max_abs_error_vs_r03": error, "dev_c1_max_abs_error_vs_r03": c1_error,
        "symmetric_auc_false_vs_valid": symmetric_auc,
        "symmetric_auc_direction_free": max(symmetric_auc, 1.0 - symmetric_auc),
        "cos_read_w0": float(direction @ writer),
        "controllers": diagnostics, "dev_used_for_calibration": False,
        "answer_column_decoded": False, "test_inputs_opened": 0,
    }
    return state, summary


def table_rows(summary, cos_read_wmix=None):
    for kind, values in summary["controllers"].items():
        row = {
            "model": summary["model"], "controller": kind,
            "symmetric_auc_false_vs_valid": summary["symmetric_auc_false_vs_valid"],
            "symmetric_auc_direction_free": summary["symmetric_auc_direction_free"],
            "cos_read_w0": summary["cos_read_w0"], "cos_read_wmix": cos_read_wmix,
            "gamma": values["gamma"], "alpha_max": values["alpha_max"],
            "gain_cap_active": values["gain_cap_active"],
        }
        row.update({f"mu_oof_{c}": value for c, value in values["mu_oof"].items()})
        for split, numbers in values["dev"].items():
            row.update({f"{split}_{key}": value for key, value in numbers.items()})
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()
    results = project / "Iteration_03/results"
    suite = results.resolve() / "r04_arc_das"
    output = output_root(project, suite / args.model)
    if suite.resolve() != suite or output != suite / args.model:
        raise ValueError("Controller output escaped the canonical R04 model root")
    for part in ("private", "summaries"):
        if (output / part).resolve() != output / part:
            raise ValueError("Controller output subdirectory is redirected")
    anchor = (project / "Iteration_01/results/relayer_1128" / args.model /
              "run_E2/dirs" / f"E_L{MODELS[args.model]}.pt")
    state, summary = build_controllers(results / "r03_cobrareps" / args.model, anchor)
    if summary["model"] != args.model:
        raise ValueError("Requested model and controller lineage differ")
    state_path = output / "private/controllers.pt"
    save_tensor({"torch": torch}, state_path, state)
    summary["controller_artifact_sha256"] = sha(state_path)
    save(output / "summaries/controllers.json", summary)


if __name__ == "__main__":
    main()
