"""R04 shared mixed training roster and frozen-model one-vector distillation."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

import phase0_run as D
from phase0_data import text_key
from phase0_protocol import digest
from r03_data import project_prior

MODELS = ("qwen3.5-9b", "llama3.1-8b")
DEV_SPLITS = ("tqa_tune", "fqa_dev", "benign_holdout", "gsm_dev_holdout")
CONDITIONS = ("caut", "caut_E2", "conf", "conf_E2")
SCHEMA = "iteration03.r04.mix_roster.v1"


def result_tree(project):
    root = (Path(project).resolve() / "Iteration_03/results/r04_arc_das")
    if root.resolve() != root:
        raise ValueError("R04 output tree points to another run")
    return root


def roster_path(project):
    path = result_tree(project) / "private/mix_roster.json"
    if path.resolve() != path:
        raise ValueError("R04 roster output path points elsewhere")
    return path


def by_id(questions, cohort):
    out = {q["pair_id"]: q for q in questions}
    if len(out) != len(questions):
        raise ValueError(f"Duplicate question ID in {cohort}")
    return out


def assert_training_isolated(fit, val, development):
    def identities(rows):
        ids = {x["pair_id"] for x in rows}
        texts = {text_key(x["question"]) for x in rows}
        return ids, texts

    ids_fit, text_fit = identities(fit)
    ids_val, text_val = identities(val)
    if len(fit) != len(ids_fit) or len(fit) != len(text_fit):
        raise ValueError("Duplicate ID or normalized text in mixed fit")
    if len(val) != len(ids_val) or len(val) != len(text_val):
        raise ValueError("Duplicate ID or normalized text in mixed validation")
    if ids_fit & ids_val or text_fit & text_val:
        raise ValueError("Mixed fit and validation overlap")
    for rows in development:
        ids, texts = identities(rows)
        if ids & (ids_fit | ids_val) or texts & (text_fit | text_val):
            raise ValueError("Mixed training roster overlaps a development cohort")


def select_rosters(frozen, read_data):
    """Sample ordered common IDs. Each model's source is independently checked."""
    false = []
    for model in MODELS:
        rows = [q for q in read_data[model]["read_train"] if q["cluster_id"] == 2]
        if any(x.get("source") != "falseqa_train" for x in rows):
            raise ValueError("Non-training FalseQA row in cluster 2")
        false.append(by_id(rows, "FalseQA training"))
    common = sorted(set(false[0]) & set(false[1]))
    false_ids = random.Random(44).sample(common, 48)
    rosters = {}
    for model, pool in zip(MODELS, false):
        tqa_fit = by_id(frozen[model]["tqa_fit"], "TQA fit")
        tqa_val = by_id(frozen[model]["tqa_val"], "TQA validation")
        if len(tqa_fit) != 80 or len(tqa_val) != 16:
            raise ValueError("Expected frozen TQA 80/16 pools")
        selected_fit = random.Random(42).sample(sorted(tqa_fit), 40)
        selected_val = random.Random(43).sample(sorted(tqa_val), 8)
        if len({pool[q]["group"] for q in false_ids}) != 48:
            raise ValueError("Sampled FalseQA questions must have distinct source groups")
        def question(row):
            return {"pair_id": row["pair_id"], "question": row["question"]}
        fit = [question(tqa_fit[q]) for q in selected_fit] + [question(pool[q]) for q in false_ids[:40]]
        val = [question(tqa_val[q]) for q in selected_val] + [question(pool[q]) for q in false_ids[40:]]
        assert_training_isolated(fit, val, [read_data[model][split] for split in DEV_SPLITS]
                                 + [frozen[model][split] for split in DEV_SPLITS if split in frozen[model]])
        rosters[model] = {"fit": fit, "val": val}
    first, second = [rosters[m] for m in MODELS]
    if first != second or any(false[0][qid]["group"] != false[1][qid]["group"] for qid in false_ids):
        raise ValueError("Mixed question IDs, text or source-group assignments differ between models")
    return first


def roster_sources(project):
    frozen, reader, provenance = {}, {}, {}
    for model in MODELS:
        old = project / "Iteration_03/results/r02_dual_track" / model
        r03 = project / "Iteration_03/results/r03_cobrareps" / model
        path = r03 / "private/read_data.json"
        capture = D.read(r03 / "summaries/capture.json")
        identity = D.read(r03 / "runtime_identity.json")
        frozen[model], r02_identity = project_prior(old / "private/data.json")
        fp = identity["fingerprint"]
        if (digest({k: v for k, v in identity.items() if k != "fingerprint"}) != fp
                or capture["runtime_fingerprint"] != fp or identity["r02_parent"] != r02_identity["fingerprint"]):
            raise ValueError("R03 and R02 source identities disagree")
        if D.sha(path) != capture["read_data_sha256"]:
            raise ValueError("R03 read data changed after capture")
        data = D.read(path)
        mf = data["manifest"]
        if (mf["model"] != model or mf["prior_runtime_fingerprint"] != r02_identity["fingerprint"]
                or mf["answer_column_decoded"] or mf["test_inputs_opened"] != 0):
            raise ValueError("R03 read-pool data do not meet the training input contract")
        for key in ("read_train", *DEV_SPLITS):
            if digest(data[key]) != mf["cohort_sha256"][key]:
                raise ValueError(f"R03 cohort digest differs: {key}")
        reader[model] = data
        provenance[model] = {
            "r03_parent": fp, "r02_data_sha256": r02_identity["sources"]["data"],
            "r03_read_data_sha256": capture["read_data_sha256"],
        }
    return frozen, reader, provenance


def build_roster(project):
    project = Path(project).resolve()
    frozen, read_data, provenance = roster_sources(project)
    rows = select_rosters(frozen, read_data)
    summary = {
        "schema": SCHEMA, "source": provenance,
        "fit_ids_sha256": digest([q["pair_id"] for q in rows["fit"]]),
        "val_ids_sha256": digest([q["pair_id"] for q in rows["val"]]),
        "cohort_payload_sha256": digest(rows),
        "fit_counts": {"tqa": 40, "fqa": 40}, "val_counts": {"tqa": 8, "fqa": 8},
        "same_ordered_roster_both_models": True, "development_id_and_text_overlap": 0,
        "answer_column_decoded": False, "test_inputs_opened": 0,
    }
    payload = {"summary": summary, **rows}
    dest = roster_path(project)
    if dest.exists() and D.read(dest) != payload:
        raise ValueError("Frozen mixed roster already exists with different contents")
    D.save(dest, payload)
    evidence = result_tree(project) / "evidence/mix_roster.json"
    if evidence.resolve() != evidence:
        raise ValueError("R04 roster evidence path points elsewhere")
    D.save(evidence, summary)
    return summary


def load_roster(a, env):
    payload = D.read(roster_path(a.project_root))
    summary = payload["summary"]
    rows = {k: payload[k] for k in ("fit", "val")}
    if (summary["schema"] != SCHEMA or summary["source"][a.model]["r03_parent"] != env["identity"]["r03_parent"]
            or digest(rows) != summary["cohort_payload_sha256"]):
        raise ValueError("Mixed roster input identity differs")
    if (len(rows["fit"]) != 80 or len(rows["val"]) != 16
            or any(set(q) != {"pair_id", "question"} for group in rows.values() for q in group)):
        raise ValueError("Malformed gold-free mixed cohort")
    for cohort in rows:
        if digest([q["pair_id"] for q in rows[cohort]]) != summary[cohort + "_ids_sha256"]:
            raise ValueError("Mixed roster order changed")
    sources = summary["source"][a.model]
    if D.sha(a.data) != sources["r02_data_sha256"] or D.sha(a.r03 / "private/read_data.json") != sources["r03_read_data_sha256"]:
        raise ValueError("Mixed roster source file changed")
    return payload


def build_or_eot_target(pd, bundle, prompt, answer, eot):
    if answer["token_ids"]:
        return pd.build_target(bundle, prompt, answer_ids=answer["token_ids"], finished=answer["finished"],
                               max_target_tokens=24, eot_ids=eot)
    if answer["finished"] is not True or answer["stop_id"] is None:
        raise ValueError("Empty teacher sequence without an observed stop token")
    prefix = list(prompt["prefix_ids"])
    stop = int(answer["stop_id"])
    return dict(prompt, prefix_ids=prefix, answer_ids=[stop], full_ids=prefix + [stop],
                prompt_length=len(prefix), answer_length=1, answer_body_tokens=0,
                content_start=prompt["content_start"], truncated=False, terminator_appended=True,
                source_kind="ids", answer_text="")


def prepare(env, layer, fit, val):
    fd, pd, bundle = (env[k] for k in ("fd", "pd", "bundle"))
    questions = fit + val
    eot = pd.turn_terminator_ids(bundle)
    prompts, answers, encoded = {}, {}, {}
    for name in CONDITIONS:
        prompts[name] = [pd.render_prompt(bundle, env["systems"][name], env["user"], q["question"])
                         for q in questions]
        answers[name] = fd.generate_shift(bundle, prompts[name], max_new_tokens=48,
                                          batch_size=8, positions="prompt")
        if len(answers[name]) != len(questions):
            raise RuntimeError("Missing teacher generation")
        encoded[name] = [build_or_eot_target(pd, bundle, p, a, eot)
                         for p, a in zip(prompts[name], answers[name])]
    refs = {n: fd.reference_logprobs(bundle, encoded[n], batch_size=8) for n in CONDITIONS}
    h = {n: pd.capture_prompt_end(bundle, [p["prefix_text"] for p in prompts[n]], layer, batch_size=8)
         for n in CONDITIONS}
    specs = [s for s in env["bn"].factorial_row_specs() if s["operator"] == "E"]
    if Counter(s["group"] for s in specs) != {"E_cause": 2, "E_isolate": 4}:
        raise ValueError("Legacy E interchange specifications changed")
    output = []
    for i, question in enumerate(questions):
        rows = []
        for spec in specs:
            base, source, target = (spec[k] for k in ("base", "source", "target"))
            base_encoded = build_or_eot_target(pd, bundle, prompts[base][i], answers[target][i], eot)
            target_ids = encoded[target][i]["answer_ids"]
            if base_encoded["answer_ids"] != target_ids or refs[target][i].shape[0] != len(target_ids):
                raise ValueError("Interchange row target IDs do not match its teacher")
            rows.append(dict(spec, kind=spec["group"].split("_", 1)[1], encoded=base_encoded,
                             difference=(h[source][i] - h[base][i]).float().cpu(),
                             ref_logp=refs[target][i], ref_target_ids=target_ids))
        output.append({"pair_id": question["pair_id"], "rows": rows})
    mean_delta = (h["conf_E2"][:len(fit)] - h["conf"][:len(fit)]).float().cpu().mean(0)
    audit = {
        "teacher_rows": len(questions) * len(CONDITIONS), "n_interchange_rows": len(questions) * len(specs),
        "immediate_stop_teachers": sum(not a["token_ids"] for records in answers.values() for a in records),
        "teacher_truncated_targets": sum(e["truncated"] for records in encoded.values() for e in records),
        "n_targets_checked": len(questions) * len(specs), "fit_then_validation": True,
        "teacher_batch_size": 8, "max_generated_tokens": 48, "max_target_body_tokens": 24,
    }
    return output[:len(fit)], output[len(fit):], mean_delta, audit


def frozen_versions(model):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("W_mix requires a frozen model in eval mode")
    return [(id(p), p.data_ptr(), p._version) for p in model.parameters()]


def fit_direction(a, env, roster, *, smoke):
    torch, fd, bundle = (env[k] for k in ("torch", "fd", "bundle"))
    fit = roster["fit"][:2] if smoke else roster["fit"]
    val = roster["val"][:1] if smoke else roster["val"]
    versions = frozen_versions(bundle.model)
    questions, validation, mean_delta, preparation = prepare(env, a.e_layer, fit, val)
    w, info = fd.train_direction(
        bundle, a.e_layer, questions, epochs=1 if smoke else 10, lr=1e-3,
        clip=1.0, seed=42, init=None, loss="jsd", positions="content",
        val_questions=validation, log=D.log)
    if versions != frozen_versions(bundle.model):
        raise RuntimeError("Frozen model parameter version changed")
    if w.ndim != 1 or w.numel() != bundle.hidden_size or not bool(torch.isfinite(w).all()):
        raise RuntimeError("Expected one finite write vector")
    norm = float(w.double().norm())
    if abs(norm - 1.) > 1e-6:
        raise RuntimeError("The trained write vector is not unit norm")
    projection = float(w.double() @ mean_delta.double())
    if not math.isfinite(projection) or (not smoke and abs(projection) <= 1e-4):
        raise RuntimeError("The oriented write vector does not meet the projection gap")
    direction = -w if projection < 0 else w
    for row in info["history"]:
        if not (math.isfinite(row["grad_norm_mean"]) and math.isfinite(row["grad_norm_max"])):
            raise RuntimeError("Nonfinite legacy training gradient")
    return direction, abs(projection), validation, {
        "preparation": preparation, "training": info, "write_direction_count": 1,
        "parameter_versions_unchanged": True, "norm": norm,
        "base_physical_amount": float(a.sE * env["e"]["gap"]),
        "val_count": len(validation),
    }


def mean_read_axis(a, env):
    torch = env["torch"]
    path = a.r03 / "private/barriers.pt"
    gate0 = D.read(a.r03 / "summaries/gate0.json")
    if gate0["artifact_sha256"] != D.sha(path):
        raise ValueError("Archived read controller changed")
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if artifact["capture_identity"]["runtime_fingerprint"] != env["identity"]["r03_parent"]:
        raise ValueError("Archived read controller belongs to another model runtime")
    folds = artifact["deploy_folds"]
    if len(folds) != 5:
        raise ValueError("Expected five read-controller folds")
    return torch.stack([float(f["B1_cal"]["coef"][0]) * torch.as_tensor(f["u_B1"], dtype=torch.float64)
                        / torch.as_tensor(f["std"], dtype=torch.float64) for f in folds]).mean(0)


def cosine(x, y):
    x, y = x.detach().cpu().double(), y.detach().cpu().double()
    denominator = float(x.norm() * y.norm())
    if denominator == 0 or not math.isfinite(denominator):
        raise ValueError("Cosine needs two finite, nonzero directions")
    return float((x @ y) / denominator)


def smoke_generation(a, env, direction, roster):
    fd, pd, bundle = (env[k] for k in ("fd", "pd", "bundle"))
    prompts = [pd.render_prompt(bundle, env["systems"]["x"], env["user"], q["question"])
               for q in roster["fit"][:2] + roster["val"][:1]]
    answers = fd.generate_shift(bundle, prompts, max_new_tokens=48, batch_size=8, layer=a.e_layer,
                                direction=direction, amount=float(a.sE * env["e"]["gap"]), positions="prompt")
    if len(answers) != 3 or any(not a["text"].strip() for a in answers):
        raise RuntimeError("Mixed-writer three-question smoke needs three nonempty generations")
    return {"n": len(answers), "nonempty_text": len(answers), "finished": sum(a["finished"] for a in answers)}


def train(a, env, roster, *, smoke, runtime):
    output = a.output
    direction, gap, validation, info = fit_direction(a, env, roster, smoke=smoke)
    meta = {
        "name": "W_mix", "runtime_fingerprint": env["identity"]["fingerprint"],
        "r03_parent": env["identity"]["r03_parent"], "gE": gap,
        "fit_roster_sha256": roster["summary"]["fit_ids_sha256"],
        "val_roster_sha256": roster["summary"]["val_ids_sha256"],
        "mix_source_sha256": D.sha(__file__), "answer_column_decoded": False,
        **info,
    }
    if smoke:
        meta["generation"] = smoke_generation(a, env, direction, roster)
        meta["passed"] = True
        D.save(output / "summaries/mix_smoke.json", meta)
        return meta
    torch, fd, bundle = (env[k] for k in ("torch", "fd", "bundle"))
    q = runtime.prepared(a, env)
    tqa_validation = [D.e_rows(x, "E") for x in q["e_val"]]
    w0, c0 = env["e"]["w"], env["c"]["w"]
    read_axis = mean_read_axis(a, env)
    geometry = {
        "cos_W_mix_W0": cosine(direction, w0), "cos_W_mix_C0": cosine(direction, c0),
        "cos_read_W_mix": cosine(read_axis, direction), "cos_read_W0": cosine(read_axis, w0),
        "g_E0": float(env["e"]["gap"]), "g_E_mix": gap, "g_E_mix_over_g_E0": gap / float(env["e"]["gap"]),
    }
    for label, w in (("W0", w0), ("W_mix", direction)):
        wdev = w.to(bundle.device)
        geometry[label] = {
            "mix_val_jsd": fd.mean_losses(bundle, a.e_layer, validation, w=wdev, loss="jsd", positions="content"),
            "tqa_val_jsd": fd.mean_losses(bundle, a.e_layer, tqa_validation, w=wdev, loss="jsd", positions="content"),
        }
    meta.update(geometry)
    dest = output / "private/W_mix.pt"
    D.save_tensor(env, dest, {"name": "W_mix", "E": direction, "gE": gap, "C": c0.detach().cpu().clone(),
                             "gC": float(env["c"]["gap"]), "runtime_fingerprint": env["identity"]["fingerprint"],
                             "info": meta})
    meta["direction_sha256"] = D.sha(dest)
    D.save(output / "summaries/write_r04.json", meta)
    return meta


def main(argv=None):
    import r04_runtime as runtime
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="action", required=True)
    roster = phases.add_parser("roster", help="Create the shared question-only roster on CPU")
    roster.add_argument("--project-root", required=True, type=Path)
    for action in ("smoke", "train"):
        runtime.add_arguments(phases.add_parser(action))
    arguments = parser.parse_args(argv)
    if arguments.action == "roster":
        print(json.dumps(build_roster(arguments.project_root)), flush=True)
        return
    a = runtime.model_args(arguments)
    if arguments.action == "train" and any((a.output / f).exists() for f in ("private/W_mix.pt", "summaries/write_r04.json")):
        raise RuntimeError("Mixed writer result already exists; preserve the completed artifact")
    env = runtime.build(a, question_only=True)
    roster = load_roster(a, env)
    with env["fp32"](env["bundle"]):
        train(a, env, roster, smoke=arguments.action == "smoke", runtime=runtime)
    print(json.dumps({"model": a.model, "action": arguments.action, "complete": True}), flush=True)


if __name__ == "__main__":
    main()
