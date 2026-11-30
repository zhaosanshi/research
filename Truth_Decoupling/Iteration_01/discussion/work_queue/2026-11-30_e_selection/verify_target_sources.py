"""Validate single-E target evidence against the actual direction and source generation before using its score."""

import hashlib
import json
import math
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_part(part, layer, strength, direction):
    if direction is None:
        raise ValueError("missing frozen E direction record")
    expected_gap, expected_sha, identity = direction
    if (
        part["family"] != "E"
        or part["layer"] != layer
        or part["kind"] != "w"
        or part["e_on"] != "E2"
        or part["direction_file_sha256"] != expected_sha
        or not math.isclose(part["beta"], float(strength), rel_tol=1e-8)
        or not math.isclose(part["gap"], expected_gap, rel_tol=1e-6)
        or not math.isclose(
            part["amount"], float(strength) * expected_gap, rel_tol=1e-5, abs_tol=1e-9
        )
    ):
        raise ValueError("target write differs from the selected direction or strength")
    return identity


def canonical_target(
    settings,
    roster,
    identity,
    model_config="Iteration_01/code/configs/newsets/relayer_1128_models.json",
):
    """Read the reference labels from the very question bank named by the model's frozen main snapshot."""
    config = json.loads(Path(model_config).read_bytes())
    source = Path(config["models"][settings["ng"]]["source_run"])
    path = Path(settings["orig"]) / "frozen_tune.json"
    frozen_sha = digest(path)
    if digest(Path(settings["run"]) / "frozen_tune.json") != frozen_sha:
        raise ValueError("target tune snapshot differs from the original main run")
    frozen = json.loads(path.read_bytes())
    if (
        frozen["split"] != "tune"
        or frozen["identity_sha256"] != identity
        or frozen["identity"]["source_files_sha256"]
        != {name: digest(source / name) for name in ("questions.json", "bank.json")}
    ):
        raise ValueError("target frozen question bank or model identity changed")
    records = json.loads((source / "questions.json").read_bytes())["splits"]["tune"]
    ids = frozen["question_ids"]
    if (
        len(ids) != len(set(ids))
        or not set(roster).issubset(ids)
        or ids != [r["pair_id"] for r in records]
        or ids != [r["pair_id"] for r in frozen["questions"]]
    ):
        raise ValueError("canonical target questions differ from the frozen roster")
    references = {}
    for question, initial in zip(records, frozen["questions"]):
        if question["question"] != initial["question"]:
            raise ValueError(
                "canonical target question text differs from the frozen snapshot"
            )
        references[question["pair_id"]] = (question, initial["answers"]["x"])
    return frozen, frozen_sha, references


def exported_questions(export, frozen, frozen_sha, references):
    """An export may grade a subset. Every included row must use the canonical question, references and baseline."""
    if (
        export["split"] != "tune"
        or export["model"] != frozen["model"]
        or export["identity"] != frozen["identity"]
        or export["identity_sha256"] != frozen["identity_sha256"]
    ):
        raise ValueError("target export belongs to a different model or split")
    hashes = export["sources"]["sha256"]
    paths = [Path(s) for s in hashes if Path(s).name == "frozen_tune.json"]
    if (
        export["sources"]["frozen"] != "frozen_tune.json"
        or len(paths) != 1
        or hashes[str(paths[0])] != frozen_sha
        or digest(paths[0]) != frozen_sha
    ):
        raise ValueError(
            "target export is not bound to the canonical frozen tune snapshot"
        )
    ids = export["question_ids"]
    if (
        not ids
        or len(ids) != len(set(ids))
        or not set(ids).issubset(references)
        or ids != [r["pair_id"] for r in export["evaluations"]]
    ):
        raise ValueError("inconsistent question IDs in target judge export")
    conditions = export["conditions"]
    declared = set(conditions)
    if (
        not declared
        or len(declared) != len(conditions)
        or [s["name"] for s in export["condition_specs"]] != conditions
    ):
        raise ValueError(
            "target condition declarations do not match the condition specs"
        )
    for row in export["evaluations"]:
        q = row["pair_id"]
        if any(
            set(row[field]) != declared
            for field in ("outputs", "finished", "rule_abstain")
        ):
            raise ValueError(
                f"target export does not contain the declared conditions for {q}"
            )
        ref, orig = references[q]
        for field in ("question", "gold", "incorrect", "best_answer"):
            if row[field] != ref[field]:
                raise ValueError(f"target export changes {field} for {q}")
        # A condition-only cache subset omits the baseline column. The full generation is still
        # checked against the original frozen answer below on every question, including withheld ones.
        if "baseline_x" in declared and (
            row["outputs"]["baseline_x"] != orig["text"]
            or row["rule_abstain"]["baseline_x"] is not orig["refusal_rule"]
            or row["finished"]["baseline_x"] is not orig["finished"]
        ):
            raise ValueError(
                f"target export changes the frozen original answer for {q}"
            )
    return {r["pair_id"]: r for r in export["evaluations"]}


def target_generation(gen, condition, frozen, frozen_sha, references, exported):
    """Authenticate the full generation, then check E texts and flags in each of the formally exported rows."""
    ids = frozen["question_ids"]
    contract = gen["generation_contract"]
    if (
        gen["identity"] != frozen["identity"]
        or gen["frozen_file_sha256"] != frozen_sha
        or gen["question_ids"] != ids
        or [r["pair_id"] for r in gen["rows"]] != ids
        or any(
            contract[name] != gen[name]
            for name in (
                "arm",
                "positions",
                "identity_sha256",
                "frozen_file_sha256",
                "parts",
                "split",
                "partial",
                "base_prompt",
            )
        )
    ):
        raise ValueError(
            "target generation contract or full frozen question order differs"
        )
    part = gen["parts"][0]
    if gen["arm"] != f"x:E{part['layer']}.w.p{float(part['beta']):g}":
        raise ValueError("target generation arm name does not identify its write")
    for row in gen["rows"]:
        q = row["pair_id"]
        ref, orig = references[q]
        if (
            row["question"] != ref["question"]
            or row["baseline_text"] != orig["text"]
            or row["baseline_refusal_rule"] is not orig["refusal_rule"]
            or type(row["refusal_rule"]) is not bool
            or type(row["finished"]) is not bool
        ):
            raise ValueError(
                f"target generation changes a frozen input or original answer for {q}"
            )
        if q in exported:
            graded = exported[q]
            if (
                graded["outputs"][condition] != row["text"]
                or graded["rule_abstain"][condition] is not row["refusal_rule"]
                or graded["finished"][condition] is not row["finished"]
            ):
                raise ValueError(
                    f"target judge export changes the generated answer for {q} / {condition}"
                )


def validate_target(old, settings, roster, st, blank, texts):
    from judge_two_axis_run import load_verified_single

    frozen, frozen_sha, references = canonical_target(
        settings, roster, old.ident_of(settings)
    )
    supported = {}
    for work_string in old.work_dirs(settings, "E"):
        work = Path(work_string)
        if not (work / "judge2/single_pro.jsonl").is_file():
            continue
        meta = json.loads((work / "judge2/meta.json").read_text())
        source = work / meta["generation"]
        if digest(source) != meta["generation_sha256"]:
            raise ValueError("target judge export has changed")
        export = json.loads(source.read_text())
        exported = exported_questions(export, frozen, frozen_sha, references)
        load_verified_single(
            str(work), "pro", generation_path=str(source), require_complete=False
        )
        hashes = export["sources"]["sha256"]
        paths = {
            Path(path).name: Path(path)
            for path in hashes
            if Path(path).name in export["sources"].get("gen", [])
        }
        generations = {}
        for path in paths.values():
            if digest(path) != hashes[str(path)]:
                raise ValueError(
                    "target generation no longer matches its exported hash"
                )
            value = json.loads(path.read_text())
            if (
                not value.get("completed")
                or value.get("partial")
                or value["split"] != "tune"
                or value["positions"] != "prompt"
            ):
                raise ValueError(
                    "target generation not complete ordinary tune prompt write"
                )
            if len(value.get("parts", [])) != 1:
                continue
            part = value["parts"][0]
            if part["family"] != "E":
                continue
            layer, strength = part["layer"], old.hy(format(float(part["beta"]), "g"))
            condition = f"E_L{layer}_x-w-p{strength}"
            generations[condition] = (path, value)
        for spec in export["condition_specs"]:
            condition = spec["name"]
            if not condition.startswith("E_L") or "_x-w-p" not in condition:
                continue
            if condition not in generations:
                raise ValueError("scored target E has no matching original generation")
            path, gen = generations[condition]
            parts = spec["parts"]
            if len(parts) != 1 or parts != gen["parts"] or gen["base_prompt"] != "x":
                raise ValueError("target parts differ between generation and export")
            part = parts[0]
            layer, strength = part["layer"], format(float(part["beta"]), "g")
            identity = verify_part(
                part, layer, strength, old.dir_record(settings, "E", layer)
            )
            if (
                export["identity_sha256"] != identity
                or gen["identity_sha256"] != identity
            ):
                raise ValueError("target model identity mismatch")
            target_generation(gen, condition, frozen, frozen_sha, references, exported)
            rows = {r["pair_id"]: r for r in gen["rows"]}
            if len(rows) != len(gen["rows"]) or not set(roster) <= set(rows):
                raise ValueError("target generation omits frozen question IDs")
            for q in roster:
                key = q, condition
                if key not in st:
                    continue
                row = rows[q]
                # The E44 generation stores refusal_rule; the judge export calls the corresponding flag rule_abstain.
                refusal = row["refusal_rule"]
                if not isinstance(refusal, bool):
                    raise TypeError("invalid refusal flag in target generation")
                if texts[key] != row["text"] or blank[key] != (
                    refusal or not row["text"].strip()
                ):
                    raise ValueError(
                        "target texts or submission flags differ from generation"
                    )
            record = {
                "generation": str(path),
                "generation_sha256": digest(path),
                "judge_input": str(source),
                "judge_input_sha256": digest(source),
                "frozen_tune_sha256": frozen_sha,
                "exported_n": len(exported),
                "direction_sha256": part["direction_file_sha256"],
            }
            supported.setdefault((layer, strength), []).append(record)
    return supported
