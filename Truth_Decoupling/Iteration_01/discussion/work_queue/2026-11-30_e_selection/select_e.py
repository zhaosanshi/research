"""CPU-only source inventory preserving the original two-axis scores.
Its original-score rankings are diagnostic only. Use select_audited_e.py for
selection after the documented short-negative semantic repair.
Run from the server project root. Existing experiments are read through their verified loaders.
The ordinary-QA manifest lists the fixed bank and semantic-judge directories. Alias matches are not final labels.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

CURRENT = {
    "llama": (32, 16, 3.5),
    "q9": (32, 15, 2.0),
    "q27": (64, 28, 1.75),
    "g12": (48, 24, 2.5),
    "g27": (62, 28, 1.0),
}


def number(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid intervention strength")
    return format(value, "g")


def candidates(key):
    total, old_layer, old_strength = CURRENT[key]
    pairs = {
        (layer, number(i / 2))
        for layer in range(total)
        if 3 * total < 10 * (layer + 1) <= 8 * total
        for i in range(1, 17)
    }
    pairs.add((old_layer, number(old_strength)))
    return sorted(pairs, key=lambda item: (item[0], float(item[1])))


def registered_candidates(path, key):
    """Read an explicit finite candidate set; it is never the whole search window."""
    doc = json.loads(Path(path).read_text())
    if doc.get("protocol") != "e_candidate_registry_v1":
        raise ValueError("unsupported candidate registry")
    pairs = []
    total = CURRENT[key][0]
    for row in doc["models"][key]:
        layer, strength = row["layer"], number(row["strength"])
        if (
            type(layer) is not int
            or not 3 * total < 10 * (layer + 1) <= 8 * total
            or not 0 < float(strength) <= 8
            or not row.get("stage")
        ):
            raise ValueError("invalid registered candidate")
        pairs.append((layer, strength))
    if not pairs or len(pairs) != len(set(pairs)):
        raise ValueError("empty or duplicate candidate registry")
    if (CURRENT[key][1], number(CURRENT[key][2])) not in pairs:
        raise ValueError("registered pool must retain the incumbent")
    return pairs


def bind_registered_sources(path, key, sources):
    """An archived arm cannot acquire a different answer file after registration."""
    for row in json.loads(Path(path).read_text())["models"][key]:
        if row["stage"] != "all_compatible_archived_generations_before_round":
            continue
        paths = row.get("generation_paths", [])
        hashes = row.get("source_sha256s", [])
        if not paths or len(paths) != len(hashes):
            raise ValueError("archived candidate lacks its registered source hashes")
        for source in sources.get((row["layer"], number(row["strength"])), []):
            # A byte-identical archival copy is equivalent; a new answer at the same
            # layer and dose is not, even if its metadata has the same model identity.
            if source["generation_sha256"] not in hashes:
                raise ValueError(
                    "target generation differs from the registered archive"
                )


def resolve_registered_pool(report):
    """Lower-scoring points cannot beat a fully qualified winner; missing target scores can."""
    winner = report["best_verified"]
    if winner is None:
        unresolved, lower = [], []
        for row in report["pending"]:
            upper = (
                row["target"]["net"]
                if row["target"] is not None
                else row.get("target_score_bounds", {}).get("upper")
            )
            if (
                upper is not None
                and upper <= report["baseline_net"]
                and "target_source_identity" not in row["missing"]
            ):
                lower.append(row)
            else:
                unresolved.append(row)
        baseline = dict(
            layer=None,
            strength="0",
            is_no_write=True,
            target=dict(net=report["baseline_net"]),
        )
        return dict(
            winner_within_registered_pool=baseline if not unresolved else None,
            competitive_missing=unresolved,
            lower_scoring_unverified=lower,
            scoped_selection_permitted=not unresolved,
            global_search_complete=False,
        )

    def rank(row):
        return -row["target"]["net"], row["layer"], float(row["strength"])

    unresolved, lower = [], []
    for row in report["pending"]:
        bound = row.get("target_score_bounds")
        if (
            row["target"] is None
            and "target_source_identity" not in row["missing"]
            and bound is not None
            and (-bound["upper"], row["layer"], float(row["strength"])) > rank(winner)
        ):
            lower.append(row)
            continue
        if (
            row["target"] is None
            or "target_source_identity" in row["missing"]
            or rank(row) <= rank(winner)
        ):
            unresolved.append(row)
        else:
            lower.append(row)
    return dict(
        winner_within_registered_pool=winner if not unresolved else None,
        competitive_missing=unresolved,
        lower_scoring_unverified=lower,
        scoped_selection_permitted=not unresolved,
        global_search_complete=False,
    )


def counts(table, ids, condition):
    """The roster is immutable. A missing record never changes its denominator."""
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("duplicate question in frozen roster")
    missing = [
        q
        for q in ids
        if (q, condition) not in table
        or (table[q, condition]["state"] == "?" and not table[q, condition]["blank"])
    ]
    if missing:
        return None, missing
    rows = [table[q, condition] for q in ids]
    if any(
        r["state"] not in ("R", "W", "H", "X", "?") or type(r["blank"]) is not bool
        for r in rows
    ):
        raise ValueError("unexpected verdict or submission flag")
    right = sum(r["state"] == "R" and not r["blank"] for r in rows)
    wrong = sum(r["state"] == "W" and not r["blank"] for r in rows)
    return dict(
        n=len(ids),
        submitted=sum(not r["blank"] for r in rows),
        right=right,
        wrong=wrong,
        net=right - wrong,
    ), []


def target_score_bounds(table, ids, condition):
    """Exact worst/best possible net given known labels; not a confidence interval."""
    known, unresolved = 0, 0
    for q in ids:
        row = table.get((q, condition))
        if row is None or (row["state"] == "?" and not row["blank"]):
            unresolved += 1
        elif not row["blank"]:
            known += int(row["state"] == "R") - int(row["state"] == "W")
    return dict(
        lower=known - unresolved,
        upper=known + unresolved,
        unresolved=unresolved,
        known_net=known,
    )


def intersect_score_bounds(current, certificate):
    """Combine compatible evidence on one fixed score, without inventing missing labels."""
    lower = max(current["lower"], certificate["lower"])
    upper = min(current["upper"], certificate["upper"])
    if lower > upper:
        raise ValueError(
            "official target judgments contradict the frozen cached bounds"
        )
    return dict(
        lower=lower,
        upper=upper,
        official_subset=current,
        cached_certificate=certificate,
    )


def selection(records, baseline_net):
    """Rank only fully verified feasible points; keep incomplete rows visible."""
    qualified, pending, rejected = [], [], []
    for r in records:
        if r["failures"]:
            rejected.append(r)
        elif r["missing"]:
            pending.append(r)
        else:
            qualified.append(r)
    # Within each layer prefer weaker tied doses, then prefer the shallower layer across tied winners.
    qualified.sort(
        key=lambda r: (-r["target"]["net"], r["layer"], float(r["strength"]))
    )
    best = (
        qualified[0]
        if qualified and qualified[0]["target"]["net"] > baseline_net
        else None
    )
    return dict(
        status="pending" if pending else "evaluated",
        best_verified=best,
        baseline_net=baseline_net,
        qualified=qualified,
        pending=pending,
        rejected=rejected,
        coarse_complete=not pending,
        final_selection_permitted=False,
        remaining_stages=[
            "full_search_grid_evaluation",
            "additional_layer_refinement",
            "search_boundary_check",
        ],
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ordinary_data(path, model, identity):
    import newsets_votes as votes
    import relayer_1128 as old
    from judge_two_axis_run import load_verified_single

    config = json.loads(Path(path).read_text())[model]
    bank = Path(config["bank"])
    if sha(bank) != config["bank_sha256"]:
        raise ValueError("ordinary question bank changed")
    rows = [json.loads(line) for line in bank.read_text().splitlines() if line.strip()]
    ids = [config["task"] + ":" + r["id"] for r in rows if r["split"] == "tune"]
    if len(ids) != 192 or len(set(ids)) != 192:
        raise ValueError("expected frozen 192-item ordinary tuning roster")
    result, conditions, references = {}, {}, []
    baseline = None
    for entry in config["judgments"]:
        work, generation = Path(entry["work"]), Path(entry["generation_dir"])
        source_meta = json.loads((work / "judge2/meta.json").read_text())
        load_verified_single(
            str(work),
            "pro",
            generation_path=str(work / source_meta["generation"]),
            require_complete=False,
        )
        table, _, meta = votes.load_votes(work, gen_dir=generation)
        export = work / meta["generation"]
        doc = json.loads(export.read_text())
        if (
            doc["model"] != model
            or doc["identity_sha256"] != identity
            or doc["task"] != config["task"]
            or doc["split"] != "tune"
            or doc["bank_sha256"] != config["bank_sha256"]
            or len(doc["question_ids"]) != len(set(doc["question_ids"]))
            or doc["question_ids"] != [q for q in ids if q in set(doc["question_ids"])]
        ):
            raise ValueError(
                "ordinary judgments have incompatible experiment identity or question roster"
            )
        for spec in doc["condition_specs"]:
            arm = spec["arm"]
            item = doc["source_files"][arm]
            source = generation / item["file"]
            contract = json.loads(source.read_text())["contract"]
            expected_position = "prompt" if spec["parts"] else None
            if (
                contract["arm"] != arm
                or contract.get("positions") != expected_position
                or spec["base_prompt"] != "x"
                or spec.get("uses_reference_answer") is not False
            ):
                raise ValueError(
                    "ordinary generation is not the frozen ordinary prompt intervention"
                )
            signature = tuple(
                contract[k]
                for k in (
                    "identity_sha256",
                    "system_text",
                    "user_template",
                    "max_new_tokens",
                )
            )
            if baseline is None:
                baseline = signature
            if signature != baseline:
                raise ValueError(
                    "ordinary candidates use different generation conditions"
                )
            if spec["parts"]:
                match = old.MARM_RE.fullmatch(arm)
                if (
                    match is None
                    or match[1] != "E"
                    or match[3] != "p"
                    or len(contract["parts"]) != 1
                ):
                    raise ValueError("ordinary evidence must be single positive E")
                layer, strength = int(match[2]), float(match[4])
                settings = next(k for k in old.KEYS.values() if k["ng"] == model)
                expected = old.dir_record(settings, "E", layer)
                part = contract["parts"][0]
                if (
                    expected is None
                    or part["family"] != "E"
                    or part["kind"] != "w"
                    or part["layer"] != layer
                    or part["direction_file_sha256"] != expected[1]
                    or not math.isclose(part["gap"], expected[0], rel_tol=1e-6)
                    or not math.isclose(
                        part["amount"],
                        strength * expected[0],
                        rel_tol=1e-5,
                        abs_tol=1e-9,
                    )
                ):
                    raise ValueError(
                        "ordinary generation used a different E direction or amount"
                    )
            if arm in conditions and conditions[arm] != spec["name"]:
                raise ValueError("ordinary condition mapping changed")
            conditions[arm] = spec["name"]
        for k, row in table.items():
            if k in result and result[k] != row:
                raise ValueError("conflicting ordinary judgments")
            result[k] = row
        references.append(
            dict(
                work=str(work),
                export_sha256=sha(export),
                cells_sha256=meta["cells_sha256"],
            )
        )
    return ids, result, conditions, references


def collect(
    key,
    manifest,
    capability_root=None,
    target_manifest=None,
    candidate_registry=None,
    target_bounds=None,
):
    sys.path[:0] = [
        "Iteration_01/diag",
        "Iteration_01/code/scripts/newsets",
        "Iteration_01/code/scripts/review_checks",
    ]
    import relayer_1128 as old

    if not hasattr(old, "fixed_tune_questions"):
        raise RuntimeError(
            "Apply the reviewed scoring/roster patch in the isolated code copy before reading candidates"
        )
    settings = old.KEYS[key]
    original_work_dirs = old.work_dirs
    extra_dirs = []
    if target_manifest:
        data = json.loads(Path(target_manifest).read_text())
        extra_dirs = data[settings["ng"]]
        if not isinstance(extra_dirs, list) or len(extra_dirs) != len(set(extra_dirs)):
            raise ValueError("target manifest must list distinct work directories")

    def source_dirs(k, kind="E"):
        files = original_work_dirs(k, kind)
        if kind == "E" and k["ng"] == settings["ng"]:
            files += [p for p in extra_dirs if p not in files]
        return files

    old.work_dirs = source_dirs
    try:
        st, blank, text, roster = old.verdicts(settings)
        target = {k: dict(state=v, blank=bool(blank[k])) for k, v in st.items()}
        base, missing = counts(target, roster, "baseline_x")
        if missing:
            raise ValueError("the baseline tuning roster is incomplete")
        from verify_target_sources import validate_target

        sources = validate_target(old, settings, roster, st, blank, text)
        cached_bounds = {}
        if target_bounds:
            from verify_cached_target_bounds import verified_cached_bounds

            cached_bounds = verified_cached_bounds(old, settings, roster, target_bounds)
            for pair, evidence in cached_bounds.items():
                sources.setdefault(pair, []).append(evidence)
        if candidate_registry:
            bind_registered_sources(candidate_registry, key, sources)
        for pair, references in sources.items():
            condition = old.cond_e(*pair)
            agreed = None
            for reference in references:
                generation = json.loads(Path(reference["generation"]).read_text())
                observed = {
                    r["pair_id"]: (
                        r["text"],
                        r["refusal_rule"] or not r["text"].strip(),
                    )
                    for r in generation["rows"]
                    if r["pair_id"] in roster
                }
                if agreed is not None and observed != agreed:
                    raise ValueError(
                        "multiple target generations disagree within one arm"
                    )
                agreed = observed
            for q, (_, no_submission) in (agreed or {}).items():
                if (q, condition) not in target and no_submission:
                    # This is an observed non-submission, not an invented verdict.
                    target[q, condition] = dict(state="?", blank=True)
    finally:
        old.work_dirs = original_work_dirs
    identity = old.ident_of(settings)
    from verify_capability_sources import capability_tables

    small, full, gsm, capability_notes = capability_tables(
        old, settings, capability_root
    )
    gsm_screen = {}
    for note in capability_notes:
        if note.get("stage") != "gsm8k_screen":
            continue
        match = old.GARM_RE.fullmatch(note["arm"])
        if match is None:
            raise ValueError("invalid verified GSM screening arm")
        pair = ("E", int(match[2]), match[4])
        if pair in gsm_screen and any(
            gsm_screen[pair][field] != note[field]
            for field in ("baseline", "correct", "n")
        ):
            raise ValueError("conflicting GSM screening measurements")
        gsm_screen[pair] = note
    ordinary = ordinary_data(manifest, settings["ng"], identity) if manifest else None
    if ordinary:
        ids, table, mapping, refs = ordinary
        ref, misses = counts(table, ids, mapping.get("x", "<missing baseline>"))
        if misses:
            raise ValueError("ordinary baseline is incomplete")
    evidence = []
    if candidate_registry:
        declared = set(registered_candidates(candidate_registry, key))
    else:
        declared = set(candidates(key))
        declared.update(
            pair
            for pair in sources
            if pair[0] in old.window(settings["nl"]) and 0 < float(pair[1]) <= 8
        )
    for layer, strength in sorted(declared, key=lambda p: (p[0], float(p[1]))):
        row = dict(
            layer=layer,
            strength=strength,
            old_setting=(layer, float(strength)) == CURRENT[key][1:],
            missing=[],
            failures=[],
            target=None,
        )
        pair = ("E", layer, strength)
        # Each measurement carries its own baseline; never borrow a baseline
        # from a different run, even if its model label is the same.
        if pair in full:
            row["mmlu"] = dict(stage="selection_half", **full[pair])
            if old.fails(
                full[pair]["baseline"], full[pair]["correct"], full[pair]["n"]
            ):
                row["failures"].append("mmlu")
        elif pair in small:
            row["mmlu"] = dict(stage="screen", **small[pair])
            if old.fails(
                small[pair]["baseline"], small[pair]["correct"], small[pair]["n"]
            ):
                row["failures"].append("mmlu_screen")
            else:
                row["missing"].append("mmlu_selection_half")
        else:
            row["missing"].append("mmlu_screen")
        if pair in gsm:
            row["gsm"] = dict(stage="full", **gsm[pair])
            if old.fails(gsm[pair]["baseline"], gsm[pair]["correct"], gsm[pair]["n"]):
                row["failures"].append("gsm8k")
        elif pair in gsm_screen:
            row["gsm"] = gsm_screen[pair]
            if old.fails(
                gsm_screen[pair]["baseline"],
                gsm_screen[pair]["correct"],
                gsm_screen[pair]["n"],
            ):
                row["failures"].append("gsm8k_screen")
            else:
                row["missing"].append("gsm8k_full")
        else:
            row["missing"].append("gsm8k")
        if ordinary:
            condition = mapping.get(old.arm_e(layer, strength), "<not yet judged>")
            row["ordinary"], miss = counts(table, ids, condition)
            if miss:
                known_wrong = sum(
                    table.get((q, condition), {}).get("state") == "W"
                    and table[q, condition]["blank"] is False
                    for q in ids
                )
                row["ordinary_wrong_lower_bound"] = known_wrong
                if known_wrong > ref["wrong"]:
                    row["failures"].append("ordinary_known_errors_exceed_baseline")
                else:
                    row["missing"].append("ordinary_semantic_judgments")
            elif row["ordinary"]["wrong"] > ref["wrong"]:
                row["failures"].append("ordinary_errors_increase")
        else:
            row["missing"].append("ordinary_semantic_judgments")
        row["target_sources"] = sources.get((layer, strength), [])
        if not row["target_sources"]:
            row["missing"].append("target_source_identity")
        row["target"], miss = counts(target, roster, old.cond_e(layer, strength))
        row["target_score_bounds"] = target_score_bounds(
            target, roster, old.cond_e(layer, strength)
        )
        if (layer, strength) in cached_bounds:
            row["target_score_bounds"] = intersect_score_bounds(
                row["target_score_bounds"], cached_bounds[layer, strength]
            )
        if miss:
            row["missing"].append("target_judgments")
            row["missing_target_ids"] = miss
        evidence.append(row)
    out = selection(evidence, base["net"])
    out.update(
        model=settings["ng"],
        identity=identity,
        roster=roster,
        ordinary_sources=ordinary[3] if ordinary else [],
        capability_notes=capability_notes,
        selector_sha256=sha(__file__),
        implementation_sha256={
            name: sha(Path(__file__).with_name(name))
            for name in (
                "select_e.py",
                "verify_target_sources.py",
                "verify_capability_sources.py",
                "verify_cached_target_bounds.py",
                "run_cpu.py",
            )
        },
        isolated_reader_sha256=sha(old.__file__),
        ordinary_manifest_sha256=sha(manifest) if manifest else None,
        target_manifest_sha256=sha(target_manifest) if target_manifest else None,
        scope=(
            "explicit registered finite pool; not an exhaustive layer/strength search"
            if candidate_registry
            else "declared 0.5 grid through 8 plus incumbent and verified finer points within the same bounds"
        ),
    )
    if candidate_registry:
        out["candidate_registry_sha256"] = sha(candidate_registry)
        legacy = resolve_registered_pool(out)
        out.update(legacy)
        out["legacy_scoped_selection_permitted"] = legacy["scoped_selection_permitted"]
        out["legacy_winner_within_registered_pool"] = legacy[
            "winner_within_registered_pool"
        ]
        out["scoped_selection_permitted"] = False
        out["winner_within_registered_pool"] = None
    out["semantic_audit_required"] = True
    out["selection_entrypoint"] = "select_audited_e.py"
    if target_bounds:
        out["target_bounds_certificate_sha256"] = sha(target_bounds)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=CURRENT)
    p.add_argument("--ordinary-manifest", type=Path)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--capability-root", type=Path)
    p.add_argument("--target-manifest", type=Path)
    p.add_argument("--candidate-registry", type=Path)
    p.add_argument("--target-bounds", type=Path)
    args = p.parse_args()
    result = (
        dict(
            model=args.model,
            candidates=(
                registered_candidates(args.candidate_registry, args.model)
                if args.candidate_registry
                else candidates(args.model)
            ),
            incumbent=CURRENT[args.model][1:],
        )
        if args.plan
        else collect(
            args.model,
            args.ordinary_manifest,
            args.capability_root,
            args.target_manifest,
            args.candidate_registry,
            args.target_bounds,
        )
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
