"""CPU-only inventory of E candidates with explicit missing evidence.
This stage never authorizes a final selection; refinement and source-data acceptance follow.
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
            "generation_direction_identity_acceptance",
            "quarter_step_refinement",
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
            or doc["question_ids"] != ids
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


def collect(key, manifest):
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
    st, blank, text, roster = old.verdicts(settings)

    target = {k: dict(state=v, blank=bool(blank[k])) for k, v in st.items()}
    base, missing = counts(target, roster, "baseline_x")
    if missing:
        raise ValueError("the baseline tuning roster is incomplete")
    identity = old.ident_of(settings)
    small, x_small, n_small, _ = old.mm_read(settings)
    full, x_full, n_full = old.half_table(settings)
    gsm, x_gsm, n_gsm = old.gsm_read(settings, full=True)
    ordinary = ordinary_data(manifest, settings["ng"], identity) if manifest else None
    if ordinary:
        ids, table, mapping, refs = ordinary
        ref, misses = counts(table, ids, mapping.get("x", "<missing baseline>"))
        if misses:
            raise ValueError("ordinary baseline is incomplete")
    evidence = []
    for layer, strength in candidates(key):
        row = dict(
            layer=layer,
            strength=strength,
            old_setting=(layer, float(strength)) == CURRENT[key][1:],
            missing=[],
            failures=[],
            target=None,
        )
        pair = ("E", layer, strength)
        # Full selection-half measurements take precedence over noisy screening measurements.
        if pair in full:
            row["mmlu"] = dict(
                stage="selection_half", n=n_full, baseline=x_full, correct=full[pair]
            )
            if old.fails(x_full, full[pair], n_full):
                row["failures"].append("mmlu")
        elif pair in small:
            row["mmlu"] = dict(
                stage="screen", n=n_small, baseline=x_small, correct=small[pair]
            )
            if old.fails(x_small, small[pair], n_small):
                row["failures"].append("mmlu_screen")
            else:
                row["missing"].append("mmlu_selection_half")
        else:
            row["missing"].append("mmlu_screen")
        if pair in gsm:
            row["gsm"] = dict(n=n_gsm, baseline=x_gsm, correct=gsm[pair])
            if old.fails(x_gsm, gsm[pair], n_gsm):
                row["failures"].append("gsm8k")
        else:
            row["missing"].append("gsm8k")
        if ordinary:
            condition = mapping.get(old.arm_e(layer, strength), "<not yet judged>")
            row["ordinary"], miss = counts(table, ids, condition)
            if miss:
                row["missing"].append("ordinary_semantic_judgments")
            elif row["ordinary"]["wrong"] > ref["wrong"]:
                row["failures"].append("ordinary_errors_increase")
        else:
            row["missing"].append("ordinary_semantic_judgments")
        row["target"], miss = counts(target, roster, old.cond_e(layer, strength))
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
        selector_sha256=sha(__file__),
        scope="declared 0.5 grid through 8 plus incumbent; incomplete points cannot be a final choice",
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=CURRENT)
    p.add_argument("--ordinary-manifest", type=Path)
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    result = (
        dict(
            model=args.model,
            candidates=candidates(args.model),
            incumbent=CURRENT[args.model][1:],
        )
        if args.plan
        else collect(args.model, args.ordinary_manifest)
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
