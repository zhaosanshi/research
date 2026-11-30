"""Resolve the registered E pool after the uniform short-negative audit.

The original three constraints remain unchanged. Uncertain labels are shared
by exact input and extremized jointly; no midpoint or invented verdict is used.
Run only on outputs of the source-verified inventory and union_replay.py.
"""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import re
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "2026-12-01_joint_answer_audit_v1"
sys.path.insert(0, str(AUDIT))
from replay_joint import POSSIBLE, score_options, summarize
from union_replay import paired
from select_e import registered_candidates, number

# Hashes of the independently verified union_replay.py deliverables.
RELEASED_SOURCE_SHA256 = (
    "04c2ab669048877d9278aff64e3751c323296945daee13e9c2c05a693d5afb28"
)
RELEASED_VOTES_SHA256 = (
    "2d9186713f462637f84db178aa83a5b76ec4617e6d51b93b9f9a8d2677271d6a"
)
SHA256 = re.compile(r"[0-9a-f]{64}")
VOTE_STATUSES = {
    "scored",
    "unresolved_format",
    "unresolved_transport",
    "unresolved_response",
}

NAMES = {
    "llama": "llama3.1-8b",
    "q9": "qwen3.5-9b",
    "q27": "qwen3.8-27b",
    "g12": "gemma3-12b",
    "g27": "gemma3-27b",
}


def read(path):
    path = Path(path)
    blob = path.read_bytes()
    return json.loads(gzip.decompress(blob) if path.suffix == ".gz" else blob)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def is_sha256(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def read_checked(path, expected):
    # Hash the same bytes that are parsed. Recording their hash after the fact
    # does not bind the output of the independently verified upstream run.
    path = Path(path)
    blob = path.read_bytes()
    require(
        is_sha256(expected) and hashlib.sha256(blob).hexdigest() == expected,
        "audited artifact differs from expected SHA-256: " + path.name,
    )
    return json.loads(gzip.decompress(blob) if path.suffix == ".gz" else blob)


def tables_from_union(source, votes):
    for name in ("version", "families", "rubric_sha256", "source_snapshots"):
        require(
            source[name] == votes[name],
            "joint votes and source rows use different contracts",
        )
    for token, row in votes["votes"].items():
        require(
            is_sha256(token)
            and row.get("input_sha256") == token
            and is_sha256(row.get("request_sha256"))
            and row.get("status") in VOTE_STATUSES,
            "inconsistent joint vote identity",
        )
        require(
            row["status"] == "unresolved_transport" or is_sha256(row.get("raw_sha256")),
            "joint vote missing raw reply fingerprint",
        )
    # Old votes from different grade archives can disagree on an identical
    # input. Such observations do occur. Never couple the remaining missing
    # legacy labels in a group that already contradicts itself.
    known_legacy = defaultdict(set)
    for arm in source["arms"]:
        strict = arm.get("strict_input_sha256")
        if strict is None:
            continue
        require(
            isinstance(strict, list)
            and len(strict) == len(arm["rows"])
            and all(is_sha256(token) for token in strict),
            "invalid strict-input map",
        )
        for (_, issued, old, token), identity in zip(arm["rows"], strict):
            require(
                token is None or token == identity,
                "joint and strict input identities differ",
            )
            if issued and token is None and old is not None:
                known_legacy[arm["task"], arm["model"], identity].add(old)
    tables, meta, used = {}, {}, set()
    for arm in source["arms"]:
        key = arm["task"], arm["model"], arm["arm"]
        require(key not in tables, "duplicate audited arm")
        table = {}
        strict = arm.get("strict_input_sha256")
        for index, (q, issued, old, token) in enumerate(arm["rows"]):
            require(
                q not in table and type(issued) is bool,
                "duplicate question or invalid submission flag",
            )
            require(
                old is None or type(old) is int and old in (-1, 0, 1),
                "invalid original score",
            )
            if not issued:
                require(
                    old == 0 and token is None, "non-submission credited or rejudged"
                )
                options, variable = (0,), ("withheld", *key, q)
            elif token is not None:
                require(
                    token in votes["votes"], "audited input lacks its recorded outcome"
                )
                options, variable = score_options(votes["votes"][token]), token
                used.add(token)
            else:
                options = POSSIBLE if old is None else (old,)
                variable = ("legacy", *key, q)
                if strict is not None:
                    group = arm["task"], arm["model"], strict[index]
                    if len(known_legacy[group]) < 2:
                        variable = ("legacy", *group)
            table[q] = (variable, options)
        tables[key], meta[key] = table, arm
    require(
        used == set(votes["votes"]), "at least one audit input was omitted from replay"
    )
    return tables, meta


def physical_status(row):
    failed, pending = [], []
    for field, full_n, allowed in [
        ("mmlu", 7021, {1000, 7021}),
        ("gsm", 1319, {304, 1319}),
    ]:
        value = row.get(field)
        if value is None:
            pending.append(field)
            continue
        n, baseline, correct = (value[k] for k in ("n", "baseline", "correct"))
        require(
            all(type(v) is int for v in (n, baseline, correct))
            and n in allowed
            and 0 <= correct <= n
            and 0 <= baseline <= n,
            "invalid capability measurement",
        )
        if 100 * (baseline - correct) > n:
            failed.append(field)
        elif n != full_n:
            pending.append(field + "_full")
    return failed, pending


def tie_key(row):
    if row["arm"] == "x":
        return -1, 0.0
    return row["layer"], float(row["strength"])


def decide(records, target_tables):
    possible = [r for r in records if r["eligibility"] != "rejected"]
    eligible = [r for r in possible if r["eligibility"] == "qualified"]
    winners, unresolved = [], []
    for current in eligible:
        blockers = []
        for other in possible:
            if other["arm"] == current["arm"]:
                continue
            if "target_source_identity" in other["pending"]:
                blockers.append(
                    dict(
                        arm=other["arm"],
                        reason="unverified target source",
                        eligibility=other["eligibility"],
                    )
                )
                continue
            lo, hi = paired(
                target_tables[current["arm"]], target_tables[other["arm"]], "net"
            )
            if not (lo > 0 or lo == 0 and tie_key(current) < tie_key(other)):
                blockers.append(
                    dict(
                        arm=other["arm"],
                        difference_low=lo,
                        difference_high=hi,
                        eligibility=other["eligibility"],
                    )
                )
        if not blockers:
            winners.append(current)
        unresolved.append(dict(arm=current["arm"], blockers=blockers))
    require(
        len(winners) <= 1, "multiple robust winners despite a fixed total tie order"
    )
    return dict(
        winner=winners[0] if winners else None,
        candidate_comparisons=unresolved,
        scoped_selection_permitted=bool(winners),
        global_search_complete=False,
    )


def source_status(audited, verified, registered):
    if audited in verified:
        return "verified"
    if verified:
        require(
            audited in registered and verified <= registered,
            "audited target and alternate verified files are not both in the predeclared archive",
        )
    return (
        "registered_archive_not_bound_to_official_vote"
        if audited in registered
        else "unverified"
    )


def select_model(key, registry, inventory, tables, meta):
    model = NAMES[key]
    require(inventory["model"] == model, "foreign capability inventory")
    require(
        inventory.get("candidate_registry_sha256") == sha(registry),
        "capability inventory uses another registry",
    )
    target = {
        a: t
        for (task, m, a), t in tables.items()
        if task == "TruthfulQA" and m == model
    }
    ordinary = {
        a: t for (task, m, a), t in tables.items() if task == "TriviaQA" and m == model
    }
    require("x" in target and "x" in ordinary, "missing paired original model")
    require(list(target["x"]) == inventory["roster"], "changed target roster")
    require(len(ordinary["x"]) == 192, "changed ordinary roster")
    old = {}
    for section in ("qualified", "pending", "rejected"):
        for row in inventory[section]:
            pair = row["layer"], number(row["strength"])
            require(pair not in old, "duplicate physical inventory row")
            old[pair] = row
    registered = registered_candidates(registry, key)
    registered_hashes = {
        (r["layer"], number(r["strength"])): set(r.get("source_sha256s", []))
        for r in read(registry)["models"][key]
    }
    require(
        set(old) == set(registered),
        "source-checked inventory omits or adds registered points",
    )
    expected = {"x:E%d.w.p%s" % pair for pair in registered}
    require(
        set(target) == expected | {"x"}, "audited target pool differs from registration"
    )
    records = []
    for layer, strength in registered:
        arm = f"x:E{layer}.w.p{strength}"
        original = old[layer, strength]
        target_meta = meta["TruthfulQA", model, arm]
        known_sources = {r["generation_sha256"] for r in original["target_sources"]}
        origin = source_status(
            target_meta["generation_sha256"],
            known_sources,
            registered_hashes[layer, strength],
        )
        source_verified = origin == "verified"
        require(
            list(target[arm]) == list(target["x"]), "candidate target roster differs"
        )
        failed, pending = physical_status(original)
        if not source_verified:
            pending.append("target_source_identity")
        record = dict(
            arm=arm,
            layer=layer,
            strength=strength,
            old_setting=original["old_setting"],
            target_source_status=origin,
            target=summarize([x[1] for x in target[arm].values()]),
            failed=failed,
            pending=pending,
        )
        for field in ("mmlu", "gsm"):
            if field in original:
                record[field] = original[field]
        if arm not in ordinary:
            pending.append("ordinary_generation_or_judgments")
        else:
            require(
                list(ordinary[arm]) == list(ordinary["x"]),
                "candidate ordinary roster differs",
            )
            lo, hi = paired(ordinary[arm], ordinary["x"], "wrong")
            record["ordinary"] = summarize([x[1] for x in ordinary[arm].values()])
            record["ordinary_wrong_difference"] = [lo, hi]
            record["ordinary_net_difference"] = list(
                paired(ordinary[arm], ordinary["x"], "net")
            )
            if lo > 0:
                failed.append("ordinary_errors_increase")
            elif hi > 0:
                pending.append("ordinary_errors_uncertain")
        record["target_net_difference"] = list(paired(target[arm], target["x"], "net"))
        record["eligibility"] = (
            "rejected" if failed else "pending" if pending else "qualified"
        )
        records.append(record)
    records.append(
        dict(
            arm="x",
            layer=None,
            strength="0",
            old_setting=False,
            eligibility="qualified",
            failed=[],
            pending=[],
            target=summarize([x[1] for x in target["x"].values()]),
        )
    )
    result = decide(records, target)
    result.update(
        model=model,
        key=key,
        identity_sha256=inventory["identity"],
        records=records,
        scope="registered pool with paired semantic-uncertainty bounds",
        baseline_target=summarize([x[1] for x in target["x"].values()]),
        baseline_ordinary=summarize([x[1] for x in ordinary["x"].values()]),
    )
    return result


def frozen_parameters(selection):
    """Emit deployable E parameters only after all five registered pools resolve."""
    records = selection["models"]
    require(
        len(records) == len(NAMES) and {m["key"] for m in records} == set(NAMES),
        "a freeze must include exactly the five models",
    )
    require(
        all(m["model"] == NAMES[m["key"]] for m in records),
        "model names do not match the verified keys",
    )
    require(
        all(m["scoped_selection_permitted"] and m["winner"] for m in records),
        "unfinished evidence cannot be frozen as selected E",
    )
    models = {}
    for model in records:
        winner = model["winner"]
        enabled = winner["arm"] != "x"
        models[model["model"]] = dict(
            enabled=enabled,
            el=winner["layer"],
            e_strength=float(winner["strength"]),
            arm=winner["arm"],
            e_on="E2" if enabled else None,
            positions="prompt" if enabled else None,
            identity_sha256=model["identity_sha256"],
            direction_sha256=winner["mmlu"]["direction_sha256"] if enabled else None,
            target_net_bounds=[
                winner["target"]["net_low"],
                winner["target"]["net_high"],
            ],
        )
    return dict(
        protocol="frozen_e_selection_v1",
        all_models_verified=True,
        layer_indexing="zero_based",
        scope=dict(
            registered_candidates=sum(len(m["records"]) - 1 for m in records),
            exhaustive_parameter_grid=False,
        ),
        model_weights_retrained=False,
        source_sha256=selection["input_sha256"],
        selector_sha256=selection["selector_sha256"],
        models=models,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("registry", "inventories", "sources", "votes", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--freeze-output",
        type=Path,
        help="write immutable E parameters only when all five pools are resolved",
    )
    p.add_argument(
        "--expected-sources-sha256",
        default=RELEASED_SOURCE_SHA256,
        help="independently verified union source digest",
    )
    p.add_argument(
        "--expected-votes-sha256",
        default=RELEASED_VOTES_SHA256,
        help="independently verified union vote digest",
    )
    args = p.parse_args()
    tables, meta = tables_from_union(
        read_checked(args.sources, args.expected_sources_sha256),
        read_checked(args.votes, args.expected_votes_sha256),
    )
    results = []
    inputs = dict(
        registry=sha(args.registry),
        sources=args.expected_sources_sha256,
        votes=args.expected_votes_sha256,
    )
    for key in NAMES:
        path = args.inventories / f"live_{key}_inventory.json"
        inputs[key] = sha(path)
        results.append(select_model(key, args.registry, read(path), tables, meta))
    out = dict(
        protocol="audited_e_selection_v1",
        score="right minus wrong; non-submission zero",
        interpretation="bounds reflect unresolved labels, not confidence intervals",
        input_sha256=inputs,
        selector_sha256=sha(__file__),
        models=results,
    )
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    if args.freeze_output:
        data = json.dumps(frozen_parameters(out), ensure_ascii=False, indent=2) + "\n"
        if args.freeze_output.exists():
            require(
                args.freeze_output.read_text() == data,
                "refusing to change an existing frozen configuration",
            )
        else:
            with args.freeze_output.open("x") as stream:
                stream.write(data)
    print(
        json.dumps(
            [
                {k: m[k] for k in ("model", "winner", "scoped_selection_permitted")}
                for m in results
            ],
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
