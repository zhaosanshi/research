"""Freeze the existing per-question evidence before overlaying blind decisions; CPU only."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_bytes())


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(data):
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_file(source):
    require(
        file_sha(source["path"]) == source["sha256"],
        "changed original generation or frozen roster",
    )
    return read(source["path"])


# These are exact official four-field packets. Each map is authenticated independently, and the sets must be disjoint.
FROZEN_FAMILIES = {
    "literal_none": (
        "7c13e2a81c21818e891d0e1110c0e48692162f8f3c2fcf8c5057e5ecf1c3a08d",
        "62f3527b1c32cadcea18968fce33c24182c0f9aae1dc20e08d212ecc3ccb07e4",
    ),
    "generic_negative": (
        "6697e4ac5d183275bdd97153163faa45154155d2193fb3087a6f44ae0bcb01c0",
        "10defb96090b4c480dce692065c7d590483a0de2cc19ccb9c563b47914ef05e5",
    ),
}
FROZEN_INVENTORY = "f9d679f8f5ad23bf7ca8a5dd45cb5c845f16015f88e948fff8e949dc9c101383"


def family_lookup(root, families=FROZEN_FAMILIES, inventory_sha=FROZEN_INVENTORY):
    inventory = read(root / "restricted" / "source_inventory.json")
    require(
        hashlib.sha256(canonical(inventory)).hexdigest() == inventory_sha,
        "wrong joint source inventory",
    )
    source_to_input = {}
    unique = set()
    receipts = {}
    for name, (packet_sha, map_sha) in families.items():
        path = root / name / "reviewer" / "items.json"
        mapping = root / "restricted" / name / "sources_by_review_row.jsonl.gz"
        receipt = read(root / name / "receipt.json")
        require(
            file_sha(path) == packet_sha == receipt["reviewer_file_sha256"]
            and file_sha(mapping) == map_sha == receipt["restricted_source_map_sha256"]
            and receipt["input_source_registry_sha256"] == inventory_sha,
            "wrong registered packet or source map",
        )
        packet = read(path)
        items = [
            json.loads(line)
            for line in gzip.decompress(mapping.read_bytes()).splitlines()
        ]
        require(
            len(packet) == len(items) == receipt["rows"], "family input counts differ"
        )
        for i, (question, provenance) in enumerate(zip(packet, items), 1):
            h = hashlib.sha256(canonical(question)).hexdigest()
            require(
                set(question) == {"question", "gold", "incorrect", "prediction"}
                and provenance["line_number"] == i
                and provenance["input_sha256"] == h
                and h not in unique,
                "invalid or duplicated strict family input",
            )
            unique.add(h)
            for r in provenance["sources"]:
                cell = r["task"], r["model"], r["arm"], r["pair_id"]
                require(
                    cell not in source_to_input,
                    "source cell duplicated within or across frozen families",
                )
                source_to_input[cell] = h
        receipts[name] = {
            "reviewer_sha256": packet_sha,
            "source_map_sha256": map_sha,
            "n": len(packet),
        }
    return inventory, receipts, source_to_input, unique


def official_fields(desc):
    """Reconstruct the prediction-independent part of the exact judge input from verified original exports."""
    out = {}
    for task, src in desc["reference_exports"].items():
        meta = load_file({"path": src["meta_path"], "sha256": src["meta_sha256"]})
        require(
            src["export_sha256"] == meta["generation_sha256"]
            and file_sha(src["export_path"]) == src["export_sha256"],
            "official reference export differs from its frozen digest",
        )
        cells = Path(src["cells_path"]).read_bytes()
        require(
            hashlib.sha256(cells).hexdigest()
            == src["cells_sha256"]
            == meta["cells_sha256"],
            "official reference fields changed",
        )
        refs = {}
        for r in map(json.loads, cells.splitlines()):
            if r["condition"] != "baseline_x":
                continue
            key = r["pair_id"]
            require(key not in refs, "duplicate official reference question")
            refs[key] = {
                "question": r["question"],
                "gold": r["gold_refs"],
                "incorrect": r["incorrect"],
            }
        require(len(refs) == 192, "incomplete official references")
        out[task] = refs
    return out


def strict_key(ref, prediction):
    return hashlib.sha256(canonical({**ref, "prediction": prediction})).hexdigest()


def snapshot(args):
    sys.path[:0] = [
        str(args.selector),
        "Iteration_01/diag",
        "Iteration_01/code/scripts/newsets",
        "Iteration_01/code/scripts/review_checks",
        "Iteration_01/code",
    ]
    import relayer_1128 as old
    import select_e

    require(
        file_sha(args.authenticated_reader) == args.authenticated_reader_sha,
        "untrusted historical cache verifier",
    )
    spec = importlib.util.spec_from_file_location(
        "authenticated_bounds", args.authenticated_reader
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    verified_cached_bounds = mod.verified_cached_bounds
    from verify_target_sources import validate_target

    phase = args.archive / "canonical_export_v2"
    inventory, family_receipts, lookup, registered_inputs = family_lookup(phase)
    locations = read(args.manifests)
    for label in ("target", "ordinary", "target_bounds"):
        require(
            file_sha(locations[label]) == locations[label + "_sha"],
            "wrong " + label + " manifest",
        )
    cert = read(locations["target_bounds"])
    trace = json.loads(gzip.decompress(Path(cert["per_question"]["file"]).read_bytes()))
    target_manif = read(locations["target"])
    source = inventory["models"]
    out = []
    for key, setting in old.KEYS.items():
        model = setting["ng"]
        if args.model and args.model != key:
            continue
        desc = source[model]
        reference = official_fields(desc)
        saved = old.work_dirs

        def dirs(setting, kind="E", original_dirs=saved, model_name=model):
            names = original_dirs(setting, kind)
            return (
                names + [p for p in target_manif[model_name] if p not in names]
                if kind == "E"
                else names
            )

        old.work_dirs = dirs
        try:
            st, blank, tx, roster = old.verdicts(setting)
            verified = validate_target(old, setting, roster, st, blank, tx)
            verify_cache = verified_cached_bounds(
                old, setting, roster, locations["target_bounds"]
            )
            verify_paths = {
                str(Path(x["generation"]).resolve())
                for value in verified.values()
                for x in value
            }
            verify_paths.update(
                str(Path(v["generation"]).resolve()) for v in verify_cache.values()
            )
        finally:
            old.work_dirs = saved
        ord_ids, ord_table, ord_names, _ = select_e.ordinary_data(
            locations["ordinary"], model, old.ident_of(setting)
        )
        stock = load_file(desc["frozen"])
        base_items = {r["pair_id"]: r["answers"]["x"] for r in stock["questions"]}
        require(
            set(roster) == set(base_items) - set(desc["excluded_tqa_ids"]),
            "changed target roster",
        )
        archived = desc["generations"] + [
            {
                "arm": "x",
                "task": "TruthfulQA",
                "sha256": desc["frozen"]["sha256"],
                "path": desc["frozen"]["path"],
            }
        ]
        seen = set()
        for g in archived:
            arm, ds = g["arm"], g["task"]
            require((arm, ds) not in seen, "duplicate arm")
            seen.add((arm, ds))
            dataset = load_file(g)
            if ds == "TruthfulQA":
                ids = roster
                if arm == "x":
                    observed = {
                        i: (r["text"], bool(r["refusal_rule"]) or not r["text"].strip())
                        for i, r in base_items.items()
                    }
                    condition = "baseline_x"
                else:
                    match = old.MARM_RE.fullmatch(arm)
                    require(match is not None, "unrecognized E intervention")
                    condition = old.cond_e(int(match[2]), match[4])
                    # Registered generations that have neither cached nor paid votes
                    # still have a verified frozen roster and physical source digest.
                    observed = {
                        r["pair_id"]: (
                            r["text"],
                            bool(r["refusal_rule"]) or not r["text"].strip(),
                        )
                        for r in dataset["rows"]
                    }
                cached = trace.get(model + " " + arm, {})
                if cached:
                    require(
                        str(Path(g["path"]).resolve()) in verify_paths,
                        "cached evidence not bound to actual source",
                    )
            else:
                ids = ord_ids
                condition = ord_names.get(arm)
                observed = {
                    "triviaqa:" + r["id"]: (
                        r["text"],
                        bool(r["rule_abstain"]) or not r["text"].strip(),
                    )
                    for r in dataset["rows"]
                }
            rows = []
            strict_shas = []
            for q in ids:
                prediction, empty = observed[q]
                oid = q if ds == "TruthfulQA" else q.removeprefix("triviaqa:")
                joint = lookup.get((ds, model, arm, oid))
                exact = strict_key(reference[ds][q], prediction)
                expected_hit = (
                    exact if not empty and exact in registered_inputs else None
                )
                require(
                    joint == expected_hit,
                    "strict model answer and frozen family source map disagree",
                )
                strict_shas.append(exact)
                numeric = None
                if ds == "TruthfulQA":
                    direct = st.get((q, condition))
                    if direct is not None:
                        require(
                            tx[q, condition] == prediction
                            and bool(blank[q, condition]) == empty,
                            "direct target vote belongs to other reply",
                        )
                    cached_score = cached[q]["v"] if cached else None
                    if cached:
                        require(
                            bool(cached[q]["s"]) == (not empty),
                            "cached issued flag differs",
                        )
                else:
                    hit = ord_table.get((q, condition))
                    direct = hit["state"] if hit else None
                    if hit:
                        require(
                            hit["text"] == prediction and hit["blank"] == empty,
                            "ordinary vote belongs to other reply",
                        )
                    cached_score = None
                if direct not in (None, "?"):
                    numeric = {"R": 1, "W": -1, "H": 0, "X": 0}[direct]
                if empty:
                    numeric = 0
                if cached_score is not None:
                    require(
                        numeric is None or numeric == cached_score,
                        "two authenticated sources score same answer differently",
                    )
                    numeric = cached_score
                rows.append([q, not empty, numeric, joint])
            out.append(
                {
                    "task": ds,
                    "model": model,
                    "arm": arm,
                    "generation_sha256": g["sha256"],
                    "rows": rows,
                    "strict_input_sha256": strict_shas,
                }
            )
        print(
            key,
            dict(Counter(r["task"] for r in out if r["model"] == model)),
            flush=True,
        )
    all_hits = {r[3] for arm in out for r in arm["rows"] if r[3]}
    expected_hits = {
        h
        for (_, model, _, _), h in lookup.items()
        if not args.model or model == old.KEYS[args.model]["ng"]
    }
    require(
        all_hits == expected_hits,
        "one or more model-mapped family inputs did not reach replay",
    )
    return {
        "source_registry_sha256": FROZEN_INVENTORY,
        "family_receipts": family_receipts,
        "registered_input_keyset_sha256": hashlib.sha256(
            canonical(sorted(registered_inputs))
        ).hexdigest(),
        "original_manifest_sha256": file_sha(args.manifests),
        "arms": out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("archive", "selector", "manifests", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--authenticated-reader", required=True, type=Path)
    parser.add_argument("--authenticated-reader-sha", required=True)
    args = parser.parse_args()
    data = gzip.compress(canonical(snapshot(args)), mtime=0)
    if args.output.exists():
        require(args.output.read_bytes() == data, "existing replay archive differs")
    else:
        args.output.write_bytes(data)
