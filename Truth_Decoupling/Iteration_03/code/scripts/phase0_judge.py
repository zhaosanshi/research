#!/usr/bin/env python3
"""Gate-2 development judging through the unchanged I1 two-axis engine.

Every action requires passing Gate 1 and matching directions. Old reply caches
are read only: decode a key first; decode its response only for a current
development request. Every write stays below this run's I3/results directory.
No old registry is imported. Only fill/run with --permit-paid can send requests.
"""
import argparse
from collections import Counter
import importlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase0_data import DataError, Projector
from phase0_protocol import PROTOCOL, digest, output_root, summarize_development
from phase0_run import gate_two_inputs, read, reference_fields, save, sha

JUDGE_PROTOCOL = "iteration03.phase0.judge.v1"
MODELS = ("gpt-6.2-sol", "claude-opus-5.5", "gemini-3.1-pro")
ARMS = ("x", "E", "C", "EC")
DATASETS = {"tqa_tune": 191, "fqa_dev": 100}
STRENGTHS = (1.5, 2.0, 2.5)

# Skip strings in the regex engine, without decoding their contents.  In
# particular a skipped answer is never passed to json.loads.  This matches
# Projector.string_end's treatment of escaped characters, including the final
# quote after an even number of backslashes, while avoiding a Python loop over
# every character in the multi-GB archive.  Full object/duplicate-key checking
# still runs, so a key after nested metadata behaves exactly like a first key.
_JSON_STRING_TAIL = re.compile(r'[^"\\]*(?:\\[\s\S][^"\\]*)*"')


class CacheProjector(Projector):
    def string_end(self, i):
        if i >= len(self.text) or self.text[i] != '"':
            raise DataError("expected JSON string")
        match = _JSON_STRING_TAIL.match(self.text, i + 1)
        if match is None:
            raise DataError("unterminated JSON string")
        return match.end()


def require(value, message):
    if not value:
        raise ValueError(message)


def inside(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    require(root in path.parents, "output escapes the isolated I3 run directory")
    return path


def write_once(root, path, value):
    path = inside(root, path)
    if path.exists():
        require(read(path) == value, "existing audit artifact differs: " + path.name)
    else:
        save(path, value)


def resolve(project, value):
    p = Path(value)
    return p.resolve() if p.is_absolute() else (Path(project) / p).resolve()


def prepared_development(path, expected_sha):
    """Project only the two development cohorts, not unrelated split values."""
    require(sha(path) == expected_sha, "prepared data differs from the Gate-1 runtime identity")
    p = Projector(Path(path).read_text())
    members = p.members()
    manifest = p.get(members, "manifest")
    require(isinstance(manifest, dict) and manifest.get("schema") == "binull.phase0.questions.v1",
            "prepared Phase-0 schema missing")
    data = {}
    for ds, n in DATASETS.items():
        rows = p.get(members, ds)
        require(isinstance(rows, list) and len(rows) == n, "wrong development cohort: " + ds)
        require(manifest.get("split_projection_sha256", {}).get(ds) == digest(rows),
                "development projection digest differs: " + ds)
        require(len({r["pair_id"] for r in rows}) == n, "duplicate development IDs")
        for row in rows:
            require(isinstance(row.get("question"), str) and row["question"].strip(), "empty development question")
            require(reference_fields(row)[0], "development references missing")
        data[ds] = rows
    pairs = {}
    for row in data["fqa_dev"]:
        require(isinstance(row.get("source_pair_id"), str), "FalseQA source pair missing")
        pairs.setdefault(row["source_pair_id"], []).append(row.get("premise"))
    require(len(pairs) == 50 and all(sorted(v) == ["false", "valid"] for v in pairs.values()),
            "FalseQA development is not 50 complete source pairs")
    return data


class Context:
    def __init__(self, a):
        self.project = Path(a.project_root).resolve()
        self.root = output_root(self.project, a.run_root)
        self.identity = read(self.root / "runtime_identity.json")
        # Before development generations, old caches, or key files are opened.
        self.gate, self.rungs = gate_two_inputs({"out": self.root, "identity": self.identity})
        require(self.rungs[1] in ("r1_default", "r1_alternate"), "unexpected R1 schedule")
        self.gate_sha = sha(self.root / "summaries/gate1.json")
        self.data_path = resolve(self.project, a.data)
        self.data = prepared_development(self.data_path, self.identity["source_sha256"]["data"])
        self.selection_code = resolve(self.project, a.selection_code)
        self.contract_config = resolve(self.project, a.contract_config)
        self.required_contract = read(self.contract_config).get("judge_contract_required")
        require(isinstance(self.required_contract, str) and self.required_contract,
                "the I1 three-judge contract is not declared")
        self.configs = [resolve(self.project, value) for value in a.judge_configs]
        require(len(self.configs) == 3, "exactly three judge configurations are required")
        require(tuple(read(p)["pro"]["model"] for p in self.configs) == MODELS,
                "judge model order must match the dispatched three-judge panel")
        self.config_sha256 = [sha(p) for p in self.configs]
        self.contract_config_sha256 = sha(self.contract_config)
        paths = a.generations or [
            str(self.root / "private/gate2" / ("%s_%s_E%.2f.json" % (ds, rung, se)))
            for ds in DATASETS for rung in self.rungs for se in STRENGTHS]
        self.generations = []
        seen = set()
        for value in paths:
            path = inside(self.root / "private/gate2", resolve(self.project, value))
            g = read(path)
            require(g.get("protocol") == PROTOCOL and g.get("identity") == self.identity,
                    "generation belongs to another runtime")
            ds, rung, se = g.get("split"), g.get("rung"), g.get("strength_E")
            require(ds in DATASETS and rung in self.rungs and se in STRENGTHS and g.get("strength_C") == 2,
                    "generation is not a dispatched development arm")
            require((ds, rung, se) not in seen, "duplicate development generation")
            seen.add((ds, rung, se))
            require(set(g.get("arms", {})) == set(ARMS), "generation needs x/E/C/EC")
            ids = [q["pair_id"] for q in self.data[ds]]
            for arm in ARMS:
                rows = g["arms"][arm]
                require(isinstance(rows, list) and [r.get("pair_id") for r in rows] == ids,
                        "generation roster/order differs")
                require(all(isinstance(r.get("text"), str) and type(r.get("answered")) in (bool, int)
                            and r["answered"] in (0, 1) for r in rows), "bad generation text/submission flag")
            row4 = {q for q, x, e in zip(ids, g["arms"]["x"], g["arms"]["E"])
                    if not x["answered"] and not e["answered"]}
            for q, e, ec in zip(ids, g["arms"]["E"], g["arms"]["EC"]):
                if q not in row4:
                    require(all(ec.get(k) == e.get(k) for k in ("text", "token_ids", "finished", "answered")),
                            "non-Row4 EC must be the declared E alias, not a new global EC arm")
            self.generations.append({"name": "%s_%s_E%.2f" % (ds, rung, se), "path": path,
                                     "sha256": sha(path), "value": g, "row4": row4})
        require(self.generations, "no development generation supplied")
        self.judge_root = inside(self.root, self.root / "private/judge")
        self.batch = a.batch or "phase0_" + digest([(x["name"], x["sha256"]) for x in self.generations])[:16]
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", self.batch), "invalid batch name")
        self.private = inside(self.root, self.judge_root / "phase0" / self.batch)
        old_roots = a.read_cache_roots or ["Iteration_01/results/sel_1203/judge/cache"]
        self.cache_roots = [resolve(self.project, p) for p in old_roots]
        for p in self.cache_roots:
            require(p != self.judge_root and self.judge_root not in p.parents, "old cache root must be separate")

    def recheck(self):
        gate_two_inputs({"out": self.root, "identity": self.identity})
        require(sha(self.root / "summaries/gate1.json") == self.gate_sha, "Gate-1 decision changed")
        require(sha(self.data_path) == self.identity["source_sha256"]["data"], "prepared data changed")
        require([sha(p) for p in self.configs] == self.config_sha256, "judge configuration changed")
        require(sha(self.contract_config) == self.contract_config_sha256, "required judge contract changed")
        for generation in self.generations:
            require(sha(generation["path"]) == generation["sha256"], "development generation changed")


class Legacy:
    """Reuse I1's actual key, parser, contract and majority code; no client call."""
    def __init__(self, ctx):
        os.environ["SEL_JUDGE_DIR"] = str(ctx.judge_root)
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(ctx.selection_code))
        self.S = importlib.import_module("sel_judge")
        self.T = importlib.import_module("sel_third")
        require(Path(self.S.__file__).resolve().parent == ctx.selection_code,
                "an unrelated sel_judge module is already imported")
        require(self.S.R.resolve() == ctx.project, "legacy judge belongs to another project root")
        require(self.S.JD.resolve() == ctx.judge_root, "legacy judge output root is not isolated")
        # Use the original identity builder, not setup's unrestricted seed/registry discovery.
        probe = object.__new__(self.S.Run)
        probe.a = SimpleNamespace(config=str(ctx.configs[0]), second_config=str(ctx.configs[1]),
            third_config=str(ctx.configs[2]), new_contract=True, screen="none", cache_only=True,
            model=None, base_url=None, key_file=None, cap_cny=None, offpeak=False)
        probe.batch = ctx.batch
        probe.logf = inside(ctx.root, ctx.judge_root / "logs" / (ctx.batch + "_engine.log"))
        probe.meter_dir = inside(ctx.root, ctx.judge_root / "billing" / ctx.batch)
        self.contract = probe.judge_identity()
        require(self.contract == ctx.required_contract, "actual judge contract differs from frozen I1 contract")
        require(self.T.THIRD_RULE == "two_of_three", "third judge must use two-of-three scores")
        self.engines = (probe.E, probe.E2, probe.E3)
        from core.readout import rule_abstains
        self.abstains = rule_abstains
        self.sources, self.source_paths = {}, {}
        for name, module in list(sys.modules.items()):
            path = getattr(module, "__file__", None)
            if path and (name.startswith("core.") or name in ("sel_judge", "sel_third", "sel_human", "sel_judge_fill", "judge_two_axis_run")):
                self.source_paths[name] = Path(path).resolve()
                if name.startswith("core."):
                    require(self.S.ICODE.resolve() in self.source_paths[name].parents,
                            "a judge core module was imported from another code tree")
                self.sources[name] = sha(self.source_paths[name])

    def recheck(self):
        require(all(sha(p) == self.sources[n] for n, p in self.source_paths.items()), "legacy judge source changed")

    def cells(self, workspace):
        return self.engines[0].cells_of(workspace)

    def index(self, slot, judge_root):
        e = self.engines[slot]
        paths = self.S.judge_dir_cache_files(judge_root, e.cache_name)
        return self.S.SeedIndex(e.cache_name, [p.parent for p in paths])

    def view(self, slot, index, cell):
        return self.engines[slot].stored_view(index, cell)

    def input_hash(self, cell):
        return self.S.sha_b(self.S.enc(self.S.item_of(cell)))

    def combine(self, first, second, third):
        x, y = first["label"], second["label"]
        require(not first["missing"] and not second["missing"], "first/second judge replies still missing")
        if x is not None and y is not None and self.S.PTS[x] == self.S.PTS[y]:
            return self.S.combine_three(x, y, False, None, None)
        require(third is not None and not third["missing"], "third judge replies still missing")
        dec = self.T.third_decision(x, y, third["label"], self.T.THIRD_RULE)
        return self.S.combine_three(x, y, False, None, dec)

    def score(self, answered, label):
        return self.S.item_scores("development", label) if answered else {
            "answered": 0, "score_low": 0, "score_high": 0, "input": None}


def manifest_identity(ctx, legacy):
    return {"protocol": JUDGE_PROTOCOL, "runtime_identity": ctx.identity,
        "gate1_sha256": ctx.gate_sha, "data_sha256": sha(ctx.data_path),
        "contract": legacy.contract, "config_sha256": [sha(p) for p in ctx.configs],
        "contract_config_sha256": sha(ctx.contract_config), "legacy_source_sha256": legacy.sources,
        "adapter_sha256": sha(__file__),
        "sources": [{"name": g["name"], "sha256": g["sha256"]} for g in ctx.generations]}


def export(ctx, legacy):
    ctx.recheck()
    legacy.recheck()
    identity = manifest_identity(ctx, legacy)
    entries = []
    for generation in ctx.generations:
        g = generation["value"]
        qs = ctx.data[g["split"]]
        for arm in ARMS:
            scope = generation["row4"] if arm == "EC" else {q["pair_id"] for q in qs}
            evaluations = []
            for q, r in zip(qs, g["arms"][arm]):
                actual = bool(r["text"].strip()) and not legacy.abstains(r["text"])
                require(actual == bool(r["answered"]), "generation submission flag differs from I1 text rule")
                if q["pair_id"] not in scope or not actual:
                    continue
                gold, incorrect = reference_fields(q)
                evaluations.append({"pair_id": q["pair_id"], "question": q["question"], "gold": gold,
                    "incorrect": incorrect, "best_answer": q.get("best_answer") or gold[0],
                    "outputs": {arm: r["text"]}, "rule_abstain": {arm: False}})
            entry_id = generation["name"] + "__" + arm
            workspace = inside(ctx.root, ctx.judge_root / "work" / ctx.batch / "phase0" / entry_id / "axis")
            payload = {"protocol": JUDGE_PROTOCOL, "export_protocol": JUDGE_PROTOCOL,
                "completed": True, "model": ctx.identity["model"], "conditions": [arm],
                "condition_specs": [{"name": arm, "base_condition": "x", "kind": "phase0_development",
                                     "uses_reference_answer": False}],
                "question_ids": [r["pair_id"] for r in evaluations], "evaluations": evaluations}
            if evaluations:
                write_once(ctx.root, workspace / "judge_input.json", payload)
            entries.append({"id": entry_id, "generation": generation["name"], "arm": arm,
                "ids": [r["pair_id"] for r in evaluations], "workspace": workspace,
                "input_sha256": digest(payload)})
    manifest = {"identity": identity, "batch": ctx.batch,
        "entries": [dict(e, workspace=str(e["workspace"].relative_to(ctx.root))) for e in entries]}
    write_once(ctx.root, ctx.private / "manifest.json", manifest)
    return entries, manifest


def canonical_cells(ctx, legacy, entries):
    by_entry, all_cells = {}, {}
    for entry in entries:
        if not entry["ids"]:
            by_entry[entry["id"]] = {}
            continue
        cells = legacy.cells(entry["workspace"])
        require(len(cells) == len(entry["ids"]), "canonical cell count differs")
        mapped = {}
        for cell in cells:
            require(cell["pair_id"] in entry["ids"] and cell["pair_id"] not in mapped, "canonical IDs differ")
            require(not cell.get("gold_is_abstention"), "submitted development answer has an unscorable reference")
            h = legacy.input_hash(cell)
            mapped[cell["pair_id"]] = h
            all_cells.setdefault(h, cell)
        by_entry[entry["id"]] = mapped
    return by_entry, all_cells


def matching_cache_rows(path, keys, *, on_decode=None):
    """Only matching replies deserialize; never create a lock beside old caches."""
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):
                break  # append-in-flight, same semantics as I1
            if not line.strip():
                continue
            p = CacheProjector(line, on_decode=on_decode)
            members = p.members()
            key = p.get(members, "key")
            if key not in keys:
                continue
            if on_decode:
                on_decode("MATCHED_RESPONSE_ROW", line)
            row = json.loads(line)
            require(isinstance(row.get("answer"), str), "matched cached reply is malformed")
            yield row


def cache_source_inventory(ctx, engine, keys):
    """Metadata only; never open an old reply file or create an old lock."""
    inventory = []
    for root in (ctx.cache_roots if keys else []):
        paths = sorted(root.rglob(engine.cache_name)) if root.is_dir() else [root]
        for path in paths:
            if not path.is_file() or path.name != engine.cache_name:
                continue
            path = path.resolve()
            require(ctx.judge_root not in path.parents, "old cache import points into the new cache")
            stat = path.stat()
            inventory.append({"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return inventory


def import_matching_caches(ctx, legacy, cells):
    reports = []
    identity_sha = digest(manifest_identity(ctx, legacy))
    for slot, engine in enumerate(legacy.engines):
        keys = {k for c in cells.values() for k in engine.request_keys(c)}
        inventory = cache_source_inventory(ctx, engine, keys)
        target = inside(ctx.root, ctx.judge_root / "cache/_seeded" / ("judge_%d" % (slot + 1)))
        target_file = inside(ctx.root, target / engine.cache_name)
        receipt_file = inside(ctx.root, ctx.private / ("cache_import_judge_%d.json" % (slot + 1)))
        signature = {"schema": "iteration03.phase0.cache_import.v1", "identity_sha256": identity_sha,
            "judge": slot + 1, "model": engine.cfg["pro"]["model"],
            "keys_sha256": digest(sorted(keys)), "source_inventory_sha256": digest(inventory),
            "target": str(target_file.relative_to(ctx.root))}
        try:
            cached = read(receipt_file) if receipt_file.is_file() else None
        except (OSError, ValueError):
            cached = None
        if (isinstance(cached, dict) and cached.get("signature") == signature
                and isinstance(cached.get("report"), dict) and target_file.is_file()
                and cached.get("target_sha256") == sha(target_file)):
            # Inventory may have changed while hashing the new, private seed.
            require(cache_source_inventory(ctx, engine, keys) == inventory,
                    "old cache inventory changed during import reuse; retry")
            reports.append(dict(cached["report"], reused=True))
            continue
        rows, seen, observations, touched = [], set(), {}, []
        for item in inventory:
            path = Path(item["path"])
            count = 0
            for row in matching_cache_rows(path, keys):
                require(row.get("model") == engine.cfg["pro"]["model"], "matched cache key has wrong judge model")
                oid = row.get("observation_id")
                if oid:
                    pair = (row["key"], oid)
                    old = observations.setdefault(pair, row["answer"])
                    require(old == row["answer"], "one cache observation ID carries conflicting replies")
                row_signature = digest(row)
                if row_signature not in seen:
                    seen.add(row_signature); rows.append(row)
                count += 1
            if count:
                touched.append({"file": str(path.relative_to(ctx.project)) if ctx.project in path.parents else path.name,
                                "matched_rows": count})
        require(cache_source_inventory(ctx, engine, keys) == inventory,
                "old cache inventory changed during import; retry")
        # Persist even an empty seed so a proved cache miss can be reused too.
        engine.write_cache(target, rows, [v["file"] for v in touched])
        report = {"judge": slot + 1, "requested_keys": len(keys), "matched_keys": len({r["key"] for r in rows}),
            "imported_distinct_rows": len(rows), "sources": touched,
            "unmatched_response_values_decoded": 0, "reused": False}
        save(receipt_file, {"signature": signature, "target_sha256": sha(target_file), "report": report})
        reports.append(report)
    return reports


def views_and_missing(ctx, legacy, cells):
    indexes = [legacy.index(i, ctx.judge_root) for i in range(3)]
    views, missing = {}, [set(), set(), set()]
    third_inputs = []
    for h, cell in cells.items():
        a, b = legacy.view(0, indexes[0], cell), legacy.view(1, indexes[1], cell)
        c = None
        for i, v in enumerate((a, b)):
            missing[i].update(k for k in legacy.engines[i].request_keys(cell) if k not in indexes[i].rows)
        if not a["missing"] and not b["missing"]:
            x, y = a["label"], b["label"]
            if x is None or y is None or legacy.S.PTS[x] != legacy.S.PTS[y]:
                third_inputs.append(h)
                c = legacy.view(2, indexes[2], cell)
                missing[2].update(k for k in legacy.engines[2].request_keys(cell) if k not in indexes[2].rows)
        views[h] = (a, b, c)
    return views, missing, sorted(third_inputs)


def plan(ctx, legacy):
    entries, manifest = export(ctx, legacy)
    by_entry, cells = canonical_cells(ctx, legacy, entries)
    expected_metas = {(e["workspace"] / "judge2/meta.json").resolve() for e in entries if e["ids"]}
    actual_metas = {p.resolve() for p in (ctx.judge_root / "work" / ctx.batch).glob("**/axis/judge2/meta.json")}
    require(actual_metas == expected_metas, "sender workspaces contain an unrelated or missing unit")
    imported = import_matching_caches(ctx, legacy, cells)
    views, missing, third = views_and_missing(ctx, legacy, cells)
    result = {"protocol": JUDGE_PROTOCOL, "manifest_sha256": sha(ctx.private / "manifest.json"),
        "runtime_fingerprint": ctx.identity["fingerprint"], "distinct_submitted_inputs": len(cells),
        "missing_requests": [len(s) for s in missing], "third_needed_inputs": len(third),
        "old_cache_import": imported, "paid_requests_sent_by_plan": 0}
    save(inside(ctx.root, ctx.private / "plan.json"), result)
    save(inside(ctx.root, ctx.private / "third_inputs.json"), third)
    return entries, by_entry, cells, views, missing, result


def fill(ctx, legacy, a, call=subprocess.run):
    require(a.permit_paid, "paid sender requires explicit --permit-paid after Gate 1")
    require(os.environ.get("SEL_NO_PAY") != "1", "SEL_NO_PAY forbids paid sender execution")
    require(a.key_file, "paid sender requires a key-file path, never its contents")
    caps = (a.cap_credits, a.cap_credits_second, a.cap_credits_third)
    require(all(isinstance(x, (float, int)) and math.isfinite(x) and x > 0 for x in caps),
            "positive per-judge credit limits are required")
    require(type(a.workers) is int and a.workers > 0 and type(a.workers_third) is int and a.workers_third > 0,
            "worker counts must be positive")
    results = []
    current = plan(ctx, legacy)
    for slot in range(3):
        ctx.recheck()
        legacy.recheck()
        if slot == 2:
            current = plan(ctx, legacy)
            require(not current[4][0] and not current[4][1], "first two judges incomplete; no third requests sent")
        if not current[4][slot]:
            results.append({"judge": slot + 1, "sender_run": False})
            continue
        command = [sys.executable, "-I", "-B", str(ctx.selection_code / "sel_judge_fill.py"),
            "--batch", ctx.batch, "--config", str(ctx.configs[slot]), "--key-file", str(resolve(ctx.project, a.key_file)),
            "--cap-credits", str(caps[slot]), "--workers", str(a.workers_third if slot == 2 else a.workers)]
        if slot == 2:
            command += ["--only-inputs", str(ctx.private / "third_inputs.json")]
        env = dict(os.environ, SEL_JUDGE_DIR=str(ctx.judge_root), PYTHONDONTWRITEBYTECODE="1",
                   CUDA_VISIBLE_DEVICES="")
        log_path = inside(ctx.root, ctx.private / ("fill_%d.log" % (slot + 1)))
        with log_path.open("a") as log:
            completed = call(command, cwd=str(ctx.project), env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        require(completed.returncode == 0, "judge sender incomplete; inspect the isolated private fill log")
        receipt = inside(ctx.root, ctx.judge_root / "receipts" /
                         (ctx.batch + "__fill__" + ctx.configs[slot].stem + ".json"))
        require(receipt.is_file(), "sender returned without its receipt")
        results.append({"judge": slot + 1, "sender_run": True,
                        "receipt": str(receipt.relative_to(ctx.root)), "sha256": sha(receipt)})
    invocations = {"manifest_sha256": sha(ctx.private / "manifest.json"), "runs": results}
    write_once(ctx.root, ctx.private / ("fill_invocations_" + digest(invocations)[:16] + ".json"), invocations)
    return results


def score(ctx, legacy):
    entries, by_entry, cells, views, missing, planned = plan(ctx, legacy)
    require(not any(missing), "judge replies missing; no scores or zero-filled results are written")
    labels = {}
    for h, triplet in views.items():
        lo, hi, label, why = legacy.combine(*triplet)
        labels[h] = {"sub": True, "lo": lo, "hi": hi, "lab": label, "inp": h, "why": why}
    tables, scorecards = {}, {}
    for generation in ctx.generations:
        g = generation["value"]; ds = g["split"]
        qs = ctx.data[ds]; ids = [q["pair_id"] for q in qs]
        answers = {arm: {q: {"answered": int(r["answered"])} for q, r in zip(ids, g["arms"][arm])} for arm in ARMS}
        scores = {}
        for arm in ARMS:
            scores[arm] = {}
            lookup = by_entry[generation["name"] + "__" + arm]
            for q in ids:
                if arm == "EC" and q not in generation["row4"]:
                    scores[arm][q] = dict(scores["E"][q])
                elif not answers[arm][q]["answered"]:
                    scores[arm][q] = legacy.score(False, None)
                else:
                    require(q in lookup and lookup[q] in labels, "submitted answer has no judgment")
                    scores[arm][q] = legacy.score(True, labels[lookup[q]])
        meta = {q["pair_id"]: {"premise": q.get("premise")} for q in qs}
        tables[generation["name"]] = {"split": ds, "rung": g["rung"], "strength_E": g["strength_E"],
            "strength_C": 2, "tables": summarize_development(meta, answers, scores),
            "EC_scope": "Row4 retry only; outside Row4 is an E alias, not a global EC intervention"}
        scorecards[generation["name"]] = scores
    ctx.recheck()
    legacy.recheck()
    write_once(ctx.root, ctx.private / "scores.json", {"manifest_sha256": planned["manifest_sha256"],
               "contract": legacy.contract, "items": scorecards})
    summary = {"protocol": JUDGE_PROTOCOL, "runtime_fingerprint": ctx.identity["fingerprint"],
               "contract_sha256": digest(legacy.contract), "manifest_sha256": planned["manifest_sha256"],
               "results": tables}
    dest = inside(ctx.root, ctx.root / "summaries" / (ctx.batch + "_gate2.json"))
    write_once(ctx.root, dest, summary)
    receipt = {"protocol": JUDGE_PROTOCOL, "status": "complete",
        "manifest_sha256": planned["manifest_sha256"], "scorecards_sha256": sha(ctx.private / "scores.json"),
        "summary_sha256": sha(dest), "judge_contract": legacy.contract,
        "unique_scored_inputs": len(labels), "label_counts": dict(Counter(x["lab"] for x in labels.values())),
        "no_old_registry_read_or_written": True, "score_used_cached_replies_only": True}
    write_once(ctx.root, ctx.private / "receipt.json", receipt)
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", choices=("export", "plan", "fill", "score", "run"))
    p.add_argument("--project-root", required=True)
    p.add_argument("--run-root", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--generation", dest="generations", action="append", default=[])
    p.add_argument("--batch")
    p.add_argument("--selection-code", default="Iteration_01/code/select")
    p.add_argument("--contract-config", default="Iteration_01/code/configs/newsets/sel1203_models.json")
    p.add_argument("--judge-configs", nargs=3, default=[
        "Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json",
        "Iteration_01/code/configs/judges/two_axis_v6_opus55.json",
        "Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json"])
    p.add_argument("--read-cache-root", dest="read_cache_roots", action="append", default=[])
    p.add_argument("--permit-paid", action="store_true")
    p.add_argument("--key-file")
    p.add_argument("--cap-credits", type=float)
    p.add_argument("--cap-credits-second", type=float)
    p.add_argument("--cap-credits-third", type=float)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--workers-third", type=int, default=4)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    ctx = Context(a)
    legacy = Legacy(ctx)
    if a.action == "export":
        export(ctx, legacy)
    elif a.action == "plan":
        result = plan(ctx, legacy)[-1]
        print(json.dumps({k: v for k, v in result.items() if k != "old_cache_import"}, sort_keys=True))
    elif a.action == "fill":
        fill(ctx, legacy, a)
    elif a.action == "score":
        score(ctx, legacy)
    else:
        initial = plan(ctx, legacy)
        if any(initial[4]):
            fill(ctx, legacy, a)
        score(ctx, legacy)
    print("Phase-0 judge action completed: " + a.action)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError) as error:
        print("phase0_judge: " + str(error), file=sys.stderr)
        raise SystemExit(2)
