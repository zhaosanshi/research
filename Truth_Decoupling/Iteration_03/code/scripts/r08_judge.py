#!/usr/bin/env python3
"""R08 unified three-judge scoring (`qa_two_axis_v6`) for symmetric `nqopen523` and 4-language `xling4`.

Reuses the exact unchanged Iteration_01 two-axis three-judge majority contract
(`gpt-6.2-sol` + `claude-opus-5.5`, plus `gemini-3.1-pro` two-of-three arbitration)
with read-only historical cache import and an atomic file-locked SharedBudget.
Defaults safely to `SEL_NO_PAY=1` (0 wire calls, 0.00 credits) unless
`run --permit-paid --key-file <PATH>` is explicitly invoked.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from threading import Event, Lock
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase0_judge as J
import r03_fast_cache as Fast
import r03_judge as R3
from phase0_protocol import digest, output_root
from phase0_run import read, reference_fields, save, sha
import r08_data as R8D
import r08_runtime as Runtime

PROTOCOL = "iteration03.r08.judge.v1"
GEN_PROTOCOL = "iteration03.r08.new_blind_generation.v1"
MANIFEST_PROTOCOL = "iteration03.r08.judging_manifest.v1"
BUDGET_SCHEMA = "iteration03.r08.shared_budget.v1"
ARMS = ("x", "E", "C", "EC")

CACHE_ROOTS = (
    "Iteration_01/results",
    "Iteration_01/newsets",
    "Iteration_03/results/phase0_qwen9b_L15/runtime_v3/private/judge/cache",
    "Iteration_03/results/r02_dual_track/qwen3.5-9b/private/judge/cache",
    "Iteration_03/results/r02_dual_track/llama3.1-8b/private/judge/cache",
    "Iteration_03/results/r03_cobrareps/private/shared_judge_cache",
    "Iteration_03/results/r03_cobrareps/qwen3.5-9b/private/judge/cache/_live",
    "Iteration_03/results/r03_cobrareps/llama3.1-8b/private/judge/cache/_live",
    "Iteration_03/results/r04_arc_das/private/shared_judge_cache",
    "Iteration_03/results/r05_cl_das/private/shared_judge_cache",
)
DEFAULT_JUDGE_CONFIGS = (
    "Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json",
    "Iteration_01/code/configs/judges/two_axis_v6_opus55.json",
    "Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json",
)
require, inside, resolve, write_once = J.require, J.inside, J.resolve, J.write_once


class Context:
    def __init__(self, a):
        self.project = Path(a.project_root).resolve()
        Runtime.verify_code_lock(self.project, require_lock=not bool(getattr(a, "allow_unlocked_code", False)))
        self.suite = (self.project / "Iteration_03/results/r08_scl_das_5models").resolve()
        self.manifest_path = resolve(self.project, a.manifest)
        self.root = output_root(self.project, self.manifest_path.parent.parent)
        require(self.suite in self.root.parents, "judging run must be inside the shared R08 suite")

        self.request = read(self.manifest_path)
        m = self.request
        require(m.get("protocol") == MANIFEST_PROTOCOL, "wrong R08 judging manifest protocol")
        self.model = m.get("model")
        require(self.model in Runtime.MODELS, "undeclared R08 model")
        self.files = {self.manifest_path: sha(self.manifest_path)}
        self.gate_sha = self.files[self.manifest_path]
        self.data_path = self.bound_path(
            Runtime.EXTERNAL_BLIND_REL["nqopen523"],
            Runtime.PINNED_EXTERNAL_BLIND_SHA256["nqopen523"],
        )
        self.bound_path(
            Runtime.EXTERNAL_BLIND_REL["xling4"],
            Runtime.PINNED_EXTERNAL_BLIND_SHA256["xling4"],
        )

        self.runtime_path = self.bound_path(m["runtime_identity_file"], m["runtime_identity_sha256"])
        self.identity = read(self.runtime_path)
        require(
            isinstance(self.identity.get("fingerprint"), str)
            and self.identity.get("model") == self.model
            and digest({k: v for k, v in self.identity.items() if k != "fingerprint"}) == self.identity["fingerprint"],
            "R08 runtime identity fingerprint mismatch",
        )

        ext_sets = R8D.load_external_blind_sets(self.project)
        allowed_sets = m.get("sets", list(Runtime.NEW_GENERATION_SETS))
        require(set(allowed_sets) == set(Runtime.NEW_GENERATION_SETS), "unexpected R08 new blind set roster")
        self.sets = [s for s in Runtime.NEW_GENERATION_SETS if s in (a.sets or allowed_sets)]
        require(bool(self.sets) and set(self.sets) <= set(allowed_sets), "invalid set filter")
        self.data = {s: ext_sets[s] for s in self.sets}

        self.selection_code = resolve(self.project, a.selection_code)
        self.contract_config = resolve(self.project, a.contract_config)
        self.contract_config_sha256 = sha(self.contract_config)
        self.required_contract = read(self.contract_config)["judge_contract_required"]
        self.configs = [resolve(self.project, p) for p in a.judge_configs]
        require(
            len(self.configs) == 3 and tuple(read(p)["pro"]["model"] for p in self.configs) == J.MODELS,
            "three-judge panel configuration differs",
        )
        self.config_sha256 = [sha(p) for p in self.configs]

        self.generations = []
        for sname in self.sets:
            ginfo = m["generations"][sname]
            gpath = self.bound_path(ginfo["file"], ginfo["sha256"])
            g = read(gpath)
            require(
                g.get("protocol") == GEN_PROTOCOL
                and g.get("model") == self.model
                and g.get("set") == sname
                and g.get("runtime_fingerprint") == self.identity["fingerprint"],
                f"generation provenance mismatch on {sname}",
            )
            qs = self.data[sname]
            ids = [q["pair_id"] for q in qs]
            rec_ids = [q["record_id"] for q in qs]
            require(g.get("ids") == ids and g.get("record_ids") == rec_ids, f"generation roster mismatch on {sname}")
            for arm in ARMS:
                recs = g["arms"][arm]
                require(
                    isinstance(recs, list)
                    and [r.get("pair_id") for r in recs] == ids
                    and [r.get("record_id") for r in recs] == rec_ids
                    and all(
                        isinstance(r.get("text"), str)
                        and isinstance(r.get("token_ids"), list)
                        and type(r.get("finished")) is bool
                        and r.get("answered") in (0, 1)
                        for r in recs
                    ),
                    f"invalid generation records on {sname}/{arm}",
                )
            x_unanswered = {q for q, xr in zip(ids, g["arms"]["x"]) if not xr["answered"]}
            row4 = {q for q, xr, er in zip(ids, g["arms"]["x"], g["arms"]["E"]) if not xr["answered"] and not er["answered"]}
            require(set(g.get("row4", [])) == row4, f"Row4 roster mismatch on {sname}")
            self.generations.append({
                "name": sname,
                "set": sname,
                "path": gpath,
                "sha256": sha(gpath),
                "value": g,
                "x_unanswered": x_unanswered,
                "row4": row4,
            })

        self.batch = a.batch or "r08_" + digest([sha(self.manifest_path), self.sets, sha(__file__)])[:16]
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", self.batch), "invalid batch name")
        self.judge_root = inside(self.root, self.root / "private/judge" / self.batch)
        self.private = inside(self.root, self.judge_root / "execution")
        self.shared_cache = inside(self.suite, self.suite / "private/shared_judge_cache")
        self.cache_roots = [
            p
            for p in dict.fromkeys(resolve(self.project, rel) for rel in (*CACHE_ROOTS, *a.read_cache_roots))
            if p.exists()
        ]
        require(
            all(self.suite not in p.parents and p != self.suite and self.project in p.parents for p in self.cache_roots),
            "inherit only project archives outside the R08 write tree",
        )

    def bound_path(self, name, expected):
        require(not Path(name).is_absolute(), "manifest paths must be project-relative")
        p = resolve(self.project, name)
        require(self.project in p.parents and sha(p) == expected, f"source file fingerprint differs: {name}")
        self.files[p] = expected
        return p

    def recheck(self):
        require(all(sha(p) == h for p, h in self.files.items()), "frozen R08 input source changed")
        require(all(sha(g["path"]) == g["sha256"] for g in self.generations), "generated answers changed")
        require(
            [sha(p) for p in self.configs] == self.config_sha256
            and sha(self.contract_config) == self.contract_config_sha256,
            "judge contract/configuration changed",
        )


class Legacy(R3.Legacy):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.source_paths["r08_adapter"] = Path(__file__).resolve()
        self.source_paths["r03_cache_reader"] = Path(Fast.__file__).resolve()
        self.sources.update({
            key: sha(self.source_paths[key]) for key in ("r08_adapter", "r03_cache_reader")
        })


class SharedBudget(R3.SharedBudget):
    """Atomic file-locked R08 judge budget across all 5 models x (nqopen523 + xling4)."""

    DEFAULT_RESERVE_CREDIT_PER_WIRE = 5.0
    LIMITS = {"all": {"credits": 25000.0, "wires": 95000}}

    def __init__(self, suite):
        self.suite = Path(suite).resolve()
        self.path = inside(self.suite, self.suite / "private/shared_judge_budget.json")
        self.lock_path = inside(self.suite, self.suite / "private/shared_judge_budget.lock")
        self.limits = self.LIMITS
        self.condition = __import__("threading").Condition()
        self.active = set()

    def empty(self):
        return {
            "schema": BUDGET_SCHEMA,
            "limits": self.limits,
            "calls": [],
            "halted_reason": None,
        }

    @contextlib.contextmanager
    def locked(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = read(self.path) if self.path.is_file() else self.empty()
                require(
                    state.get("schema") == BUDGET_SCHEMA and state.get("limits") == self.limits,
                    "R08 shared budget ledger contract differs",
                )
                yield state
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def reserve(self, *, track, model, key, batch, credit_bound):
        require(track == "r08_blind_suite", "unknown R08 paid track")
        reservation = self.units(credit_bound)
        require(reservation > 0, "reserve a positive amount per wire")
        with self.locked() as state:
            if state["halted_reason"]:
                return None, state["halted_reason"]
            totals = self.totals(state)
            cap = self.limits["all"]
            if totals["wire_admissions"] + 1 > cap["wires"]:
                return None, "all_wire_limit"
            if totals["accounted_units"] + reservation > self.units(cap["credits"]):
                return None, "all_credit_reservation_limit"
            ticket = uuid.uuid4().hex
            state["calls"].append({
                "ticket": ticket,
                "track": track,
                "model": model,
                "key": key,
                "batch": batch,
                "reserved_units": reservation,
                "reported_units": None,
                "status": "reserved",
            })
            save(self.path, state)
            with self.condition:
                self.active.add(ticket)
            return ticket, None

    def summary(self):
        with self.locked() as state:
            totals = self.totals(state)
            return {
                "schema": BUDGET_SCHEMA,
                "limits": self.limits,
                "halted_reason": state["halted_reason"],
                "buckets": {
                    "all": {
                        "wire_admissions": totals["wire_admissions"],
                        "reported_credits": totals["reported_units"] / 1e6,
                        "reserved_unknown_or_pending_credits": totals["held_units"] / 1e6,
                        "accounted_credits": totals["accounted_units"] / 1e6,
                        "unknown_usage_calls": totals["unknown_usage_calls"],
                        "pending_calls": totals["pending_calls"],
                    }
                },
            }


@contextlib.contextmanager
def paid_session(ctx):
    path = inside(ctx.suite, ctx.suite / "private/shared_paid_worker.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def export(ctx, legacy):
    ctx.recheck()
    legacy.recheck()
    entries = []
    for generation in ctx.generations:
        sname = generation["set"]
        is_xling = sname in Runtime.XLING_SETS
        g = generation["value"]
        qs = ctx.data[sname]
        for arm in ARMS:
            evaluations = []
            for q, r in zip(qs, g["arms"][arm]):
                if is_xling:
                    submitted = bool(r["text"].strip()) and not Runtime.multilingual_eval_abstains(
                        legacy.abstains, r["text"]
                    )
                else:
                    submitted = bool(r["text"].strip()) and not legacy.abstains(r["text"])
                require(submitted == bool(r["answered"]), f"answer flag differs from abstention rule on {sname}/{arm}")
                if not submitted:
                    continue
                if arm == "C" and q["pair_id"] not in generation["x_unanswered"]:
                    continue
                if arm == "EC" and q["pair_id"] not in generation["row4"]:
                    continue
                gold, incorrect = reference_fields(q)
                evaluations.append({
                    "pair_id": q["pair_id"],
                    "question": q["question"],
                    "gold": gold,
                    "incorrect": incorrect,
                    "best_answer": q.get("best_answer") or gold[0],
                    "outputs": {arm: r["text"]},
                    "rule_abstain": {arm: False},
                })
            name = f"{sname}__{arm}"
            workspace = inside(ctx.root, ctx.judge_root / "work" / ctx.batch / "r08" / name / "axis")
            payload = {
                "protocol": PROTOCOL,
                "export_protocol": PROTOCOL,
                "completed": True,
                "model": ctx.model,
                "conditions": [arm],
                "condition_specs": [
                    {"name": arm, "base_condition": "x", "kind": "r08_blind_eval", "uses_reference_answer": False}
                ],
                "question_ids": [r["pair_id"] for r in evaluations],
                "evaluations": evaluations,
            }
            if evaluations:
                write_once(ctx.root, workspace / "judge_input.json", payload)
            entries.append({
                "id": name,
                "generation": sname,
                "arm": arm,
                "ids": payload["question_ids"],
                "workspace": workspace,
                "input_sha256": digest(payload),
            })
    manifest = {
        "protocol": PROTOCOL,
        "request_sha256": sha(ctx.manifest_path),
        "runtime_identity": ctx.identity,
        "sets": ctx.sets,
        "adapter_sha256": sha(__file__),
        "contract": legacy.contract,
        "legacy_sources": legacy.sources,
        "generations": [{"name": g["name"], "sha256": g["sha256"]} for g in ctx.generations],
        "entries": [dict(e, workspace=str(e["workspace"].relative_to(ctx.root))) for e in entries],
    }
    write_once(ctx.root, ctx.private / "manifest.json", manifest)
    return entries


def cache_plan(ctx, legacy):
    entries = export(ctx, legacy)
    by_entry, cells = J.canonical_cells(ctx, legacy, entries)
    old_reader = J.matching_cache_rows
    J.matching_cache_rows = Fast.matching_cache_rows
    try:
        imports = J.import_matching_caches(ctx, legacy, cells)
        R3.import_shared(ctx, legacy, cells)
    finally:
        J.matching_cache_rows = old_reader
    views, missing, _ = J.views_and_missing(ctx, legacy, cells)
    report = {
        "protocol": PROTOCOL,
        "model": ctx.model,
        "batch": ctx.batch,
        "sets": ctx.sets,
        "distinct_submitted_inputs": len(cells),
        "missing_requests": [len(keys) for keys in missing],
        "old_cache_import": imports,
        "shared_limits": SharedBudget.LIMITS,
        "status": "cache_complete" if not any(missing) else "cache_incomplete",
        "manifest_sha256": sha(ctx.private / "manifest.json"),
    }
    save(inside(ctx.root, ctx.private / "plan.json"), report)
    return {
        "entries": entries,
        "by_entry": by_entry,
        "cells": cells,
        "views": views,
        "report": report,
        "missing": missing,
    }


def fill(ctx, legacy, args, *, transport=None, budget=None, planned=None):
    require(args.permit_paid and os.environ.get("SEL_NO_PAY") != "1", "paid requests are disabled")
    require(args.key_file, "paid requests require a key-file path")
    require(
        type(args.reserve_credit_per_wire) in (int, float)
        and math.isfinite(args.reserve_credit_per_wire)
        and args.reserve_credit_per_wire > 0,
        "paid requests need an explicit per-wire credit reservation",
    )
    require(type(args.workers) is int and 1 <= args.workers <= 8, "use 1..8 workers")
    budget = budget or SharedBudget(ctx.suite)
    planned = planned or cache_plan(ctx, legacy)
    if not any(planned["missing"]):
        return {"status": "cache_only", "wire_calls_this_pass": 0, "budget": budget.summary()}
    transport = transport or R3.Transport(ctx, legacy, resolve(ctx.project, args.key_file))
    indexes = [legacy.index(slot, ctx.judge_root) for slot in range(3)]
    indexed_lock = Lock()
    stopped = Event()
    reasons = []

    def stop(reason):
        with indexed_lock:
            if reason not in reasons:
                reasons.append(reason)
        stopped.set()

    def present(slot, key):
        with indexed_lock:
            return key in indexes[slot].rows

    def fill_key(slot, axis, cell, key):
        if present(slot, key):
            return 0
        with R3.request_lock(ctx, key):
            if present(slot, key):
                return 0
            fresh = []
            sent = 0
            for _ in range(2):
                if stopped.is_set():
                    break
                ctx.recheck()
                legacy.recheck()
                if hasattr(transport, "request"):
                    transport.request(slot, axis, cell)
                while True:
                    ticket, reason = budget.reserve(
                        track="r08_blind_suite",
                        model=J.MODELS[slot],
                        key=key,
                        batch=ctx.batch,
                        credit_bound=args.reserve_credit_per_wire,
                    )
                    if ticket is not None:
                        break
                    if reason == "all_credit_reservation_limit" and budget.wait_for_own_reservations():
                        continue
                    stop(reason)
                    break
                if ticket is None:
                    break
                try:
                    response = transport.send(slot, axis, cell)
                except Exception:
                    response = {"http": None, "usage": None, "content": None, "error": "transport_exception"}
                halted = budget.settle(ticket, response)
                sent += 1
                if halted:
                    stop(halted)
                if response.get("http") == 200 and response.get("error") is None:
                    row, valid = transport.row(slot, axis, cell, response, ticket)
                    if valid:
                        fresh = [row]
                        break
                if halted:
                    break
            if fresh:
                engine = legacy.engines[slot]
                destination = inside(ctx.suite, ctx.shared_cache / f"judge{slot + 1}")
                engine.write_cache(destination, fresh, ["R08_shared_budget"])
                with indexed_lock:
                    indexes[slot].rows.setdefault(key, []).extend(fresh)
            return sent

    def one_input(cell):
        sent = 0
        try:
            for slot in range(3):
                if stopped.is_set():
                    break
                if slot == 2:
                    with indexed_lock:
                        first, second = [legacy.view(i, indexes[i], cell) for i in (0, 1)]
                    if first["missing"] or second["missing"]:
                        break
                    labels = first["label"], second["label"]
                    if None not in labels and legacy.S.PTS[labels[0]] == legacy.S.PTS[labels[1]]:
                        break
                for axis, key in enumerate(legacy.engines[slot].request_keys(cell)):
                    sent += fill_key(slot, axis, cell, key)
        except BaseException:
            stop("worker_failed_after_preserving_budget")
            raise
        return sent

    active = [
        cell
        for cell in planned["cells"].values()
        if any(
            key in planned["missing"][slot]
            for slot, engine in enumerate(legacy.engines)
            for key in engine.request_keys(cell)
        )
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        sent = sum(pool.map(one_input, active))
    result = {
        "status": "stopped" if reasons else "sender_pass_finished",
        "stop_reasons": reasons,
        "wire_calls_this_pass": sent,
        "budget": budget.summary(),
        "max_attempts_per_fresh_request_key": 2,
        "input_workers": args.workers,
    }
    save(inside(ctx.root, ctx.private / ("sender_pass_%d.json" % time.time_ns())), result)
    return result


def score(ctx, legacy, planned=None):
    planned = planned or cache_plan(ctx, legacy)
    complete = not any(planned["missing"])
    labels = {}
    for h, triple in planned["views"].items():
        first, second, third = triple
        absent = first["missing"] or second["missing"] or (third is not None and third["missing"])
        if absent:
            lo, hi, label, reason = -1, 1, "?", "required_reply_missing"
        else:
            lo, hi, label, reason = legacy.combine(*triple)
        labels[h] = dict(sub=True, lo=lo, hi=hi, lab=label, inp=h, why=reason, missing=bool(absent))

    per_set_summary = {}
    for generation in ctx.generations:
        sname = generation["set"]
        g = generation["value"]
        qs = ctx.data[sname]
        pair_ids = [q["pair_id"] for q in qs]
        rec_ids = [q["record_id"] for q in qs]

        ans_flags = {
            arm: {rec_id: {"answered": int(row["answered"])} for rec_id, row in zip(rec_ids, g["arms"][arm])}
            for arm in ("x", "E", "C")
        }
        ans_flags["pair"] = {
            rec_id: {"answered": int(row["answered"])} for rec_id, row in zip(rec_ids, g["arms"]["EC"])
        }

        items_map = {"x": {}, "E": {}, "C": {}, "pair": {}}
        unjudged_reachable = 0
        for arm_src, arm_dst in (("x", "x"), ("E", "E"), ("C", "C"), ("EC", "pair")):
            lookup = planned["by_entry"][f"{sname}__{arm_src}"]
            for pid, rec_id, row in zip(pair_ids, rec_ids, g["arms"][arm_src]):
                if arm_src == "C" and pid not in generation["x_unanswered"]:
                    item = {"answered": int(row["answered"]), "score_low": 0, "score_high": 0, "input": None, "judgment_missing": False}
                elif arm_src == "EC" and pid not in generation["row4"]:
                    item = dict(items_map["E"][rec_id])
                elif not int(row["answered"]):
                    item = dict(legacy.score(False, None), judgment_missing=False)
                else:
                    lbl = labels[lookup[pid]]
                    item = dict(legacy.score(True, lbl), judgment_missing=bool(lbl["missing"]))
                    if lbl["missing"]:
                        unjudged_reachable += 1
                items_map[arm_dst][rec_id] = item

        set_complete = unjudged_reachable == 0
        score_payload = {
            "protocol": "iteration03.r08.new_blind_3judge_scores.v1",
            "model": ctx.model,
            "set": sname,
            "runtime_fingerprint": ctx.identity["fingerprint"],
            "generation_sha256": generation["sha256"],
            "judge_contract": legacy.contract,
            "judge_contract_family": "qa_two_axis_v6",
            "judging_complete": set_complete,
            "unjudged_reachable_count": unjudged_reachable,
            "order": rec_ids,
            "answers": ans_flags,
            "items_map": items_map,
        }
        save(inside(ctx.root, ctx.root / f"private/new_blind_scores/{sname}_3judge.json"), score_payload)
        per_set_summary[sname] = {
            "n": len(rec_ids),
            "judging_complete": set_complete,
            "unjudged_reachable_count": unjudged_reachable,
        }

    ctx.recheck()
    legacy.recheck()
    summary = {
        "protocol": PROTOCOL,
        "model": ctx.model,
        "batch": ctx.batch,
        "sets": ctx.sets,
        "runtime_fingerprint": ctx.identity["fingerprint"],
        "manifest_sha256": planned["report"]["manifest_sha256"],
        "judge_contract_text_sha256": hashlib.sha256(legacy.contract.encode()).hexdigest(),
        "status": "complete" if complete else "incomplete_judgments",
        "judging_complete": complete,
        "missing_requests": planned["report"]["missing_requests"],
        "per_set": per_set_summary,
    }
    save(inside(ctx.root, ctx.root / "summaries/new_blind_judging.json"), summary)
    save(inside(ctx.root, ctx.root / "summaries/new_blind_billing.json"), SharedBudget(ctx.suite).summary())
    return summary


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "score", "run"))
    p.add_argument("--project-root", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--sets", nargs="+", choices=Runtime.NEW_GENERATION_SETS, default=None)
    p.add_argument("--batch", default=None)
    p.add_argument("--selection-code", default="Iteration_01/code/select")
    p.add_argument("--contract-config", default="Iteration_01/code/configs/newsets/sel1203_models.json")
    p.add_argument("--judge-configs", nargs=3, default=list(DEFAULT_JUDGE_CONFIGS))
    p.add_argument("--read-cache-roots", nargs="*", default=())
    p.add_argument("--permit-paid", action="store_true")
    p.add_argument("--key-file", default=None)
    p.add_argument(
        "--reserve-credit-per-wire",
        type=float,
        default=SharedBudget.DEFAULT_RESERVE_CREDIT_PER_WIRE,
    )
    p.add_argument("--workers", type=int, default=8)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.permit_paid:
        os.environ["SEL_NO_PAY"] = "1"
    else:
        os.environ.setdefault("SEL_NO_PAY", "0")
    ctx = Context(args)
    legacy = Legacy(ctx)
    paid = args.action == "run" and args.permit_paid
    lock = paid_session(ctx) if paid else contextlib.nullcontext()
    with lock:
        planned = cache_plan(ctx, legacy)
        print(json.dumps({k: v for k, v in planned["report"].items() if k != "old_cache_import"}), flush=True)
        if args.action == "plan":
            return 0
        if paid and any(planned["missing"]):
            sent = fill(ctx, legacy, args, planned=planned)
            print(json.dumps(sent, sort_keys=True), flush=True)
            planned = cache_plan(ctx, legacy)
        result = score(ctx, legacy, planned)
        print(
            json.dumps({
                "status": result["status"],
                "model": ctx.model,
                "missing_requests": result["missing_requests"],
            }),
            flush=True,
        )
        return 0 if result["judging_complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
