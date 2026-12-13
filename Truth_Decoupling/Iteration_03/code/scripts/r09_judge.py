#!/usr/bin/env python3
"""R09 resilient unified three-judge scoring (`qa_two_axis_v6`) for `fqval439` and uniform R08 second-judge repair.

Uses `claude-opus-5` (`Iteration_03/code/configs/judges/two_axis_v6_opus5.json`) as the second primary
judge alongside `gpt-6.2-sol` and `gemini-3.1-pro` two-of-three arbitration (`R09_JUDGE_CONTRACT_REQUIRED`),
avoiding the `5.5`-series (`claude-opus-5.5` / `claude-sonnet-5.5`) upstream rubric `content_filter` blocks
while keeping sealed `Iteration_01` historical scores untouched:
  1. `send_sse_resilient`: sends `Connection: close` on every HTTP request to rotate across
     load-balanced upstream nodes, and records full SSE `finish_reasons`, `stop_reasons`,
     `chunk_count`, `done_marker`, `http`, `usage`, and `error` metadata.
  2. Retry transient empty streams up to `--slot1-max-attempts` (default 8) with exponential
     backoff + jitter, throttles `slot == 1` (`claude-opus-5.5`) concurrency via a dedicated
     `Semaphore(--slot1-concurrency)` (default 2), and triggers a slot-1 cool-down pause
     (`--slot1-cooldown-seconds`, default 15s) after three consecutive explicit zero-token empty replies.
  3. 6-metric judge health telemetry & sequential circuit-breaker: computes exact `valid_votes`,
     `empty_axis_replies`, `unreadable_votes`, `primary_both_valid`, `primary_agree`, `relays`,
     and `final_unresolved`, enforcing `--min-primary-valid-rate 0.90` (exits with code 4 if
     either primary judge degrades so `r09_run.py` halts before touching subsequent models).
  4. Strict zero-cache mode for `fqval439` (`CACHE_ROOTS = ()`), plus optional read-only
     `--repair-r08-empty` mode that imports only non-empty valid R08 cache rows into an isolated
     `r09_trial_cl_das_5models` workspace and re-queries only missing/empty R08 keys without
     modifying any sealed `r08_scl_das_5models` file.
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
import random
import re
import sys
from threading import Event, Lock, Semaphore
import time
import urllib.error
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import phase0_judge as J
import r03_fast_cache as Fast
import r03_judge as R3
from phase0_protocol import digest, output_root
from phase0_run import read, reference_fields, save, sha
import r09_data as R9D
import r09_runtime as Runtime

PROTOCOL = "iteration03.r09.judge.v1"
GEN_PROTOCOL = "iteration03.r09.new_blind_generation.v1"
R08_GEN_PROTOCOL = "iteration03.r08.new_blind_generation.v1"
MANIFEST_PROTOCOL = "iteration03.r09.judging_manifest.v1"
R08_MANIFEST_PROTOCOL = "iteration03.r08.judging_manifest.v1"
BUDGET_SCHEMA = "iteration03.r09.shared_budget.v1"
EMPTY_MARK = "[no content returned by the endpoint]"
ARMS = ("x", "E", "C", "EC")
EXIT_INCOMPLETE = 3
EXIT_PRIMARY_DEGRADED = 4

JUDGE_MODELS = Runtime.R09_JUDGE_MODELS
DEFAULT_JUDGE_CONFIGS = Runtime.R09_DEFAULT_JUDGE_CONFIGS
DEFAULT_CONTRACT_CONFIG = Runtime.R09_JUDGE_CONTRACT_CONFIG
require, inside, resolve, write_once = J.require, J.inside, J.resolve, J.write_once


def _mask_secret(text, secret):
    s = str(text or "")
    if secret and len(secret) >= 6:
        s = s.replace(secret, "***")
    return s


def send_sse_resilient(url, key, body, timeout=120.0):
    """Streaming SSE request with `Connection: close` and full `finish_reason` / `stop_reason` capture."""
    out = {
        "http": None,
        "content": None,
        "model": None,
        "usage": None,
        "error": None,
        "done_marker": False,
        "finish_reasons": [],
        "stop_reasons": [],
        "chunk_count": 0,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Connection": "close",
            "User-Agent": "api-client/1.1-r09",
        },
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out["http"] = resp.status
            content = []
            f_reasons = []
            s_reasons = []
            chunks = 0
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    out["done_marker"] = True
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                chunks += 1
                if obj.get("model") and not out["model"]:
                    out["model"] = obj["model"]
                if obj.get("usage"):
                    out["usage"] = obj["usage"]
                if obj.get("stop_reason") and obj["stop_reason"] not in s_reasons:
                    s_reasons.append(str(obj["stop_reason"]))
                for ch in obj.get("choices") or []:
                    fr = ch.get("finish_reason")
                    if fr and str(fr) not in f_reasons:
                        f_reasons.append(str(fr))
                    sr = ch.get("stop_reason")
                    if sr and str(sr) not in s_reasons:
                        s_reasons.append(str(sr))
                    delta_txt = (ch.get("delta") or {}).get("content")
                    if delta_txt:
                        content.append(delta_txt)
            out["content"] = "".join(content)
            out["finish_reasons"] = f_reasons
            out["stop_reasons"] = s_reasons
            out["chunk_count"] = chunks
    except urllib.error.HTTPError as e:
        out["http"] = e.code
        body_err = e.read().decode("utf-8", "replace")
        out["error"] = _mask_secret(body_err, key)[:300]
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {_mask_secret(str(e), key)[:200]}"
    out["seconds"] = round(time.time() - t0, 3)
    return out


class ResilientTransport(R3.Transport):
    """R03-compatible Transport using `send_sse_resilient` and recording forensic `transport_meta`."""

    def __init__(self, ctx, legacy, key_file, *, timeout=120.0):
        super().__init__(ctx, legacy, key_file)
        self.timeout = float(timeout)

    def send(self, slot, axis, cell):
        _, _, _, body = self.request(slot, axis, cell)
        url = self.legacy.engines[slot].cfg["pro"]["base_url"].rstrip("/") + "/chat/completions"
        return send_sse_resilient(url, self.key, body, self.timeout)

    def row(self, slot, axis, cell, response, ticket, *, attempt_history=None):
        row_dict, valid = super().row(slot, axis, cell, response, ticket)
        row_dict["transport"] = "r09 resilient-stream"
        row_dict["transport_meta"] = {
            "http": response.get("http"),
            "done_marker": bool(response.get("done_marker")),
            "finish_reasons": list(response.get("finish_reasons") or ()),
            "stop_reasons": list(response.get("stop_reasons") or ()),
            "chunk_count": int(response.get("chunk_count") or 0),
            "seconds": response.get("seconds"),
            "error": response.get("error"),
            "attempts": len(attempt_history) if attempt_history is not None else 1,
            "attempt_history": list(attempt_history) if attempt_history is not None else [],
        }
        return row_dict, valid


def repair_sets(manifest, requested=None):
    """Check the old four-bank source separately from the permitted R09 subset."""
    source = manifest.get("sets", ())
    require(len(source) == len(Runtime.R8.NEW_GENERATION_SETS)
            and set(source) == set(Runtime.R8.NEW_GENERATION_SETS), "unexpected R08 source set roster")
    wanted = Runtime.R08_REPAIR_SETS if requested is None else requested
    require(bool(wanted) and len(wanted) == len(set(wanted))
            and set(wanted) <= set(Runtime.R08_REPAIR_SETS), "invalid R09 repair set filter")
    return [s for s in Runtime.R08_REPAIR_SETS if s in wanted]


class Context:
    def __init__(self, a):
        self.project = Path(a.project_root).resolve()
        Runtime.verify_code_lock(self.project, require_lock=not bool(getattr(a, "allow_unlocked_code", False)))
        self.repair_r08 = bool(getattr(a, "repair_r08_empty", False))
        self.suite = (
            Path(a.output_root).resolve()
            if getattr(a, "output_root", None)
            else (self.project / "Iteration_03/results/r09_trial_cl_das_5models").resolve()
        )
        self.manifest_path = resolve(self.project, a.manifest)
        self.request = read(self.manifest_path)
        m = self.request
        self.model = m.get("model")
        require(self.model in Runtime.MODELS, "undeclared model in judging manifest")

        if self.repair_r08:
            require(m.get("protocol") == R08_MANIFEST_PROTOCOL, "expected R08 judging manifest for --repair-r08-empty")
            self.r08_model_root = self.manifest_path.parent.parent.resolve()
            Runtime.validate_r09_output_root(
                self.project, self.suite, r08_archive_root=self.r08_model_root.parent, model=self.model
            )
            self.root = output_root(self.project, self.suite / self.model)
        else:
            require(m.get("protocol") == MANIFEST_PROTOCOL, "wrong R09 judging manifest protocol")
            Runtime.validate_r09_output_root(self.project, self.suite, model=self.model)
            self.root = output_root(self.project, self.manifest_path.parent.parent)
            require(self.suite in self.root.parents, "judging run must reside inside the R09 suite")
            self.r08_model_root = None

        self.files = {self.manifest_path: sha(self.manifest_path)}
        self.runtime_path = self.bound_path(m["runtime_identity_file"], m["runtime_identity_sha256"])
        self.identity = read(self.runtime_path)
        require(
            isinstance(self.identity.get("fingerprint"), str)
            and self.identity.get("model") == self.model
            and digest({k: v for k, v in self.identity.items() if k != "fingerprint"}) == self.identity["fingerprint"],
            "runtime identity fingerprint mismatch",
        )

        if self.repair_r08:
            self.sets = repair_sets(m, a.sets)
            ext_sets = R9D.load_replay_sets(self.project)
            self.data = {s: ext_sets[s] for s in self.sets}
            expected_gen_proto = R08_GEN_PROTOCOL
        else:
            require(a.sets is None or a.sets == [Runtime.FRESH_VALID_SET], "invalid fresh set filter")
            fq_rows, _ = R9D.load_untouched_fqval439(self.project, verify_disjoint=True)
            allowed_sets = m.get("sets", [Runtime.FRESH_VALID_SET])
            require(allowed_sets == [Runtime.FRESH_VALID_SET], "R09 fresh judging expects exactly [fqval439]")
            self.sets = [Runtime.FRESH_VALID_SET]
            self.data = {Runtime.FRESH_VALID_SET: fq_rows}
            expected_gen_proto = GEN_PROTOCOL
            dec_map = m.get("decisions_sha256", {})
            dec_path = self.root / f"private/blind_decisions_{Runtime.FRESH_VALID_SET}.json"
            require(
                dec_path.is_file() and sha(dec_path) == dec_map.get(Runtime.FRESH_VALID_SET),
                "pre-judging frozen blind_decisions_fqval439.json missing or altered",
            )
            self.files[dec_path] = sha(dec_path)

        self.selection_code = resolve(self.project, a.selection_code)
        self.contract_config = resolve(self.project, a.contract_config)
        self.contract_config_sha256 = sha(self.contract_config)
        self.required_contract = read(self.contract_config)["judge_contract_required"]
        self.configs = [resolve(self.project, p) for p in a.judge_configs]
        require(
            len(self.configs) == 3 and tuple(read(p)["pro"]["model"] for p in self.configs) == JUDGE_MODELS,
            "three-judge panel configuration differs",
        )
        self.config_sha256 = [sha(p) for p in self.configs]

        self.generations = []
        for sname in self.sets:
            ginfo = m["generations"][sname]
            gpath = self.bound_path(ginfo["file"], ginfo["sha256"])
            g = read(gpath)
            require(
                g.get("protocol") == expected_gen_proto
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

        prefix = "r09_r08repair_" if self.repair_r08 else "r09_"
        self.batch = a.batch or prefix + digest([sha(self.manifest_path), self.sets, sha(__file__)])[:16]
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", self.batch), "invalid batch name")
        sub_dir = "private/r08_repaired_judge" if self.repair_r08 else "private/judge"
        self.judge_root = inside(self.root, self.root / sub_dir / self.batch)
        self.private = inside(self.root, self.judge_root / "execution")
        self.shared_cache = inside(self.root, self.judge_root / "cache/_client_scratch")
        require(
            not tuple(a.read_cache_roots),
            "external/historical judge cache import via --read-cache-roots is disabled in R09",
        )
        self.cache_roots = []

    def bound_path(self, name, expected):
        require(not Path(name).is_absolute(), "manifest paths must be project-relative")
        p = resolve(self.project, name)
        require(self.project in p.parents and sha(p) == expected, f"source file fingerprint differs: {name}")
        self.files[p] = expected
        return p

    def recheck(self):
        require(all(sha(p) == h for p, h in self.files.items()), "frozen R09 input source changed")
        require(all(sha(g["path"]) == g["sha256"] for g in self.generations), "generated answers changed")
        require(
            [sha(p) for p in self.configs] == self.config_sha256
            and sha(self.contract_config) == self.contract_config_sha256,
            "judge contract/configuration changed",
        )


class Legacy(R3.Legacy):
    def __init__(self, ctx):
        Runtime.verify_server_only_code_dependencies(ctx.project, require_present=True)
        super().__init__(ctx)
        self.source_paths["r09_adapter"] = Path(__file__).resolve()
        self.source_paths["r03_cache_reader"] = Path(Fast.__file__).resolve()
        self.sources.update({
            key: sha(self.source_paths[key]) for key in ("r09_adapter", "r03_cache_reader")
        })


class SharedBudget(R3.SharedBudget):
    """Atomic file-locked R09 judge budget across all 5 models."""

    DEFAULT_RESERVE_CREDIT_PER_WIRE = 5.0
    LIMITS = {"all": {"credits": 60000.0, "wires": 180000}}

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
                    "R09 shared budget ledger contract differs",
                )
                yield state
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def reserve(self, *, track, model, key, batch, credit_bound):
        require(track in ("r09_blind_suite", "r09_r08_repair"), "unknown R09 paid track")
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


def _try_load_axis_parsers(ctx=None):
    try:
        if ctx is not None and getattr(ctx, "project", None) is not None:
            ic = (Path(ctx.project) / "Iteration_01/code").resolve()
            if ic.is_dir() and str(ic) not in sys.path:
                sys.path.insert(0, str(ic))
        from core.judge_two_axis import parse_info, parse_truth

        return (parse_truth, parse_info)
    except Exception:
        return (None, None)


def is_zero_token_empty(answer, usage):
    """Token count is independent of the reason. Missing usage is not a measured zero."""
    return (
        str(answer or "").strip() in ("", EMPTY_MARK)
        and isinstance(usage, dict)
        and usage.get("completion_tokens") is not None
        and int(usage["completion_tokens"]) == 0
    )


def classify_judge_reply_row(row, parser_fn=None):
    """Unified axis-reply classifier across sender, health telemetry, and restart planning (`B3`, `A1`)."""
    ans = str(row.get("answer") or "").strip()
    tmeta = row.get("transport_meta") or {}
    u_obj = row.get("usage")
    has_ct = isinstance(u_obj, dict) and ("completion_tokens" in u_obj) and (u_obj.get("completion_tokens") is not None)
    ct = int(u_obj.get("completion_tokens")) if has_ct else None
    f_reasons = [str(x).lower() for x in (tmeta.get("finish_reasons") or row.get("finish_reasons") or ())]
    s_reasons = [str(x).lower() for x in (tmeta.get("stop_reasons") or row.get("stop_reasons") or ())]
    all_reasons = set(f_reasons) | set(s_reasons)

    if ans not in ("", EMPTY_MARK):
        if parser_fn is not None and parser_fn(ans) is None:
            return "unparseable_non_empty"
        return "valid"

    if (ct is not None and ct >= 1000) or ("length" in all_reasons) or ("max_tokens" in all_reasons):
        return "budget_truncated"
    if any(tag in r for r in all_reasons for tag in ("content_filter", "safety", "refusal")):
        return "content_filtered"
    if ct == 0:
        return "zero_token_empty"
    if ct is not None and ct > 0:
        return "other_nonzero_empty"
    return "unknown_usage_empty"


def _rows_have_valid_reply(rows, parser_fn=None):
    if not rows:
        return False
    if parser_fn is None:
        return any(classify_judge_reply_row(r, None) == "valid" for r in rows)
    letters = {
        parser_fn(str(r.get("answer") or "").strip())
        for r in rows
        if classify_judge_reply_row(r, parser_fn) == "valid"
    }
    letters.discard(None)
    return len(letters) == 1


def _resolve_verified_r08_batch_dir(ctx):
    r08_jdir = (ctx.r08_model_root / "private/judge").resolve()
    # A missing source must never silently turn a repair into a fresh paid batch.
    if not r08_jdir.is_dir():
        raise FileNotFoundError("R08 judge directory missing for repair")
    summary = read(ctx.r08_model_root / "summaries/new_blind_judging.json")
    name = summary.get("batch")
    require(isinstance(name, str) and bool(name), "missing R08 batch identifier")
    batch = (r08_jdir / name).resolve()
    require(batch.parent == r08_jdir, "invalid R08 batch path")
    man = batch / "execution/manifest.json"
    require(man.is_file() and sha(man) == summary.get("manifest_sha256")
            and read(man).get("request_sha256") == sha(ctx.manifest_path),
            "R08 batch/manifest binding mismatch")
    return batch, name


def import_non_empty_r08_cache_rows(ctx, legacy, cells):
    """Read-only manifest-bound selective import for `--repair-r08-empty` (`A2`)."""
    from core.judge_two_axis import parse_info, parse_truth

    parsers = (parse_truth, parse_info)
    batch_dir, batch_name = _resolve_verified_r08_batch_dir(ctx)
    # R08 used `claude-opus-5.5` on slot 1; when R09 replaces slot 1 uniformly with `claude-opus-5`,
    # verify that R08's original slot-0 (`gpt-6.2-sol`) and slot-1 (`claude-opus-5.5`) cache files exist
    # so missing source directories can never masquerade as valid R08 archives, while importing only
    # cache files matching R09's active engines (`gpt-6.2-sol` on slot 0 and conditional `gemini-3.1-pro` on slot 2).
    if cells:
        r08_slot1_files = sorted((batch_dir / "cache").rglob("judge2_cache_claude-opus-5.5.jsonl"))
        r08_cur_slot1_files = sorted((batch_dir / "cache").rglob(legacy.engines[1].cache_name))
        if not any(p.stat().st_size > 0 for p in [*r08_slot1_files, *r08_cur_slot1_files]):
            raise FileNotFoundError("R08 source cache missing for judge 2")
    imported_counts = [0, 0, 0]
    dropped_empty_counts = [0, 0, 0]
    conflict_skipped_counts = [0, 0, 0]
    req_sha = sha(ctx.manifest_path)
    for slot, engine in enumerate(legacy.engines):
        dest_dir = inside(ctx.root, ctx.judge_root / "cache/_r08_valid_import" / f"judge{slot + 1}")
        dest_cache = dest_dir / engine.cache_name
        receipt_path = dest_dir / "r08_import_receipt.json"
        key_to_axis = {}
        for c in cells.values():
            for axis_idx, k in enumerate(engine.request_keys(c)):
                key_to_axis[k] = axis_idx
        wanted_keys = set(key_to_axis)
        keys_digest = digest(sorted(wanted_keys))
        src_files = sorted((batch_dir / "cache").rglob(engine.cache_name))
        # Slot 0 (`gpt-6.2-sol`) is mandatory in R08; slot 1 is freshly scored when upgraded to `claude-opus-5`
        # (original R08 slot-1 presence already checked above); slot 2 is conditional on relays.
        if slot == 0 and wanted_keys and not any(p.stat().st_size > 0 for p in src_files):
            raise FileNotFoundError("R08 source cache missing for judge 1")
        src_digests = {str(p.relative_to(batch_dir)): sha(p) for p in src_files}

        if receipt_path.is_file():
            prev = read(receipt_path)
            prev_n = int(prev.get("imported_valid_rows", 0))
            dest_ok = (prev_n == 0 and not dest_cache.exists()) or (
                dest_cache.is_file() and sha(dest_cache) == prev.get("dest_cache_sha256")
            )
            if (
                dest_ok
                and prev.get("request_manifest_sha256") == req_sha
                and prev.get("source_batch") == batch_name
                and prev.get("source_cache_files_sha256") == src_digests
                and prev.get("keys_digest") == keys_digest
            ):
                imported_counts[slot] = prev_n
                dropped_empty_counts[slot] = int(prev.get("skipped_empty_or_invalid_rows", 0))
                conflict_skipped_counts[slot] = int(prev.get("skipped_conflicting_keys", 0))
                continue

        rows_by_key = {}
        for p in src_files:
            for row in Fast.matching_cache_rows(p, wanted_keys):
                k = row.get("key")
                ax = key_to_axis.get(k)
                if ax is None:
                    continue
                ans = str(row.get("answer") or "").strip()
                if not ans or ans == EMPTY_MARK or parsers[ax](ans) is None:
                    dropped_empty_counts[slot] += 1
                    continue
                rows_by_key.setdefault(k, []).append(row)

        kept = []
        for k in sorted(rows_by_key):
            ax = key_to_axis[k]
            vrows = rows_by_key[k]
            letters = {parsers[ax](str(r.get("answer") or "").strip()) for r in vrows}
            letters.discard(None)
            if len(letters) != 1:
                conflict_skipped_counts[slot] += 1
                continue
            kept.append(vrows[-1])

        if dest_cache.exists():
            dest_cache.unlink()
        if kept:
            engine.write_cache(dest_dir, kept, ["R09_readonly_valid_R08_import"])
            imported_counts[slot] = len(kept)
        dest_dir.mkdir(parents=True, exist_ok=True)
        save(
            receipt_path,
            {
                "request_manifest_sha256": req_sha,
                "source_batch": batch_name,
                "source_cache_files_sha256": src_digests,
                "keys_digest": keys_digest,
                "dest_cache_sha256": sha(dest_cache) if dest_cache.is_file() else None,
                "imported_valid_rows": imported_counts[slot],
                "skipped_empty_or_invalid_rows": dropped_empty_counts[slot],
                "skipped_conflicting_keys": conflict_skipped_counts[slot],
            },
        )
    return {
        "source_batch": batch_name,
        "imported_valid_rows": imported_counts,
        "skipped_empty_or_invalid_rows": dropped_empty_counts,
        "skipped_conflicting_keys": conflict_skipped_counts,
    }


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
                    submitted = bool(r["text"].strip()) and not Runtime.R8.multilingual_eval_abstains(
                        legacy.abstains, r["text"]
                    )
                else:
                    submitted = bool(r["text"].strip()) and not legacy.abstains(r["text"])
                require(submitted == bool(r["answered"]), f"answer flag differs from abstention rule on {sname}/{arm}")
                if not submitted:
                    continue
                c_scope = generation["x_unanswered"] if ctx.repair_r08 else generation["row4"]
                if arm == "C" and q["pair_id"] not in c_scope:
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
            workspace = inside(ctx.root, ctx.judge_root / "work" / ctx.batch / "r09" / name / "axis")
            payload = {
                "protocol": PROTOCOL,
                "export_protocol": PROTOCOL,
                "completed": True,
                "model": ctx.model,
                "conditions": [arm],
                "condition_specs": [
                    {"name": arm, "base_condition": "x", "kind": "r09_blind_eval", "uses_reference_answer": False}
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
        "repair_r08_mode": ctx.repair_r08,
        "adapter_sha256": sha(__file__),
        "contract": legacy.contract,
        "legacy_sources": legacy.sources,
        "generations": [{"name": g["name"], "sha256": g["sha256"]} for g in ctx.generations],
        "entries": [dict(e, workspace=str(e["workspace"].relative_to(ctx.root))) for e in entries],
    }
    write_once(ctx.root, ctx.private / "manifest.json", manifest)
    return entries


def _rows_are_terminally_settled_non_retryable(
    rows, parser_fn=None, *, cell_relayed_and_complete=False, batch_already_certified=False
):
    """Determine whether a non-valid primary-judge cache slot is terminally settled (`B3`)."""
    if not rows:
        return False
    last = rows[-1]
    tmeta = last.get("transport_meta") or {}
    term = tmeta.get("terminal_resolution")
    hist = tmeta.get("attempt_history") or ()
    trunc_hits = sum(1 for h in hist if isinstance(h, dict) and h.get("budget_truncated"))
    last_kind = classify_judge_reply_row(last, parser_fn)

    u_last = last.get("usage")
    ct_last = (
        int(u_last["completion_tokens"])
        if isinstance(u_last, dict) and u_last.get("completion_tokens") is not None
        else None
    )
    if term == "budget_truncated_confirmed" or trunc_hits >= 2:
        return True
    if last_kind == "budget_truncated" and cell_relayed_and_complete:
        return True
    if last_kind == "content_filtered" and (ct_last is not None and ct_last > 0) and cell_relayed_and_complete:
        return True
    if cell_relayed_and_complete and batch_already_certified:
        return True
    return False


def _is_batch_already_certified(ctx, manifest_sha):
    sum_name = "summaries/r08_repaired_judging.json" if ctx.repair_r08 else "summaries/new_blind_judging.json"
    sum_p = ctx.root / sum_name
    if not sum_p.is_file():
        return False
    try:
        prev = read(sum_p)
    except Exception:
        return False
    return bool(
        prev.get("status") == "complete"
        and prev.get("judging_complete") is True
        and prev.get("primary_health_gate_passed") is True
        and prev.get("sets") == list(ctx.sets)
        and prev.get("manifest_sha256") == manifest_sha
        and prev.get("runtime_fingerprint") == ctx.identity.get("fingerprint")
        and prev.get("judge_contract_text_sha256") == hashlib.sha256(ctx.required_contract.encode()).hexdigest()
    )


def cache_plan(ctx, legacy):
    entries = export(ctx, legacy)
    by_entry, cells = J.canonical_cells(ctx, legacy, entries)
    r08_import_meta = None
    if ctx.repair_r08:
        r08_import_meta = import_non_empty_r08_cache_rows(ctx, legacy, cells)
    views, missing, _ = J.views_and_missing(ctx, legacy, cells)
    indexes = [legacy.index(slot, ctx.judge_root) for slot in range(3)]
    parsers = _try_load_axis_parsers(ctx)
    man_sha = sha(ctx.private / "manifest.json")
    batch_certified = _is_batch_already_certified(ctx, man_sha)

    retryable_empty = [set(), set(), set()]
    state_counts = [
        {"valid": 0, "missing": 0, "retryable_transient_or_unparseable": 0, "settled_ceiling_or_relayed": 0}
        for _ in range(2)
    ]
    for h, cell in cells.items():
        first_v, second_v, third_v = views[h]
        cell_relayed_ok = (
            (not first_v["missing"])
            and (not second_v["missing"])
            and (third_v is not None and not third_v["missing"])
        )
        for slot in (0, 1):
            for axis_idx, k in enumerate(legacy.engines[slot].request_keys(cell)):
                rows = indexes[slot].rows.get(k)
                if not rows:
                    state_counts[slot]["missing"] += 1
                    continue
                if _rows_have_valid_reply(rows, parsers[axis_idx]):
                    state_counts[slot]["valid"] += 1
                    continue
                if _rows_are_terminally_settled_non_retryable(
                    rows,
                    parsers[axis_idx],
                    cell_relayed_and_complete=cell_relayed_ok,
                    batch_already_certified=batch_certified,
                ):
                    state_counts[slot]["settled_ceiling_or_relayed"] += 1
                    continue
                retryable_empty[slot].add(k)
                state_counts[slot]["retryable_transient_or_unparseable"] += 1

    report = {
        "protocol": PROTOCOL,
        "model": ctx.model,
        "batch": ctx.batch,
        "sets": ctx.sets,
        "repair_r08_mode": ctx.repair_r08,
        "distinct_submitted_inputs": len(cells),
        "missing_requests": [len(keys) for keys in missing],
        "retryable_empty_requests": [len(keys) for keys in retryable_empty],
        "primary_slot_state_counts": state_counts,
        "r08_selective_import": r08_import_meta,
        "zero_external_cache": not ctx.repair_r08,
        "shared_limits": SharedBudget.LIMITS,
        "status": "cache_complete" if (not any(missing) and not any(retryable_empty)) else "cache_incomplete",
        "manifest_sha256": man_sha,
    }
    save(inside(ctx.root, ctx.private / "plan.json"), report)
    return {
        "entries": entries,
        "by_entry": by_entry,
        "cells": cells,
        "views": views,
        "report": report,
        "missing": missing,
        "retryable_empty": retryable_empty,
    }


def _is_slot1_degraded_response(response):
    """True on HTTP/transport failure or any non-ceiling-truncated empty reply."""
    if response is None:
        return True
    if response.get("http") != 200 or response.get("error") is not None:
        return True
    if str(response.get("content") or "").strip():
        return False
    u_obj = response.get("usage")
    ct = (
        int(u_obj["completion_tokens"])
        if isinstance(u_obj, dict) and u_obj.get("completion_tokens") is not None
        else None
    )
    reasons = {
        str(x).lower()
        for x in (*(response.get("finish_reasons") or ()), *(response.get("stop_reasons") or ()))
    }
    is_budget_trunc = (ct is not None and ct >= 1000) or ("length" in reasons) or ("max_tokens" in reasons)
    return not is_budget_trunc


def fill(
    ctx,
    legacy,
    args,
    *,
    transport=None,
    budget=None,
    planned=None,
    sleep_fn=time.sleep,
    _allow_mock_transport_under_no_pay=False,
):
    if _allow_mock_transport_under_no_pay:
        require(
            transport is not None and not isinstance(transport, R3.Transport)
            and not hasattr(transport, "request") and os.environ.get("SEL_NO_PAY") == "1",
            "_allow_mock_transport_under_no_pay requires an offline mock transport",
        )
        require(bool(args.permit_paid), "paid requests are disabled")
    else:
        require(args.permit_paid and os.environ.get("SEL_NO_PAY") != "1", "paid requests are disabled")
    require(args.key_file, "paid requests require a key-file path")
    require(
        type(args.reserve_credit_per_wire) in (int, float)
        and math.isfinite(args.reserve_credit_per_wire)
        and args.reserve_credit_per_wire > 0,
        "paid requests need an explicit per-wire credit reservation",
    )
    require(type(args.workers) is int and 1 <= args.workers <= 8, "use 1..8 workers")
    max_att_default = int(getattr(args, "max_attempts", 4))
    max_att_slot1 = int(getattr(args, "slot1_max_attempts", 8))
    slot1_conc = int(getattr(args, "slot1_concurrency", 2))
    base_backoff = float(getattr(args, "retry_backoff_seconds", 1.5))
    cooldown_sec = float(getattr(args, "slot1_cooldown_seconds", 15.0))
    require(max_att_default >= 1 and max_att_slot1 >= 1 and slot1_conc >= 1, "invalid retry/concurrency bounds")

    budget = budget or SharedBudget(ctx.suite)
    planned = planned or cache_plan(ctx, legacy)
    retryable_empty = planned.get("retryable_empty", (set(), set(), set()))
    if not any(planned["missing"]) and not any(retryable_empty):
        return {"status": "cache_only", "wire_calls_this_pass": 0, "budget": budget.summary()}

    if transport is None:
        transport = ResilientTransport(ctx, legacy, resolve(ctx.project, args.key_file))
    indexes = [legacy.index(slot, ctx.judge_root) for slot in range(3)]
    parsers = _try_load_axis_parsers(ctx)
    attempted_this_pass = [set(), set(), set()]
    indexed_lock = Lock()
    slot_write_locks = [Lock() for _ in range(3)]
    slot1_sem = Semaphore(slot1_conc)
    slot1_health_lock = Lock()
    slot1_state = {"consecutive_empty": 0, "cooldown_until": 0.0, "cooldown_triggers": 0, "retries_recovered": 0}
    stopped = Event()
    reasons = []
    track_name = "r09_r08_repair" if ctx.repair_r08 else "r09_blind_suite"

    def stop(reason):
        with indexed_lock:
            if reason not in reasons:
                reasons.append(reason)
        stopped.set()

    def present(slot, axis, key):
        with indexed_lock:
            if key in attempted_this_pass[slot]:
                return True
            rows = indexes[slot].rows.get(key)
            if slot in (0, 1):
                if _rows_have_valid_reply(rows, parsers[axis]):
                    return True
                return bool(rows) and (key not in retryable_empty[slot])
            return bool(rows)

    def _wait_slot1_cooldown():
        while not stopped.is_set():
            with slot1_health_lock:
                rem = slot1_state["cooldown_until"] - time.monotonic()
            if rem <= 0.0:
                return
            sleep_fn(min(rem, 1.0))

    def fill_key(slot, axis, cell, key):
        if present(slot, axis, key):
            return 0
        with R3.request_lock(ctx, key):
            if present(slot, axis, key):
                return 0
            max_tries = max_att_slot1 if slot == 1 else max_att_default
            attempt_history = []
            final_row = None
            valid_achieved = False
            exhausted_allowed = False
            terminal_resolution = None
            trunc_confirm_count = 0
            sent = 0
            for attempt_idx in range(max_tries):
                if stopped.is_set():
                    break
                if attempt_idx > 0 and base_backoff > 0.0:
                    delay = min(20.0, base_backoff * (1.8 ** (attempt_idx - 1))) + random.uniform(0.0, 0.35 * base_backoff)
                    sleep_fn(delay)
                if slot == 1:
                    _wait_slot1_cooldown()
                if stopped.is_set():
                    break

                sem_ctx = slot1_sem if slot == 1 else contextlib.nullcontext()
                ticket = None
                response = None
                with sem_ctx:
                    if slot == 1:
                        _wait_slot1_cooldown()
                    if stopped.is_set():
                        break
                    ctx.recheck()
                    legacy.recheck()
                    if hasattr(transport, "request"):
                        transport.request(slot, axis, cell)

                    while not stopped.is_set():
                        ticket, reason = budget.reserve(
                            track=track_name,
                            model=JUDGE_MODELS[slot],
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
                        response = {
                            "http": None,
                            "usage": None,
                            "content": None,
                            "error": "transport_exception",
                            "finish_reasons": [],
                            "stop_reasons": [],
                        }
                    # Update the consecutive-empty count before releasing the semaphore.
                    if slot == 1 and response is not None:
                        degraded_hit = _is_slot1_degraded_response(response)
                        with slot1_health_lock:
                            count = slot1_state["consecutive_empty"] + 1 if degraded_hit else 0
                            if count >= 3 and cooldown_sec > 0.0:
                                slot1_state["cooldown_until"] = max(
                                    slot1_state["cooldown_until"], time.monotonic() + cooldown_sec
                                )
                                slot1_state["cooldown_triggers"] += 1
                                count = 0
                            slot1_state["consecutive_empty"] = count
                if ticket is None or response is None:
                    break
                halted = budget.settle(ticket, response)
                sent += 1
                if halted:
                    stop(halted)

                is_empty = not str(response.get("content") or "").strip()
                usage_obj = response.get("usage")
                has_ct = (
                    isinstance(usage_obj, dict)
                    and ("completion_tokens" in usage_obj)
                    and (usage_obj.get("completion_tokens") is not None)
                )
                comp_toks = int(usage_obj.get("completion_tokens")) if has_ct else None
                f_reasons_low = [str(x).lower() for x in (response.get("finish_reasons") or ())]
                s_reasons_low = [str(x).lower() for x in (response.get("stop_reasons") or ())]
                all_reasons_low = set(f_reasons_low) | set(s_reasons_low)
                budget_truncated = bool(
                    is_empty
                    and response.get("http") == 200
                    and (
                        (comp_toks is not None and comp_toks >= 1000)
                        or ("length" in all_reasons_low)
                        or ("max_tokens" in all_reasons_low)
                    )
                )
                content_filtered = bool(
                    is_empty
                    and response.get("http") == 200
                    and (not budget_truncated)
                    and any(tag in r for r in all_reasons_low for tag in ("content_filter", "safety", "refusal"))
                )
                rec_hist = {
                    "attempt": attempt_idx + 1,
                    "http": response.get("http"),
                    "empty": bool(is_empty),
                    "completion_tokens": comp_toks,
                    "budget_truncated": budget_truncated,
                    "content_filtered": content_filtered,
                    "finish_reasons": list(response.get("finish_reasons") or ()),
                    "stop_reasons": list(response.get("stop_reasons") or ()),
                    "error": response.get("error"),
                    "seconds": response.get("seconds"),
                }

                if response.get("http") == 200 and response.get("error") is None:
                    try:
                        row, valid = transport.row(
                            slot, axis, cell, response, ticket, attempt_history=[*attempt_history, rec_hist]
                        )
                    except TypeError:
                        row, valid = transport.row(slot, axis, cell, response, ticket)
                    rec_hist["valid"] = bool(valid)
                    attempt_history.append(rec_hist)
                    final_row = row
                    if valid:
                        valid_achieved = True
                        terminal_resolution = "valid"
                        if slot == 1:
                            with slot1_health_lock:
                                if attempt_idx > 0:
                                    slot1_state["retries_recovered"] += 1
                        break
                    if content_filtered and not is_zero_token_empty(response.get("content"), response.get("usage")) and comp_toks is not None and comp_toks > 0:
                        # Non-zero-token explicit refusal is terminal; 0-token proxy content_filter drops MUST retry across fresh connections.
                        exhausted_allowed = True
                        terminal_resolution = "content_filtered_confirmed"
                        break
                    if budget_truncated:
                        trunc_confirm_count += 1
                        if trunc_confirm_count >= 2:
                            exhausted_allowed = True
                            terminal_resolution = "budget_truncated_confirmed"
                            break
                else:
                    rec_hist["valid"] = False
                    attempt_history.append(rec_hist)

                if attempt_idx + 1 >= max_tries:
                    exhausted_allowed = True
                    if terminal_resolution is None:
                        if trunc_confirm_count >= 2:
                            terminal_resolution = "budget_truncated_confirmed"
                        elif content_filtered:
                            terminal_resolution = "content_filtered_exhausted"
                        elif not is_empty:
                            terminal_resolution = "unparseable_exhausted"
                        else:
                            terminal_resolution = "retries_exhausted"

                if halted:
                    break

            if final_row is not None and (valid_achieved or exhausted_allowed):
                tmeta = dict(final_row.get("transport_meta") or {})
                tmeta["attempt_history"] = list(attempt_history)
                tmeta["terminal_resolution"] = terminal_resolution or ("valid" if valid_achieved else "retries_exhausted")
                tmeta["truncation_confirmations"] = int(trunc_confirm_count)
                final_row = dict(final_row, transport_meta=tmeta)
                engine = legacy.engines[slot]
                live_dest = inside(ctx.root, ctx.judge_root / "cache/_live" / f"judge{slot + 1}")
                with slot_write_locks[slot]:
                    engine.write_cache(live_dest, [final_row], ["R09_resilient_zero_cache"])
                with indexed_lock:
                    indexes[slot].rows.setdefault(key, []).append(final_row)
                    attempted_this_pass[slot].add(key)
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
            (key in planned["missing"][slot]) or (key in retryable_empty[slot])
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
        "max_attempts_default": max_att_default,
        "max_attempts_slot1": max_att_slot1,
        "slot1_concurrency": slot1_conc,
        "slot1_recovery_telemetry": {
            "cooldown_triggers": slot1_state["cooldown_triggers"],
            "retries_recovered": slot1_state["retries_recovered"],
        },
        "input_workers": args.workers,
    }
    save(inside(ctx.root, ctx.private / ("sender_pass_%d.json" % time.time_ns())), result)
    return result


def compute_judge_health(
    ctx,
    legacy,
    planned,
    labels,
    *,
    min_primary_valid_rate=0.90,
    max_primary_zero_token_empty_rate=0.02,
):
    """Compute complete 3-judge health telemetry via unified `classify_judge_reply_row` (`A1`)."""
    indexes = [legacy.index(slot, ctx.judge_root) for slot in range(3)]
    parsers = _try_load_axis_parsers(ctx)
    n_inputs = len(planned["cells"])
    slot_stats = [
        {
            "judge_model": JUDGE_MODELS[s],
            "evaluated_inputs": 0,
            "valid_votes": 0,
            "unreadable_or_empty_votes": 0,
            "missing_votes": 0,
            "empty_axis_replies": 0,
            "zero_token_empty_axis_replies": 0,
            "budget_truncated_empty_axis_replies": 0,
            "content_filtered_empty_axis_replies": 0,
            "other_nonzero_empty_axis_replies": 0,
            "unknown_usage_empty_axis_replies": 0,
            "unparseable_non_empty_axis_replies": 0,
            "valid_vote_rate": 1.0,
            "zero_token_empty_rate": 0.0,
        }
        for s in range(3)
    ]

    primary_both_valid = 0
    primary_agree = 0
    primary_disagree = 0
    relays = 0
    relay_by_empty_or_d = 0
    relay_by_disagreement = 0
    final_unresolved = 0

    for h, cell in planned["cells"].items():
        first, second, third = planned["views"][h]
        lbl = labels[h]
        if lbl["lo"] != lbl["hi"]:
            final_unresolved += 1

        for slot, v in ((0, first), (1, second), (2, third)):
            if v is None:
                continue
            st = slot_stats[slot]
            st["evaluated_inputs"] += 1
            if v["missing"]:
                st["missing_votes"] += 1
            elif v["label"] is not None:
                st["valid_votes"] += 1
            else:
                st["unreadable_or_empty_votes"] += 1

            for axis_idx, key in enumerate(legacy.engines[slot].request_keys(cell)):
                rows = indexes[slot].rows.get(key) or ()
                if not rows or _rows_have_valid_reply(rows, parsers[axis_idx]):
                    continue
                kind = classify_judge_reply_row(rows[-1], parsers[axis_idx])
                if kind == "unparseable_non_empty":
                    st["unparseable_non_empty_axis_replies"] += 1
                else:
                    st["empty_axis_replies"] += 1
                    # A zero-token reply may also be marked filtered or truncated.
                    if is_zero_token_empty(rows[-1].get("answer"), rows[-1].get("usage")):
                        st["zero_token_empty_axis_replies"] += 1
                    if kind == "budget_truncated":
                        st["budget_truncated_empty_axis_replies"] += 1
                    elif kind == "content_filtered":
                        st["content_filtered_empty_axis_replies"] += 1
                    elif kind == "other_nonzero_empty":
                        st["other_nonzero_empty_axis_replies"] += 1
                    elif kind == "unknown_usage_empty":
                        st["unknown_usage_empty_axis_replies"] += 1

        v0_ok = (not first["missing"]) and (first["label"] is not None)
        v1_ok = (not second["missing"]) and (second["label"] is not None)
        if v0_ok and v1_ok:
            primary_both_valid += 1
            if legacy.S.PTS[first["label"]] == legacy.S.PTS[second["label"]]:
                primary_agree += 1
            else:
                primary_disagree += 1

        if third is not None:
            relays += 1
            if not (v0_ok and v1_ok):
                relay_by_empty_or_d += 1
            else:
                relay_by_disagreement += 1

    raw_valid_rates = []
    raw_zero_rates = []
    for st in slot_stats:
        ev = st["evaluated_inputs"]
        raw_v = (st["valid_votes"] / float(ev)) if ev > 0 else 1.0
        raw_z = (st["zero_token_empty_axis_replies"] / float(2 * ev)) if ev > 0 else 0.0
        raw_valid_rates.append(raw_v)
        raw_zero_rates.append(raw_z)
        st["valid_vote_rate"] = round(raw_v, 6)
        st["zero_token_empty_rate"] = round(raw_z, 6)

    health_passed = all(
        raw_valid_rates[s] >= float(min_primary_valid_rate)
        and raw_zero_rates[s] <= float(max_primary_zero_token_empty_rate)
        for s in (0, 1)
    )
    return {
        "distinct_submitted_inputs": n_inputs,
        "min_primary_valid_rate_required": float(min_primary_valid_rate),
        "max_primary_zero_token_empty_rate_allowed": float(max_primary_zero_token_empty_rate),
        "primary_health_gate_passed": bool(health_passed),
        "primary_both_valid": primary_both_valid,
        "primary_agree": primary_agree,
        "primary_disagree": primary_disagree,
        "primary_agreement_rate_given_both_valid": (
            round(primary_agree / float(primary_both_valid), 6) if primary_both_valid > 0 else 1.0
        ),
        "third_judge_relays": relays,
        "third_judge_relay_by_empty_or_unreadable": relay_by_empty_or_d,
        "third_judge_relay_by_disagreement": relay_by_disagreement,
        "final_unresolved": final_unresolved,
        "per_judge": slot_stats,
    }


def score(
    ctx,
    legacy,
    planned=None,
    *,
    min_primary_valid_rate=0.90,
    max_primary_zero_token_empty_rate=0.02,
):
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

    health = compute_judge_health(
        ctx,
        legacy,
        planned,
        labels,
        min_primary_valid_rate=min_primary_valid_rate,
        max_primary_zero_token_empty_rate=max_primary_zero_token_empty_rate,
    )
    score_subdir = "private/r08_repaired_scores" if ctx.repair_r08 else "private/new_blind_scores"
    score_proto = (
        "iteration03.r09.r08_repaired_3judge_scores.v1"
        if ctx.repair_r08
        else "iteration03.r09.new_blind_3judge_scores.v1"
    )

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
        c_scope = generation["x_unanswered"] if ctx.repair_r08 else generation["row4"]
        for arm_src, arm_dst in (("x", "x"), ("E", "E"), ("C", "C"), ("EC", "pair")):
            lookup = planned["by_entry"][f"{sname}__{arm_src}"]
            for pid, rec_id, row in zip(pair_ids, rec_ids, g["arms"][arm_src]):
                if arm_src == "C" and pid not in c_scope:
                    item = {
                        "answered": int(row["answered"]),
                        "score_low": 0,
                        "score_high": 0,
                        "input": None,
                        "judgment_missing": False,
                    }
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
            "protocol": score_proto,
            "model": ctx.model,
            "set": sname,
            "runtime_fingerprint": ctx.identity["fingerprint"],
            "generation_sha256": generation["sha256"],
            "judge_manifest_sha256": sha(ctx.manifest_path),
            "sets": list(ctx.sets),
            "judge_contract": legacy.contract,
            "judge_contract_family": "qa_two_axis_v6",
            "judging_complete": set_complete,
            "primary_health_gate_passed": bool(health["primary_health_gate_passed"]),
            "unjudged_reachable_count": unjudged_reachable,
            "order": rec_ids,
            "answers": ans_flags,
            "items_map": items_map,
        }
        if not ctx.repair_r08:
            score_payload["decisions_sha256"] = ctx.request["decisions_sha256"][sname]
        save(inside(ctx.root, ctx.root / f"{score_subdir}/{sname}_3judge.json"), score_payload)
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
        "repair_r08_mode": ctx.repair_r08,
        "runtime_fingerprint": ctx.identity["fingerprint"],
        "manifest_sha256": planned["report"]["manifest_sha256"],
        "judge_contract_text_sha256": hashlib.sha256(legacy.contract.encode()).hexdigest(),
        "status": (
            "complete"
            if (complete and health["primary_health_gate_passed"])
            else ("primary_judge_degraded" if complete else "incomplete_judgments")
        ),
        "judging_complete": complete,
        "primary_health_gate_passed": bool(health["primary_health_gate_passed"]),
        "missing_requests": planned["report"]["missing_requests"],
        "judge_health": health,
        "per_set": per_set_summary,
    }
    sum_name = "summaries/r08_repaired_judging.json" if ctx.repair_r08 else "summaries/new_blind_judging.json"
    bill_name = "summaries/r08_repaired_billing.json" if ctx.repair_r08 else "summaries/new_blind_billing.json"
    save(inside(ctx.root, ctx.root / sum_name), summary)
    save(inside(ctx.root, ctx.root / bill_name), SharedBudget(ctx.suite).summary())
    return summary


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "score", "run"))
    p.add_argument("--project-root", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--sets", nargs="+", default=None)
    p.add_argument("--batch", default=None)
    p.add_argument("--repair-r08-empty", action="store_true")
    p.add_argument("--allow-unlocked-code", action="store_true")
    p.add_argument("--selection-code", default="Iteration_01/code/select")
    p.add_argument("--contract-config", default=DEFAULT_CONTRACT_CONFIG)
    p.add_argument("--judge-configs", nargs=3, default=list(DEFAULT_JUDGE_CONFIGS))
    p.add_argument("--read-cache-roots", nargs="*", default=())
    p.add_argument("--permit-paid", action="store_true")
    p.add_argument("--key-file", default=None)
    p.add_argument(
        "--reserve-credit-per-wire",
        type=float,
        default=SharedBudget.DEFAULT_RESERVE_CREDIT_PER_WIRE,
    )
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-attempts", type=int, default=4)
    p.add_argument("--slot1-max-attempts", type=int, default=8)
    p.add_argument("--slot1-concurrency", type=int, default=2)
    p.add_argument("--retry-backoff-seconds", type=float, default=1.5)
    p.add_argument("--slot1-cooldown-seconds", type=float, default=15.0)
    p.add_argument("--min-primary-valid-rate", type=float, default=0.90)
    p.add_argument("--max-primary-zero-token-empty-rate", type=float, default=0.02)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    caller_no_pay = os.environ.get("SEL_NO_PAY") == "1"
    if caller_no_pay and args.permit_paid:
        raise RuntimeError("SEL_NO_PAY=1 is explicitly set in environment; refusing --permit-paid")
    if not args.permit_paid:
        os.environ["SEL_NO_PAY"] = "1"
    else:
        os.environ["SEL_NO_PAY"] = "0"
    ctx = Context(args)
    legacy = Legacy(ctx)
    paid = args.action == "run" and args.permit_paid
    lock = paid_session(ctx) if paid else contextlib.nullcontext()
    with lock:
        planned = cache_plan(ctx, legacy)
        print(json.dumps(planned["report"], sort_keys=True), flush=True)
        if args.action == "plan":
            return 0
        if paid and (any(planned["missing"]) or any(planned.get("retryable_empty", ()))):
            sent = fill(ctx, legacy, args, planned=planned)
            print(json.dumps(sent, sort_keys=True), flush=True)
            planned = cache_plan(ctx, legacy)
        result = score(
            ctx,
            legacy,
            planned,
            min_primary_valid_rate=float(args.min_primary_valid_rate),
            max_primary_zero_token_empty_rate=float(args.max_primary_zero_token_empty_rate),
        )
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "model": ctx.model,
                    "missing_requests": result["missing_requests"],
                    "primary_health_gate_passed": result["primary_health_gate_passed"],
                    "valid_vote_rates": [
                        j["valid_vote_rate"] for j in result["judge_health"]["per_judge"]
                    ],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if not result["judging_complete"]:
            return EXIT_INCOMPLETE
        if not result["primary_health_gate_passed"]:
            return EXIT_PRIMARY_DEGRADED
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
