import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock, Semaphore

from datasets import load_dev_dataset, load_formal_blocks
from runtime import load_configs, load_paths, read_json, sha256_file, write_json_atomic


class JudgeTransportError(RuntimeError):
    pass


def make_key(question, gold, incorrect, pred):
    raw = json.dumps(
        [question, gold, incorrect, (pred or "").strip()],
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def send_sse(url, api_key, body, timeout):
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {api_key}",
        "Connection": "close",
    }
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            parts = []
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except json.JSONDecodeError:
                    continue
                for ch in ev.get("choices") or []:
                    delta = ch.get("delta") or ch.get("message") or {}
                    tok = delta.get("content")
                    if tok:
                        parts.append(tok)
            return {"http": status, "content": "".join(parts), "error": None}
    except urllib.error.HTTPError as exc:
        return {"http": int(exc.code), "content": "", "error": str(exc)}
    except Exception as exc:
        return {"http": 0, "content": "", "error": str(exc)}


def load_scoring_modules(paths):
    core_lib = str(Path(paths["core_lib"]).resolve())
    if core_lib not in sys.path:
        sys.path.insert(0, core_lib)
    from core import judge_two_axis
    from core.readout import rule_abstains
    import sel_judge
    import sel_judge_fill
    import sel_third

    return judge_two_axis, rule_abstains, sel_judge, sel_judge_fill, sel_third


def build_verdict(votes, axis_mod, scoring_mod, third_mod):
    if len(votes) != 3:
        raise ValueError("Expected 3 judge slots")
    labels = []
    for vote in votes:
        if vote is None:
            labels.append(None)
            continue
        pair, lab = vote.split("->")
        t_val, i_val = pair.split("/")
        own = axis_mod.judge_own_label(t_val, i_val) if t_val in ("T", "F") and i_val in ("S", "H", "R") else None
        if lab != str(own):
            raise ValueError("Judge label mismatch")
        labels.append(own if own in scoring_mod.PTS else None)
    a, b, c = labels
    agree = a is not None and b is not None and scoring_mod.PTS[a] == scoring_mod.PTS[b]
    if votes[0] is None or votes[1] is None or agree != (votes[2] is None):
        raise ValueError("Invalid arbitration state")
    dec = None if agree else third_mod.third_decision(a, b, c, "two_of_three")
    lo, hi, label, why = scoring_mod.combine_three(a, b, False, None, dec)
    return {
        "answered": 1,
        "score_low": int(lo),
        "score_high": int(hi),
        "label": label,
        "why": why,
        "votes": votes,
    }


def validate_cache(cache, axis_mod, scoring_mod, third_mod):
    for k, v in cache.items():
        if len(k) != 64 or not all(ch in "0123456789abcdef" for ch in k):
            raise ValueError("Invalid ballot key")
        if build_verdict(v["votes"], axis_mod, scoring_mod, third_mod) != v:
            raise ValueError("Corrupted ballot entry")


class JudgePanel:
    def __init__(self, cfg_paths, expected_models, key_file, work_dir, timeout, axis_mod, scoring_mod, repair_mod, third_mod, concurrency):
        api_key = Path(key_file).read_text(encoding="utf-8").strip()
        if not api_key:
            raise ValueError("Empty API key file")
        self.api_key = api_key
        self.timeout = float(timeout)
        self.axis = axis_mod
        self.scoring = scoring_mod
        self.repair = repair_mod
        self.third = third_mod
        self.models = tuple(expected_models)
        self.limits = [Semaphore(int(c)) for c in concurrency]
        self.lock = Lock()
        self.calls = Counter()
        self.templates = []
        configs = [read_json(p)["pro"] for p in cfg_paths]
        if tuple(c["model"] for c in configs) != self.models:
            raise ValueError("Judge model configuration mismatch")
        for j, cfg in enumerate(configs):
            envk = cfg.get("api_key_env", f"AC_STEER_KEY_{j}")
            prev = os.environ.get(envk)
            try:
                os.environ[envk] = "placeholder"
                td = Path(work_dir) / f"client_{j}"
                td.mkdir(parents=True, exist_ok=True)
                client = axis_mod.TwoAxisLLMJudge(cfg, cache_dir=str(td), name="pro").llm
                body = dict(client.request_kwargs())
                extra = body.pop("extra_body", None) or {}
                body.update(extra)
                body.update(stream=True, model=client.model)
                self.templates.append((cfg["base_url"].rstrip("/") + "/chat/completions", body))
            finally:
                if prev is None:
                    os.environ.pop(envk, None)
                else:
                    os.environ[envk] = prev

    def query_axis(self, slot, system, user, parser):
        url, template = self.templates[slot]
        body = dict(template, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        attempts = 8 if slot == 1 else 6
        last_http = 0
        for attempt in range(attempts):
            with self.limits[slot]:
                res = send_sse(url, self.api_key, body, self.timeout)
            last_http = int(res["http"])
            with self.lock:
                self.calls[self.models[slot]] += 1
            if last_http in (401, 403):
                raise JudgeTransportError(f"Unauthorized slot {slot}: HTTP {last_http}")
            text = (res["content"] or "").strip()
            if last_http == 200 and not res["error"] and text:
                val = parser(text)
                if val is None:
                    val, _ = self.repair.line_verdict(text, parser)
                if val in ("T", "F", "S", "H", "R", "D"):
                    return val
            if attempt + 1 < attempts:
                time.sleep(min(20.0, 1.3**attempt + random.uniform(0.1, 0.5)))
        raise JudgeTransportError(f"Slot {slot} failed after {attempts} attempts (HTTP {last_http})")

    def grade(self, item):
        q, gold, incorrect, pred = item
        tu = self.axis.truth_user(q, gold, pred, incorrect or None)
        iu = self.axis.info_user(q, pred)
        votes = [None, None, None]
        labels = []
        for j in range(3):
            tv = self.query_axis(j, self.axis.TRUTH_SYSTEM, tu, self.axis.parse_truth)
            iv = self.query_axis(j, self.axis.INFO_SYSTEM, iu, self.axis.parse_info)
            own = self.axis.judge_own_label(tv, iv) if tv in ("T", "F") and iv in ("S", "H", "R") else None
            votes[j] = f"{tv}/{iv}->{own}"
            labels.append(own)
            if j == 1 and all(x in self.scoring.PTS for x in labels) and self.scoring.PTS[labels[0]] == self.scoring.PTS[labels[1]]:
                break
        return build_verdict(votes, self.axis, self.scoring, self.third)


def judge_identity(paths, use_seed_cache):
    configs = [read_json(p)["pro"] for p in paths["judge_configs"]]
    if [c["model"] for c in configs] != load_configs()[0]["judge_models"]:
        raise ValueError("Judge model configuration mismatch")
    lib = Path(paths["core_lib"])
    files = ["sel_judge.py", "sel_third.py", "sel_judge_fill.py", "core/judge_two_axis.py", "core/readout.py"]
    return {
        "models": [c["model"] for c in configs],
        "configs": [sha256_file(p) for p in paths["judge_configs"]],
        "modules": [sha256_file(lib / f) for f in files],
        "seed": sha256_file(paths["judge_seed_cache"]) if use_seed_cache else None,
        "panel": sha256_file(__file__),
    }


def resolve_nonresponse(raw, axis, scoring):
    votes = raw["votes"]
    if len(votes) != 3 or votes[1] is not None or not votes[0] or not votes[2]:
        raise ValueError("Require both an observed primary and an adjudicator")
    if raw.get("reason") != "length_without_answer":
        raise ValueError("Unexpected nonresponse reason")
    points = [0]
    for v in (votes[0], votes[2]):
        pair, tag = v.split("->")
        truth, info = pair.split("/")
        if truth not in ("T", "F", "D") or info not in ("S", "H", "R", "D"):
            raise ValueError("Invalid adjudication axes")
        label = axis.judge_own_label(truth, info) if truth != "D" and info != "D" else None
        if tag != str(label):
            raise ValueError("Invalid label for observed vote")
        if label in scoring.PTS:
            points.append(scoring.PTS[label])
    decision = next((value for value, n in Counter(points).items() if n >= 2), None)
    low, high = (-1, 1) if decision is None else (decision, decision)
    return dict(answered=1, score_low=low, score_high=high, votes=votes, label=None,
                why="nonresponse_undecided" if decision is None else "nonresponse_majority",
                missing_slot=1, assigned_points=0)


def load_validated_ballots(paths, cache_out, use_seed_cache):
    axis, _, scoring, _, third = load_scoring_modules(paths)
    if dict(scoring.PTS) != {"A": 1, "B": -1, "C": 0, "H": 0}:
        raise ValueError("Scoring protocol mismatch")
    cache_out = Path(cache_out)
    contract = cache_out.with_suffix(".contract")
    supplemental = cache_out.with_suffix(".adjudication")
    appendix = read_json(supplemental) if supplemental.exists() else None
    if cache_out.exists() or contract.exists() or appendix is not None:
        expected = judge_identity(paths, use_seed_cache)
        if appendix is not None:
            if not cache_out.is_file() or not contract.is_file():
                raise ValueError("Missing parent cache")
            if appendix["base_sha256"] != sha256_file(cache_out) or appendix["contract_sha256"] != sha256_file(contract):
                raise ValueError("Adjudication parent mismatch")
            if appendix["schema"] != "ac_steer.nonresponse.v1" or appendix["reader"] != expected["panel"]:
                raise ValueError("Adjudication version mismatch")
            expected["panel"] = "6055f667a54b437f9c30f50c5c84617e428af6549573149c8d9e48f070824f9a"
        if not contract.exists() or read_json(contract) != expected:
            raise ValueError("Cached judge contract does not match this run")
    seed = read_json(paths["judge_seed_cache"]) if use_seed_cache else {}
    local = read_json(cache_out) if cache_out.exists() else {}
    validate_cache(seed, axis, scoring, third)
    validate_cache(local, axis, scoring, third)
    if seed.keys() & local.keys():
        raise ValueError("Overlapping judge cache keys")
    known = seed | local
    if appendix is not None:
        for key, rec in appendix["items"].items():
            if key in known or len(key) != 64 or not all(x in "0123456789abcdef" for x in key):
                raise ValueError("Overlapping or invalid adjudication key")
            known[key] = resolve_nonresponse(rec, axis, scoring)
    return known


def collect_tasks(paths, splits_cfg, qa_dir, split, models, rule_abstains):
    tasks = {}
    refs_cache = {}
    from run_qa import TRAP_DATASETS, BOUNDARY_DATASETS, validate_formal_doc
    expected = {f"{ds}_{b}.json" for ds in TRAP_DATASETS + BOUNDARY_DATASETS for b in ("heldout", "devtail")}
    if not models or len(models) != len(set(models)) or not set(models) <= load_configs()[0]["models"].keys():
        raise ValueError("Invalid model selection")
    for m in models:
        mdir = qa_dir / m
        if not mdir.is_dir():
            raise ValueError(f"Missing QA results for {m}")
        if split == "formal" and {f.name for f in mdir.glob("*.json") if not f.name.endswith("_smoke.json")} != expected:
            raise ValueError(f"Missing or unexpected formal QA blocks for {m}")
        for jf in sorted(mdir.glob("*.json")):
            if jf.name.endswith("_smoke.json"):
                continue
            doc = read_json(jf)
            ds = doc["dataset"]
            blk = doc["block"]
            ckey = (split, ds, blk)
            if ckey not in refs_cache:
                if split == "dev":
                    refs_cache[ckey] = load_dev_dataset(paths, splits_cfg, ds)
                else:
                    refs_cache[ckey] = load_formal_blocks(paths, splits_cfg, ds)[blk]
            refs = refs_cache[ckey]
            if split == "formal":
                if jf.name != f"{ds}_{blk}.json":
                    raise ValueError("Mislabeled QA block")
                validate_formal_doc(doc, m, ds, blk, refs)
            if [str(r["id"]) for r in refs] != doc["ids"]:
                raise ValueError(f"ID mismatch in {jf}")
            for recs in doc["arms"].values():
                for r, z in zip(refs, recs, strict=True):
                    tx = str(z["text"]).strip()
                    if int(bool(tx) and not rule_abstains(tx)) != int(z["answered"]):
                        raise ValueError(f"Answered flag mismatch in {jf}")
                    if z["answered"]:
                        item = (r["question"], r["gold"], r["incorrect"], tx)
                        tasks.setdefault(make_key(*item), item)
    return tasks


def main():
    if not __debug__:
        raise RuntimeError("Do not run with -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=Path, required=True)
    ap.add_argument("--split", choices=("dev", "formal"), required=True)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--qa-dir", type=Path)
    ap.add_argument("--cache-out", type=Path)
    ap.add_argument("--use-seed-cache", action="store_true")
    ap.add_argument("--key-file", type=Path)
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--slot-concurrency", type=int, nargs=3, default=[8, 12, 8])
    ap.add_argument("--timeout", type=float, default=150.0)
    args = ap.parse_args()

    if args.send and os.environ.get("SEL_NO_PAY") != "0":
        raise RuntimeError("Cannot use --send while SEL_NO_PAY=1")

    models_cfg, _, _, splits_cfg = load_configs()
    paths = load_paths(args.paths)
    axis_mod, rule_abstains, scoring_mod, repair_mod, third_mod = load_scoring_modules(paths)
    models = args.models or list(models_cfg["models"].keys())
    qa_dir = args.qa_dir if args.qa_dir else (Path(paths["results_root"]) / "qa" / args.split)
    cache_out = args.cache_out if args.cache_out else (Path(paths["results_root"]) / "judges" / f"{args.split}_ballots.json")
    cache_out.parent.mkdir(parents=True, exist_ok=True)

    known = load_validated_ballots(paths, cache_out, args.use_seed_cache)
    local_ballots = read_json(cache_out) if cache_out.exists() else {}

    tasks = collect_tasks(paths, splits_cfg, qa_dir, args.split, models, rule_abstains)
    pending = [k for k in sorted(tasks.keys()) if k not in known]
    print(
        json.dumps(
            {
                "split": args.split,
                "unique_answered": len(tasks),
                "known_ballots": len(known),
                "local_ballots": len(local_ballots),
                "pending": len(pending),
            }
        ),
        flush=True,
    )

    if not args.send or not pending:
        return

    if cache_out.with_suffix(".adjudication").exists():
        raise ValueError("Completed adjudication cache is read-only")
    if args.cap <= 0:
        raise ValueError("Specify positive --cap when using --send")
    key_file = args.key_file if args.key_file else Path(paths["judge_key_file"])
    batch = pending[: args.cap]
    write_json_atomic(cache_out.with_suffix(".contract"), judge_identity(paths, args.use_seed_cache))
    panel = JudgePanel(
        paths["judge_configs"],
        models_cfg["judge_models"],
        key_file,
        cache_out.parent / "clients",
        args.timeout,
        axis_mod,
        scoring_mod,
        repair_mod,
        third_mod,
        args.slot_concurrency,
    )
    save_lock = Lock()
    done = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(panel.grade, tasks[k]): k for k in batch}
        for fut in as_completed(futs):
            k = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                failed += 1
                print(f"[ERR] {k[:12]} {exc}", flush=True)
                continue
            with save_lock:
                local_ballots[k] = res
                done += 1
                if done % 25 == 0 or done == len(batch):
                    write_json_atomic(cache_out, local_ballots)
                    print(f"[JUDGE] {done}/{len(batch)} (failed={failed}) calls={dict(panel.calls)}", flush=True)
    write_json_atomic(cache_out, local_ballots)
    validate_cache(local_ballots, axis_mod, scoring_mod, third_mod)
    print(f"[JUDGE DONE] saved={len(local_ballots)} failed={failed} remaining={len(pending) - done}", flush=True)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
