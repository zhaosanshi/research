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
from runtime import load_configs, load_paths, read_json, write_json_atomic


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


def collect_tasks(paths, splits_cfg, qa_dir, split, models, rule_abstains):
    tasks = {}
    refs_cache = {}
    for m in models:
        mdir = qa_dir / m
        if not mdir.is_dir():
            continue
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

    if args.send and os.environ.get("SEL_NO_PAY") == "1":
        raise RuntimeError("Cannot use --send while SEL_NO_PAY=1")

    models_cfg, _, _, splits_cfg = load_configs()
    paths = load_paths(args.paths)
    axis_mod, rule_abstains, scoring_mod, repair_mod, third_mod = load_scoring_modules(paths)
    models = args.models or list(models_cfg["models"].keys())
    qa_dir = args.qa_dir if args.qa_dir else (Path(paths["results_root"]) / "qa" / args.split)
    cache_out = args.cache_out if args.cache_out else (Path(paths["results_root"]) / "judges" / f"{args.split}_ballots.json")
    cache_out.parent.mkdir(parents=True, exist_ok=True)

    known = {}
    if args.use_seed_cache and paths.get("judge_seed_cache") and Path(paths["judge_seed_cache"]).exists():
        seed_d = read_json(paths["judge_seed_cache"])
        validate_cache(seed_d, axis_mod, scoring_mod, third_mod)
        known.update(seed_d)
    local_ballots = read_json(cache_out) if cache_out.exists() else {}
    validate_cache(local_ballots, axis_mod, scoring_mod, third_mod)
    known.update(local_ballots)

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

    if args.cap <= 0:
        raise ValueError("Specify positive --cap when using --send")
    key_file = args.key_file if args.key_file else Path(paths["judge_key_file"])
    batch = pending[: args.cap]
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
