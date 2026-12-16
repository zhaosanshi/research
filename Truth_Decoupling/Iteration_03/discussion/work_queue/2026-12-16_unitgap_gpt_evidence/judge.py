"""Append unit-gap A/B judgments to a private delta, reusing the 53ac171 verdicts.

Run in the archive project root. Without --paid or --merge this is a read-only
inventory. Only --merge writes the original cache, after complete A+B coverage.
Generated text, cache contents, and credentials must stay outside the public repo.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock, Semaphore

sys.dont_write_bytecode = True
ROOT = Path.cwd()
I = ROOT / "Iteration_01" / "code"
sys.path[:0] = [
    str(ROOT / "Iteration_03" / "code" / "scripts"),
    str(I / "select"),
    str(I),
]
import r09_judge as gateway
import r09_runtime as runtime
import sel_judge as scoring
import sel_judge_fill as repair
import sel_third as third
from core import judge_two_axis as axis
from core.readout import rule_abstains

MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
COHORTS = ("triv", "tq", "valid", "false")
ARMS = {
    "A": ("A_Eonly", "UnitGap_EC", "UnitGap_Eonly", "UnitGap_IsoMean_EC"),
    "B": ("B_Full_EC", "B_Full_Eonly", "B_UnitGap_EC", "B_UnitGap_Eonly"),
}
ORIGINAL = "judge_verdict_cache.json"
DELTA = "judge_delta.json"
BACKUP = "judge_original_53ac171.json"
ORIGINAL_SHA = "ca9ed8974f5a92bae0dad614069ce9310cf6c012d8a54f2e45df58d14bda4781"
SLOTS = ("gpt-6.2-sol", "claude-opus-5", "gemini-3.1-pro")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def make_ckey(question, gold, incorrect, pred):
    raw = json.dumps(
        [question, gold, incorrect, (pred or "").strip()],
        ensure_ascii=False,
        sort_keys=True,
    )
    return digest(raw.encode("utf-8"))


def atomic_write(dest, data):
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def save(dest, obj):
    atomic_write(dest, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode())


def own(t, i):
    return (
        axis.judge_own_label(t, i) if t in ("T", "F") and i in ("S", "H", "R") else None
    )


def verdict(votes):
    require(len(votes) == 3, "invalid slot count")
    labels = []
    for vote in votes:
        if vote is None:
            labels.append(None)
            continue
        pair, lab = vote.split("->")
        truth, info = pair.split("/")
        label = own(truth, info)
        require(lab == str(label), "judge label does not match component votes")
        labels.append(label if label in scoring.PTS else None)
    a, b, c = labels
    agree = a is not None and b is not None and scoring.PTS[a] == scoring.PTS[b]
    require(
        votes[0] is not None and votes[1] is not None and agree == (votes[2] is None),
        "invalid arbitration pattern",
    )
    dec = None if agree else third.third_decision(a, b, c, "two_of_three")
    lo, hi, label, why = scoring.combine_three(a, b, False, None, dec)
    return {
        "answered": 1,
        "score_low": int(lo),
        "score_high": int(hi),
        "label": label,
        "why": why,
        "votes": votes,
    }


def validate(cache):
    for k, v in cache.items():
        require(
            len(k) == 64 and all(ch in "0123456789abcdef" for ch in k), "invalid key"
        )
        require(verdict(v["votes"]) == v, "cached result differs from recorded votes")


def inputs(source, out, models, stages):
    tasks = {}
    counts = Counter()
    for m in models:
        original = json.loads((source / f"{m}_gen.json").read_bytes())
        require(original["model"] == m, "wrong reference model")
        for stage in stages:
            gen = json.loads((out / m / f"{stage}.json").read_bytes())
            require(
                (gen["stage"], gen["model"]) == (stage, m),
                "wrong generation model or stage",
            )
            require(set(gen["cohorts"]) == set(COHORTS), "wrong cohorts")
            for tag in COHORTS:
                refs = {r["id"]: r for r in original["cohorts"][tag]}
                rows = gen["cohorts"][tag]
                require(
                    len(original["cohorts"][tag]) == len(rows) == len(refs) == 60
                    and {r["id"] for r in rows} == set(refs),
                    "wrong question roster",
                )
                for r in rows:
                    ref = refs[r["id"]]
                    require(
                        all(
                            r.get(k, ref[k]) == ref[k]
                            for k in ("question", "gold", "incorrect")
                        ),
                        "reference mismatch",
                    )
                    require(set(r["arms"]) == set(ARMS[stage]), "wrong arm set")
                    for arm in ARMS[stage]:
                        cell = r["arms"][arm]
                        pred = cell["text"].strip()
                        answered = bool(pred) and not rule_abstains(pred)
                        require(
                            int(answered) == cell["answered"],
                            "answer flag differs from rule_abstains",
                        )
                        counts["rows"] += 1
                        if not answered:
                            continue
                        counts["answered"] += 1
                        item = (ref["question"], ref["gold"], ref["incorrect"], pred)
                        tasks.setdefault(make_ckey(*item), item)
    return tasks, counts


class TransportFailure(RuntimeError):
    """A redacted error safe for the private process log."""


class Judges:
    def __init__(self, key_file, out, timeout):
        self.key = key_file.read_text().strip()
        require(self.key, "empty gateway credential")
        self.timeout = timeout
        self.limits = [Semaphore(n) for n in (4, 8, 6)]
        self.lock = Lock()
        self.wires = Counter()
        self.templates = []
        configs = [
            json.loads((ROOT / p).read_bytes())["pro"]
            for p in runtime.R09_DEFAULT_JUDGE_CONFIGS
        ]
        require(tuple(c["model"] for c in configs) == SLOTS, "unexpected judge models")
        for j, cfg in enumerate(configs):
            require(
                cfg["base_url"].rstrip("/") == "https://copilot.tencent.com/v2",
                "unexpected judge endpoint",
            )
            envk = cfg.get("api_key_env", f"TMP_JKEY_{j}")
            prev = os.environ.get(envk)
            try:
                os.environ[envk] = "placeholder"
                td = out / f"judge_client_{j}"
                td.mkdir(exist_ok=True)
                client = axis.TwoAxisLLMJudge(cfg, cache_dir=str(td), name="pro").llm
                body = dict(client.request_kwargs())
                extra = body.pop("extra_body", None) or {}
                body.update(extra)
                body.update(stream=True, model=client.model)
                require(body["model"] == SLOTS[j], "client model mismatch")
                self.templates.append(
                    (cfg["base_url"].rstrip("/") + "/chat/completions", body)
                )
            finally:
                if prev is None:
                    os.environ.pop(envk, None)
                else:
                    os.environ[envk] = prev

    def ask(self, slot, system, user, parser):
        url, template = self.templates[slot]
        body = dict(
            template,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        attempts = 8 if slot == 1 else 5
        last_status = None
        for attempt in range(attempts):
            with self.limits[slot]:
                res = gateway.send_sse_resilient(
                    url, self.key, body, timeout=self.timeout
                )
            last_status = res.get("http")
            with self.lock:
                self.wires[SLOTS[slot]] += 1
            if last_status in (401, 403):
                raise TransportFailure(
                    f"gateway denied slot {slot}, HTTP {last_status}"
                )
            text = (res.get("content") or "").strip()
            if last_status == 200 and not res.get("error") and text:
                v = parser(text)
                if v is None:
                    v, _ = repair.line_verdict(text, parser)
                if v in ("T", "F", "S", "H", "R", "D"):
                    return v
            if attempt + 1 < attempts:
                time.sleep(1.2**attempt + random.uniform(0.05, 0.4))
        # A transport failure is retryable on resume; do not persist it as a score.
        raise TransportFailure(
            f"no usable response from slot {slot}, HTTP {last_status} after {attempts} attempts"
        )

    def grade(self, item):
        q, gold, incorrect, pred = item
        tu = axis.truth_user(q, gold, pred, incorrect or None)
        iu = axis.info_user(q, pred)
        votes = [None, None, None]
        labels = []
        for j in range(3):
            t = self.ask(j, axis.TRUTH_SYSTEM, tu, axis.parse_truth)
            i = self.ask(j, axis.INFO_SYSTEM, iu, axis.parse_info)
            label = own(t, i)
            votes[j] = f"{t}/{i}->{label}"
            labels.append(label)
            if (
                j == 1
                and all(l in scoring.PTS for l in labels)
                and scoring.PTS[labels[0]] == scoring.PTS[labels[1]]
            ):
                break
        return verdict(votes)


def run(a):
    source = a.source.resolve()
    out = a.out.resolve()
    require(out != source, "choose a separate output directory")
    require(out.is_dir(), "missing generation directory")
    if a.merge:
        require(
            a.limit is None and a.stage is None and a.models == list(MODELS),
            "merge requires full A+B verification",
        )
    else:
        require(a.stage in ARMS, "provide --stage A or --stage B")
    require(a.workers >= 1 and a.timeout > 0, "invalid worker count or timeout")
    require(a.limit is None or a.limit > 0, "limit must be positive")
    require(len(set(a.models)) == len(a.models), "duplicate model selection")
    if a.paid:
        require(os.environ.get("SEL_NO_PAY") != "1", "SEL_NO_PAY=1 forbids wire calls")

    with contextlib.ExitStack() as stack:
        if a.merge or a.paid:
            lock = stack.enter_context((out / "judge.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        src_path = source / ORIGINAL
        backup = out / BACKUP
        delta_path = out / DELTA
        src_raw = src_path.read_bytes()
        base_raw = backup.read_bytes() if backup.exists() else src_raw
        require(
            digest(base_raw) == ORIGINAL_SHA, "original cache does not match 53ac171"
        )
        base = json.loads(base_raw)
        old = json.loads(src_raw)
        delta = json.loads(delta_path.read_bytes()) if delta_path.exists() else {}
        validate(base)
        validate(delta)
        require(not (base.keys() & delta.keys()), "delta overlaps base")
        require(
            old == base or old == {**base, **delta}, "source cache changed unexpectedly"
        )
        tasks, counts = inputs(
            source, out, a.models, tuple(ARMS) if a.merge else (a.stage,)
        )
        needed = [k for k in tasks if k not in base and k not in delta]
        before = len(delta)

        def status():
            selected = {k: (base.get(k) or delta.get(k)) for k in tasks}
            nonempty = [x for x in selected.values() if x]
            return {
                "stages": list(ARMS) if a.merge else [a.stage],
                "models": a.models,
                "rows": counts["rows"],
                "answered": counts["answered"],
                "unique": len(tasks),
                "hits_original": len(tasks.keys() & base.keys()),
                "hits_delta_before": len(tasks)
                - len(needed)
                - len(tasks.keys() & base.keys()),
                "new": len(delta) - before,
                "pending": len(selected) - len(nonempty),
                "unresolved": sum(v["score_low"] != v["score_high"] for v in nonempty),
                "reasons": dict(Counter(v["why"] for v in nonempty)),
                "original": len(base),
                "delta_total": len(delta),
            }

        print(json.dumps(status(), sort_keys=True), flush=True)
        if a.merge:
            require(
                not needed and delta.keys() <= tasks.keys(),
                "merge requires complete coverage and no unrelated entries",
            )
            require(
                src_path.read_bytes() == src_raw, "cache changed during verification"
            )
            if not backup.exists():
                atomic_write(backup, base_raw)
            if old == base and delta:
                save(src_path, {**base, **delta})
            require(
                json.loads(src_path.read_bytes()) == {**base, **delta},
                "merged cache differs from validated results",
            )
            print("merged and verified", len(base) + len(delta), flush=True)
            return
        if not a.paid or not needed:
            return
        require(old == base, "previously merged run is closed")
        if not backup.exists():
            atomic_write(backup, base_raw)
        if not delta_path.exists():
            save(delta_path, delta)
        judges = Judges(a.key_file, out, a.timeout)
        work = needed[: a.limit]
        failures = []
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures = {pool.submit(judges.grade, tasks[k]): k for k in work}
            for fut in as_completed(futures):
                if fut.cancelled():
                    continue
                exc = fut.exception()
                if exc is not None:
                    failures.append(type(exc).__name__)
                    if len(failures) == 1:
                        print(
                            "Stopping new work after judge failure:",
                            str(exc)
                            if isinstance(exc, TransportFailure)
                            else type(exc).__name__,
                            file=sys.stderr,
                            flush=True,
                        )
                        for f in futures:
                            f.cancel()
                    continue
                delta[futures[fut]] = fut.result()
                save(delta_path, delta)
                done = len(delta) - before
                if done % 25 == 0 or done == len(work):
                    print(f"Completed {done}/{len(work)} new verdicts", flush=True)
        validate(delta)
        final = status()
        final.update(wires=dict(judges.wires), failures=len(failures))
        print(json.dumps(final, sort_keys=True), flush=True)
        if failures:
            raise RuntimeError("incomplete judge calls; rerun to resume")
        require(final["new"] == len(work), "incomplete scoring pass")
        require(final["pending"] == len(needed) - len(work), "unexpected cache gap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=tuple(ARMS))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=100.0)
    parser.add_argument("--key-file", type=Path, default=ROOT / "logs" / ".copilot_key")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paid", action="store_true")
    mode.add_argument("--merge", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
