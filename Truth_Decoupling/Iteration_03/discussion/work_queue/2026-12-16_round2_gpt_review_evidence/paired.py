"""Rescore original and live development answers against one shared cache.
Read-only by default. No benchmark re-runs, no answer text in stdout.
"""

import argparse
import fcntl
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if not __debug__:
    raise RuntimeError("Keep assertions enabled")
p = argparse.ArgumentParser()
for key in ["source", "previous", "round2", "live"]:
    p.add_argument("--" + key, required=True, type=Path)
p.add_argument("--paid", action="store_true")
p.add_argument("--limit", type=int)
p.add_argument("--key-file", type=Path, default=Path("logs") / ".copilot_key")
args = p.parse_args()
os.environ["EVIDENCE_DIR"] = str(args.source.resolve())
sys.path.insert(0, str(args.previous / "code"))
import audit
import judge


def read(f):
    return json.loads(f.read_bytes())


def collect():
    caches = [
        read(args.source / judge.ORIGINAL),
        read(args.previous / judge.DELTA),
        read(args.round2 / "judge_delta_round2.json"),
    ]
    for cache in caches:
        judge.validate(cache)
    cache = caches[0] | caches[1] | caches[2]
    assert len(cache) == 2280
    tasks = {}
    missing = Counter()
    for m in judge.MODELS:
        base = read(args.source / (m + "_gen.json"))
        refs = {(q["tag"], q["id"]): q for q in audit.sample(m)[0]}
        run = read(args.live / (m + "_live.json"))
        assert len(refs) == 240 and set(run["results"]) == {
            "New_FullSpanUnit",
            "Old_SplitFull",
        }
        for tag, rows in base["cohorts"].items():
            assert len(rows) == 60
            for i, q in enumerate(rows):
                z = refs[(tag, q["id"])]
                answers = {"x": (z["t"]["x"], z["a"]["x"])}
                for method, doc in run["results"].items():
                    gen = doc["cohorts"][tag][i]
                    assert gen["id"] == q["id"]
                    answers[method] = (gen["arm"]["text"], gen["arm"]["answered"])
                for label, (s, ans) in answers.items():
                    if ans:
                        item = (q["question"], q["gold"], q["incorrect"], s.strip())
                        key = judge.make_ckey(*item)
                        if key not in cache:
                            tasks[key] = item
                            missing[label + "/" + tag] += 1
    print("uncovered", dict(missing), "unique", len(tasks), flush=True)
    return tasks


def main():
    tasks = collect()
    dst = args.live / "review_votes.json"
    assert not args.paid or os.environ.get("SEL_NO_PAY") == "0"
    with (args.live / "review_votes.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        memo = read(dst) if dst.exists() else {}
        assert memo.keys() <= tasks.keys()
        judge.validate(memo)
        todo = sorted(tasks.keys() - memo.keys())
        if args.paid and todo:
            assert len(tasks) == 30
            if args.limit is not None:
                assert args.limit > 0
                todo = todo[: args.limit]
            gateway = judge.Judges(args.key_file, args.live, 100.0)
            with ThreadPoolExecutor(max_workers=10) as pool:
                futures = {pool.submit(gateway.grade, tasks[key]): key for key in todo}
                for fut in as_completed(futures):
                    v = fut.result()
                    judge.validate({futures[fut]: v})
                    memo[futures[fut]] = v
                    judge.save(dst, memo)
            print("wire", dict(gateway.wires))
        print(
            "reviewed",
            len(memo),
            "pending",
            len(tasks) - len(memo),
            Counter(v["why"] for v in memo.values()),
        )


if __name__ == "__main__":
    main()
