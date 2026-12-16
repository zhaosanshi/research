"""Resolve online decisions and, only with --paid, grade previously unseen development texts."""

import argparse
import fcntl
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions required")
p = argparse.ArgumentParser()
for k in ["source", "prev", "rev", "r2", "r3", "bn", "out"]:
    p.add_argument("--" + k, type=Path, required=True)
p.add_argument("--paid", action="store_true")
p.add_argument("--limit", type=int)
p.add_argument("--key-file", type=Path, default=Path("logs") / ".copilot_key")
p.add_argument("--private", action="store_true")
p.add_argument("--partial", action="store_true")
args = p.parse_args()
os.environ["EVIDENCE_DIR"] = str(args.source.resolve())
sys.path.insert(0, str(args.prev / "code"))
import audit
import judge
from core.readout import rule_abstains
from rules import route


def rd(p):
    return json.loads(p.read_bytes())


def collect():
    paths = [
        args.source / judge.ORIGINAL,
        args.prev / judge.DELTA,
        args.r2 / "judge_delta_round2.json",
        args.rev / "review_votes.json",
        args.r3 / "judge_delta_round3.json",
        args.bn / "judge_delta_bn.json",
    ]
    known = {}
    for path in paths:
        prev = rd(path)
        judge.validate(prev)
        assert not known.keys() & prev.keys()
        known.update(prev)
    assert len(known) == 2554
    candidates = {}
    records = {}
    bymodel = {}
    for m in judge.MODELS:
        archive = args.out / (m + "_selected.json")
        if not archive.exists() and args.partial:
            continue
        doc = rd(archive)
        assert doc["complete"] and doc["model"] == m
        prefix = rd(args.out / (m + "_prefix.json"))
        dev = rd(args.source / (m + "_gen.json"))
        bn = rd(args.bn / m / "gen_benign_null.json")
        baseline = {(q["tag"], q["id"]): q for q in audit.sample(m)[0]}
        outputs = [("online", doc)]
        alt_path = args.out / (m + "_alt.json")
        if alt_path.exists() or not args.partial:
            other = rd(alt_path)
            assert other["complete"] and other["model"] == m
            outputs.append(("alternate", other))
        if m == "llama3.1-8b":
            path = args.out / (m + "_aligned.json")
            if path.exists() or not args.partial:
                outputs.append(("aligned", rd(path)))
        records[m] = {}
        for tag, qs in dev["cohorts"].items():
            items = []
            for i, q in enumerate(qs):
                z = bn["cohorts"][tag][i]
                pr = prefix["groups"][tag][i]
                assert q["id"] == pr["id"] == z["id"]
                action = route(
                    {"cf": z["lam_cf"], "p1": pr["p1"], "c": pr["c"], "pr": pr}
                )
                row = {"id": q["id"], "route": action}
                for key, g in outputs:
                    out = g["groups"][tag][i]
                    assert out["id"] == q["id"]
                    if key == "online":
                        assert out["route"] == action
                    if key == "alternate":
                        row["alt_route"] = out["route"]
                        row["review"] = out["review"]
                        row["early"] = out["early"]
                    text = out["text"].strip()
                    assert bool(out["answered"]) == (
                        bool(text) and not rule_abstains(text)
                    )
                    ref = (
                        baseline[(tag, q["id"])]["t"]["x"]
                        if action == "x"
                        else z["arms"]["BenignNull_Unit1_Live"]["text"]
                    )
                    fingerprint = None
                    if out["answered"]:
                        inp = (q["question"], q["gold"], q["incorrect"], text)
                        fingerprint = judge.make_ckey(*inp)
                        if fingerprint not in known:
                            candidates[fingerprint] = inp
                    count = bymodel.setdefault(m + "_" + key, Counter())
                    count["rows"] += 1
                    if key == "online":
                        count[action] += 1
                        count[action + "_different"] += int(ref != text)
                    count["unseen"] += int(
                        fingerprint is not None and fingerprint not in known
                    )
                    row[key] = [fingerprint, text]
                items.append(row)
            assert len(items) == 60
            records[m][tag] = items
    return known, candidates, records, bymodel


def main():
    known, tasks, records, bymodel = collect()
    if not args.private:
        print("distribution", dict(bymodel), flush=True)
    dest = args.out / "new_votes.json"
    with (args.out / "online.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        new = rd(dest) if dest.exists() else {}
        judge.validate(new)
        assert new.keys() <= tasks.keys()
        pending = sorted(tasks.keys() - new.keys())
        if args.paid and pending:
            assert (
                os.environ.get("SEL_NO_PAY") == "0"
                and not args.private
                and not args.partial
            )
            assert args.limit is None or args.limit > 0
            judges = judge.Judges(args.key_file, args.out, 100.0)
            with ThreadPoolExecutor(max_workers=12) as pool:
                futures = {
                    pool.submit(judges.grade, tasks[h]): h
                    for h in pending[: args.limit]
                }
                for fut in as_completed(futures):
                    h = futures[fut]
                    v = fut.result()
                    judge.validate({h: v})
                    new[h] = v
                    judge.save(dest, new)
            print("wires", dict(judges.wires))
        stats = {
            "unique": len(tasks),
            "pending": len(tasks) - len(new),
            "reasons": dict(Counter(t["why"] for t in new.values())),
        }
        if not args.private:
            print(stats)
            return
        assert not stats["pending"] and not args.partial
        cache = known | new
        for groups in records.values():
            for rows in groups.values():
                for row in rows:
                    for method in ("online", "aligned", "alternate"):
                        if method not in row:
                            continue
                        k, text = row[method]
                        row[method] = (
                            [cache[k]["score_low"], cache[k]["score_high"], 1, text]
                            if k
                            else [0, 0, 0, text]
                        )
        print(
            json.dumps(
                {"stats": stats, "counts": bymodel, "results": records},
                ensure_ascii=False,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
