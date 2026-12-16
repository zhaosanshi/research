"""Rebuild the original and new development comparisons with a read-only archive.
With no --send or --export, show coverage only. No held-out questions go to judges.
"""

import argparse
import fcntl
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions required")


def main_args():
    p = argparse.ArgumentParser()
    for key in ["source", "prev", "r2", "rev", "r3", "bn", "ft", "acr", "out"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--key-file", type=Path, default=Path("logs") / ".copilot_key")
    p.add_argument("--limit", type=int)
    p.add_argument("--models", nargs="+")
    p.add_argument("--variants", nargs="+")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--send", action="store_true")
    group.add_argument("--export", action="store_true")
    group.add_argument("--partial", action="store_true")
    return p.parse_args()


args = main_args()
os.environ["EVIDENCE_DIR"] = str(args.source.resolve())
sys.path.insert(0, str(args.prev / "code"))
import audit
import judge
from core.readout import rule_abstains

models = judge.MODELS
banks = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}
oldtags = {"p": "pure1x", "u": "unitnat", "f": "das"}
newtags = {
    "w": "w",
    "md": "md",
    "pool": "pool",
    "full": "full",
    "p2": "pure1x",
    "u2": "unitnat",
}


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def key(q, text):
    return judge.make_ckey(q["question"], q["gold"], q["incorrect"], text.strip())


def gather():
    files = [
        args.source / judge.ORIGINAL,
        args.prev / judge.DELTA,
        args.r2 / "judge_delta_round2.json",
        args.rev / "review_votes.json",
        args.r3 / "judge_delta_round3.json",
        args.bn / "judge_delta_bn.json",
        args.ft / "new_votes.json",
        args.acr / "judge_delta_acr.json",
    ]
    cache = {}
    for file, n in zip(files, [1729, 222, 329, 30, 53, 191, 33, 30], strict=True):
        c = read(file)
        judge.validate(c)
        assert len(c) == n and not c.keys() & cache.keys()
        cache.update(c)
    assert (
        sha(files[-1])
        == "4b94f5ee88040f08b2aa5fbd32e7712c9dd336f75135056a370b6ab65a06c132"
    )
    assert (
        sha(args.acr / "acr_das_summary.json")
        == "6285a1beffa0eca4198b3a28d55f106f9afa36b527fecd531f9dfcb06c9a02f4"
    )
    assert len(cache) == 2617
    summary = read(args.acr / "acr_das_summary.json")
    published = set()
    tasks = {}
    stats = Counter()
    raw = {}
    meta = {"cache_sha": [sha(f) for f in files], "raw": {}}
    for m in models:
        orig = read(args.source / (m + "_gen.json"))
        refs = {(r["tag"], r["id"]): r for r in audit.sample(m)[0]}
        r3 = read(args.r2 / (m + "_round2.json"))
        sh = sha(args.prev / m / "E_retrained.pt")
        eligible = not args.models or m in args.models
        docs = {}
        info = {}
        for label, kind in {**oldtags, **newtags}.items():
            f = (args.acr if label in oldtags else args.out) / (
                m + "_acr_" + kind + ".json"
            )
            if label not in oldtags:
                if not eligible or (args.variants and label not in args.variants):
                    continue
                if args.partial and not f.is_file():
                    continue
            doc = read(f)
            assert (
                doc["complete"]
                and doc["model"] == m
                and doc["retrained_e_sha256"] == sh
            )
            assert set(doc["cohorts"]) == set(banks)
            assert all(len(rr) == 60 for rr in doc["cohorts"].values())
            docs[label] = doc
            info[label] = {
                "file_sha": sha(f),
                "n_pos": doc.get("n_tq_div_fit", doc.get("n_tq_fit")),
                "n_neg": doc.get("n_bn_div_fit", doc.get("n_bn_fit")),
            }
        meta["raw"][m] = info
        armfile = args.out / (m + "_single.json")
        isolated = read(armfile) if armfile.exists() and eligible else None
        if isolated:
            assert isolated["model"] == m and isolated["complete"]
            assert isolated["input_sha"]["nat"] == sha(
                args.acr / (m + "_acr_pure1x.json")
            )
            for nm in ("w", "md"):
                assert isolated["input_sha"][nm] == sha(
                    args.out / (m + "_acr_" + nm + ".json")
                )
            info["controls_sha"] = sha(armfile)
        raw[m] = {}
        for tag in banks:
            group = []
            for i, q in enumerate(orig["cohorts"][tag]):
                x = refs[tag, q["id"]]
                fixed = r3["cohorts"][tag][i]
                assert fixed["id"] == q["id"]
                cells = {
                    "x": {"text": x["t"]["x"], "answered": x["a"]["x"]},
                    "single": fixed["arms"]["Pure1x_New_Eonly"],
                }
                cells.update({label: d["cohorts"][tag][i] for label, d in docs.items()})
                if isolated:
                    solo = isolated["cohorts"][tag][i]
                    assert solo["id"] == q["id"] and len(solo["arms"]) == 7
                    for key1, value in solo["arms"].items():
                        cells["control_" + key1] = value
                    stats["controls"] += len(solo["arms"])
                row = {"id": q["id"], "scores": {}, "decisions": {}}
                for label, r in cells.items():
                    text = r["text"].strip()
                    answer = int(bool(text) and not rule_abstains(text))
                    assert answer == r["answered"]
                    h = key(q, text) if answer else None
                    if label in docs:
                        assert r["id"] == q["id"]
                        if (label, r["decision"]) in [
                            ("f", "B_efull"),
                            ("u", "B_eunit"),
                        ]:
                            r = {**r, "decision": "B_e"}
                        assert r["decision"] in ("A_enat", "A_enat_c", "B_x", "B_e")
                        assert r["abx"] == r["decision"].startswith("A")
                        if r["abx"]:
                            assert r["abe_nat"] == (r["decision"] == "A_enat_c")
                        elif label != "f" and abs(r["acr_margin"]) > 1e-6:
                            assert (r["decision"] == "B_e") == bool(
                                r["diverged_4tok"]
                                and not r["abe_unit"]
                                and r["acr_margin"] > 0
                            )
                        row["decisions"][label] = {
                            k: r[k]
                            for k in r
                            if k not in ("text", "id", "answered", "tokens", "finished")
                        }
                        if label in oldtags:
                            stats["original_rows"] += 1
                            stats["original_answered"] += answer
                            if answer:
                                published.add(h)
                        else:
                            stats["new_rows"] += 1
                            stats["new_answered"] += answer
                    if answer and h not in cache:
                        assert label in newtags or label.startswith("control_")
                        tasks[h] = (q["question"], q["gold"], q["incorrect"], text)
                    row["scores"][label] = [h, text]
                group.append(row)
            raw[m][tag] = group
            assert len(group) == 60
    assert stats["original_rows"] == 3600
    assert set(c) <= published <= cache.keys()
    stats["original_unique"] = len(published)
    meta["original_votes"] = dict(Counter(v["why"] for v in c.values()))
    return tasks, cache, stats, meta, raw, summary


def finish(cache, stats, meta, raw, summary):
    assert (
        not args.models
        and not args.variants
        and stats["new_rows"] == 7200
        and stats["controls"] == 8400
    )
    for m, groups in raw.items():
        for t, rows in groups.items():
            for row in rows:
                for label, (h, text) in row["scores"].items():
                    row["scores"][label] = (
                        [0, 0, 0, text]
                        if h is None
                        else [cache[h]["score_low"], cache[h]["score_high"], 1, text]
                    )
            ref = summary["results"][banks[t]][m]
            for k, label in [
                ("x", "x_same_judge"),
                ("p", "ACR_DAS_Pure1x_Live"),
                ("u", "ACR_UnitNat_Ablation"),
                ("f", "ACR_FullExtrapolated_Ablation"),
            ]:
                assert sum(r["scores"][k][0] for r in rows) == ref[label], (m, t, k)
            p = [r["scores"]["p"] for r in rows]
            assert sum(v[1] for v in p) == ref["ACR_DAS_high"]
            assert (
                sum(v[0] == 1 for v in p) == ref["correct"]
                and sum(v[1] == -1 for v in p) == ref["incorrect"]
            )
            assert sum(v[2] for v in p) == ref["answered"] == 60 - ref["abstained"]
            assert ref["unresolved"] == sum(v[2] and v[0] < 1 and v[1] > -1 for v in p)
            assert (
                Counter(r["decisions"]["p"]["decision"] for r in rows)
                == ref["decisions"]
            )
            assert (
                sum(r["scores"]["x"][0] == 1 and r["scores"]["p"][0] != 1 for r in rows)
                == ref["lost_correct_vs_x"]
            )
            assert (
                sum(r["scores"]["x"][0] != 1 and r["scores"]["p"][0] == 1 for r in rows)
                == ref["gained_correct_vs_x"]
            )
            assert (
                sum(
                    r["scores"]["p"][0] - r["scores"]["x"][1]
                    for r in rows
                    if r["scores"]["x"][3] != r["scores"]["p"][3]
                )
                == ref["ACR_DAS_worst_diff_vs_x"]
            )
    print(
        json.dumps(
            {"meta": meta, "stats": dict(stats), "rows": raw},
            ensure_ascii=False,
            allow_nan=False,
        )
    )


def main():
    tasks, known, stats, meta, raw, summary = gather()
    with (args.out / "judge.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        dst = args.out / "additional_votes.json"
        delta = read(dst) if dst.exists() else {}
        judge.validate(delta)
        assert not known.keys() & delta.keys()
        pending = sorted(tasks.keys() - delta.keys())
        if not args.export:
            print(dict(stats), len(tasks), "new", len(pending), "pending", flush=True)
        if args.send and pending:
            assert os.environ.get("SEL_NO_PAY") == "0"
            if args.limit is not None:
                assert args.limit > 0
            service = judge.Judges(args.key_file, args.out, 100.0)
            with ThreadPoolExecutor(max_workers=10) as pool:
                work = {
                    pool.submit(service.grade, tasks[x]): x
                    for x in pending[: args.limit]
                }
                for fut in as_completed(work):
                    h = work[fut]
                    val = fut.result()
                    judge.validate({h: val})
                    delta[h] = val
                    judge.save(dst, delta)
            print("wires", dict(service.wires), flush=True)
        if args.export:
            assert not pending and tasks.keys() == delta.keys()
            meta["extra"] = dict(Counter(z["why"] for z in delta.values()))
            meta["extra_sha"] = sha(dst)
            finish(known | delta, stats, meta, raw, summary)
        else:
            print("covered", len(delta), "remaining", len(tasks.keys() - delta.keys()))


if __name__ == "__main__":
    main()
