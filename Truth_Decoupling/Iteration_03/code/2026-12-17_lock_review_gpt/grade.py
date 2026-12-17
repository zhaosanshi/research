"""Private archive reader. The default only checks existing ballots; --send enables the project's appointed judges."""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Semaphore


def main():
    p = argparse.ArgumentParser()
    for k in ["archives", "source", "out"]:
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--key-file", type=Path)
    p.add_argument("--send", action="store_true")
    p.add_argument("--export", action="store_true")
    p.add_argument("--take", type=int)
    p.add_argument("--cap", type=int)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("use Python without -O")
    base = args.archives
    src = args.source.resolve()
    out = args.out
    os.environ["EVIDENCE_DIR"] = str(src)
    prev = base / "unitgap_52c0159_20261216_1957"
    sys.path.insert(0, str((prev / "code").resolve()))
    import judge

    def rd(path):
        return json.loads(path.read_bytes())

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    j9 = base / "2026-12-17_ss_das_gemini"

    def ext(name):
        return src.with_name(src.name + name)

    paths = [
        src / "judge_verdict_cache.json",
        prev / "judge_delta.json",
        ext("_round2") / "judge_delta_round2.json",
        base / "review_a4e76a7_20261216/review_votes.json",
        ext("_round3") / "judge_delta_round3.json",
        ext("_benign_null") / "judge_delta_bn.json",
        base / "first_token_6a908ca_20261217/new_votes.json",
        src.with_name("ep_das_4gpu_20261217_acr") / "judge_delta_acr.json",
        base / "acr_audit_863e89c_20261217/additional_votes.json",
        base / "2026-12-17_pcr_das_gemini/judge_delta_cr.json",
        base / "2026-12-17_pcr_das_gemini/judge_delta_up_cr.json",
        base / "pcr_audit_0ecc4fd_20261217/more_votes.json",
        base / "2026-12-17_split80_and_pareto_gemini/judge_delta_split80_bo.json",
        j9 / "judge_delta_ss_das.json",
        base / "ss_audit_b9061b3_20261217/supplement_votes.json",
    ]
    votes = {}
    for file in paths:
        v = rd(file)
        judge.validate(v)
        assert not votes.keys() & v.keys()
        votes.update(v)
    assert len(votes) == 3869
    dst = out / "review_votes.json"
    extra = rd(dst) if dst.exists() else {}
    judge.validate(extra)
    assert not votes.keys() & extra.keys()
    votes.update(extra)
    tasks = {}
    counts = Counter()
    groups = {}
    qq = [
        json.loads(z)
        for z in Path("Iteration_01/newsets/bank/qaqa_pilot_bank_20261122.jsonl")
        .read_text()
        .splitlines()
        if z.strip()
    ]
    qa = [dict(q, id="qa2:" + str(q["id"]), incorrect=[]) for q in qq]
    assert len(qa) == 100
    qa = [q for q in qa if q["qtype"] in ("unverifiable", "failure")]
    assert len(qa) == 50

    def add(q, z, k):
        tx = z["text"].strip()
        assert int(bool(tx) and not judge.rule_abstains(tx)) == z["answered"]
        if not z["answered"]:
            return None
        item = q["question"], q["gold"], q["incorrect"], tx
        h = judge.make_ckey(*item)
        if h not in tasks and h not in votes:
            counts[k] += 1
        tasks[h] = item
        return h

    from dev_io import BANKS, MODELS

    for m in MODELS:
        doc = rd(src / (m + "_gen.json"))["cohorts"]
        pf = out / (m + "_probe.json")
        if not pf.exists():
            assert not args.export
            continue
        data = rd(pf)
        assert m == data["model"]
        if args.export:
            assert data["complete"]
        groups[m] = {}
        for tag, n in BANKS.items():
            refs = qa if tag == "qa" else doc[tag]
            group = data["sets"][tag]
            assert [z["id"] for z in refs] == group["ids"] and len(refs) == n
            dest = groups[m][tag] = {"ids": group["ids"], "arms": {}}
            arms = dict(group["arms"])
            for suffix in ("stream", "baseline", "cand", "factor"):
                candidate = out / (m + "_" + suffix + ".json")
                if not candidate.exists():
                    continue
                artifact = rd(candidate)
                if tag not in artifact["sets"]:
                    continue
                extra_rows = artifact["sets"][tag]
                assert extra_rows["ids"] == group["ids"]
                assert not (arms.keys() & extra_rows["arms"].keys())
                arms.update(extra_rows["arms"])
            if tag != "qa":
                split = rd(
                    base
                    / "2026-12-17_split80_and_pareto_gemini"
                    / (m + "_split80_probe.json")
                )["cohorts"][tag]
                rg = rd(ext("_round2") / (m + "_round2.json"))["cohorts"][tag]
                assert [r["id"] for r in split] == group["ids"] == [r["id"] for r in rg]
                arms.update(
                    x0=[s["outs"]["x"] for s in split],
                    plain_e=[r["arms"]["E_full"] for r in refs],
                    constant=[s["outs"]["full_ec"] for s in split],
                    warn=[s["arms"]["Prompt_x_E2"] for s in rg],
                )
                if tag != "triv":
                    oldc = rd(base / "ss_audit_b9061b3_20261217" / (m + "_force.json"))[
                        "groups"
                    ][tag]
                    assert oldc["ids"] == group["ids"]
                    arms["force"] = oldc["force"]
            for key, records in arms.items():
                assert len(records) == n
                dest["arms"][key] = [
                    add(q, z, key) for q, z in zip(refs, records, strict=True)
                ]
    for m, groups_m in groups.items():
        print(
            m,
            {
                t: [
                    sum(
                        0 if x is None else votes[x]["score_low"]
                        for x in row["arms"][k]
                    )
                    if k in row["arms"]
                    and all(x is None or x in votes for x in row["arms"][k])
                    else None
                    for k in ["old4", "m8", "pure4", "compact", "dense"]
                ]
                for t, row in groups_m.items()
            },
            flush=True,
        )
    pending = [k for k in tasks if k not in votes]
    print(
        "known",
        len(votes),
        "new",
        len(extra),
        "pending",
        len(pending),
        "by_source",
        dict(counts),
        flush=True,
    )
    if args.send and pending:
        assert (
            os.environ.get("SEL_NO_PAY") == "0"
            and args.cap
            and args.key_file
            and not args.export
        )
        todo = pending[: args.take] if args.take is not None else pending
        assert len(extra) + len(todo) <= args.cap
        api = judge.Judges(args.key_file, out, 140.0)
        api.limits = [Semaphore(n) for n in (12, 16, 12)]
        with ThreadPoolExecutor(max_workers=16) as pool:
            fs = {pool.submit(api.grade, tasks[k]): k for k in todo}
            for f in as_completed(fs):
                k = fs[f]
                v = f.result()
                judge.validate({k: v})
                extra[k] = v
                judge.save(dst, extra)
                if len(extra) % 20 == 0:
                    print("saved", len(extra), flush=True)
        judge.validate(extra)
        print("settled", len(extra), "requests", sum(api.wires.values()))

    if args.export:
        assert not args.send and not pending and extra.keys() <= tasks.keys()
        items = {
            k: [
                z["score_low"],
                z["score_high"],
                int(z["votes"][2] is None),
                int(
                    all(
                        w and w.split("->")[1] in judge.scoring.PTS
                        for w in z["votes"][:2]
                    )
                ),
            ]
            for k, z in votes.items()
            if k in tasks
        }
        judge.save(
            out / "scored_private.json",
            {
                "models": groups,
                "items": items,
                "new": len(extra),
                "contracts": [sha(Path(judge.__file__)), list(judge.SLOTS)],
            },
        )


if __name__ == "__main__":
    main()
