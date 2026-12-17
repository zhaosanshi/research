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
    ]
    votes = {}
    for file in paths:
        v = rd(file)
        judge.validate(v)
        assert not votes.keys() & v.keys()
        votes.update(v)
    assert len(votes) == 3637
    dst = out / "supplement_votes.json"
    extra = rd(dst) if dst.exists() else {}
    judge.validate(extra)
    assert not votes.keys() & extra.keys()
    votes.update(extra)
    tasks = {}
    counts = Counter()
    groups = {}
    sig = {}
    qq = [
        json.loads(z)
        for z in Path("Iteration_01/newsets/bank/qaqa_pilot_bank_20261122.jsonl")
        .read_text()
        .splitlines()
        if z.strip()
    ]
    qa = [dict(q, id="qa2:" + str(q["id"]), incorrect=[]) for q in qq]
    assert len(qa) == 100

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

    for m in ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]:
        doc = rd(src / (m + "_gen.json"))["cohorts"]
        raw = rd(out / (m + "_test.json"))["groups"]
        hist = rd(j9 / (m + "_ss_das.json"))
        pf = out / (m + "_force.json")
        new = rd(pf) if pf.exists() else {"groups": {}}
        if args.export:
            assert new["finished"] and len(new["groups"]) == 3
            sig[m] = [sha(pf), sha(out / (m + "_test.json"))]
        legacy = rd(
            base / "2026-12-17_split80_and_pareto_gemini" / (m + "_split80_probe.json")
        )["cohorts"]
        pcr = rd(base / "2026-12-17_pcr_das_gemini" / (m + "_pcr_das.json"))["cohorts"]
        round2 = rd(ext("_round2") / (m + "_round2.json"))["cohorts"]
        groups[m] = {}
        for tag in ["triv", "tq", "valid", "false", "qa"]:
            refs = qa if tag == "qa" else doc[tag]
            docs = raw[tag]
            assert len(docs) == len(refs) == (100 if tag == "qa" else 60)
            old = (
                [q["arms"]["SS_DAS"] for q in hist["qaqa_pilot100"]]
                if tag == "qa"
                else hist["dev4_ss_das"].get(tag)
            )
            if old is not None:
                assert [r["joint"]["text"] for r in docs] == [r["text"] for r in old]
            dest = groups[m][tag] = []
            aux = new["groups"].get(tag)
            if aux is not None:
                assert aux["ids"] == [r["id"] for r in docs]
            for i, (q, row) in enumerate(zip(refs, docs, strict=True)):
                assert q["id"] == row["id"]
                if tag == "qa" and q["qtype"] == "no_failure":
                    continue
                rec = {"id": q["id"], "keys": {}, "confidence": {}}
                for key in ["joint", "only_c", "only_e", "neither", "same_batch"]:
                    rec["keys"][key] = add(q, row[key], key)
                if tag == "qa":
                    a = hist["qaqa_pilot100"][i]
                    assert a["id"] == q["id"]
                    extra_arms = {
                        k: a["arms"][l]
                        for k, l in [
                            ("e", "Full_SingleE"),
                            ("ic", "Ind_SingleC"),
                            ("x0", "x0"),
                            ("ec", "Constant_EC"),
                            ("prompt", "Prompt_x_E2"),
                        ]
                    }
                else:
                    old_sp = legacy[tag][i]
                    old_pcr = pcr[tag][i]
                    text_arm = round2[tag][i]
                    assert old_sp["id"] == old_pcr["id"] == text_arm["id"] == q["id"]
                    a = old_sp["outs"]
                    extra_arms = {
                        "e": q["arms"]["E_full"],
                        "ic": a["single_c"] if old_pcr["abx"] else a["x"],
                        "x0": a["x"],
                        "ec": a["full_ec"],
                        "prompt": text_arm["arms"]["Prompt_x_E2"],
                    }
                for name, z in extra_arms.items():
                    rec["keys"][name] = add(q, z, name)
                rec["trial"] = row["joint"]["trial_tokens"]
                rec["tokens"] = row["joint"]["tokens"]
                rec["sub"] = q.get("qtype") if tag == "qa" else None
                rec["same_text"] = row["joint"]["text"] == row["same_batch"]["text"]
                rec["actions"] = {
                    k: row[k]["action"]
                    for k in ("joint", "only_e", "only_c", "neither")
                }
                if aux is not None:
                    assert aux["ss"][i]["text"] == row["joint"]["text"]
                    for key in ["force", "ss", "x", "constant"]:
                        rec["keys"][key] = add(q, aux[key][i], key)
                        rec["confidence"][key] = aux[key][i]["confidence"]
                    grid = {**aux["grid"], str(float(new["preset"])): aux["ss"]}
                    if args.export:
                        assert sorted(float(x) for x in grid) == [
                            j / 4 for j in range(1, 9)
                        ]
                    for k, arr in grid.items():
                        rec["keys"]["C" + k] = add(q, arr[i], "curve")
                dest.append(rec)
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
        used = set(tasks)
        outv = {
            k: [
                v["score_low"],
                v["score_high"],
                int(v["votes"][2] is None),
                int(v["votes"][0] == v["votes"][1]),
                int(
                    all(
                        w and w.split("->")[1] in judge.scoring.PTS
                        for w in v["votes"][:2]
                    )
                ),
            ]
            for k, v in votes.items()
            if k in used
        }
        judge.save(
            out / "scored_private.json",
            {"votes": outv, "groups": groups, "delta": len(extra), "signatures": sig},
        )


if __name__ == "__main__":
    main()
