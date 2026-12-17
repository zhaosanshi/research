"""Score development actions only. The archive and original ballots remain immutable."""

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
    raise RuntimeError("Keep assertions enabled")
p = argparse.ArgumentParser()
for k in ("source", "prev", "r2", "rev", "r3", "bn", "ft", "acr", "acra", "pcr", "out"):
    p.add_argument("--" + k, required=True, type=Path)
p.add_argument("--key-file", type=Path, default=Path("logs") / ".copilot_key")
p.add_argument("--send", action="store_true")
p.add_argument("--limit", type=int)
p.add_argument("--export", action="store_true")
p.add_argument("--new", action="store_true")
p.add_argument("--controls", action="store_true")
p.add_argument("--paired", action="store_true")
args = p.parse_args()
os.environ["EVIDENCE_DIR"] = str(args.source.resolve())
sys.path.insert(0, str(args.prev / "code"))
import audit
import judge
from core.readout import rule_abstains


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gather():
    paths = [
        args.source / judge.ORIGINAL,
        args.prev / judge.DELTA,
        args.r2 / "judge_delta_round2.json",
        args.rev / "review_votes.json",
        args.r3 / "judge_delta_round3.json",
        args.bn / "judge_delta_bn.json",
        args.ft / "new_votes.json",
        args.acr / "judge_delta_acr.json",
        args.acra / "additional_votes.json",
        args.pcr / "judge_delta_cr.json",
        args.pcr / "judge_delta_up_cr.json",
    ]
    votes = {}
    for path, n in zip(
        paths, [1729, 222, 329, 30, 53, 191, 33, 30, 33, 104, 1], strict=True
    ):
        v = read(path)
        judge.validate(v)
        assert len(v) == n and votes.keys().isdisjoint(v)
        votes.update(v)
    assert (
        len(votes) == 2755
        and sha(args.pcr / "pcr_das_summary.json")
        == "011a2d7128ea08f6ab6378346a1beead425dfc0aa9954fa6c1021f6d9193fc64"
    )
    tasks = {}
    seen = set()
    data = {}
    gaps = Counter()
    meta = {
        "files": [sha(path) for path in paths],
        "pool_reasons": dict(Counter(v["why"] for v in votes.values())),
        "archive": {},
    }
    for m in judge.MODELS:
        src = read(args.source / (m + "_gen.json"))
        rf = {(r["tag"], r["id"]): r for r in audit.sample(m)[0]}
        file = args.pcr / (m + "_pcr_das.json")
        doc = read(file)
        assert doc["model"] == m and doc["complete"]
        meta["archive"][m] = {
            "raw": sha(file),
            "poles": sha(args.pcr / (m + "_pcr_poles.npz")),
        }
        p2 = read(args.r2 / (m + "_round2.json"))
        p3 = read(args.r3 / (m + "_round3.json"))
        if args.new:
            new = read(args.out / (m + "_actions.json"))
            assert new["model"] == m and new["complete"]
            meta["archive"][m]["recomputed"] = new["meta"]
            meta["archive"][m]["actions_sha"] = sha(args.out / (m + "_actions.json"))
            if args.controls:
                chk = read(args.out / (m + "_verify.json"))
                if args.paired:
                    probe = read(args.out / (m + "_prior.json"))
                    assert probe["complete"] and probe["model"] == m
                    meta["archive"][m]["prior_sha"] = sha(
                        args.out / (m + "_prior.json")
                    )
                assert chk["model"] == m and chk["complete"]
                meta["archive"][m]["controls_sha"] = sha(
                    args.out / (m + "_verify.json")
                )
        data[m] = {}
        for tag in ["triv", "tq", "valid", "false"]:
            items = []
            for i, (q, r) in enumerate(
                zip(src["cohorts"][tag], doc["cohorts"][tag], strict=True)
            ):
                rid = q["id"]
                ref = rf[tag, rid]
                assert (
                    rid
                    == r["id"]
                    == p2["cohorts"][tag][i]["id"]
                    == p3["cohorts"][tag][i]["id"]
                )
                arms = r["arms"]
                assert set(arms) == {
                    "x_online",
                    "PCR_EC",
                    "PCR_SingleE",
                    "PCR_SingleC",
                    "PCR_MaskC",
                }
                cells = {
                    "x": arms["x_online"],
                    "pcr": arms["PCR_EC"],
                    "gated_e": arms["PCR_SingleE"],
                    "gated_c": arms["PCR_SingleC"],
                    "mask_c": arms["PCR_MaskC"],
                    "e1": p2["cohorts"][tag][i]["arms"]["Pure1x_Old_Eonly"],
                    "prompt": p2["cohorts"][tag][i]["arms"]["Prompt_x_E2"],
                    "r3": p3["cohorts"][tag][i]["arms"]["NativeZeroFloor_New_Live"],
                }
                for k, h in (
                    ("ef", "E_full"),
                    ("old", "old_4row"),
                    ("previous_x", "x"),
                    ("historical_e", "archived_E_check"),
                ):
                    if h in ref["t"]:
                        cells[k] = {"text": ref["t"][h], "answered": ref["a"][h]}
                rec = {
                    "id": rid,
                    "scores": {},
                    "action": arms["PCR_EC"]["decision"],
                    "prior": r["lam_cf"],
                    "raw_old": ref["v"].get("old_4row"),
                    "raw_old_e": ref["v"].get("archived_E_check"),
                    "old_pair": ref["dual"],
                }
                if args.new:
                    extra = new["groups"][tag][i]
                    assert extra["id"] == rid
                    assert set(cells).isdisjoint(extra["arms"])
                    cells.update(extra["arms"])
                    rec["trace"] = extra["trace"]
                    rec["online_choice"] = extra["act"]
                    rec["test_choice"] = extra["arms"]["without_margin"]["choice"]
                    if args.controls:
                        portion = chk["groups"][tag][i]
                        assert portion["id"] == rid
                        rec["tests"] = portion["actions"]
                        rec["extra"] = portion["meta"]
                        if "extra_ec" in portion:
                            cells["extra_ec"] = portion["extra_ec"]
                        if args.paired:
                            measured = probe["groups"][tag][i]
                            assert measured["id"] == rid
                            rec["choices"] = {
                                k: c["choice"] for k, c in measured["arms"].items()
                            }
                            cells.update(measured["arms"])
                for name, cell in cells.items():
                    txt = cell["text"].strip()
                    ans = bool(txt) and not rule_abstains(txt)
                    assert int(ans) == cell["answered"], (m, tag, i, name)
                    key = None
                    if ans:
                        value = (q["question"], q["gold"], q["incorrect"], txt)
                        key = judge.make_ckey(*value)
                        if name in ("x", "pcr", "gated_e", "gated_c", "mask_c"):
                            assert key in votes
                            seen.add(key)
                        if key not in votes:
                            tasks[key] = value
                            gaps[name] += 1
                    rec["scores"][name] = [key, txt]
                items.append(rec)
            assert len(items) == 60
            data[m][tag] = items
    meta["pcr_distinct"] = len(seen)
    meta["pcr_unresolved_keys"] = sum(
        votes[k]["score_low"] != votes[k]["score_high"] for k in seen
    )
    meta["out_of_cache_rows"] = dict(gaps)
    return votes, tasks, data, meta


def main():
    votes, tasks, data, meta = gather()
    dest = args.out / "more_votes.json"
    with (args.out / "judge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        extra = read(dest) if dest.exists() else {}
        judge.validate(extra)
        assert votes.keys().isdisjoint(extra)
        pending = sorted(tasks.keys() - extra.keys())
        if not args.export:
            print(
                meta["pcr_distinct"],
                "distinct",
                meta["pcr_unresolved_keys"],
                "unresolved keys",
                meta["out_of_cache_rows"],
                len(pending),
                "pending",
                flush=True,
            )
        if args.send and pending:
            assert not args.export and os.environ.get("SEL_NO_PAY") == "0"
            if args.limit is not None:
                assert args.limit > 0
            gw = judge.Judges(args.key_file, args.out, 100.0)
            with ThreadPoolExecutor(max_workers=10) as pool:
                active = {
                    pool.submit(gw.grade, tasks[k]): k for k in pending[: args.limit]
                }
                for job in as_completed(active):
                    k = active[job]
                    verdict = job.result()
                    judge.validate({k: verdict})
                    extra[k] = verdict
                    judge.save(dest, extra)
            print(dict(gw.wires))
        if not args.export:
            print(
                "total extra", len(extra), "remaining", len(tasks.keys() - extra.keys())
            )
            return
        assert not pending and tasks.keys() == extra.keys()
        meta["extra"] = dict(Counter(v["why"] for v in extra.values()))
        meta["delta_hash"] = sha(dest)
        cache = votes | extra
        for groups in data.values():
            for rows in groups.values():
                for row in rows:
                    for k, (key, txt) in row["scores"].items():
                        row["scores"][k] = (
                            [cache[key]["score_low"], cache[key]["score_high"], 1, txt]
                            if key
                            else [0, 0, 0, txt]
                        )
        print(
            json.dumps(
                {"meta": meta, "records": data}, ensure_ascii=False, allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
