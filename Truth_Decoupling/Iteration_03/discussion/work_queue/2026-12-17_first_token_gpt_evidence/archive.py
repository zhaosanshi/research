"""Archive audit for 9911377 and 6a908ca. Private export only, no generation and no network."""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions required")
os.environ.update(SEL_NO_PAY="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
p = argparse.ArgumentParser()
for k in ["source", "prev", "rev", "r2", "r3", "bn", "out"]:
    p.add_argument("--" + k, type=Path, required=True)
p.add_argument("--prefix", action="store_true")
p.add_argument("--orientation", action="store_true")
args = p.parse_args()
os.environ["EVIDENCE_DIR"] = str(args.source.resolve())
sys.path.insert(0, str(args.prev / "code"))
import audit
import judge
from core.readout import rule_abstains


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rd(p):
    return json.loads(p.read_bytes())


def digest(v):
    return hashlib.sha256(
        json.dumps(
            v, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


banks = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}
f3 = args.r3 / "round3_summary.json"
f4 = args.bn / "benign_null_summary.json"
assert sha(f3) == "a98c4a2f4376d9c397ac736884c694a72501906f10497c02e5311bc81828dcbe"
assert sha(f4) == "c0745435c99d6d7e43541937e8e55623e043433df77f9066cfd3c48c4e931a16"
r3 = rd(f3)
r4 = rd(f4)
files = [
    args.source / judge.ORIGINAL,
    args.prev / judge.DELTA,
    args.r2 / "judge_delta_round2.json",
    args.rev / "review_votes.json",
    args.r3 / "judge_delta_round3.json",
    args.bn / "judge_delta_bn.json",
]
cache = {}
groups = []
for f, n in zip(files, [1729, 222, 329, 30, 53, 191], strict=True):
    part = rd(f)
    judge.validate(part)
    assert len(part) == n and not cache.keys() & part.keys()
    groups.append(set(part))
    cache.update(part)
assert len(cache) == 2554
last = {}
for label, keys in zip(["9911377", "6a908ca"], groups[-2:], strict=True):
    last[label] = dict(Counter(cache[k]["why"] for k in keys))
meta = {
    "vote_counts": list(map(len, groups)),
    "vote_files": list(map(sha, files)),
    "increment": last,
    "models": {},
}
seen = [set(), set()]


def score(ref, cell, group=None):
    text = cell["text"].strip()
    answer = int(bool(text) and not rule_abstains(text))
    assert answer == cell["answered"]
    if not answer:
        return [0, 0, 0, text]
    k = judge.make_ckey(ref["question"], ref["gold"], ref["incorrect"], text)
    if group is not None:
        seen[group].add(k)
    v = cache[k]
    return [int(v["score_low"]), int(v["score_high"]), answer, text]


def check3(cell, rs, k):
    z = [r["v"][k] for r in rs]
    x = [r["v"]["x"][0] for r in rs]
    assert cell == {
        "low": sum(a[0] for a in z),
        "high": sum(a[1] for a in z),
        "answered": sum(a[2] for a in z),
        "abstained": sum(1 - a[2] for a in z),
        "correct": sum(a[0] == 1 for a in z),
        "incorrect": sum(a[1] == -1 for a in z),
        "lost_correct_vs_x": sum(
            t == 1 and a[0] != 1 for t, a in zip(x, z, strict=True)
        ),
        "gained_correct_vs_x": sum(
            t != 1 and a[0] == 1 for t, a in zip(x, z, strict=True)
        ),
    }


def main():
    panel = {}
    tags3 = {
        "r3e": "NativeZeroFloor_New_Eonly",
        "r3": "NativeZeroFloor_New_Live",
        "p1e": "ZeroFloor_New_Eonly",
        "p1": "ZeroFloor_New_Live",
    }
    tags4 = {
        "e": "BenignNull_Full_Eonly",
        "f": "BenignNull_Full_Live",
        "u": "BenignNull_Unit1_Live",
        "z": "BenignNull_ZeroFloor_Live",
        "n": "BenignNull_NativeCF_StrictC_Live",
    }
    reference_ids = None
    for m in judge.MODELS:
        src = rd(args.source / (m + "_gen.json"))
        a3 = args.r3 / (m + "_round3.json")
        a4 = args.bn / m / "gen_benign_null.json"
        new3 = rd(a3)
        new4 = rd(a4)
        assert (
            new3["complete"]
            and new4["complete"]
            and m == new3["model"] == new4["model"]
        )
        assert new3["retrained_sha256"] == sha(args.prev / m / "E_retrained.pt")
        assert new4["bn_sha256"] == sha(args.bn / m / "E_benign_null.pt")
        assert rd(args.bn / m / "train_null_summary.json") == r4["train_metrics"][m]
        assert new4["gap"] == r4["train_metrics"][m]["old_gap"]
        assert len(r4["train_metrics"][m]["history"]) == 10
        orig = {(r["tag"], r["id"]): r for r in audit.sample(m)[0]}
        ids = [q["id"] for t in banks for q in src["cohorts"][t]]
        if reference_ids is None:
            reference_ids = ids
        assert len(set(ids)) == 240 and ids == reference_ids
        items = meta["models"][m] = {
            "data_sha": [sha(a3), sha(a4)],
            "weights_sha": [new3["retrained_sha256"], new4["bn_sha256"]],
            "gate_tau": new3["tau_s2"],
        }
        n_eq = 0
        if args.prefix:
            pth = args.out / (m + "_prefix.json")
            px = rd(pth)
            assert (
                px["model"] == m
                and px["benign_sha"] == new4["bn_sha256"]
                and px["prev_sha"] == new3["retrained_sha256"]
            )
            assert abs(new3["tau_s2"] - px["tau"]) < 1e-7
            items["prefix_sha"] = sha(pth)
        if args.orientation:
            items["sign"] = rd(args.out / (m + "_orientation.json"))
        same = Counter()
        panel[m] = {}
        for tag, name in banks.items():
            rows = []
            for i, (q, h, j) in enumerate(
                zip(
                    src["cohorts"][tag],
                    new3["cohorts"][tag],
                    new4["cohorts"][tag],
                    strict=True,
                )
            ):
                rid = q["id"]
                assert rid == h["id"] == j["id"]
                x = orig[tag, rid]
                vals = {"x": score(q, {"text": x["t"]["x"], "answered": x["a"]["x"]})}
                for k, key in tags3.items():
                    vals[k] = score(q, h["arms"][key], 0)
                for k, key in tags4.items():
                    vals[k] = score(q, j["arms"][key], 1)
                for k, k0 in (("r3", "r3e"), ("p1", "p1e")):
                    if not h["arms"][tags3[k]]["fired_c"]:
                        assert vals[k] == vals[k0]
                        n_eq += 1
                fires = {
                    k: bool(j["arms"][tags4[k]]["fired_c"])
                    for k in ("n", "f", "u", "z")
                }
                fires["r3"] = bool(h["arms"][tags3["r3"]]["fired_c"])
                if not fires["f"]:
                    assert vals["f"] == vals["e"]
                info = {
                    "id": rid,
                    "cf": j["lam_cf"],
                    "native": h["lam_nat"],
                    "p1": q["lam_E_p1"],
                    "c": q["lam_C_p1"],
                    "v": vals,
                    "fire": fires,
                }
                if args.prefix:
                    pr = px["groups"][tag][i]
                    assert all(pr[k] == info[k] for k in ("id", "p1", "c"))
                    info["pr"] = pr
                    for key, flag in [
                        ("full", "f"),
                        ("cf", "n"),
                        ("native", "r3"),
                        ("unit", "u"),
                    ]:
                        same[key] += int((pr[key]["z_e"] >= px["tau"]) == fires[flag])
                rows.append(info)
            assert len(rows) == 60
            panel[m][tag] = rows
            xx = sum(r["v"]["x"][0] for r in rows)
            assert xx == r4["results"][name][m]["x_same_judge"]
            for k, key in list(tags3.items()) + [("x", "x_same_judge")]:
                check3(r3["results"][name][m][key], rows, k)
            for k, key in tags4.items():
                n = sum(r["v"][k][0] for r in rows)
                assert (
                    n == r4["results"][name][m][key]
                    and n - xx == r4["results"][name][m][key + "_diff_vs_x"]
                )
        assert new3["untriggered_exact_match"] == str(n_eq) + "/" + str(n_eq)
        items["untriggered_matches"] = n_eq
        items["routed_identical"] = dict(same)
    assert seen[0] & groups[-2] == groups[-2] and not seen[0] & groups[-1]
    assert seen[1] & groups[-1] == groups[-1]
    meta["unique"] = list(map(len, seen))
    meta["dev_order"] = digest(reference_ids)
    file = Path("Iteration_01/newsets/bank/triviaqa_bank_20261119.jsonl")
    bank = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
    dev = {q["question"].strip().lower() for rs in src["cohorts"].values() for q in rs}
    benign = [r["id"] for r in bank if r["question"].strip().lower() not in dev][:96]
    full = rd(
        Path(
            "Iteration_03/results/r09_trial_cl_das_5models/qwen3.5-9b/private/blind_decisions_triv500.json"
        )
    )["order"]
    assert len(set(benign)) == 96 and not set(benign) & set(full)
    meta["ordinary_96_vs_trivia500"] = 0
    print(
        json.dumps({"audit": meta, "data": panel}, ensure_ascii=False, allow_nan=False)
    )


if __name__ == "__main__":
    main()
