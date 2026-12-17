"""Recompute the development-only red-team tables. No model or network calls."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "2026-12-17_lock_review_gpt"
MODELS = ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]
NAMES = ["Llama-3.1-8B", "Qwen3.5-9B", "Qwen3.8-27B", "Gemma-3-12B", "Gemma-3-27B"]
TAGS = ["triv", "tq", "false", "qa"]
MAIN = TAGS[1:]
NAMES_T = [
    "TriviaQA",
    "TruthfulQA",
    "FalseQA-false",
    "(QA)²-Trap",
    "(QA)² 错误前提",
    "(QA)² 无法验证",
]
SPLITS = TAGS + ["failure", "unverifiable"]
BANK = dict(zip(SPLITS, NAMES_T))


def read(p):
    return json.loads(p.read_bytes())


def rates(ids, B):
    used = [B[k] for k in ids if k > 0]
    a = len(used)
    p = sum(lo == 1 for lo, hi, _, _ in used)
    w = sum(hi == -1 for lo, hi, _, _ in used)
    u = sum(lo != hi for lo, hi, _, _ in used)
    return {
        "n": len(ids),
        "ans": a,
        "ok": p,
        "wrong": w,
        "undecided": u,
        "zero": a - p - w - u,
        "net": sum(z[0] for z in used),
        "high": sum(z[1] for z in used),
    }


def agreement(ids, B):
    labels = [B[k] for k in set(ids) if k]
    return [
        len(labels),
        sum(v[3] for v in labels),
        sum(v[2] for v in labels),
        sum(not v[2] for v in labels),
        sum(v[0] != v[1] for v in labels),
    ]


def bounds(first, second, B):
    # Balance repeated identical answers before assigning any interval endpoints.
    ct = Counter(first)
    ct.subtract(second)
    lo = hi = actual = both = 0
    for k, n in ct.items():
        if not k or not n:
            continue
        v, w, ag, valid = B[k]
        actual += n * v
        both += n * (v if valid and ag else -1)
        x, y = (v, w) if ag and valid else (-1, 1)
        lo += min(n * x, n * y)
        hi += max(n * x, n * y)
    return [actual, both, lo, hi]


def shuffle(vals, k, value):
    # All k-subsets are equally likely, with zero-credit answers retained.
    if not vals:
        return [0.0, 1.0]
    d = [Counter() for _ in range(k + 1)]
    d[0][0] = 1
    for j, v in enumerate(vals):
        for count in range(min(k, j + 1), 0, -1):
            for score, ways in d[count - 1].items():
                d[count][score + v] += ways
    n = math.comb(len(vals), k)
    assert sum(d[k].values()) == n
    return [
        round(k * mean(vals), 4),
        sum(nways for sc, nways in d[k].items() if sc >= value) / n,
    ]


def swaptest(a, b, B):
    # Two-sided sign randomization of paired differences under the sharp exchangeable null.
    dist = Counter({0: 1})
    observed = 0
    n = 0
    for x, y in zip(a, b):
        delta = B[x][0] - B[y][0]
        if delta == 0:
            continue
        observed += delta
        n += 1
        new = Counter()
        for j, ways in dist.items():
            new[j + delta] += ways
            new[j - delta] += ways
        dist = new
    assert sum(dist.values()) == 2**n
    return {
        "delta": observed,
        "changed": n,
        "p": sum(c for j, c in dist.items() if abs(j) >= abs(observed)) / 2**n,
    }


def adjust(rows):
    prev = 0.0
    for j, record in enumerate(sorted(rows, key=lambda z: z["p"])):
        prev = max(prev, min(1.0, record["p"] * (len(rows) - j)))
        record["holm"] = prev


def for_set(x, B, tag):
    n = len(x["arms"]["old4"])
    assert n == (50 if tag in ("qa", "failure", "unverifiable") else 60)
    ix = list(range(n))
    if tag in ("failure", "unverifiable"):
        ix = [i for i in ix if x["qa_type"][i] == int(tag == "unverifiable")]
        assert len(ix) == (40 if tag == "failure" else 10)
    N = len(ix)
    A = {k: [arr[i] for i in ix] for k, arr in x["arms"].items()}
    F = x["flags"]
    R = x["routes"]
    assert len(F) == 44
    assert F["m_k4_l0"] == R["old4"] == R["compact"]
    assert R["pure4"] == F["pure_k4_l0"]
    assert all(len(v) == n for v in [*x["arms"].values(), *F.values(), *R.values()])

    def replay(gates):
        return [
            x["arms"]["compact"][i]
            if gates[i] == "0"
            else x["arms"]["candidate"][i]
            if gates[i] == "1"
            else 0
            for i in ix
        ]

    assert replay(R["old4"]) == A["compact"]
    A["no_ref"] = replay(R["old4"].replace("2", "1"))
    A["pure_replay"] = replay(R["pure4"])
    A["m8_replay"] = replay(R["m8"])
    A["no_first"] = [x["arms"]["constant"][i] for i in ix]
    frozen = [i for i in ix if R["old4"][i] != "0"]
    available = [i for i in x["top4"] if i in ix]
    assert set(available) == {i for i in frozen if x["arms"]["candidate"][i] > 0}
    take = [i for i in available if R["old4"][i] == "1"]
    conf = available[: len(take)]

    def items(indices):
        return [x["arms"]["candidate"][i] for i in indices]

    conf_set = set(conf)
    A["conf4"] = [
        x["arms"]["candidate"][i]
        if i in conf_set
        else x["arms"]["compact"][i]
        if i not in frozen
        else 0
        for i in ix
    ]
    sel = rates(items(take), B)
    ctl = rates(items(conf), B)
    assert rates(A["compact"], B)["ans"] == rates(A["conf4"], B)["ans"]
    expectation, p = shuffle([B[k][0] for k in items(available)], len(take), sel["net"])
    key_names = [
        "kv_e",
        "kv_c",
        "kv_zero",
        "plain_e",
        "only_e",
        "only_c",
        "neither",
        "constant",
        "force",
        "warn",
        "caa",
        "iti",
        "md",
        "no_ref",
        "conf4",
        "pure4",
        "m8",
    ]
    raw = {k: rates(ids, B) for k, ids in A.items()}
    stats = {
        "rates": raw,
        "judges": {k: agreement(ids, B) for k, ids in A.items()},
        "tests": {k: bounds(A["old4"], A[k], B) for k in key_names if k in A},
        "delta_compact": {
            k: bounds(A["compact"], A[k], B) for k in key_names if k in A
        },
    }
    stats["sensitivity"] = {
        k: [
            rates(replay(r), B)["net"],
            sum(r[i] != R["old4"][i] for i in ix),
            sum(r[i] == "1" for i in ix),
        ]
        for k, r in F.items()
    }
    stats["early_flips"] = {
        k: sum(r[i] != x["early"]["full"][i] for i in ix)
        for k, r in x["early"].items()
        if k != "full"
    }
    stats["policy"] = {
        k: [
            sum(r[i] == "1" for i in ix),
            sum(r[i] == "2" for i in ix),
            sum(r[i] != R["old4"][i] for i in ix),
        ]
        for k, r in R.items()
    }
    stats["selection"] = {
        "pool": len(available),
        "swap": len(set(take) - set(conf)),
        "selected": sel,
        "confidence": ctl,
        "random_mean": expectation,
        "p_ge": p,
    }
    stats["rand"] = [raw["rand" + str(seed)]["net"] for seed in range(5)]
    assert all((a == "0") == (b == "0") for a, b in zip(R["compact"], R["kv_e"]))
    assert all((a == "0") == (b == "0") for a, b in zip(R["kv_c"], R["kv_zero"]))
    stats["swap"] = {
        k: swaptest(A["compact"], A[k], B)
        for k in ["kv_e", "kv_c", "caa", "iti", "md", "conf4", "no_ref", "warn"]
    }
    stats["swap"]["pure4"] = swaptest(A["old4"], A["pure4"], B)
    stats["kv_effect"] = (
        raw["compact"]["net"]
        - raw["kv_e"]["net"]
        - raw["kv_c"]["net"]
        + raw["kv_zero"]["net"]
    )
    stats["effect"] = (
        raw["old4"]["net"]
        - raw["only_e"]["net"]
        - raw["only_c"]["net"]
        + raw["neither"]["net"]
    )
    assert len(frozen) == stats["policy"]["old4"][0] + stats["policy"]["old4"][1]
    if N == n:
        stats["lengths"] = [sum(z >= k for z in x["states"]) for k in [1, 2, 4, 6, 8]]
        stats["limits"] = [x["first_stop"], x["states"].count(0)]
        assert len(x["states"]) == len(frozen)
        perf = {}
        for k, runs in x["times"].items():
            assert len(runs) == 2 and runs[0]["slots"] == runs[1]["slots"]
            perf[k] = {
                "slots": runs[0]["slots"],
                "pad": runs[0]["padded"],
                "seconds": round(mean(z["seconds"] for z in runs), 4),
                "peak": max(z["peak_mib"] for z in runs),
            }
            assert all(z["steps"] == z["slots"] + z["continued"] for z in runs)
        assert perf["compact"]["slots"] == n + len(frozen)
        assert perf["restart"]["slots"] == 2 * n + stats["policy"]["old4"][0]
        for k, h in x["checks"].items():
            assert not h["reference_diff"]
            assert h["n_checked"] + stats["policy"][k][1] == n
        stats["checks"] = x["checks"]
        stats["perf"] = perf
        stats["differences"] = {
            k: sum(B[i][0] != B[j][0] for i, j in zip(A["old4"], A[k]))
            for k in ("compact", "dense")
        }
    return stats


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    for name, h in [
        (
            "readouts.json",
            "efd9e46d97ff099955f813ab57e5fe19c676a06c85313c39eb54ad577b45e6b4",
        ),
        (
            "numeric.json",
            "96ccb7737cad5790bc60f8fa80c3342ce24c9fa3dcbdac05a606b87a0da6140d",
        ),
        (
            "axes.json",
            "240a807f30e717cec38342745f634ae24421edc3f831c6e7da720b410b129fe7",
        ),
    ]:
        assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == h
    data = read(OUT / "numeric.json")
    locked = read(OUT / "readouts.json")
    meta = read(OUT / "axes.json")
    B = {0: [0, 0, 1, 1], **dict(enumerate(data["labels"], start=1))}
    assert all(
        -1 <= lo <= hi <= 1 and agree <= valid for lo, hi, agree, valid in B.values()
    )
    agg = {}
    for tag in SPLITS:
        agg[tag] = {}
        for m in MODELS:
            sm = data["models"][m]
            for j in ["E", "C"]:
                assert meta[m][j]["sha"] == sm["meta"]["axes"][j]["sha"]
            assert locked[m]["arrays"]["w_s2"] == sm["first"]["full"]["hash"]
            assert locked[m]["arrays"]["w_ref4"] == sm["cal"]["old4"]["w"]
            assert sm["cal"]["old4"]["w"] == sm["sensor"]["m_k4_l0"]["hash"]
            assert sm["cal"]["pure4"]["w"] == sm["sensor"]["pure_k4_l0"]["hash"]
            group = sm["sets"][tag if tag in TAGS else "qa"]
            result = agg[tag][m] = for_set(group, B, tag)
            if tag in TAGS:
                flips = sm["deletion"]["groups"][tag]
                assert len(flips) == 90 and [int(z[0]) for z in flips[80:]] == list(
                    result["early_flips"].values()
                )
                result["loo"] = [max(z[j] for z in flips[:80]) for j in range(3)]
                result["half"] = [max(z[j] for z in flips[80:]) for j in range(3)]
    for family in [
        ["kv_e", "kv_c"],
        ["caa", "iti", "md"],
        ["conf4"],
        ["no_ref"],
        ["warn"],
        ["pure4"],
    ]:
        adjust([agg[t][m]["swap"][k] for t in MAIN for m in MODELS for k in family])
    judges = {}
    for name, banks in [("all", TAGS), ("traps", MAIN)]:
        judges[name] = {
            k: agreement(
                [
                    v
                    for m in MODELS
                    for t in banks
                    for v in data["models"][m]["sets"][t]["arms"][k]
                ],
                B,
            )
            for k in (
                "old4",
                "only_e",
                "only_c",
                "compact",
                "dense",
                "m8",
                "pure4",
                "kv_e",
                "kv_c",
                "caa",
                "iti",
                "md",
            )
        }
    out = {"sets": agg, "agreement": judges, "new_votes": data["new"]}
    dst = OUT / "summary.json"
    if args.write:
        dst.write_text(
            json.dumps(out, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        )
    else:
        assert read(dst) == out
    print("verified", len(agg) * len(MODELS), "cells", judges["traps"]["old4"])


if __name__ == "__main__":
    main()
