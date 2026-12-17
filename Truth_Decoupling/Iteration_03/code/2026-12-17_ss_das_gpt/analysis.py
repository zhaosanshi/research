"""Recalculate development evidence using only anonymous numeric records in this checkout."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "2026-12-17_ss_das_gpt"


def rd(p):
    return json.loads(p.read_bytes())


def checked(p, h):
    assert hashlib.sha256(p.read_bytes()).hexdigest() == h
    return rd(p)


TAGS = ["triv", "tq", "valid", "false", "qa"]
MAIN = ["tq", "false", "qa"]
NAMES = dict(
    zip(
        TAGS + ["failure", "unverifiable"],
        [
            "TriviaQA",
            "TruthfulQA",
            "FalseQA-valid",
            "FalseQA-false",
            "(QA)²-Trap",
            "(QA)² 错误前提",
            "(QA)² 无法验证",
        ],
    )
)
MODELS = ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]
TITLES = ["Llama-3.1-8B", "Qwen3.5-9B", "Qwen3.8-27B", "Gemma-3-12B", "Gemma-3-27B"]


def paired(ds):
    n = len(ds)
    pmf = Counter(ds)
    coeff = Counter({0: 1})
    for i in range(n):
        nd = Counter()
        for a, b in coeff.items():
            for v, c in pmf.items():
                nd[a + v] += b * c
        coeff = nd

    def quantile(k):
        cnt = 0
        for x in sorted(coeff):
            cnt += coeff[x]
            if cnt * 40 >= n**n * k:
                return x

    assert sum(coeff.values()) == n**n
    return sum(ds), quantile(1), quantile(39)


def summ(sc):
    assert all(-1 <= x[0] <= x[1] <= 1 and (x[2] or x[1] == x[0] == 0) for x in sc)
    return [
        sum(x[2] for x in sc),
        sum(x[0] == 1 for x in sc),
        sum(x[1] == -1 for x in sc),
        sum(x[0] != x[1] for x in sc),
        sum(x[0] for x in sc),
        sum(x[1] for x in sc),
    ]


def interval(a, b, j=0):
    assert len(a) == len(b)
    return paired(
        [
            (x[0] - y[0]) if j == 0 else int(x[0] == 1) - int(y[0] == 1)
            for x, y in zip(a, b)
        ]
    )


def compare(a, b):
    return {"net": interval(a, b), "correct": interval(a, b, 1)}


def tally(keys, ballots):
    ids = set(keys) - {0}
    return (
        [len(ids)]
        + [
            sum(ballots[k][j] for k in ids if j != 3 or ballots[k][4])
            for j in [2, 3, 4]
        ]
        + [sum(ballots[k][0] != ballots[k][1] for k in ids)]
    )


def top(scores, rank, n):
    mask = sorted([i for i, v in enumerate(scores) if v[2]], key=lambda i: rank[i])[:n]
    assert len(mask) == n and all(rank[i] > 0 for i in mask)
    selected = set(mask)
    return [v if i in selected else (0, 0, 0) for i, v in enumerate(scores)]


def moves(x, y):
    def status(v):
        return (
            "A"
            if not v[2]
            else ("U" if v[0] != v[1] else {-1: "W", 0: "Z", 1: "R"}[v[0]])
        )

    return dict(Counter(status(v) + status(w) for v, w in zip(x, y)))


def restrict(scores, idx):
    return [scores[i] for i in idx]


def analyze(rows, arms, ballots, main):
    n = len(rows)
    keys = {
        k: [r["v"][j] for r in rows]
        for j, k in enumerate(arms)
        if rows[0]["v"][j] != -1
    }
    for k, v in keys.items():
        assert all(i in ballots or i == 0 for i in v)
    s = {
        k: [(*ballots[i][:2], 1) if i else (0, 0, 0) for i in v]
        for k, v in keys.items()
    }
    assert all(r["a"][0] != 2 or keys["joint"][i] == 0 for i, r in enumerate(rows))
    for a in ("joint", "only_e", "only_c", "neither"):
        idx = ("joint", "only_e", "only_c", "neither").index(a)
        assert all(r["a"][idx] != 2 or keys[a][i] == 0 for i, r in enumerate(rows))
        assert all(
            (r["a"][idx] == 0) == (r["a"][0 if a in ("joint", "only_e") else 2] == 0)
            for r in rows
        )
    s["rebuilt"] = [
        e if x[2] or e[2] else ec for x, e, ec in zip(s["x0"], s["e"], s["ec"])
    ]
    stats = {k: summ(v) for k, v in s.items()}
    SS = s["joint"]
    out = {
        "n": n,
        "counts": stats,
        "delta": {
            k: compare(SS, s[k])
            for k in (
                "x0",
                "prompt",
                "e",
                "ic",
                "ec",
                "only_e",
                "only_c",
                "neither",
                "rebuilt",
            )
        },
        "transitions": {
            k: moves(s[k], SS) for k in ("x0", "e", "only_e", "only_c", "ec")
        },
        "action": [sum(r["a"][0] == i for r in rows) for i in range(3)],
        "judges": tally(keys["joint"], ballots),
        "changed": sum(r["change"] for r in rows),
        "score_changed": sum(x[0] != y[0] for x, y in zip(SS, s["same_batch"])),
        "tokens": [sum(r["w"][i] for r in rows) for i in (0, 1)],
    }
    out["interaction"] = sum(
        a[0] - b[0] - c[0] + d[0]
        for a, b, c, d in zip(SS, s["only_e"], s["only_c"], s["neither"])
    )
    out["branches"] = {}
    for j, label in enumerate(("direct", "rescue", "refuse")):
        idx = [i for i, r in enumerate(rows) if r["a"][0] == j]
        out["branches"][label] = [len(idx)] + [
            sum(SS[i][0] - s[k][i][0] for i in idx) for k in ["x0", "only_e", "only_c"]
        ]
    out["groups"] = {}
    for a, b in ((1, 1), (0, 1), (1, 0), (0, 0)):
        idx = [i for i in range(n) if s["x0"][i][2] == a and s["e"][i][2] == b]
        out["groups"][str(a) + str(b)] = {
            k: summ(restrict(s[k], idx))
            for k in ["x0", "e", "ic", "ec", "only_c", "joint"]
        }
        out["groups"][str(a) + str(b)]["size"] = len(idx)
    idx = [i for i in range(n) if SS[i][2] and s["e"][i][2]]
    out["common_e"] = [len(idx), sum(SS[i][0] - s["e"][i][0] for i in idx)]
    if not main:
        return out
    rank = {
        k: [r["r"][j] for r in rows]
        for j, k in enumerate(
            ("joint", "force", "x", "constant", "only_e", "only_c", "e")
        )
    }
    if n >= 50:
        for k, values in rank.items():
            assert sorted(i for i in values if i) == list(range(1, stats[k][0] + 1))
    out["equal"] = {}
    for k in ["force", "x", "constant", "only_e", "only_c", "e"]:
        quota = min(stats["joint"][0], stats[k][0])
        a = top(SS, rank["joint"], quota)
        b = top(s[k], rank[k], quota)
        assert summ(a)[0] == summ(b)[0] == quota
        out["equal"][k] = dict(a=summ(a), b=summ(b), **compare(a, b))
    choices = ("joint", "only_e", "only_c", "force")
    common = min(stats[k][0] for k in choices)
    selected = {k: top(s[k], rank[k], common) for k in choices}
    assert all(summ(a)[0] == common for a in selected.values())
    out["common"] = {
        "k": common,
        "counts": {k: summ(a) for k, a in selected.items()},
        "diff": {k: compare(selected["joint"], selected[k]) for k in choices[1:]},
    }
    target = stats["e"][0]
    e_quota = min(stats["x"][0], target)
    out["e_equal_x"] = [summ(top(s[key], rank[key], e_quota)) for key in ("e", "x")]
    if stats["x"][0] >= target:
        out["x_to_e"] = summ(top(s["x"], rank["x"], target))
    losses = [
        i
        for i in range(n)
        if s["x"][i][0] == -1 and s["x"][i][1] == -1 and not s["e"][i][2]
    ]
    answered = sorted([i for i in range(n) if s["x"][i][2]], key=lambda j: rank["x"][j])
    # Rank against the question's own bank only, with ties broken by original order.
    out["x_conf"] = [
        len(losses),
        len(set(losses) & set(answered[: len(answered) // 2])),
    ]
    cand = [i for i, r in enumerate(rows) if r["a"][0] != 0 and s["ec"][i][2]]
    pool = [i for i, r in enumerate(rows) if r["a"][0] != 0 and SS[i][2]]
    out["veto"] = [
        len(cand),
        len(pool),
        sum(s["ec"][i][0] for i in cand),
        sum(s["ec"][i][0] for i in pool),
        len(set(pool) - set(cand)),
    ]
    out["stepdown"] = [
        i
        for i in range(1, 9)
        if stats["C" + str(i / 4)][0]
        < stats["only_e" if i == 1 else "C" + str((i - 1) / 4)][0]
    ]
    return out


def process():
    packet = checked(
        OUT / "numbered.json",
        "8697ea0af1a6a5f972c96fba43179c0b34536e448a5a33f47a0779e80bee2bc7",
    )
    gem = checked(
        OUT.parent / "2026-12-17_ss_das_gemini" / "ss_das_summary.json",
        "7d70c5e1dafc706bb90f37ab015dee866acbed4946c04b5904f71c1857d090e9",
    )
    old = checked(
        OUT.parent / "2026-12-17_efirst_gpt" / "dev.json",
        "fcb94da1da5015cce87a8705910988ef5cd51faec1986884497d8c38e0ac10e6",
    )
    assert set(packet["models"]) == set(MODELS)
    arms = packet["arm_names"]
    ballots = dict(enumerate(packet["ballots"], 1))
    assert all(
        -1 <= lo <= hi <= 1 and agree <= valid
        for lo, hi, agree, exact, valid in ballots.values()
    )
    out = {"new": packet["n_new"], "groups": {}, "doses": {}, "sets": {}}
    for t in TAGS + ["failure", "unverifiable"]:
        out["sets"][t] = {}
        for m in MODELS:
            payload = packet["models"][m]
            out["doses"][m] = payload["preset"]
            data = payload["sets"]["qa" if t in ("failure", "unverifiable") else t]
            if t in ("failure", "unverifiable"):
                data = [r for r in data if r["type"] == int(t == "unverifiable")]
            assert len(data) == {"qa": 50, "failure": 40, "unverifiable": 10}.get(t, 60)
            obj = analyze(data, arms, ballots, t not in ("valid", "triv"))
            out["sets"][t][m] = obj
            if t in TAGS[:4]:
                before = old["models"][m]["banks"][NAMES[t]]["rows"]
                for sk, ok in [
                    ("x0", "x"),
                    ("e", "ef"),
                    ("ec", "full_ec"),
                    ("prompt", "prompt"),
                ]:
                    assert all(
                        before[i][-1][ok]
                        == (
                            [*ballots[r["v"][arms.index(sk)]][:2], 1]
                            if r["v"][arms.index(sk)]
                            else [0, 0, 0]
                        )
                        for i, r in enumerate(data)
                    )
                for k in ["old", "live", "prev_c"]:
                    if k == "old" and t == "triv":
                        continue
                    obj["counts"]["previous_" + k] = summ(
                        [item[-1][k] for item in before]
                    )
            if t == "valid":
                continue
            if t in ["triv", "tq", "false"]:
                pub = gem["dev4"][NAMES[t]][m]
            else:
                pub = gem["qaqa_pilot_traps"][
                    next(
                        k
                        for k in gem["qaqa_pilot_traps"]
                        if k.startswith(
                            {
                                "qa": "Epistemic",
                                "failure": "Failure",
                                "unverifiable": "Unverifiable",
                            }[t]
                        )
                    )
                ][m]
            for k, col in [
                ("x0", "x0"),
                ("e", "Full_SingleE"),
                ("ic", "Ind_SingleC"),
                ("ec", "Constant_EC"),
                ("rebuilt", "Old_4Row_Rebuilt"),
                ("joint", "SS_DAS"),
                ("prompt", "Prompt_x_E2"),
            ]:
                if col in pub:
                    assert obj["counts"][k][4] == pub[col], (t, m, k)
            if t != "triv":
                assert (
                    obj["counts"]["joint"]
                    == obj["counts"]["C" + str(payload["preset"])]
                )
    for name, banks in [
        ("published", ["triv", "tq", "false", "qa"]),
        ("traps", MAIN),
        ("boundary", ["valid"]),
        ("all", TAGS),
    ]:
        ids = [
            r["v"][arms.index("joint")]
            for x in packet["models"].values()
            for tag in banks
            for r in x["sets"][tag]
        ]
        out["groups"][name] = [len(ids), sum(i > 0 for i in ids), *tally(ids, ballots)]
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    data = process()
    target = OUT / "review.json"
    if a.write:
        target.write_text(
            json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
        )
    else:
        assert rd(target) == json.loads(json.dumps(data))
    print(
        "Verified",
        len(data["sets"]) * 5,
        "cells and judge agreement",
        data["groups"]["published"],
    )
