"""Read only the published development packet at 2370f65. Offline. No raw IDs or answers.

Run with --write to regenerate the two artifacts, otherwise check them byte for byte.
Python 3.9+, NumPy 2.0.2. No trained model, judging client, network or project imports.
"""

import argparse
import json
import re
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from math import comb
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]
SOURCE = BASE / "results/2026-12-17_ss_das_gpt/numbered.json"
CHECKSUM = "8697ea0af1a6a5f972c96fba43179c0b34536e448a5a33f47a0779e80bee2bc7"
TARGET = BASE / "results/2026-12-17_lock_review_gpt/statistics.json"
REPORT = BASE / "discussion/work_queue/2026-12-17_lock_review_gpt_statistics.md"
NBOOT = 40000
SEED = 20261217
MAIN = ("tq", "false", "qa")
SIZES = {"triv": 60, "tq": 60, "false": 60, "qa": 50, "failure": 40, "unverifiable": 10}
DATASET = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "false": "FalseQA-false",
    "qa": "(QA)²-Trap",
    "failure": "(QA)² 错误前提",
    "unverifiable": "(QA)² 无法核实",
}
MODELS = ("Llama-3.1-8B", "Qwen3.5-9B", "Qwen3.8-27B", "Gemma-3-12B", "Gemma-3-27B")
RANKS = ("joint", "force", "x", "constant", "only_e", "only_c", "e")
COMMON = ("joint", "only_e", "only_c", "force")
METRICS = ("net", "correct")


def read_packet():
    raw = SOURCE.read_bytes()
    if sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError(
            "Expected the unmodified, anonymous 2370f65 development packet"
        )
    # Skip the unrequested development set before decoding this fixed-format JSON.
    raw, removed = re.subn(rb'"valid":\[.*?\],"false":', b'"false":', raw)
    packet = json.loads(raw)
    assert removed == 5 and tuple(packet["models"]) == tuple(
        m.lower().replace("-3", "3") for m in MODELS
    )
    for data in packet["models"].values():
        assert set(data["sets"]) == {"triv", *MAIN}
        assert all(len(rows) == SIZES[tag] for tag, rows in data["sets"].items())
    # Indices are anonymous ballot aliases, not question numbers. Zero means no answer.
    votes = np.array([[0, 0, 1, 1, 1]] + packet["ballots"], dtype=np.int64)
    return packet["arm_names"], packet["models"], votes


def summary(keys, votes):
    points = votes[keys]
    distinct = votes[np.unique(keys[keys > 0])]
    return {
        "answered": int((keys > 0).sum()),
        "correct": int((points[:, 0] == 1).sum()),
        "wrong": int((points[:, 1] == -1).sum()),
        "unresolved": int((points[:, 0] != points[:, 1]).sum()),
        "net": int(points[:, 0].sum()),
        "distinct": len(distinct),
        "valid_two": int(distinct[:, 4].sum()),
        "agreed_score": int(distinct[:, 2].sum()),
        "arbitration": int((distinct[:, 2] == 0).sum()),
        "distinct_unresolved": int((distinct[:, 0] != distinct[:, 1]).sum()),
    }


@lru_cache(None)
def swap_p(n1, n2, magnitude):
    """Two-sided exact label swaps for paired outcomes with differences 0, ±1, ±2."""
    tail = sum(
        comb(n1, a) * comb(n2, b)
        for a in range(n1 + 1)
        for b in range(n2 + 1)
        if abs(2 * a - n1 + 4 * b - 2 * n2) >= magnitude
    )
    return tail / (1 << (n1 + n2))


def contrast(left, right, votes, natural=False):
    # One common unknown score per ballot. Cancel exact duplicates before taking
    # adversarial endpoints, including any repeats in the same model and bank.
    signed = Counter(left)
    signed.subtract(right)
    signed.pop(0, None)
    active = [k for k, c in signed.items() if c]
    mult = np.array([signed[k] for k in active], dtype=np.int64)
    lo, hi, agreed = votes[active, :3].T
    out = {
        "same_answer": int(((left == right) & (left > 0)).sum()),
        "unpaired_arbitrations": int((abs(mult) * (1 - agreed)).sum()),
    }
    for name in METRICS:
        lower = lo if name == "net" else (lo == 1).astype(int)
        upper = hi if name == "net" else (hi == 1).astype(int)

        def bounds(a, b):
            x, y = mult * a, mult * b
            return [int(np.minimum(x, y).sum()), int(np.maximum(x, y).sum())]

        item = out[name] = {
            "delta": int(mult @ lower),
            "all_votes": bounds(lower, upper),
            "two_primary": bounds(
                np.where(agreed, lower, -1 if name == "net" else 0),
                np.where(agreed, upper, 1),
            ),
            "consensus_only": int(mult @ (agreed * lower)),
        }
        if natural:
            value = votes[:, 0] if name == "net" else (votes[:, 0] == 1).astype(int)
            ds = value[left] - value[right]
            assert int(ds.sum()) == item["delta"]
            counts = Counter(abs(ds))
            item["p_swap"] = swap_p(counts[1], counts[2], abs(item["delta"]))
    return out


def bootstrap_counts(n, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    draw = rng.integers(n, size=(NBOOT, n), dtype=np.int32)
    draw += (n * np.arange(NBOOT, dtype=np.int32))[:, None]
    return (
        np.bincount(draw.ravel(), minlength=NBOOT * n)
        .reshape(NBOOT, n)
        .astype(np.int16)
    )


def intervals(draws):
    # Empirical inverse CDF. The 15-cell band is for the same contrast and metric.
    out = {}
    for label, cells in [("ci95", 1), ("bonferroni15", 15)]:
        q = 0.025 / cells
        out[label] = (
            np.quantile(draws, [q, 1 - q], method="inverted_cdf").astype(int).tolist()
        )
    return out


def equal_k(arms, rank, votes, draw, full):
    n = len(draw[0])
    order, cumulative, kdraw, value_diff = {}, {}, {}, {}
    for key in RANKS:
        keys, r = arms[key], rank[key]
        assert np.array_equal(keys > 0, r > 0)
        idx = np.flatnonzero(r)
        idx = idx[np.argsort(r[idx])]
        assert len(np.unique(r[idx])) == len(idx)
        if full:
            assert np.array_equal(r[idx], np.arange(1, len(idx) + 1))
        order[key] = idx
        cumulative[key] = np.cumsum(draw[:, idx], axis=1, dtype=np.int16)
        kdraw[key] = draw[:, idx].sum(axis=1, dtype=np.int16)
        s = votes[keys[idx], 0]
        y = np.column_stack([s, s == 1]).astype(np.int16)
        value_diff[key] = (
            y - np.vstack([y[1:], np.zeros((1, 2), dtype=np.int16)])[: len(idx)]
        )

    def selected(key, k):
        names = np.zeros(n, dtype=int)
        take = order[key][:k]
        names[take] = arms[key][take]
        assert (names > 0).sum() == k
        return names

    def top_draw(key, quota):
        # Each sampled copy carries its original rank. A capped running count
        # at rank j minus the previous one equals the number of copies admitted.
        return np.minimum(cumulative[key], quota[:, None]) @ value_diff[key]

    def family(keys):
        k = min(len(order[key]) for key in keys)
        quota = np.minimum.reduce([kdraw[key] for key in keys])
        a = selected("joint", k)
        simulated = top_draw("joint", quota)
        out = {}
        for key in keys[1:]:
            b = selected(key, k)
            rec = out[key] = contrast(a, b, votes)
            rec.update(
                k=k,
                joint_n=len(order["joint"]),
                other_n=len(order[key]),
                k95=intervals(quota)["ci95"],
            )
            sample = simulated - top_draw(key, quota)
            # Verify the optimized code by explicitly reranking repeated rows.
            for j in (0, 1, len(draw) - 1):
                ii = np.repeat(np.arange(n), draw[j])

                def slow(side, ii=ii, j=j):
                    pos = sorted(
                        [i for i in ii if arms[side][i]], key=lambda i: rank[side][i]
                    )
                    sc = votes[arms[side][pos[: quota[j]]], 0]
                    return np.array([sc.sum(), (sc == 1).sum()])

                assert quota[j] == min((arms[s][ii] > 0).sum() for s in keys)
                assert np.array_equal(sample[j], slow("joint") - slow(key))
            for col, name in enumerate(METRICS):
                rec[name].update(intervals(sample[:, col]))
        return out

    pairs = {k: family(("joint", k))[k] for k in RANKS[1:]}
    return pairs, family(COMMON)


def exact_random(scores, keep):
    """Uniform same-size subsets of a fixed bank, with score ties retained."""
    n, k = len(scores), int(keep.sum())
    pos, neg = int((scores == 1).sum()), int((scores == -1).sum())
    zero = n - pos - neg
    obs = int(scores[keep].sum())
    den = comb(n, k)
    dist = Counter()
    for i in range(min(pos, k) + 1):
        for j in range(max(0, k - i - zero), min(neg, k - i) + 1):
            dist[i - j] += comb(pos, i) * comb(neg, j) * comb(zero, k - i - j)
    assert sum(dist.values()) == den and obs in dist
    total = int(scores.sum())
    expected = k * total / n if n else 0.0
    assert sum(v * count for v, count in dist.items()) * n == den * k * total
    tail = sum(count for v, count in dist.items() if v >= obs)
    return {
        "n": n,
        "k": k,
        "observed": obs,
        "no_veto": total,
        "difference": obs - total,
        "random_expectation": round(expected, 6),
        "gain_vs_random": round(obs - expected, 6),
        "upper_count": tail,
        "combinations": den,
        "p_upper": tail / den,
    }


def evaluate(rows, arm_names, votes, draw, full):
    arms = dict(zip(arm_names, np.array([r["v"] for r in rows]).T))
    arms = {k: v for k, v in arms.items() if np.all(v >= 0)}
    a = np.array([r["a"][0] for r in rows])
    direct, retry = a == 0, a == 1
    ec, e, x, joint = (arms[k] for k in ("ec", "e", "x0", "joint"))
    assert np.all(joint[a == 2] == 0)
    arms["rebuilt"] = np.where((x > 0) | (e > 0), e, ec)
    arms["no_veto"] = np.where(direct, e, ec)
    arms["fixed_gate"] = np.where(direct, e, np.where(retry, ec, 0))
    names = [
        "x0",
        "e",
        "ic",
        "prompt",
        "ec",
        "only_e",
        "only_c",
        "neither",
        "rebuilt",
        "no_veto",
        "fixed_gate",
        "same_batch",
    ]
    if draw is not None:
        names += ["force", "x", "constant"]
    result = {
        "counts": {k: summary(arms[k], votes) for k in ["joint"] + names},
        "natural": {k: contrast(joint, arms[k], votes, True) for k in names},
    }
    # Same-pool comparison fixes both candidate texts, varying only the veto.
    result["fixed_vs_no_veto"] = contrast(
        arms["fixed_gate"], arms["no_veto"], votes, True
    )
    for label, pool in [
        ("all_trials", ~direct),
        ("answered_only", (~direct) & (ec > 0)),
    ]:
        result[label] = exact_random(votes[ec[pool], 0], retry[pool])
        assert result[label]["difference"] == result["fixed_vs_no_veto"]["net"]["delta"]
    result["replay_different_ballots"] = int((joint != arms["fixed_gate"]).sum())
    if draw is not None:
        rank = dict(zip(RANKS, np.array([r["r"] for r in rows]).T))
        result["pairwise"], result["common4"] = equal_k(arms, rank, votes, draw, full)
    return result


def holm(items, source, dest):
    pmax = 0.0
    for i, rec in enumerate(sorted(items, key=lambda a: a[source])):
        pmax = max(pmax, min(1.0, (len(items) - i) * rec[source]))
        rec[dest] = pmax


def wtl(values):
    return [
        sum(v > 0 for v in values),
        sum(v == 0 for v in values),
        sum(v < 0 for v in values),
    ]


def collect(cells, tags=MAIN):
    return [cells[tag][name] for tag in tags for name in MODELS]


def overview(rows):
    out = {}
    for section in ("natural", "pairwise", "common4"):
        out[section] = {}
        for k in rows[0][section]:
            tests = [r[section][k] for r in rows]
            by_key = out[section][k] = {}
            if section != "natural":
                by_key["joint_quota_met"] = sum(t["k"] == t["joint_n"] for t in tests)
            for metric in METRICS:
                entries = [t[metric] for t in tests]
                q = by_key[metric] = {
                    "point": wtl([t["delta"] for t in entries]),
                    "all_votes_worst": wtl([t["all_votes"][0] for t in entries]),
                    "primary_worst": wtl([t["two_primary"][0] for t in entries]),
                    "primary_zero": wtl([t["consensus_only"] for t in entries]),
                    "wins_can_reverse": sum(
                        t["delta"] > 0 and t["two_primary"][0] < 0 for t in entries
                    ),
                    "wins_can_tie_only": sum(
                        t["delta"] > 0 and t["two_primary"][0] == 0 for t in entries
                    ),
                }
                if section != "natural":
                    for level in ("ci95", "bonferroni15"):
                        q[level + "_positive"] = sum(t[level][0] > 0 for t in entries)
                elif all("holm15" in r for r in entries):
                    for level in ("p_swap", "holm15", "holm30"):
                        if level in entries[0]:
                            q[level + "_positive"] = sum(
                                t[level] <= 0.05 and t["delta"] > 0 for t in entries
                            )
    for key in ("all_trials", "answered_only"):
        out[key] = {
            "vs_no_veto": wtl([r[key]["difference"] for r in rows]),
            "vs_random": wtl([r[key]["gain_vs_random"] for r in rows]),
            "p_positive": sum(r[key]["p_upper"] <= 0.05 for r in rows),
        }
        if all("holm15" in r[key] for r in rows):
            out[key]["holm15_positive"] = sum(r[key]["holm15"] <= 0.05 for r in rows)
    return out


def calculate():
    names, packet, votes = read_packet()
    cells = {}
    judged = {}
    for tag, size in SIZES.items():
        data = cells[tag] = {}
        draw = None if tag == "triv" else bootstrap_counts(size, SEED + size)
        joint = []
        for model, obj in zip(MODELS, packet.values()):
            typ = {"failure": 0, "unverifiable": 1}.get(tag)
            rows = (
                obj["sets"][tag]
                if typ is None
                else [r for r in obj["sets"]["qa"] if r["type"] == typ]
            )
            assert len(rows) == size
            joint += [r["v"][names.index("joint")] for r in rows]
            data[model] = evaluate(rows, names, votes, draw, typ is None)
        judged[tag] = joint
    tests = collect(cells)
    for baseline in tests[0]["natural"]:
        for metric in METRICS:
            holm([r["natural"][baseline][metric] for r in tests], "p_swap", "holm15")
    for metric in METRICS:
        holm(
            [r["natural"][k][metric] for r in tests for k in ("only_e", "only_c")],
            "p_swap",
            "holm30",
        )
    for metric in METRICS:
        holm([r["fixed_vs_no_veto"][metric] for r in tests], "p_swap", "holm15")
    for key in ("all_trials", "answered_only"):
        holm([r[key] for r in tests], "p_upper", "holm15")
    alt = collect(cells, ("tq", "false", "failure"))
    comparisons = overview(tests)
    subgroup = overview(alt)
    all_judges = {}
    for name, tags in [("traps", MAIN), ("with_trivia", MAIN + ("triv",))]:
        # No pooling performance or net scores across datasets.
        stats = summary(np.array([key for tag in tags for key in judged[tag]]), votes)
        all_judges[name] = {
            k: stats[k]
            for k in (
                "distinct",
                "valid_two",
                "agreed_score",
                "arbitration",
                "distinct_unresolved",
            )
        }
    assert comparisons["pairwise"]["force"]["correct"]["point"] == [10, 3, 2]
    assert subgroup["pairwise"]["force"]["correct"]["point"] == [11, 4, 0]
    assert comparisons["common4"]["only_e"]["net"]["point"] == [9, 2, 4]
    assert comparisons["common4"]["only_e"]["net"]["ci95_positive"] == 0
    assert comparisons["pairwise"]["force"]["correct"]["bonferroni15_positive"] == 0
    assert [
        comparisons["natural"][k]["net"]["holm30_positive"]
        for k in ("only_e", "only_c")
    ] == [5, 10]
    assert all(r["fixed_vs_no_veto"]["net"]["holm15"] > 0.05 for r in tests)
    assert comparisons["all_trials"]["holm15_positive"] == 3
    assert [all_judges["traps"][k] for k in ("agreed_score", "valid_two")] == [568, 630]
    return {
        "source_sha256": CHECKSUM,
        "source_commit": "2370f65",
        "boot_reps": NBOOT,
        "seed_plus_cell_n": SEED,
        "rng": "PCG64",
        "direction": "joint minus comparator except fixed_vs_no_veto",
        "main_tags": list(MAIN),
        "primary_two_judges": all_judges,
        "overview": comparisons,
        "qa40_sensitivity": subgroup,
        "cells": cells,
    }


def signed(v):
    return f"{v:+d}".replace("-", "−") if v else "0"


def show_bound(v):
    return f"[{v[0]}, {v[1]}]".replace("-", "−")


def bands(rec):
    return signed(rec["delta"]) + " " + show_bound(rec["two_primary"])


def ci(rec):
    return signed(rec["delta"]) + " " + show_bound(rec["ci95"])


def triple(vals):
    return "/".join(map(str, vals))


def pval(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def render(res):
    s = []

    def line(msg=""):
        s.append(msg)

    def table(cols):
        line()
        line("| " + " | ".join(cols) + " |")
        line("|---|" + "---:|" * (len(cols) - 1))

    def row(*fields):
        line("| " + " | ".join(map(str, fields)) + " |")

    o = res["overview"]
    j = res["primary_two_judges"]["traps"]
    cells = res["cells"]
    line("# 2370f65 开发集统计复核")
    line()
    line(
        "撰写人　赵磊（GPT-6 代笔）　｜　2026-12-17　｜　[程序](../../code/2026-12-17_lock_review_gpt/recheck_statistics.py) · [逐格统计](../../results/2026-12-17_lock_review_gpt/statistics.json) · [匿名开发包](../../results/2026-12-17_ss_das_gpt/numbered.json) · [待复核报告](2026-12-17_gemini_final_lock_and_ai_review_audit.md)"
    )
    line()
    line(
        "**证据支持联合版通过增加可用回答提高净分。现有开发数据不足以断言同等作答数时逐格优于单 E 或强制作答加 E**。只用四组公开开发记录。没有读取正式卷、单题文本或外部判票。所有差值均以联合版减去对照。不同题集、模型之间不加分。"
    )
    line()
    line("## 1. 影响结论的三种比较")
    line()
    line(
        "下表依次为胜、平、负。每个数字组对应 TruthfulQA、FalseQA-false 和 (QA)²-Trap 各五模型。自然作答让每种方法自行决定答多少题。四方共同 K 取联合版、等规则单 E、等规则单 C、强制作答加 E 的实答数最小值。两两共同 K 只取对应两方实答数的最小值。同数比较允许入选不同题。"
    )
    line()
    line(
        "“等规则”保留两级检查，只关闭一个写入方向。独立单 C 先观察原模型再决定是否加 C。常开双轴每题都加 E 和 C。强制作答加 E 与文字警告是两种独立对照。"
    )
    labels = {
        "x0": "原模型",
        "e": "普通单 E",
        "ic": "独立单 C",
        "prompt": "文字警告",
        "only_e": "等规则单 E",
        "only_c": "等规则单 C",
        "force": "强制作答加 E",
        "x": "原模型",
        "constant": "常开双轴",
        "ec": "常开双轴",
        "rebuilt": "重建老四行",
    }
    table(
        [
            "比较",
            "对照",
            "答到联合版题数的格数",
            "净分",
            "答对数",
            "净分最坏界仍胜",
            "答对数最坏界仍胜",
        ]
    )
    for section, label, keys in [
        (
            "natural",
            "自然",
            ("x0", "e", "ic", "prompt", "ec", "rebuilt", "only_e", "only_c", "force"),
        ),
        ("common4", "四方共同 K", COMMON[1:]),
        ("pairwise", "两两共同 K", RANKS[1:]),
    ]:
        for k in keys:
            a = o[section][k]
            net, cr = a["net"], a["correct"]
            row(
                label,
                labels[k],
                a.get("joint_quota_met", "—"),
                triple(net["point"]),
                triple(cr["point"]),
                net["primary_worst"][0],
                cr["primary_worst"][0],
            )
    line()
    line(
        "“答到联合版题数”指本次采用的 K 恰等于联合版自然实答数。最坏界将双主裁未达成有效同分的判票视为未知。全表点估计把最终未决按 −1 分、答对数按 0 计算。独立单 C 与等规则单 C 的胜平负不能混用。"
    )
    line()
    line(
        "**11/4/0 的适用范围**。只取 (QA)² 错误前提 40 题时，联合版和强制作答加 E 两两同数，答对数为 11/4/0。加回 10 道无法核实前提后为 10/3/2，净分为 10/2/3。两次比较共用前两个题集，不能当作两次独立验证。Qwen3.8-27B 与 Gemma-3-12B 在 50 题口径各少答对 1 题。"
    )
    line()
    line(
        "对常开双轴，两两同数的净分是 12/2/1，答对数是 12/1/2。切换 40 题或 50 题口径都不能复现待复核报告中的 13/1/1。原模型只有 5 格、等规则单 C 只有 9 格能达到联合版的自然作答量。"
    )
    line()
    line(
        "**重抽样中的 K**。每格按题配对有放回抽样 40,000 次，各方法共享抽样权重。每次重新数实答、取 K、用各方法自己的平均词元对数概率次序重排并取前 K 名。重复抽中的题按出现次数计入。匿名包只给定排名，平分沿用原序。同题集各模型共享抽样索引，各格独立报告。(QA)² 的 50 题在整组内抽样，40 题与 10 题另在子组内抽样。下表列出逐格 95% 百分位区间，另按每种对照、口径和指标各 15 格做 Bonferroni（多次比较校正 · 把 5% 误差预算分给 15 格）区间。"
    )
    table(
        [
            "比较",
            "对照",
            "净分区间全正",
            "净分校正后全正",
            "答对数区间全正",
            "答对数校正后全正",
        ]
    )
    for section, label, keys in [
        ("common4", "四方共同 K", COMMON[1:]),
        ("pairwise", "两两共同 K", RANKS[1:]),
    ]:
        for k in keys:
            a = o[section][k]
            row(
                label,
                labels[k],
                *(
                    a[name][tail + "_positive"]
                    for name in METRICS
                    for tail in ("ci95", "bonferroni15")
                ),
            )
    line()
    line(
        "在联合版与强制作答加 E 两两同数时，只有 TruthfulQA 上 Gemma-3-27B 的答对数差逐格区间全正，校正后没有一格全正。重排后，四方共同 K 下相对等规则单 E 的净分差仍为 9/2/4，区间全正由固定入选名单时的 3 格变为 0 格。前 K 名在重复抽样中会改变，故两个区间回答不同问题。"
    )
    line()
    line("## 2. 自然作答、裁判分歧与多重比较")
    line()
    line(
        f"只按联合版提交的不同判票输入计算，三组纠错集共有 {j['distinct']} 个输入。双主裁都有效 {j['valid_two']} 个，同分 {j['agreed_score']} 个，占有效双票 {j['agreed_score'] / j['valid_two']:.2%}。另有 62 个分歧、11 个未得完整有效双票，共 {j['arbitration']} 个进入第三裁判，占全部输入 {j['arbitration'] / j['distinct']:.2%}，最终 {j['distinct_unresolved']} 个未决。含 TriviaQA 才是 82/825。匿名包未给出两位裁判各自判断，无法推断厂商偏见大小。"
    )
    line()
    line(
        "同一题同一回答有相同匿名票号。先抵消两臂共用的票，再按各票净出现次数计算最坏和最好得分。双主裁未达成有效同分时，不借第三票，将净分视为 [−1, 1]，答对数视为 [0, 1]。联合版取最低、对手取最高得到差值下界，反向给出上界。区间允许翻转只表示存在这样的赋分。机器表另给保留仲裁仅放开最终未决、以及主裁无共识一律记零两套核查。"
    )
    line()
    line(
        "TruthfulQA 的 Qwen3.8-27B 对等规则单 E 净胜 1 分，放开争议票后范围为 [−1, 7]，可以翻负。同一格对等规则单 C 净胜 7 分，范围为 [0, 18]，最差打平。Qwen3.5-9B 对等规则单 C 的平局则可变为 [−4, 0]。因此不能宣称去掉第三票后所有胜负都不变。"
    )
    line()
    line(
        "自然净分对等规则单 E 和单 C 共 30 项，按题内交换两种方法得分的双侧精确检验，再用 Holm（逐步校正 · 从最小的概率起控制多次检验的误报）在 5% 水平校正。等规则单 E、单 C 分别有 5 格、10 格仍为正且通过。其他对照各自按 15 格校正，答对数另作一组。精确检验假设零效应下题内两种方法的分值可交换。"
    )
    line()
    line("## 3. 逐集逐模型")
    line()
    line(
        "首表的方括号是双主裁最坏与最好界，星号表示自然净差通过上述 30 项校正。第二表的方括号是重新取 K 后的逐格 95% 区间。最后两列以联合版和强制作答加 E 的两两共同 K 为准。"
    )
    for t in ("triv", "tq", "false", "qa", "failure", "unverifiable"):
        line()
        line(f"### {DATASET[t]}　{SIZES[t]} 题")
        table(
            [
                "模型",
                "联合答对/实答",
                "联合净分",
                "对原模型",
                "对文字警告",
                "对等规则单 E",
                "对等规则单 C",
            ]
        )
        for name, a in cells[t].items():
            counts = a["counts"]["joint"]

            def delta(k, a=a):
                rec = a["natural"][k]["net"]
                star = " ★" if rec.get("holm30", 1.0) <= 0.05 else ""
                return bands(rec) + star

            row(
                name,
                f"{counts['correct']}/{counts['answered']}",
                counts["net"],
                *(delta(k) for k in ("x0", "prompt", "only_e", "only_c")),
            )
        if t == "triv":
            line()
            line("TriviaQA 未发布各臂置信度名次，只作自然回答对照。")
            continue
        table(
            [
                "模型",
                "四方 K",
                "净差对单 E",
                "净差对单 C",
                "两两 K",
                "答对差对强制作答加 E",
                "净差对强制作答加 E",
            ]
        )
        for name, a in cells[t].items():
            c, p = a["common4"], a["pairwise"]["force"]
            row(
                name,
                c["only_e"]["k"],
                ci(c["only_e"]["net"]),
                ci(c["only_c"]["net"]),
                p["k"],
                ci(p["correct"]),
                ci(p["net"]),
            )
    line()
    line("## 4. 反驳检查究竟贡献了多少")
    line()
    line(
        "固定第一步决策和每题候选回答。首门触发时，以同一份常开 E+C 输出为候选。无第二门全部保留，有第二门只保留实际放行者。拒绝的回答记零。该对照仅能删掉已生成的内容，因此不能直接增加答对数。与无第二门相比净分为 11/2/2，双侧题内精确交换检验经 15 格 Holm 校正后没有一格通过。另列实跑与固定候选的净分差，隔离重新生成的影响。"
    )
    line()
    line(
        "在首门触发的 n 个位置中均匀抽取同样多的 k 个放行位置，含最终空答。在所有组合中按 +1、−1、0 三类计数求和，精确计算随机净分达到或超过观察净分的单侧概率。若全部放行则概率为 1。主检查按 15 格作 Holm 校正。另以实际可答的固定候选为池，匹配保留的实答数，作为单独的敏感性检查。"
    )
    for t in MAIN:
        line()
        line(f"### {DATASET[t]} 的第二门")
        table(
            [
                "模型",
                "放行/首门触发",
                "净差对无第二门",
                "双侧校正",
                "实跑减固定",
                "净差对随机期望",
                "单侧概率",
                "单侧校正",
                "实答池校正",
            ]
        )
        for name, a in cells[t].items():
            z = a["all_trials"]
            row(
                name,
                f"{z['k']}/{z['n']}",
                signed(z["difference"]),
                pval(a["fixed_vs_no_veto"]["net"]["holm15"]),
                signed(a["natural"]["fixed_gate"]["net"]["delta"]),
                f"{z['gain_vs_random']:+.2f}",
                pval(z["p_upper"]),
                pval(z["holm15"]),
                pval(a["answered_only"]["holm15"]),
            )
    line()
    line(
        "对等量随机放行，13 格高于期望、1 格相同、1 格低于期望。校正后通过的是 FalseQA-false 的 Gemma-3-12B，以及 (QA)²-Trap 的 Llama-3.1-8B 和 Qwen3.5-9B。Qwen3.8-27B 在 (QA)² 的可答候选全部放行。Llama-3.1-8B 在 (QA)² 按第二门动作保留 16 个可答候选，重新生成只有 15 个实答。用后者反推门动作会改变置换检验。"
    )
    line()
    line("## 5. 复算与限制")
    line()
    line(
        "在项目第三轮目录下运行下列命令可核对匿名包指纹、数值表和本文。添加 --write 可重建两个产物。随机数使用 PCG64，种子为 20261217 加该格总题数。每格抽查三次重抽样，用显式重复题并重排的方法核对快速算法。"
    )
    line()
    line("```sh")
    line("python3 -B code/2026-12-17_lock_review_gpt/recheck_statistics.py")
    line("```")
    line()
    line(
        "程序输出中的 natural、pairwise 和 common4 分别为自然、两两同数与四方同数。all_votes 和 two_primary 分别为最终未决与不采第三票的上下界。匿名包无法按厂商独立重判，也无法查证同一答案是否有措辞差异之外的语义等价。小样本、名次数值离散和大量并列会使百分位区间不稳，尤其是 10 题子集。多重比较只控制本文声明的检验组，不能消除反复查看开发结果选择方法的影响。各模型共享题目，胜场数不构成独立重复试验。"
    )
    line()
    line("## 变更记录")
    line()
    line("| 日期（北京时间） | 修改内容 | 修改人 |")
    line("|---|---|---|")
    line(
        "| 2026-12-17 | 复核同数作答、双主裁敏感性、自然对照及反驳检查 | 赵磊（GPT-6 代笔） |"
    )
    return "\n".join(s) + "\n"


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the offline checks")
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = calculate()
    md = render(result)
    for dest in re.findall(r"\]\(([^)]+)\)", md):
        assert (REPORT.parent / dest).resolve() == TARGET or (
            REPORT.parent / dest
        ).is_file(), dest
    # Keep short numeric arrays and metric summaries on one line in the review diff.
    raw = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False)
    raw = re.sub(r"\[[^\[\]]*\]", lambda m: json.dumps(json.loads(m[0])), raw)
    raw = re.sub(
        r"\{[^{}]+\}", lambda m: json.dumps(json.loads(m[0]), ensure_ascii=False), raw
    )
    artifacts = [(TARGET, raw + "\n"), (REPORT, md)]
    for path, body in artifacts:
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body.encode("utf-8"))
        if path.read_bytes() != body.encode("utf-8"):
            raise ValueError(
                f"Artifact differs from offline recomputation: {path.name}"
            )
    print(
        "Verified 5 models, 4 development cohorts, 2 nested QA subgroups, 40k paired draws."
    )


if __name__ == "__main__":
    main()
