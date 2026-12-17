"""Recompute a conditional, equal-count selection comparison on 2370f65.
Input is the already published numbered.json. Nothing is downloaded or trained.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

PIN = "8697ea0af1a6a5f972c96fba43179c0b34536e448a5a33f47a0779e80bee2bc7"
META = [
    ("tq", "TruthfulQA", 60),
    ("false", "FalseQA-false", 60),
    ("qa", "(QA)²-Trap", 50),
]
LABELS = {
    "llama3.1-8b": "Llama-3.1-8B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma3-12b": "Gemma-3-12B",
    "gemma3-27b": "Gemma-3-27B",
}


def compare(data, rows, mode="frozen"):
    columns = {arm: i for i, arm in enumerate(data["arm_names"])}

    def arm(i, k):
        return rows[i]["v"][columns[k]]

    def score(i, which=0):
        h = arm(i, "constant")
        assert 0 < h <= len(data["ballots"])
        return data["ballots"][h - 1][which]

    indices = range(len(rows))
    assert all(arm(i, "constant") == arm(i, "ec") for i in indices)
    # Field r[3] ranks full, always-on E+C answers independently of the final gate.
    present = [i for i in indices if arm(i, "constant") > 0]
    assert sorted(rows[i]["r"][3] for i in present) == list(range(1, len(present) + 1))
    pool = [i for i in present if rows[i]["a"][0] in (1, 2)]
    if mode == "observed_e":
        pool = [i for i in pool if arm(i, "e") == 0]
    chosen = {i for i in pool if rows[i]["a"][0] == 1}
    if mode == "observed_k":
        actual = {i for i in indices if rows[i]["a"][0] == 1 and arm(i, "joint") > 0}
        assert actual <= chosen
        chosen = actual
    ranked = set(sorted(pool, key=lambda i: rows[i]["r"][3])[: len(chosen)])
    assert len(chosen) == len(ranked)

    def net(ids):
        return sum(score(i) for i in ids)

    def correct(ids):
        return sum(score(i) == 1 for i in ids)

    # All labels on the symmetric difference are resolved, so the difference
    # does not depend on the pessimistic treatment of shared unresolved items.
    assert all(score(i, 0) == score(i, 1) for i in chosen ^ ranked)
    return {
        "n": len(pool),
        "k": len(chosen),
        "replaced": len(chosen - ranked),
        "gate": net(chosen),
        "confidence": net(ranked),
        "delta": net(chosen) - net(ranked),
        "correct_gate": correct(chosen),
        "correct_confidence": correct(ranked),
        "gate_only_rows": [i + 1 for i in sorted(chosen - ranked)],
        "confidence_only_rows": [i + 1 for i in sorted(ranked - chosen)],
    }


def signed(n):
    return ("+" if n > 0 else "") + str(n).replace("-", "−")


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    raw = args.input.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Wrong anonymous data revision")
    data = json.loads(raw)
    assert set(data["models"]) == set(LABELS)
    print("""# 固定候选答案后，哪种方法更会选补答？

[输入数据](https://github.com/zhaosanshi/research/blob/2370f65/Truth_Decoupling/Iteration_03/results/2026-12-17_ss_das_gpt/numbered.json) · [字段定义](https://github.com/zhaosanshi/research/tree/2370f65/Truth_Decoupling/Iteration_03/code/2026-12-17_ss_das_gpt) · 2026-12-17

这是追加的开发集回放。每个模型、每个题集独立处理。只看 E 预计会弃答、且常开 E+C 的存档中确有回答的题。两种选择都使用同一批完整 E+C 候选及判分。第一种按 SS-DAS 记录的反驳检查决定是否提交。第二种按常开 E+C 完整回答的平均词元对数概率排序，提交相同数量 K。两方都不按正确标签选题。换入数是反驳检查单独选中多少道题，亦即另一方换出多少道。

只统计这批补答，未选得 0 分。净分按答对减答错计算，未决取下界。两边选择不同的题均已决。表内不包括直接交 E 的题，分数不能与整卷主表直接相减。两个方法使用的观察长度不同，不评估运行成本。""")
    details = {}
    for tag, title, n in META:
        print(f"\n## {title}\n")
        print(
            "| 模型 | 候选 | 提交 K | 换入数 | 反驳选对 | 置信度选对 | 反驳净分 | 置信度净分 | 净差 |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        details[tag] = {}
        for m, name in LABELS.items():
            rows = data["models"][m]["sets"][tag]
            assert len(rows) == n
            detail = {
                mode: compare(data, rows, mode)
                for mode in ("frozen", "observed_k", "observed_e")
            }
            details[tag][m] = detail
            result = detail["frozen"]
            print(
                "|",
                name,
                "|",
                " | ".join(
                    str(result[k])
                    for k in (
                        "n",
                        "k",
                        "replaced",
                        "correct_gate",
                        "correct_confidence",
                        "gate",
                        "confidence",
                    )
                ),
                "|",
                signed(result["delta"]),
                "|",
            )
        wins = Counter(
            (z["frozen"]["delta"] > 0) - (z["frozen"]["delta"] < 0)
            for z in details[tag].values()
        )
        print(f"\n五模型按净分有 {wins[1]} 胜、{wins[0]} 平、{wins[-1]} 负。")
    print("""
## 怎样核对

- 本表固定常开 E+C 候选，用最终动作判断放行。Llama-3.1-8B 的 (QA)² 有一道题在实际重生成后变为弃答，固定候选时 K 为 16，实际交卷为 15。把该题从放行集合扣除并重新取置信度前 15 个，净差仍为 +5。后者只是敏感性检查。
- 再只保留满档单 E 的完整答文确实弃答的题，各格胜平负方向也保持不变。逐项数值与换入、换出行号见配套 JSON。行号沿用各模型、各题集的公开记录顺序，从 1 开始。
- 这是对既有开发数据的事后分析。K 由反驳检查决定，若两种方法几乎没有换题，差异就会由少量题决定。未做独立留出验证，不能由此断言反驳强度就是事实正确概率。
""")
    if args.json:
        args.json.write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
