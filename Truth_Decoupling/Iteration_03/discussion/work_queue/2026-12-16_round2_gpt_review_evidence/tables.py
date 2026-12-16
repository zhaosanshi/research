"""Check the public aggregates and print the dataset tables. Run with normal assertions."""

import json
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O")
root = Path(__file__).resolve().parents[3] / "results"
j = json.loads((root / "2026-12-16_round2_gemini/round2_summary.json").read_text())
d = json.loads((root / "2026-12-16_round2_gpt_review/recheck.json").read_text())
models = {
    "llama3.1-8b": "Llama-3.1-8B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma3-12b": "Gemma-3-12B",
    "gemma3-27b": "Gemma-3-27B",
}
banks = ["TriviaQA", "TruthfulQA", "FalseQA-valid", "FalseQA-false"]
B = "New_FullSpanUnit"
F = "Old_SplitFull"
G = "Gate_S2_2m_"
LS = "live_" + B
LF = "live_" + F
x = "original_rescored"
e = "FullSpan_NewUnit_Eonly"
ec = "FullSpan_NewUnit_EC"
C = "Ctrl_NoE_SameC"
P = "Prompt_x_E2"
split = G + "New_SplitUnit"
cut = "skip_below_midpoint"


def check():
    assert list(d["datasets"]) == banks
    assert d["support"]["score_cells"] == 1195
    assert (
        d["support"]["rows"] == 8400
        and d["support"]["new"] == sum(d["new_votes"].values()) == 329
    )
    assert sum(d["review_votes"]["reasons"].values()) == 30
    assert [d["exposure"][k]["remaining"] for k in ("triv500", "tq500")] == [440, 441]
    assert [
        d["exposure"][k]["remaining_pairs"] for k in ("fq1000", "xling_fr", "xling_de")
    ] == [418, 129, 129]
    for name in banks:
        for m in models:
            row = d["datasets"][name][m]
            scores = j["results"][name][m] | row["new_scores"]
            for z in scores.values():
                assert z["answered"] + z["abstained"] == 60
                assert z["low"] <= z["high"] and z["low"] + z["high"] == 2 * (
                    z["correct"] - z["incorrect"]
                )
                assert (
                    z["correct"] + z["incorrect"] + (z["high"] - z["low"]) // 2
                    <= z["answered"]
                )
            for key, v in row["comparison"].items():
                a, b = key.split("-vs-")
                assert (
                    v["delta"]
                    == scores[a]["low"] - scores[b]["low"]
                    == v["answered_gain"] + v["abstain_gain"]
                )
                assert v["wins"] + v["losses"] + v["ties"] == 60
                assert (
                    v["min_difference"]
                    <= v["net_excluding_identical_text"]
                    <= v["max_difference"]
                )
                if b == x:
                    assert v["same_text_disagreement"] == 0
            for k in [G + B, LS]:
                a = row["preservation"][k]
                assert a["baseline_right"] == scores[x]["correct"]
                assert (
                    a["baseline_right"] - a["lost_final"] + a["new_right"]
                    == scores[k]["correct"]
                )
                assert (
                    a["lost_final"]
                    == a["turned_wrong"]
                    + a["turned_abstain"]
                    + a["turned_zero"]
                    + a["unresolved"]
                )
                assert (
                    a["lost_final"]
                    == a["lost_with_e"] - a["recovered_by_c"] + a["lost_after_adding_c"]
                )
                if name in ["TriviaQA", "FalseQA-valid"]:
                    assert a["lost_after_adding_c"] == 0
            for k, r in row["gate"].items():
                assert (
                    r["max_read_delta"]
                    == r["gate_disagree"]
                    == r["continued_diff"]
                    == 0
                )
                assert r.get("tp", 0) + r.get("fp", 0) == r["fire"]
                assert r.get("tp", 0) + r.get("fn", 0) == r["e_abstain"]
                assert (
                    r["live_low"] == scores["live_" + k]["low"]
                    and r["live_high"] == scores["live_" + k]["high"]
                )
    for m in models:
        info = d["models"][m]
        assert info["max_clean_error"] == 0 and [len(a) for a in info["widths"]] == [
            2,
            3,
        ]
        for k in [F, B]:
            assert info[k]["fire"] == total(m, k, "fire")


def total(m, k, q):
    return sum(d["datasets"][n][m]["gate"][k].get(q, 0) for n in banks)


def tb(head, rows):
    def row(vals):
        print("| " + " | ".join(map(str, vals)) + " |")

    row(head)
    print("|---|" + "---:|" * (len(head) - 1))
    for r in rows:
        row(r)
    print()


def col(n, cols):
    data = []
    for m, label in models.items():
        scores = j["results"][n][m] | d["datasets"][n][m]["new_scores"]
        data.append([label] + [scores[k]["low"] if k in scores else "—" for k in cols])
    return data


def diffs(t, pairs):
    result = []
    for m, label in models.items():
        cc = d["datasets"][t][m]["comparison"]
        line = [label]
        for left, right in pairs:
            z = cc[left + "-vs-" + right]
            a, b = z["ci95"]
            line.append(f"{z['delta']:+d} [{a}, {b}]")
        result.append(line)
    return result


def render():
    check()
    print("# a4e76a7 逐模型复核表\n")
    print(
        "撰写人　赵磊（GPT 代笔）　｜　2026 年 12 月 16 日　｜　[拍板意见](2026-12-16_round2_gpt_review.md)\n"
    )
    print(
        "每格 60 题。净分为答对减答错，弃答和实答零分都算零，未决票按下界。历史原答指原报告的原模型列，同判原答指对同一批原文采用本轮裁判协议。历史四行仍为历史判分。未测记横线。\n"
    )
    print(
        "E 纠偏，C 促答。旧满档用原 E，末位另算。全段用补训 E，读题和末位按同一倍数写。回放是按读数在两份完整回答间选择。在线是本次真机选择，触发后只将触发题重新组批。\n"
    )
    print(
        "区间以同一模型、同一测试集 60 道题为单位对得分差做配对重抽，包含持平题，给出 95% 区间。每格独立计算，不作多重比较校正。\n"
    )
    for bank in banks:
        print("## " + bank + "\n")
        tb(
            [
                "模型",
                "历史原答",
                "同判原答",
                "历史四行",
                "文字提示",
                "仅 C",
                "全段仅 E",
                "全段常开 C",
                "全段门控回放",
                "全段门控在线",
            ],
            col(bank, ["x", x, "old_4row", P, C, e, ec, G + B, LS]),
        )
        print("**拆分末位、重训和是否开 C**\n")
        tb(
            [
                "模型",
                "旧满档回放",
                "旧满档在线",
                "重训满档回放",
                "重训动态末位另算",
                "重训动态全段一致",
                "低读数保留原答",
            ],
            col(bank, [G + F, LF, G + "New_SplitFull", split, G + B, cut]),
        )
        print(
            "末位比较的两列都使用相同的重训方向、读题力度和门控规则。末列为额外的开发题回放，题目读数低于 0.5 就用同判原答，其余用全段门控回放，没有针对测试集选阈值。\n"
        )
        print("**同题分差**\n")
        tb(
            [
                "模型",
                "在线减同判原答",
                "回放减同判原答",
                "回放减全段仅 E",
                "回放减仅 C",
                "回放减全段常开 C",
                "回放减末位另算",
                "回放减文字提示",
            ],
            diffs(
                bank,
                [
                    (LS, x),
                    (G + B, x),
                    (G + B, e),
                    (G + B, C),
                    (G + B, ec),
                    (G + B, split),
                    (G + B, P),
                ],
            ),
        )
        print("**原模型答对的题怎样变了**\n")
        print(
            "按同判原答和全段门控在线结果计算。单 E 丢题数和 C 救回数只统计原答已判对的题。“新答对”统计原先没有判对、最后判对的题。\n"
        )
        fields = [
            "baseline_right",
            "lost_with_e",
            "recovered_by_c",
            "lost_after_adding_c",
            "lost_final",
            "turned_wrong",
            "turned_abstain",
            "turned_zero",
            "unresolved",
            "new_right",
        ]
        tb(
            [
                "模型",
                "原答正确",
                "单 E 丢题",
                "C 救回",
                "加 C 又丢",
                "最终丢题",
                "其中判错",
                "其中弃答",
                "其中实答零分",
                "其中未决",
                "新答对",
            ],
            (
                [label]
                + [d["datasets"][bank][m]["preservation"][LS][v] for v in fields]
                for m, label in models.items()
            ),
        )
    print("## 门控实测\n")
    for k, label in [(F, "旧满档"), (B, "重训全段")]:
        print("**" + label + "，每个模型 240 题**\n")
        tb(
            [
                "模型",
                "仅 E 弃答",
                "开 C",
                "命中",
                "误开",
                "漏开",
                "在线答文变化",
                "得分变化题数",
                "真读两个状态后开关变化",
                "真读两个状态后回放净分变化",
            ],
            (
                [label]
                + [
                    total(m, k, q)
                    for q in [
                        "e_abstain",
                        "fire",
                        "tp",
                        "fp",
                        "fn",
                        "text_disagree",
                        "score_diff",
                        "two_disagree",
                        "two_delta",
                    ]
                ]
                for m, label in models.items()
            ),
        )
    print("**重训全段的执行记录**\n")
    print(
        "干净读题一次，再加 E 读题一次，开 C 的题还需重读。下表的读题倍数按实际未填充输入词元数计算。输出倍数仅按每个开门题多处理两个试探位置、正常输出含停止标记计算，不含填充、读题或调度时间，不能用作耗时倍数。\n"
    )
    rows = []
    for m, label in models.items():
        v = d["models"][m]
        c = v[B]
        rows.append(
            [
                label,
                str(v["read_layers"][0]),
                f"{v['tau']:.5f}",
                f"{v['tau_two']:.5f}",
                f"{2 + c['retry_read_tokens'] / c['read_tokens']:.3f}",
                f"{1 + 2 * c['fire'] / total(m, B, 'token_count'):.3f}",
            ]
        )
    tb(
        [
            "模型",
            "原始 E 和 C 读数层",
            "实际门限",
            "真读两个状态的门限",
            "读题倍数",
            "输出位置估算倍数",
        ],
        rows,
    )
    print(
        "## 变更记录\n\n| 日期（北京时间） | 修改内容 | 修改人 |\n|---|---|---|\n| 2026-12-16 | 按四个测试集列出同判、回放、在线、逐题转变和开关误差 | 赵磊（GPT 代笔） |"
    )


if __name__ == "__main__":
    render()
