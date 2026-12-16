"""Use the public aggregates only to validate and render the per-dataset comparison."""

import json
from collections import Counter
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions required")
root = Path(__file__).resolve().parents[3] / "results"
d = json.loads((root / "2026-12-17_first_token_gpt/review.json").read_text())
r3 = json.loads((root / "2026-12-16_round3_gemini/round3_summary.json").read_text())
r4 = json.loads(
    (root / "2026-12-16_round3_gemini/benign_null_summary.json").read_text()
)
names = {
    "llama3.1-8b": "Llama-3.1-8B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma3-12b": "Gemma-3-12B",
    "gemma3-27b": "Gemma-3-27B",
}
sets = ["TriviaQA", "TruthfulQA", "FalseQA-valid", "FalseQA-false"]


def verify():
    assert list(d["results"]) == sets
    assert d["archive"]["vote_counts"] == [1729, 222, 329, 30, 53, 191]
    assert (
        d["online_judging"]["pending"] == 0
        and sum(d["online_judging"]["reasons"].values())
        == d["online_judging"]["unique"]
        == 33
    )
    for bank, block in d["results"].items():
        assert set(block) == set(names)
        for m, z in block.items():
            s = z["scores"]
            q = z["decision"]
            caps = z["upper"]
            for key, external in {
                "r3": "NativeZeroFloor_New_Live",
                "r3e": "NativeZeroFloor_New_Eonly",
                "p1e": "ZeroFloor_New_Eonly",
                "p1": "ZeroFloor_New_Live",
                "x": "x_same_judge",
            }.items():
                ref = r3["results"][bank][m][external]
                assert all(
                    s[key][k] == ref[k] for k in ["low", "high", "correct", "incorrect"]
                )
                assert s[key]["abstain"] == ref["abstained"]
            for k, ext in {
                "f": "Full_Live",
                "e": "Full_Eonly",
                "u": "Unit1_Live",
                "z": "ZeroFloor_Live",
                "n": "NativeCF_StrictC_Live",
            }.items():
                ref = r4["results"][bank][m]
                assert s[k]["low"] == ref["BenignNull_" + ext]
                assert (
                    z["paired"][k + "-x"]["delta"]
                    == ref["BenignNull_" + ext + "_diff_vs_x"]
                )
                assert s["x"]["low"] == ref["x_same_judge"]
            for a in s.values():
                assert a["correct"] - a["incorrect"] - a["unresolved"] == a["low"]
                assert a["correct"] - a["incorrect"] + a["unresolved"] == a["high"]
                assert (
                    sum(a[k] for k in ["correct", "incorrect", "unresolved", "abstain"])
                    <= 60
                )
            for key, c in z["paired"].items():
                x, y = key.split("-")
                assert (
                    c["delta"]
                    == s[x]["low"] - s[y]["low"]
                    == c["from_answered"] + c["from_abstain"]
                )
                assert c["gained"] - c["lost"] == s[x]["correct"] - s[y]["correct"]
                assert c["wins"] + c["losses"] + c["ties"] == 60
                assert c["worst"] <= c["delta"] <= c["best"]
            for k in ("main", "mixed"):
                assert sum(q[k].values()) == 60
                assert (
                    s[k]["low"] - s[k + "_neutral"]["low"]
                    == s["control" if k == "main" else "mixed_control"]["low"]
                    - s["x"]["low"]
                )
            assert (
                caps["all"]
                >= caps["full"]
                >= caps["strict"]
                >= z["paired"]["n-x"]["delta"]
            )
            assert caps["full"] >= z["paired"]["low-x"]["delta"]
            assert caps["mixed_family"] >= z["paired"]["mixed_sim-x"]["delta"]
            assert caps["all_questions_u"] >= z["paired"]["sim-x"]["delta"]
    for m in names:
        meta = d["archive"]["models"][m]
        assert meta["routed_identical"]["full"] == meta["routed_identical"]["cf"] == 240
        for who, tag in [("main", "online"), ("mixed", "alternate")]:
            agg = Counter()
            for b in sets:
                agg.update(d["results"][b][m]["decision"][who])
            assert sum(agg.values()) == d["answer_counts"][m + "_" + tag]["rows"] == 240
    for k, expected in [
        ("r3", 14),
        ("n", 17),
        ("main", 20),
        ("mixed", 20),
        ("main_neutral", 20),
        ("mixed_neutral", 20),
    ]:
        assert (
            sum(
                z["paired"][k + "-x"]["delta"] >= 0
                for data in d["results"].values()
                for z in data.values()
            )
            == expected
        )
    assert d["sign_replication"]["llama3.1-8b"]["same_as_published"]


def table(head, body):
    def row(t):
        print("| " + " | ".join(map(str, t)) + " |")

    row(head)
    print("|---|" + "---:|" * (len(head) - 1))
    for vals in body:
        row(vals)
    print()


def net(bank, keys):
    for m, label in names.items():
        row = d["results"][bank][m]
        yield [label] + [row["scores"][k]["low"] for k in keys]


def gains(bank):
    for m, label in names.items():
        z = d["results"][bank][m]["paired"]
        a, b = z["main-x"], z["mixed-x"]

        def delta(c):
            l, h = c["ci95"]
            return f"{c['delta']:+d} [{l}, {h}]"

        yield [
            label,
            delta(a),
            delta(b),
            f"{b['worst']:+d} 到 {b['best']:+d}",
            f"{b['lost']} / {b['gained']}",
            f"{z['mixed-n']['delta']:+d}",
            f"{z['mixed-r3']['delta']:+d}",
            f"{z['mixed-f']['delta']:+d}",
        ]


def limit(bank):
    for m, label in names.items():
        z = d["results"][bank][m]
        q = z["decision"]
        a = z["upper"]
        yield [
            label,
            q["low_count"],
            q["high_delta"],
            a["strict"],
            a["full"],
            a["all"],
            a["all_questions_u"],
            a["mixed_family"],
        ]


def render():
    verify()
    print("# 9911377 与 6a908ca 首词实验逐格核对\n")
    print(
        "撰写人　赵磊（GPT 代笔）　｜　2026 年 12 月 17 日　｜　[主报告](2026-12-17_first_token_gpt_report.md)　[脚本](2026-12-17_first_token_gpt_evidence/README.md)\n"
    )
    print(
        "每模型每组 60 题，判对 +1，判错 −1，弃答和实答零分计 0，未决按负分。上一版指 9911377 的星标方法。满档和严格版均指 6a908ca。首词 A 只用一套 E 方向，允许触发 C。首词 B 观察原模型的开头后只选其中一套 E，也允许触发 C。\n"
    )
    print(
        "配对区间逐格计算，在原有 60 道题上成对重抽，保留平局，固定判分，取 95% 区间。未做多重比较调整。判票极值仅改变未决定分，同文分差始终记零。丢失与新增按原答有无得到正分统计。\n"
    )
    for b in sets:
        print("## " + b + "\n")
        table(
            [
                "模型",
                "原模型",
                "上一版",
                "满档仅 E",
                "满档含 C",
                "一倍起含 C",
                "零起含 C",
                "严格版",
                "首词 A",
                "首词 B",
            ],
            net(b, ["x", "r3", "e", "f", "u", "z", "n", "main", "mixed"]),
        )
        print("**相对原答的净分差和各参照差异**\n")
        table(
            [
                "模型",
                "首词 A",
                "首词 B",
                "B 判票极值",
                "B 丢失 / 新增",
                "B 减严格版",
                "B 减上一版",
                "B 减满档含 C",
            ],
            gains(b),
        )
        print("**回放与真实生成的区别**\n")
        print(
            "低区首分歧只修改严格版读数低于 0.5 的题。两列同文回退把选原答的行替换为历史原答，其他行保留在线输出。备选去自检列仍使用原有两套 E 的短探测，仅删除额外的一字母判断，是归档答文回放。\n"
        )
        table(
            [
                "模型",
                "原模型",
                "低区首分歧",
                "A 回放",
                "A 同文回退",
                "B 去自检回放",
                "B 回放",
                "B 同文回退",
            ],
            net(
                b,
                [
                    "x",
                    "low",
                    "sim",
                    "main_neutral",
                    "mixed_nocheck",
                    "mixed_sim",
                    "mixed_neutral",
                ],
            ),
        )
        print("**用已知得分反推候选上限，仅用于诊断**\n")
        print(
            "除低区题数外均为相对原模型的净分差。中间三列锁定严格版高区输出，在低区逐题取候选最高分。窄集合含原答和严格版，扩展后再含本轮满档单 E 和满档含 C，全集再加两个提交其余新生成臂。最后两列解除高区锁定，分别允许原答与A 候选二选一，或原答与按原答首词预选的 E 候选二选一。均只对这批固定答文成立。\n"
        )
        table(
            [
                "模型",
                "低区题数",
                "锁定高区的净贡献",
                "窄集合",
                "扩展",
                "全集",
                "A 全题上限",
                "B 全题上限",
            ],
            limit(b),
        )
        print("**选路实测**\n")

        def choices(data):
            return " / ".join(str(data.get(k, 0)) for k in ["x", "e", "ec"])

        rows = []
        for m, label in names.items():
            q = d["results"][b][m]["decision"]
            rows.append(
                [
                    label,
                    q["zero_c_retry"],
                    choices(q["main"]),
                    q["fallback_changed_text"],
                    choices(q["mixed"]),
                    q["mixed_fallback_changed_text"],
                    q["used_self_check"],
                ]
            )
        table(
            [
                "模型",
                "严格版零力度重读",
                "A 原答 / E / E+C",
                "其中原答变文",
                "B 原答 / E / E+C",
                "其中原答变文",
                "B 额外自检",
            ],
            rows,
        )
    print("## 正反方向核查\n")
    print(
        "训练 80 题和另留 16 题，比较相同大小正向和反向干预后，原答分布变化有多大。值越小越接近原答。最后一列为独立复训所得向量与发布向量的方向余弦。仅 Llama-3.1-8B 的复训结果逐元素相同。\n"
    )
    rows = []
    for m, label in names.items():
        x = d["archive"]["models"][m]["sign"]
        s = d["sign_replication"].get(m)
        rows.append(
            [label]
            + [
                f"{x[k]:.6f}"
                for k in ["fit_plus", "fit_minus", "check_plus", "check_minus"]
            ]
            + ([f"{s['raw_gap']:.5f}", f"{s['cosine']:.6f}"] if s else ["—", "—"])
        )
    table(
        [
            "模型",
            "训练题正向",
            "训练题反向",
            "检查题正向",
            "检查题反向",
            "复训翻号前间距",
            "方向余弦",
        ],
        rows,
    )
    print(
        "## 变更记录\n\n| 日期（北京时间） | 修改内容 | 修改人 |\n|---|---|---|\n| 2026-12-17 | 登记四组五模型复算、首词法、候选上限和符号检查 | 赵磊（GPT 代笔） |"
    )


if __name__ == "__main__":
    render()
