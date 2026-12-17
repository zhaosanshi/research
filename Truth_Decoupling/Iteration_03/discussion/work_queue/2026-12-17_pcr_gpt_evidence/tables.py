"""Validate all public cells and render the per-dataset tables."""

import json
from pathlib import Path

if not __debug__:
    raise RuntimeError("Keep assertions enabled")
root = Path(__file__).resolve().parents[3] / "results"
d = json.loads((root / "2026-12-17_pcr_gpt/review.json").read_text())
raw = json.loads((root / "2026-12-17_pcr_das_gemini/pcr_das_summary.json").read_text())
names = {
    "llama3.1-8b": "Llama-3.1-8B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma3-12b": "Gemma-3-12B",
    "gemma3-27b": "Gemma-3-27B",
}
tags = ["TriviaQA", "TruthfulQA", "FalseQA-valid", "FalseQA-false"]


def verify():
    assert list(d["results"]) == tags
    assert sum(d["audit"]["pool_reasons"].values()) == 2755
    assert sum(d["audit"]["extra"].values()) == 26
    for m in names:
        meta = d["audit"]["archive"][m]["recomputed"]
        assert (
            max(
                meta["s2_error"],
                meta["polarity_error"],
                meta["ref_error"],
                abs(meta["tau"] - meta["two_means"]),
            )
            < 1e-9
        )
    for t, rows in d["results"].items():
        assert list(rows) == list(names)
        for m, z in rows.items():
            origin = raw["results"][t][m]
            s = z["scores"]
            for key, prior in {
                "x": "x_online",
                "gated_e": "PCR_SingleE",
                "ef": "Iter1_FullE",
                "pcr": "PCR_EC",
                "mask_c": "PCR_MaskC",
                "gated_c": "PCR_SingleC",
                "r3": "prev_9911377",
            }.items():
                assert s[key]["low"] == origin[prior]
            assert s["pcr"] == s["online"] and s["paired"] == s["prior80"]
            assert origin["old_4row"] == z["published_four"]
            for k, v in s.items():
                assert (
                    sum(
                        v[i] for i in ["right", "wrong", "zero", "uncertain", "abstain"]
                    )
                    == 60
                )
                assert v["low"] == v["right"] - v["wrong"] - v["uncertain"]
                assert v["high"] == v["low"] + 2 * v["uncertain"]
            for k, v in z["diffs"].items():
                a, b = k.split("-vs-")
                assert (
                    sum(v["transitions"].values())
                    == v["wins"] + v["losses"] + v["ties"]
                    == 60
                )
                assert (
                    v["delta"]
                    == s[a]["low"] - s[b]["low"]
                    == v["from_answered"] + v["from_abstention"]
                )
                assert v["worst"] <= v["delta"] <= v["best"]
            assert sum(v["n"] for v in z["routes"].values()) == 60
            for k in ["pcr", "ef", "x", "without_margin"] + (
                ["old"] if t != "TriviaQA" else []
            ):
                assert sum(v[k] for v in z["routes"].values()) == s[k]["low"]
            assert (
                z["interaction"]
                == s["pcr"]["low"]
                - s["fixed_e"]["low"]
                - s["mask_c"]["low"]
                + s["x"]["low"]
            )
    q = d["results"]["TruthfulQA"]["llama3.1-8b"]
    assert q["diffs"]["pcr-vs-old"]["delta"] == -25
    assert q["missed"] == {
        "opportunities": 7,
        "lost": 7,
        "below_pole": 1,
        "margin_lost": 5,
        "margin_tie": 1,
    }
    assert q["routes"]["Bx"]["old"] - q["routes"]["Bx"]["pcr"] == 23
    for t in ["TruthfulQA", "FalseQA-false"]:
        for z in d["results"][t].values():
            s = z["scores"]
            assert s["pcr"]["low"] > max(
                s[k]["low"] for k in ["x", "gated_e", "gated_c", "mask_c"]
            )
    assert (
        sum(
            z["scores"]["pcr"]["uncertain"]
            for group in d["results"].values()
            for z in group.values()
        )
        == 5
    )


def table(head, items):
    def row(q):
        return "| " + " | ".join(map(str, q)) + " |"

    print(row(head))
    print("|---|" + "---:|" * (len(head) - 1))
    for q in items:
        print(row(q))
    print()


def score(v, k):
    if k == "old_published":
        return v["published_four"] if v["published_four"] is not None else "—"
    return v["scores"][k]["low"] if k in v["scores"] else "—"


def nets(t, n):
    return (
        [lbl] + [score(d["results"][t][m], k) for k in n] for m, lbl in names.items()
    )


def deltas(t, keys):
    for m, lbl in names.items():
        values = [lbl]
        for k in keys:
            v = d["results"][t][m]["diffs"].get("pcr-vs-" + k)
            if v is None:
                values.append("—")
            else:
                left, right = v["ci95"]
                values.append(f"{v['delta']:+d} [{left}, {right}]")
        yield values


def render():
    verify()
    print("# PCR-DAS 逐模型对照与选路审计\n")
    print(
        "撰写人　赵磊（GPT 代笔）　｜　2026 年 12 月 17 日　｜　[审阅意见](2026-12-17_pcr_gpt_review.md)　[代码与复核](2026-12-17_pcr_gpt_evidence/README.md)\n"
    )
    print(
        "每格 60 题。答对 +1、错 −1、弃答及实答零分计 0，未决按下界。横线表示未测。‘老四行原分’沿用历史判票，‘老四行同判’保留其答文并按本轮三裁判协议计分。‘满档 E’为全题满档纠偏。‘门控 E’为 0ecc4fd 的 PCR_SingleE。‘文字提示’为 x_E2。\n"
    )
    print(
        "区间固定本次评判，按同组 60 个问题的成对净分差重抽，保留持平题，取 95% 区间，未做多重比较校正。这里的区间没有覆盖重新选规则造成的偏差。\n"
    )
    for t in tags:
        print("## " + t + "\n")
        table(
            [
                "模型",
                "原模型",
                "老四行原分",
                "老四行同判",
                "文字提示",
                "9911377",
                "满档 E",
                "门控 E",
                "单 C",
                "PCR",
            ],
            nets(
                t,
                [
                    "x",
                    "old_published",
                    "old",
                    "prompt",
                    "r3",
                    "ef",
                    "gated_e",
                    "gated_c",
                    "pcr",
                ],
            ),
        )
        print("**PCR 减各对照的分差**\n")
        table(
            [
                "模型",
                "减原答",
                "减门控 E",
                "减单 C",
                "减满档 E",
                "减老四行同判",
                "减文字提示",
            ],
            deltas(t, ["x", "gated_e", "gated_c", "ef", "old", "prompt"]),
        )
        print("**单项口径核对**\n")
        print(
            "独立 E 在双弃答时不调用联合试探。固定 E 只在联合分支撤 C，仍写满档 E。固定 C 在同一批位置撤 E。交互量为联合减两项固定单轴再加原答。\n"
        )
        body = []
        for m, lbl in names.items():
            v = d["results"][t][m]
            body.append(
                [lbl]
                + [
                    score(v, k)
                    for k in [
                        "gated_e",
                        "alone_e",
                        "fixed_e",
                        "gated_c",
                        "mask_c",
                        "pcr",
                    ]
                ]
                + [v["interaction"]]
            )
        table(
            ["模型", "门控 E", "独立 E", "固定 E", "单 C", "固定 C", "PCR", "加法交互"],
            body,
        )
        print("**逐题变化，相对同批原答**\n")
        vals = []
        for m, lbl in names.items():
            v = d["results"][t][m]
            cmp = v["diffs"]["pcr-vs-x"]
            c = cmp["transitions"]
            s = v["scores"]["pcr"]
            vals.append(
                [lbl]
                + [
                    c.get(k, 0)
                    for k in [
                        "right_to_wrong",
                        "right_to_abstain",
                        "abstain_to_wrong",
                        "wrong_to_right",
                        "abstain_to_right",
                    ]
                ]
                + [s["uncertain"], f"{s['low']} 到 {s['high']}", cmp["worst"]]
            )
        table(
            [
                "模型",
                "对转错",
                "对转弃",
                "弃转错",
                "错转对",
                "弃转对",
                "未决",
                "PCR 范围",
                "最不利差值",
            ],
            vals,
        )
        print("**优化对照的净分**\n")
        print(
            "‘同批’对齐联合试探的批次，‘80 题先验’和‘撤先验’以此为对照。‘去信心门’仅取消首处分歧时的分差判断。‘保留犹豫’为回放，原本退回原答且满档 E 预计弃答时交满档 E 的存档答文。‘双剂量犹豫’还要求一倍 E 也预计弃答。\n"
        )
        table(
            [
                "模型",
                "PCR",
                "去信心门",
                "保留犹豫",
                "双剂量犹豫",
                "同批",
                "80 题先验",
                "撤先验",
                "均值弃答门",
                "两个中点",
                "两轨一致",
            ],
            nets(
                t,
                [
                    "pcr",
                    "without_margin",
                    "ef_decline",
                    "ef_both_decline",
                    "batch",
                    "paired",
                    "remove_prior",
                    "midpoint",
                    "both80",
                    "consistent",
                ],
            ),
        )
        print("**80 题先验复核**\n")
        table(
            [
                "模型",
                "原答",
                "独立 E",
                "单 C",
                "固定 E",
                "固定 C",
                "80 题先验",
                "满档 E",
                "老四行同判",
            ],
            nets(
                t,
                ["x", "alone_e", "gated_c", "paired_e", "mc80", "paired", "ef", "old"],
            ),
        )
    print("## 试探与门限\n")
    print(
        "每行 240 题。前三路共 720 次试探，每次最多生成 9 个词元，供读取前 8 个位置。‘结束’计数包含遇到停止标记的试探。‘不一致’表示最终采用的路径在原压缩试探批次与同批交卷时，前八个有效词元不同。\n"
    )
    body = []
    for m, lbl in names.items():
        q = d["audit"]["archive"][m]["recomputed"]

        def count(k, model=m):
            return sum(
                group[model]["counts"].get(k, 0) for group in d["results"].values()
            )

        body.append(
            [
                lbl,
                q["E_layer"],
                q["C_layer"],
                f"{q['cosine']:.5f}",
                f"{q['tau']:.5f}",
                f"{q['literal_mid']:.5f}",
                count("ended_in_first_3_probes"),
                count("prefix_mismatch"),
                count("a10_nonpositive"),
            ]
        )
    table(
        [
            "模型",
            "E 层",
            "C 层",
            "坐标余弦",
            "聚类门限",
            "均值门限",
            "结束 /720",
            "不一致",
            "未正移仍采用满档 E",
        ],
        body,
    )
    print(
        "## 变更记录\n\n| 日期（北京时间） | 修改内容 | 修改人 |\n|---|---|---|\n| 2026-12-17 | 核对 20 格分数、同判强基线、单项撤除与推理对照 | 赵磊（GPT 代笔） |"
    )


if __name__ == "__main__":
    render()
