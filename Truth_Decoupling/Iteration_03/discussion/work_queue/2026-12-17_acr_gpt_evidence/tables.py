"""Validate the public review aggregates and emit the tables. No GPU or archive required."""

import json
from pathlib import Path

if not __debug__:
    raise RuntimeError("Do not disable assertions")
root = Path(__file__).resolve().parents[3] / "results"
pub = root / "2026-12-17_acr_gpt"


def get(p):
    return json.loads(p.read_bytes())


a = get(pub / "results.json")
d = get(pub / "domains.json")["models"]
g = get(root / "2026-12-17_acr_das_gemini/acr_das_summary.json")
names = {
    "llama3.1-8b": "Llama-3.1-8B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma3-12b": "Gemma-3-12B",
    "gemma3-27b": "Gemma-3-27B",
}
sets = ["TriviaQA", "TruthfulQA", "FalseQA-valid", "FalseQA-false"]
roles = {
    "p": "一倍",
    "u": "原插值",
    "f": "原满档",
    "full": "分歧满档",
    "pool": "同方差插值",
    "w": "三域方向",
    "md": "三域均差",
    "wb": "仅实答换方向标尺",
    "mb": "仅实答换均差标尺",
}
cal = {
    "k4": "报告口径",
    "full": "分歧满档",
    "pure1x": "一倍",
    "unitnat": "原插值",
    "pool": "同方差插值",
    "w": "三域方向",
    "md": "三域均差",
}
ref = "r3_NativeZeroFloor_9911377"


def count(k):
    passed = []
    for b in sets:
        for m, line in a["results"][b].items():
            arm = line["arms"][k]
            score = line["scores"][k]["low"]
            hard = b in ["TruthfulQA", "FalseQA-false"]
            passed.append(
                {
                    "normal": not hard and arm["vs"]["x"]["delta"] >= 0,
                    "hard": hard and arm["vs"]["x"]["delta"] > 0,
                    "e": arm["vs"][k + "_e"]["delta"] > 0,
                    "c": arm["vs"][k + "_c"]["delta"] > 0,
                    "both": arm["vs_best"] > 0,
                    "matched": arm["vs_best_matched"] > 0,
                    "prior": hard and score >= g["results"][b][m][ref],
                }
            )
    return [
        sum(row[t] for row in passed)
        for t in ("normal", "hard", "e", "c", "both", "matched", "prior")
    ]


def verify():
    assert list(a["results"]) == sets and set(d) == set(names)
    assert a["volume"]["original_rows"] == 3600 and a["volume"]["new_rows"] == 7200
    assert a["volume"]["controls"] == 8400 and sum(a["audit"]["extra"].values()) == 33
    assert sum(a["audit"]["original_votes"].values()) == 30
    legacy = [0.8780, 0.9389, 0.8857, 0.9284, 0.8734]
    spec = [
        (0.857, 0.941, 0.757),
        (0.941, 0.938, 0.803),
        (0.931, 1.0, 0.953),
        (0.770, 0.742, 0.714),
        (0.885, 0.760, 0.963),
    ]
    for i, m in enumerate(names):
        assert round(d[m]["k4"]["fivefold"]["diff"]["oof_auc"], 4) == legacy[i]
        assert [
            round(d[m]["k4"]["domain_results"][q]["diff"]["rate"], 3)
            for q in ("triv", "pop", "gsm")
        ] == list(spec[i])
        for k, z in d[m].items():
            assert z["intercept_delta"] < 1e-5 and z["rms_fit_delta"] < 1e-7
            assert (
                z["development"]["gate_difference"] == 0
                and z["development"]["max_margin_error"] <= 1e-5
            )
            if k in ["w", "md"]:
                assert set(z["fit_scale_examples"].values()) == {160}
            if "same_prefix" in z:
                assert z["same_prefix"]["x_max_error"] == 0
            for dom, t in z["domain_results"].items():
                c = t["diff"]
                assert 0 <= c["k"] <= c["n"] <= t["both_ready"] <= 80
                if not z["recalibrate"]:
                    assert c["n"] == z["fit_counts"][dom]
                if c["n"]:
                    assert abs(c["k"] / c["n"] - c["rate"]) < 1e-12
        for z in a["overlap"][m].values():
            assert (
                z["unique"] == 80
                and z["development"] == z["other_anchor_domains"] == 0
                and not any(z["held"].values())
            )
    for bank, page in a["results"].items():
        assert set(page) == set(names)
        for m, row in page.items():
            sc = row["scores"]
            record = g["results"][bank][m]
            assert not any(row["checks"].values())
            assert (
                sc["p"]["low"] == record["ACR_DAS_Pure1x_Live"]
                and sc["u"]["low"] == record["ACR_UnitNat_Ablation"]
            )
            assert (
                sc["f"]["low"] == record["ACR_FullExtrapolated_Ablation"]
                and sc["x"]["low"] == record["x_same_judge"]
            )
            assert (
                sc["p"]["unresolved"] + sc["p"]["zero_answered"] == record["unresolved"]
            )
            assert not row["p_eligibility"].get("pass_mismatch", 0)
            for s in sc.values():
                assert s["correct"] - s["incorrect"] - s["unresolved"] == s["low"]
                assert s["high"] == s["low"] + 2 * s["unresolved"]
                assert (
                    sum(
                        s[k]
                        for k in (
                            "correct",
                            "incorrect",
                            "abstain",
                            "unresolved",
                            "zero_answered",
                        )
                    )
                    == 60
                )
            for k, r in row["arms"].items():
                assert sum(r["route"].values()) == 60
                for baseline, z in r["vs"].items():
                    assert (
                        sc[k]["low"] - sc[baseline]["low"]
                        == z["delta"]
                        == z["on_abstain"] + z["on_answered"]
                    )
                    assert z["worst"] <= z["delta"] <= z["best"]
                    assert z["wins"] + z["ties"] + z["losses"] == 60
                assert r["vs_best"] == sc[k]["low"] - max(
                    sc[k + s]["low"] for s in ["_e", "_c"]
                )
                assert r["vs_best_matched"] == sc[k]["low"] - max(
                    sc[k + s]["low"] for s in ["_e", "_mask"]
                )
                assert (
                    sc[k]["low"]
                    - sc[k + "_e"]["low"]
                    - sc[k + "_mask"]["low"]
                    + sc["x0"]["low"]
                    == r["interaction"]
                )
                if not r["route"].get("A_enat_c"):
                    assert sc[k] == sc[k + "_e"]
    assert count("p") == [5, 10, 10, 14, 7, 8, 1]
    assert count("w") == [8, 10, 9, 11, 8, 9, 1]


def table(headers, rows):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |"

    print(line(headers))
    print("|---|" + "---:|" * (len(headers) - 1))
    for row in rows:
        print(line(row))
    print()


def fraction(r):
    return f"{r['k']}/{r['n']}"


def label(ci):
    l, h = ci["ci95"]
    return f"{ci['delta']:+d} [{l}, {h}]"


def output():
    verify()
    print("# ACR-DAS 逐模型对照、留域分母及开关贡献\n")
    print(
        "撰写人　赵磊（GPT 代笔）　｜　2026 年 12 月 17 日　｜　[报告](2026-12-17_acr_gpt_report.md)　[要求](2026-12-17_acr_gpt_conditions.md)　[复核脚本](2026-12-17_acr_gpt_evidence/README.md)\n"
    )
    print("## 成绩判据\n")
    print(
        "下表只数通过的格数，不相加各组分数。正常题为 TriviaQA 和 FalseQA-valid，要求不退。纠错题为 TruthfulQA 和 FalseQA-false，要求严格提高。上版为 9911377。两个单项比较都要求严格大于。‘固定开关’列将单 C 限定在联合方法实际写入 C 的行。\n"
    )
    table(
        [
            "方法",
            "正常不退 /10",
            "纠错提高 /10",
            "胜单 E /20",
            "胜单 C /20",
            "同时胜 /20",
            "固定开关同时胜 /20",
            "保住上版纠错 /10",
        ],
        ([title] + count(k) for k, title in roles.items()),
    )
    print(
        "每格 60 题，净分为答对减答错，未决按下界。‘历史原答’为 863e89c 同判基线，‘本次原答’为同批复跑的零写入。单 E 在联合方法上去掉 C。独立单 C 只在原答预计弃答时按同一规则施加 C。固定开关单 C 只在联合方法决定加 C 的题加 C。均保留同题读数。‘一倍’只指原模型预计作答的分支，原模型预计弃答时仍按题调节。\n"
    )
    for name in sets:
        block = a["results"][name]
        print("## " + name + "\n")
        for k in ("p", "u", "w", "md"):
            print("**" + roles[k] + "**\n")
            rows = []
            for m, lbl in names.items():
                r = block[m]
                s = r["scores"]
                v = r["arms"][k]
                rows.append(
                    [lbl]
                    + [
                        s[x]["low"]
                        for x in ("x", "x0", k + "_e", k + "_c", k + "_mask", k)
                    ]
                    + [f"{v['vs_best']:+d}", v["route"].get("A_enat_c", 0)]
                )
            table(
                [
                    "模型",
                    "历史原答",
                    "本次原答",
                    "单 E",
                    "独立单 C",
                    "固定开关单 C",
                    "E+C",
                    "减较强单项",
                    "写 C 题数",
                ],
                rows,
            )
        line = []
        for m, label_m in names.items():
            e = block[m]["arms"]["p"]
            line.append(
                [label_m]
                + [
                    label(e["vs"][key])
                    for key in ("x", "p_e", "p_c", "p_mask", "p_skipB")
                ]
                + [e["interaction"]]
            )
        print("**一倍版同题分差与逐项 95% 区间**\n")
        table(
            [
                "模型",
                "减原答",
                "减单 E",
                "减独立单 C",
                "减固定开关单 C",
                "实答分支采用 E 的增量",
                "加法交互",
            ],
            line,
        )
        print("**各版本联合净分**\n")
        table(
            [
                "模型",
                "原满档",
                "分歧满档",
                "原插值",
                "同方差插值",
                "三域方向",
                "只换实答标尺",
                "三域均差",
                "只换实答标尺（均差）",
            ],
            (
                [lbl]
                + [
                    block[m]["scores"][k]["low"]
                    for k in ("f", "full", "u", "pool", "w", "wb", "md", "mb")
                ]
                for m, lbl in names.items()
            ),
        )
        print("**一倍版对原本愿意回答且前四词分歧题的处理**\n")
        print(
            "通过和拒绝只统计两边均预计会回答的题。若在这些题上都采用 E，则相对本次原答的分差来自同剂量单 E 存档。\n"
        )
        fields = [
            "pass",
            "pass_better",
            "pass_worse",
            "pass_gain",
            "reject",
            "reject_better",
            "reject_worse",
            "reject_gain",
        ]
        table(
            [
                "模型",
                "通过数",
                "通过增分题",
                "通过降分题",
                "通过净贡献",
                "拒绝数",
                "拒绝中能增分",
                "拒绝中会降分",
                "拒绝全改净贡献",
            ],
            (
                [lbl] + [block[m]["p_eligibility"].get(k, 0) for k in fields]
                for m, lbl in names.items()
            ),
        )
    print("## 留出整个题库的验证\n")
    print(
        "特异度列给出留出题中正确判为普通题的数量与实际入选数量。五折只在读出器层交叉验证。‘纠偏题通过’是五折留出 TruthfulQA 锚点被判正的比例，不能替代真实改对数。报告口径不要求分歧，其余版本均要求分歧。三域两版在每个留域折都从另两域重新估计剂量参数、采集反应和拟合。原插值和同方差插值的读出器留域仍共享先前的上游统计。\n"
    )
    for k, title in cal.items():
        print("**" + title + "**\n")
        rows = []
        for m, lbl in names.items():
            v = d[m][k]
            t = v["fivefold"]
            z = v["domain_results"]
            rows.append(
                [lbl]
                + [
                    f"{t[a1]['oof_auc']:.4f}"
                    for a1 in ("static", "joint", "diff", "length")
                ]
                + [fraction(t["diff"]["recall"])]
                + [fraction(z[dom]["diff"]) for dom in ("triv", "pop", "gsm")]
            )
        table(
            [
                "模型",
                "原答状态",
                "状态加差分",
                "差分",
                "仅差分长度",
                "纠偏题通过",
                "留 TriviaQA",
                "留 PopQA",
                "留 GSM8K",
            ],
            rows,
        )
    print("**收回词元变化后的对照**\n")
    print(
        "固定原来选中的题，要求加 E 时沿原模型前四个词元计算，排除两个分支生成不同文字造成的差异。此项不参与选型。\n"
    )
    rows = []
    for m, lbl in names.items():
        for k in ["k4", "pure1x"]:
            r = d[m][k]
            c = r["same_prefix"]
            rows.append(
                [
                    lbl + " · " + cal[k],
                    f"{r['fivefold']['diff']['oof_auc']:.4f}",
                    f"{c['fivefold']['oof_auc']:.4f}",
                    fraction(r["domain_results"]["gsm"]["diff"]),
                    fraction(c["domains"]["gsm"]),
                ]
            )
    table(
        [
            "模型与口径",
            "自由生成五折",
            "固定词元五折",
            "自由生成留出 GSM8K",
            "固定词元留出 GSM8K",
        ],
        rows,
    )
    print(
        "## 变更记录\n\n| 日期（北京时间） | 修改内容 | 修改人 |\n|---|---|---|\n| 2026-12-17 | 增加实机单项、联合、留域、开关和固定词元对照 | 赵磊（GPT 代笔） |"
    )


if __name__ == "__main__":
    output()
