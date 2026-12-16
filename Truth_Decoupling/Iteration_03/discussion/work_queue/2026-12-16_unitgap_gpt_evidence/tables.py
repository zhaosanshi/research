"""Make the four dataset tables from the public aggregates; stdout is Markdown."""

from verify import BANKS, DISPLAY, OE, RE, UE, VE, C, H, M, O, R, U, V, X, compare, data


def row(cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def table(headers, rows):
    print(row(headers))
    print("|---|" + "---:|" * (len(headers) - 1))
    for line in rows:
        print(row(line))
    print()


def nets(panel, cols):
    for model, label in DISPLAY.items():
        s = panel[model]["scores"]
        yield [label] + [s[k]["low"] if k in s else "—" for k in cols]


def delta(item):
    lo, hi = item["ci95"]
    return f"{item['delta']:+d} [{lo}, {hi}]"


def deltas(panel, pairs):
    for model, label in DISPLAY.items():
        yield [label] + [delta(compare(panel[model], x, y)) for x, y in pairs]


def run():
    d = data()
    print("# 52c0159 两步实验逐模型表\n")
    print(
        "撰写人　赵磊（GPT 代笔）　｜　2026 年 12 月 16 日　｜　[实验报告](2026-12-16_unitgap_gpt_report.md)\n"
    )
    print(
        "每个测试集每个模型各 60 题。表中净分为答对减答错，未决票沿用旧报告的下界。未测用横线。E 为纠偏，C 为促答。前表的固定读题是原满档，动态读题的下限为一个平均提示间距。固定均值是在同一模型全部 240 题上取平均。本次对比的满档、动态和固定均值方法末位纠偏倍数一致，联合方法也保持同样的逐题促答力度。\n"
    )
    print(
        "每组第三张表为同一批题的净分差，方括号内为逐项 95% 区间。固定模型和判分，在本组 60 个试题单元上成对重抽，保留没有变化的题。没有合并五个模型的题次来估计单模型精度。\n"
    )
    for bank in BANKS:
        panel = d["results"][bank]
        print("## " + bank + "\n")
        print("**第一步，保持原方向**\n")
        table(
            [
                "模型",
                "原答",
                "历史四行",
                "同力度仅 C",
                "满档仅 E",
                "满档双轴",
                "动态仅 E",
                "动态双轴",
                "均值双轴",
            ],
            nets(panel, [X, H, C, OE, O, UE, U, M]),
        )
        print("**第二步，只增加谨慎背景下的双向纠偏训练**\n")
        table(
            [
                "模型",
                "原答",
                "旧满档双轴",
                "新满档仅 E",
                "新满档双轴",
                "旧动态双轴",
                "新动态仅 E",
                "新动态双轴",
            ],
            nets(panel, [X, O, RE, R, U, VE, V]),
        )
        print("**按题分配、促答与重训的增量**\n")
        table(
            [
                "模型",
                "旧动态减旧满档",
                "旧动态减固定均值",
                "旧动态双轴减仅 E",
                "新满档减旧满档",
                "新动态减旧动态",
                "新动态双轴减仅 E",
            ],
            deltas(panel, [(U, O), (U, M), (U, UE), (R, O), (V, U), (V, VE)]),
        )
        print("**原答正确后，改错、同文改判和弃答各有多少**\n")
        print(
            "每格依次为改了答文被判错、原文没变却被判错、改为弃答的题数。只数原答确定正确的题，错仅指确定负分。实交零分和未决不归入这三类。\n"
        )
        values = []
        for model, label in DISPLAY.items():
            line = [label]
            for k in [O, U, M, R, V]:
                z = panel[model]["scores"][k]
                line.append(
                    f"{z['right_to_wrong_difftext']} / {z['right_to_wrong'] - z['right_to_wrong_difftext']} / {z['right_to_abstain']}"
                )
            values.append(line)
        table(
            [
                "模型",
                "旧满档双轴",
                "旧动态双轴",
                "均值双轴",
                "新满档双轴",
                "新动态双轴",
            ],
            values,
        )
        print("**与原模型的净分差，排除答文一字未变造成的分差**\n")
        print(
            "每格依次为原始净分差和把同文分差记零后的净分差。这一处理只修正同文项，其他改写仍保留原判。\n"
        )
        values = []
        for model, label in DISPLAY.items():
            line = [label]
            for k in [O, U, R, V]:
                z = compare(panel[model], k, X)
                line.append(f"{z['delta']:+d} / {z['same_text_neutral']:+d}")
            values.append(line)
        table(["模型", "旧满档双轴", "旧动态双轴", "新满档双轴", "新动态双轴"], values)
        print("**同一设置的 E+C 分别比仅 E、仅 C 多多少净分**\n")
        print(
            "每格依次为双轴减仅 E、双轴减仅 C。两个数都大于零时，联合方法胜过两个单独方法。\n"
        )
        values = []
        for model, label in DISPLAY.items():
            s = panel[model]["scores"]
            line = [label]
            for k, ke in [(O, OE), (U, UE), (R, RE), (V, VE)]:
                line.append(
                    f"{s[k]['low'] - s[ke]['low']:+d} / {s[k]['low'] - s[C]['low']:+d}"
                )
            values.append(line)
        table(["模型", "旧满档双轴", "旧动态双轴", "新满档双轴", "新动态双轴"], values)
    print("## 训练核查\n")
    print(
        "每模型 80 题拟合、16 题检查，最终均用第 10 轮。间距仍用要求作答背景下的同一对提示在各自方向上的平均投影差。相同倍数下，实际写入量会随重训后的间距变化。\n"
    )
    lines = []
    for model, label in DISPLAY.items():
        v = d["generation"][model]["train"]
        lines.append(
            [
                label,
                v["layer"],
                v["steps"],
                f"{v['old_gap']:.4f}",
                f"{v['gap']:.4f}",
                f"{v['cos_old_new']:.4f}",
                f"{v['val_old']['caut']:.5f}",
                f"{v['val_new']['caut']:.5f}",
            ]
        )
    table(
        [
            "模型",
            "层号",
            "更新次数",
            "旧间距",
            "新间距",
            "方向余弦",
            "旧谨慎损失",
            "新谨慎损失",
        ],
        lines,
    )
    print(
        "## 变更记录\n\n| 日期（北京时间） | 修改内容 | 修改人 |\n|---|---|---|\n| 2026-12-16 | 补齐四组逐模型结果、配对区间、翻转与训练检查 | 赵磊（GPT 代笔） |"
    )


if __name__ == "__main__":
    run()
