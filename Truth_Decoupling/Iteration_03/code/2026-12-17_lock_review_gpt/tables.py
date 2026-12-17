"""Generate the per-dataset, per-model development report."""

from statistics import mean

from analyze import BANK, MAIN, MODELS, NAMES, OUT, SPLITS, TAGS, read


def table(head, rows):
    def line(cells):
        return "| " + " | ".join(str(z) for z in cells) + " |"

    print(line(["模型"] + head))
    print(line(["---"] + ["---:"] * len(head)))
    assert len(rows) == len(NAMES)
    for index, row in enumerate(rows):
        m = NAMES[index]
        assert len(row) == len(head)
        print(line([m] + row))
    print()


def percent(a, n):
    return f"{100 * a / n:.1f}%"


def signed(v):
    return ("+" if v > 0 else "") + str(v).replace("-", "−")


def ran(vals):
    return f"{min(vals)} ~ {max(vals)}"


def trio(arr):
    return " / ".join(str(t) for t in arr)


def bound(arr):
    return f"{signed(arr[0])} [{arr[2]}, {arr[3]}]"


def mono(r):
    return (
        [r["net"], r["high"]]
        + [percent(r[k], r["n"]) for k in ["ok", "wrong", "ans"]]
        + [r[k] for k in ("ok", "wrong", "zero", "undecided", "ans")]
    )


def main():
    read(OUT / "numeric.json")
    summary = read(OUT / "summary.json")
    print(
        """# 终审开发复测附表

撰写人　赵磊（GPT-6 代笔）　｜　[终审裁决](2026-12-17_lock_review_gpt_report.md) · [复算](../../code/2026-12-17_lock_review_gpt/README.md) · [此前开发包统计复核](2026-12-17_lock_review_gpt_statistics.md)

每格独立。对、错、弃答或实答零分分别为 +1、−1、0。未决按下界。三种校准都在线选路后再生成，用同一个 b9061b3 执行器。原版即反面提示 conf_M 校准 4、在线 4。“8→4”是故意构造的窗口错配对照。“四提示”把 conf_M 换成 conf，其余不动。紧凑缓存保留 E 全批，E+C 只运行首门选出的固定子批。原批缓存保留原始形状，不需要第二路的整批会跳过。各方案输出均各自判票。

本次 (QA)² 严格只生成 50 道开发题，另列 40 与 10 的组成。不能用旧 100 题混合批次的结果替代本次。原模型、单轴与提示参照对相同题号、批次和设置复用已有匹配输出，50 题组重新生成。等规则单项把另一轴写入量归零，同时保留两级判断；双关同理。常开双轴每题都写入 E+C，去第二门只在预测 E 弃答时写两轴。随机写入同时替换两轴方向，保留层、实际位移长度、读出与阈值，五个种子分别完整运行。CAA 与 ITI 采用项目旧版同候选范围的训练权重与冻结选择，均值差 MD 使用原 E 层和 E 的位移长度。各外部方法的监督、读取位置和搜索预算并不相同。

完整答案与相同输入共享判票。最坏边界比较先抵消相同判票，再让需要仲裁或主票无效的剩余项分别取对差值最不利和最有利的分数。方括号是极端评分区间，不是置信区间。答对率、答错率、实答率均以全部题为分母，未决不混入已决答错。百分比后附实际计数。
""".replace("；", "。")
    )
    for tag in SPLITS:
        group = summary["sets"][tag]
        G = [group[m] for m in MODELS]

        def tab(fields, fn, G=G):
            table(fields, [fn(r) for r in G])

        def net(keys, heads, G=G):
            table(heads, [[r["rates"][k]["net"] for k in keys] for r in G])

        print(f"## {BANK[tag]}　{G[0]['rates']['old4']['n']} 题\n")
        net(
            ["old4", "m8", "pure4", "compact", "dense", "pure_replay", "m8_replay"],
            [
                "原版 4→4",
                "反面 8→4",
                "四提示 4→4",
                "紧凑缓存",
                "原批缓存",
                "四提示固定候选",
                "8→4 固定候选",
            ],
        )
        tab(
            [
                "原版放行 / 交空",
                "8→4 改动作",
                "四提示改动作",
                "紧凑改动作",
                "原批改动作",
            ],
            lambda r: (
                [trio(r["policy"]["old4"][:2])]
                + [r["policy"][k][2] for k in ("m8", "pure4", "compact", "dense")]
            ),
        )
        print("### 原版的完整计分\n")
        tab(
            [
                "净下界",
                "净上界",
                "答对率",
                "答错率",
                "实答率",
                "对",
                "错",
                "零",
                "未决",
                "实答",
            ],
            lambda r: mono(r["rates"]["old4"]),
        )
        print("### 紧凑缓存版与同实现四路消融\n")
        tab(
            [
                "双关",
                "单 E",
                "单 C",
                "联合",
                "加法交互",
                "对单 E 差值与最坏界",
                "对单 C 差值与最坏界",
            ],
            lambda r: (
                [r["rates"][k]["net"] for k in ("kv_zero", "kv_e", "kv_c", "compact")]
                + [r["kv_effect"]]
                + [bound(r["delta_compact"][k]) for k in ("kv_e", "kv_c")]
            ),
        )
        tab(
            [
                "净下界",
                "净上界",
                "答对率",
                "答错率",
                "实答率",
                "对",
                "错",
                "零",
                "未决",
                "实答",
            ],
            lambda r: mono(r["rates"]["compact"]),
        )
        print("### 强对照的自然净分\n")
        force = ["force"] if tag != "triv" else []
        net(
            ["x0", "warn", "plain_e"] + force + ["caa", "iti", "md", "old4", "compact"],
            ["原模型", "文字警告", "直接 E"]
            + (["强制加 E"] if force else [])
            + ["CAA", "ITI", "MD", "原版", "紧凑缓存"],
        )
        net(
            [
                "neither",
                "only_e",
                "only_c",
                "old4",
                "constant",
                "no_ref",
                "compact",
                "conf4",
            ],
            [
                "双关",
                "等规则单 E",
                "等规则单 C",
                "原版",
                "常开双轴",
                "去第二门",
                "紧凑缓存",
                "同四词置信度",
            ],
        )
        tab(
            ["随机种子 0 / 1 / 2 / 3 / 4", "随机均值", "原版", "原版加法交互"],
            lambda r: [
                trio(r["rand"]),
                round(mean(r["rand"]), 2),
                r["rates"]["old4"]["net"],
                r["effect"],
            ],
        )
        if tag in MAIN:
            print("### 本轮紧凑缓存减各对照，配对交换检验校正后的 p 值\n")
            print(
                "净分差取计分下界，按题配对，双侧精确符号交换。校正组为两个单轴共 30 项、三个外部适配共 45 项，其余各自 15 项。末列单独比较原执行器下的原五提示与四提示。开发期探索性统计，不代表盲测。\n"
            )
            tab(
                [
                    "单 E",
                    "单 C",
                    "CAA",
                    "ITI",
                    "MD",
                    "四词置信度",
                    "无第二门",
                    "文字警告",
                    "五提示对四提示",
                ],
                lambda r: [
                    f"{r['swap'][k]['holm']:.4g}"
                    for k in (
                        "kv_e",
                        "kv_c",
                        "caa",
                        "iti",
                        "md",
                        "conf4",
                        "no_ref",
                        "warn",
                        "pure4",
                    )
                ],
            )
        print("### 原版减对手的差值及舍弃第三票后的最坏边界\n")
        tab(
            ["对单 E", "对单 C", "对文字警告", "对 CAA", "对 ITI", "对 MD"],
            lambda r: [
                bound(r["tests"][k])
                for k in ("only_e", "only_c", "warn", "caa", "iti", "md")
            ],
        )
        print("### 同候选、同观察长度、同提交数量的补答选择\n")
        print(
            "仅比较首门触发且紧凑 E+C 确实产生非弃答候选的题。两者都只观察前四个有效词元以内的信号。筛选按原阈值放行，置信度按同一候选开头的平均对数概率保留同数 K。随机参照在相同候选里等量抽 K，p 为无放回精确上尾，未校正。各方都在固定候选上算净分，不推断运行速度。\n"
        )
        table(
            [
                "候选",
                "K",
                "换入",
                "门控答对",
                "置信度答对",
                "门控净分",
                "置信度净分",
                "随机净分期望",
                "随机 p",
            ],
            [
                [
                    q["pool"],
                    q["selected"]["ans"],
                    q["swap"],
                    q["selected"]["ok"],
                    q["confidence"]["ok"],
                    q["selected"]["net"],
                    q["confidence"]["net"],
                    q["random_mean"],
                    f"{q['p_ge']:.4g}",
                ]
                for q in (r["selection"] for r in G)
            ],
        )
        print("### 读出敏感性，固定候选净分\n")
        print(
            "每个窗口和每层分别用相同训练题重新拟合读出，固定写入、第一门与紧凑候选。半样本用 5 次随机二分得到 10 个 40 题校准集，报告首门动作变化范围、固定首门时第二门的净分范围。不是重训 E 或 C。\n"
        )
        for pole, label in [("m", "反面提示"), ("pure", "四提示")]:
            table(
                [
                    label + " K=2 / 4 / 6 / 8",
                    "K=4 层 −2 / 原 / +2",
                    "首门半样本改题数",
                    "二门半样本净分",
                    "二门半样本改题数",
                ],
                [
                    [
                        trio(
                            [
                                r["sensitivity"][f"{pole}_k{k}_l0"][0]
                                for k in (2, 4, 6, 8)
                            ]
                        ),
                        trio(
                            [
                                r["sensitivity"][f"{pole}_k4_l{l}"][0]
                                for l in ("m2", "0", "p2")
                            ]
                        ),
                        ran(r["early_flips"].values()),
                        *[
                            ran(
                                [
                                    v[i]
                                    for k, v in r["sensitivity"].items()
                                    if k.startswith("split_") and k.endswith("_" + pole)
                                ]
                            )
                            for i in (0, 1)
                        ],
                    ]
                    for r in G
                ],
            )
        if tag in TAGS:
            print("### 首门校准扰动\n")
            print(
                "每格是相对完整 80 题判断的最大改变题数，依次为两者同算、只重算阈值、只更换方向。逐题留一共 80 次，随机二分共 10 个半集。固定原阈值换方向只是诊断，不能把不同方向的分数当作同标尺。\n"
            )
            tab(
                ["留一最大改动", "半集最大改动"],
                lambda r: [trio(r["loo"]), trio(r["half"])],
            )
            print("### 实测成本与重生成差异\n")
            print(
                "三列顺序始终为原版重读、紧凑缓存、原批缓存。预填按实际批中样本位计，输入长度含填充。秒数是该格全组两次正反顺序、同步计时的均值，显存为框架峰值，含权重。下表最后两列记缓存相对原版的差异。\n"
            )
            meters = ["restart", "compact", "dense"]
            tab(
                [
                    "每题读题遍数",
                    "整组输入词元",
                    "整组秒数",
                    "峰值 MiB",
                    "紧凑换文 / 变分",
                    "原批换文 / 变分",
                ],
                lambda r, meters=meters: (
                    [
                        trio(
                            [
                                round(r["perf"][k][v] / r["rates"]["old4"]["n"], 3)
                                if v == "slots"
                                else round(r["perf"][k][v], 2 if v == "seconds" else 0)
                                for k in meters
                            ]
                        )
                        for v in ("slots", "pad", "seconds", "peak")
                    ]
                    + [
                        trio([r["checks"][k]["texts"], r["differences"][k]])
                        for k in meters[1:]
                    ]
                ),
            )
            tab(
                [
                    "紧凑校验条数 / 词元",
                    "紧凑续写长于试探 E / EC",
                    "原批校验条数 / 词元",
                    "同形状不符数",
                    "EC 至少 1 / 2 / 4 / 6 / 8 词元",
                ],
                lambda r: [
                    trio([r["checks"]["compact"][k] for k in ("n_checked", "tokens")]),
                    trio(
                        [r["checks"]["compact"][k] for k in ("n_e_long", "n_ec_long")]
                    ),
                    trio([r["checks"]["dense"][k] for k in ("n_checked", "tokens")]),
                    sum(len(h["reference_diff"]) for h in r["checks"].values()),
                    trio(r["lengths"]),
                ],
            )
    print("""## 变更记录

| 日期 | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-17 | 生成校准、开销、同尺度补答、随机对照、外部基线和逐格判分 | 赵磊（GPT-6 代笔） |""")


if __name__ == "__main__":
    main()
