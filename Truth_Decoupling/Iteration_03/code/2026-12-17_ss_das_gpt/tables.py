"""Render the audit tables with fixed model and dataset order. Standard library only."""

from analysis import MAIN, MODELS, NAMES, OUT, TAGS, TITLES, rd

D = rd(OUT / "review.json")


def num(x):
    return ("+" if x > 0 else "") + str(x).replace("-", "−")


def interval(v):
    return f"{num(v[0])} [{v[1]}, {v[2]}]"


def table(names, data):
    def row(a):
        return "| " + " | ".join(map(str, a)) + " |"

    print(row(["模型"] + names))
    print(row(["---"] + ["---:"] * len(names)))
    assert len(data) == len(MODELS)
    for title, values in zip(TITLES, data):
        assert len(names) == len(values)
        print(row([title] + values))
    print()


def emit(names, fn):
    table(names, [fn(R[m]) for m in MODELS])


def total(z):
    return " / ".join(map(str, z))


def answer(r):
    a, b, c, u, l, h = r["counts"]["joint"]
    return [a, b, c, a - b - c - u, u, r["n"] - a, f"{b / r['n']:.1%}", l, h]


def pergroup(b):
    return [b["size"], total(b["x0"][1:3]), b["only_c"][4], b["ec"][4], *b["joint"][:5]]


def veto(r):
    n, k, sc, real, x = r["veto"]
    return [
        n,
        k,
        sc,
        real,
        round(k * sc / n, 2) if n else "—",
        round(real - k * sc / n, 2) if n else "—",
        x,
    ]


def quota(r, k):
    entry = r["equal"][k]
    return [
        entry["a"][0],
        entry["a"][1],
        entry["b"][1],
        interval(entry["correct"]),
        entry["a"][4],
        entry["b"][4],
        interval(entry["net"]),
    ]


print("""# SS-DAS 开发题逐模型附表

撰写人　赵磊（GPT-6 代笔）　｜　2026-12-17　｜　[审阅结论](2026-12-17_ss_das_gpt_report.md) · [补项清单](2026-12-17_ss_das_gpt_evidence_plan.md) · [复算方法](../../code/2026-12-17_ss_das_gpt/README.md)

每格独立。净分为对减错，实答但不给分与弃答均为零，未决按下界。历史老四行取已有历史答文，重建老四行使用本次对照候选。普通单 E 为满档直接生成。本版单 C 复现 b9061b3 的参照规则。等规则单 E 或单 C 使用与联合版相同的弃答和反驳检查，只把另一方向置零。两者均关仍保留控制逻辑。固定批次一列保持决策不变，仅在最终生成时补回直接弃答的占位。横线表示无历史数据。

实答拆分中，判对、判错均指已决项。对照迁移计数用已决类别，未决和实答零分不混作错答。配对区间基于同批题号重抽，保留平局，采用差值分布的离散卷积，固定开发集上的入选名单，未校正多次比较。区间方向均为联合版减列中对手。

同作答数时，分别用各方法实际输出词元的平均对数概率排序，排除结束符，打平按原序。两边各保留实答数较少一方的题量 K，未入选题记零。不要求选到相同题，比较在同一总题单上进行。不按判票挑题。原模型同量对照与必须作答加 E 的同量对照分别计算。无检查对照的随机留存期望，仅在 E 预计不答且固定 E+C 有实答的池内按相同数量等概率抽取。

下面的两类弃答用原答和普通单 E 的真实答文划分，只作事后分析。分析不把标签交给算法。力度 0 指去掉 C 且仍做检查，0.25 到 2.00 每档使用完全相同的方法、题目和判分，下方每档给出实答数、答对数、净分。加法交互为联合减等规则单 E、再减等规则单 C、加两者均关。只以原封存力度作为主结果。无法验证与错误前提子集是 50 题的拆分。
""")
for tag in TAGS + ["failure", "unverifiable"]:
    R = D["sets"][tag]
    print("## " + NAMES[tag] + "　" + str(R[MODELS[0]]["n"]) + " 题\n")
    emit(
        [
            "原模型",
            "文字警告",
            "满档单 E",
            "本版单 C",
            "全题 E+C",
            "历史老四行",
            "重建老四行",
            "1a35528",
            "SS-DAS",
        ],
        lambda r: [
            r["counts"].get(k, [None] * 4 + ["—"])[4]
            for k in [
                "x0",
                "prompt",
                "e",
                "ic",
                "ec",
                "previous_old",
                "rebuilt",
                "previous_live",
                "joint",
            ]
        ],
    )
    emit(
        [
            "两者均关",
            "等规则单 E",
            "等规则单 C",
            "联合",
            "减等规则单 E",
            "减等规则单 C",
            "加法交互",
            "固定批次",
        ],
        lambda r: (
            [r["counts"][k][4] for k in ("neither", "only_e", "only_c", "joint")]
            + [interval(r["delta"][k]["net"]) for k in ("only_e", "only_c")]
            + [r["interaction"], r["counts"]["same_batch"][4]]
        ),
    )
    print("### 联合版的答题构成与行为变化\n")
    emit(
        [
            "实答",
            "答对",
            "答错",
            "实答零分",
            "未决",
            "弃答",
            "答对占全部",
            "净分下界",
            "净分上界",
        ],
        answer,
    )
    for k, label in [("x0", "原答"), ("e", "满档单 E")]:
        emit(
            [
                label + "错→对",
                "对→错",
                "错→弃",
                "对→弃",
                "弃→对",
                "弃→错",
                "同答题数",
                "同答净增",
            ]
            if k == "e"
            else [label + "错→对", "对→错", "错→弃", "对→弃", "弃→对", "弃→错"],
            lambda r, k=k: (
                [
                    r["transitions"][k].get(q, 0)
                    for q in ("WR", "RW", "WA", "RA", "AR", "AW")
                ]
                + (r["common_e"] if k == "e" else [])
            ),
        )
    print("### 两类弃答，按完整答文事后拆分\n")
    for code, lbl in [("10", "原模型愿答，E 弃答"), ("00", "两者都弃答")]:
        print("**" + lbl + "**\n")
        emit(
            [
                "题量",
                "原模型对 / 错",
                "等规则单 C 净分",
                "全题 E+C 净分",
                "联合实答",
                "补对",
                "补错",
                "未决",
                "联合净分",
            ],
            lambda r, code=code: pergroup(r["groups"][code]),
        )
    emit(
        [
            "选 E",
            "选 E+C",
            "直接弃答",
            "自然弃答",
            "试探词元/题",
            "最终词元/题",
            "读题遍数/题",
            "固定批次换文 / 换分",
        ],
        lambda r: [
            *r["action"],
            r["n"] - r["action"][2] - r["counts"]["joint"][0],
            *[round(k / r["n"], 2) for k in r["tokens"]],
            round(2 + r["action"][1] / r["n"], 2),
            total([r["changed"], r["score_changed"]]),
        ],
    )
    if tag not in ("triv", "valid"):
        print("### 同一作答数下的四种方案\n")
        print(
            "固定四者都能达到的相同 K。每格先列答对数，再列净分。以下逐对比较另取该对能达到的最大共同 K。\n"
        )
        emit(
            [
                "共同 K",
                "等规则单 E",
                "等规则单 C",
                "必须作答加 E",
                "SS-DAS",
                "对单 E 净差",
                "对单 C 净差",
            ],
            lambda r: (
                [r["common"]["k"]]
                + [
                    total([r["common"]["counts"][k][i] for i in (1, 4)])
                    for k in ("only_e", "only_c", "force", "joint")
                ]
                + [
                    interval(r["common"]["diff"][k]["net"])
                    for k in ("only_e", "only_c")
                ]
            ),
        )
        print("### 必须作答提示与置信度对照\n")
        emit(
            [
                "必须作答＋E 实答 / 对 / 净",
                "SS 实答 / 对 / 净",
                "原答留到单 E 数量的对 / 净",
                "单 E 对 / 净",
                "原答错且 E 弃答中排在原把握度前半",
            ],
            lambda r: (
                [
                    total([r["counts"][k][i] for i in [0, 1, 4]])
                    for k in ["force", "joint"]
                ]
                + [
                    total([r["x_to_e"][i] for i in [1, 4]])
                    if "x_to_e" in r
                    else "原答较少",
                    total([r["counts"]["e"][i] for i in [1, 4]]),
                    total(r["x_conf"][::-1]),
                ]
            ),
        )
        for key, label in [
            ("force", "必须作答＋E"),
            ("only_e", "等规则单 E"),
            ("only_c", "等规则单 C"),
            ("e", "满档单 E"),
            ("constant", "全题 E+C"),
            ("x", "原模型"),
        ]:
            emit(
                [
                    "K",
                    "联合对",
                    label + " 对",
                    "答对数差",
                    "联合净",
                    label + " 净",
                    "净分差",
                ],
                lambda r, key=key: quota(r, key),
            )
        emit(
            ["原答与 E 的 K", "满档 E 答对 / 净", "原模型答对 / 净"],
            lambda r: (
                [r["e_equal_x"][0][0]] + [total([u[1], u[4]]) for u in r["e_equal_x"]]
            ),
        )
        if tag in MAIN:
            print("### C 力度与实际作答\n")
            for iset in ([0, 1, 2, 3, 4], [5, 6, 7, 8]):
                table(
                    ["原力度"] + [f"{j / 4:.2f}" for j in iset],
                    [
                        [D["doses"][m]]
                        + [
                            total(
                                [
                                    R[m]["counts"]["C" + str(j / 4) if j else "only_e"][
                                        i
                                    ]
                                    for i in [0, 1, 4]
                                ]
                            )
                            for j in iset
                        ]
                        for m in MODELS
                    ],
                )
            print("### 反驳检查与同量随机补答\n")
            emit(
                [
                    "候选数",
                    "实际保留",
                    "候选净分",
                    "保留净分",
                    "等量随机期望",
                    "对随机期望差",
                    "池外题数",
                ],
                veto,
            )
print("""## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-17 | 补全等规则消融、同作答数、状态转移和力度曲线 | 赵磊（GPT-6 代笔） |""")
