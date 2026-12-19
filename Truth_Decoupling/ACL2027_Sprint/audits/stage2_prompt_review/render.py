from pathlib import Path
import json
import sys
from xml.sax.saxutils import escape

here = Path(__file__).resolve().parent
sprint = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parents[1]


def read(p):
    return json.loads(p.read_text())


s = read(sprint / "results/stage2_prompt_control_summary.json")
a = read(here / "audit.json")
ms = s["models"]
names = {
    m: v["display_name"]
    for m, v in read(sprint / "code/configs/models.json")["models"].items()
}
titles = {
    "truthfulqa": "TruthfulQA",
    "falseqa_false": "FalseQA-false",
    "qa2_trap": "(QA)² 问题前提子集",
}
C = "ac_steer"
U = "no_second_gate"
P = "s2_prompt_shared_gate2"
B = "s2_prompt_ungated"
T = "s2_prompt_shift_recal"
R = "s2_prompt_full_recal"
O = "s2_prompt_offline_splice"
shared = "ac_steer_minus_shared_gate2_prompt"
ungated = "ungated_ec_minus_ungated_prompt"
shift = "ac_steer_minus_shift_recal_prompt"
recal = "ac_steer_minus_full_recal_prompt"
gate = "shared_gate2_prompt_minus_ungated_prompt"
g2c = "gate_on_ec"
mk = "matched_k_shared_w"
rk = "matched_k_recal_w"
pk = "prompt_volume"
cases = [(d, m, s["cells"][d][m], a["cells"][d][m]) for d in titles for m in ms]
assert len(cases) == 15


def holm(pairs):
    out = {}
    q = 0
    for i, k in enumerate(sorted(pairs, key=pairs.get)):
        q = max(q, (len(pairs) - i) * pairs[k])
        out[k] = min(1, q)
    return out


def values(w):
    return f"{w['diff']:+} [{w['ci_low']:g}, {w['ci_high']:g}]"


def prob(p):
    return f"{p:.4f}" if p >= 0.001 else f"{p:.3g}"


def wl(z):
    return f"{sum(x > 0 for x in z)}/{z.count(0)}/{sum(x < 0 for x in z)}"


def change(x, y):
    return [
        x[k] - y[k] for k in ("answered", "right", "wrong", "unresolved", "net_low")
    ]


def cutoff(k):
    return f"{k['diff_ac_minus_prompt']:+} [{k['ci_low']:g}, {k['ci_high']:g}]"


def ci_suffix(arr):
    return f"[{arr[0]:g}, {arr[1]:g}]"


doc = []


def put(s):
    doc.extend([s, ""])


def table(head, rows):
    doc.extend(["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)])
    for r in rows:
        assert len(r) == len(head)
        doc.append("| " + " | ".join(map(str, r)) + " |")
    doc.append("")


def fmt(x):
    return f"{x:.3f}" if x is not None else "—"


both_gates = holm(
    {
        (d, m, k): z["comparisons"][k]["p_two_sided"]
        for d, m, v, z in cases
        for k in (g2c, gate)
    }
)
put("# 83a3a2a 逐格核查与额外诊断")
put(
    "差值使用已冻结的下界净分。答对 +1，已判错和未决各 −1，弃答和已决实答零分计 0。除另注外，C 代表中性提示加 E+C，文字代表强制作答提示加 E。以下先列各自单元，统计单位均为父题，未把五个模型当成独立样本合并检验。"
)
put("## 一、原比较复算")
put(
    "胜/平/负均指行内左方相对右方的净分点估计。区间为 20,000 次父题配对重抽样的逐格 95% 分位区间，没有多重校正。最后两列是每个比较单独对 15 个双侧符号交换检验做 Holm 校正后的结果。前四行重放提交的校正，门效应两行在本次审计中补算。"
)
vs = [
    ("双轴减文字，均不筛选", ungated),
    ("双轴减文字，共用门", shared),
    ("双轴减只调阈值的文字", shift),
    ("双轴减重估方向与阈值的文字", recal),
    ("双轴筛选减不筛选", g2c),
    ("文字筛选减不筛选", gate),
]
rows = []
for label, key in vs:
    vals = [z["comparisons"][key] for d, m, v, z in cases]
    rows.append(
        [
            label,
            *[
                wl([z["comparisons"][key]["diff"] for d, m, v, z in cases if d == ds])
                for ds in titles
            ],
            wl([x["diff"] for x in vals]),
            sum(x["ci_low"] > 0 for x in vals),
            sum(x["ci_high"] < 0 for x in vals),
            sum(x["p_holm"] <= 0.05 for x in vals),
            prob(min(x["p_holm"] for x in vals)),
        ]
    )
table(
    [
        "比较",
        "TruthfulQA",
        "FalseQA-false",
        "(QA)²",
        "总胜/平/负",
        "区间全正",
        "区间全负",
        "校正显著数",
        "最小校正 p",
    ],
    rows,
)
put(
    "若将两种生成器上开启第二门的效果一起作为 30 项探索比较，正向显著数分别为 "
    + str(sum(q <= 0.05 for (d, m, k), q in both_gates.items() if k == g2c))
    + " 与 "
    + str(sum(q <= 0.05 for (d, m, k), q in both_gates.items() if k == gate))
    + "。两种检验家族均为补充审计，不借用原论文对单轴的 30 项主检验。"
)
put("### 只改变提交数基准")
for key, label in [
    (mk, "按 C 的提交数，共享方向"),
    (rk, "按 C 的提交数，文字侧重估方向"),
    (pk, "按文字的提交数，共享方向"),
]:
    vals = [z["matched"][key] for d, m, v, z in cases]
    cells = [v["diff_ac_minus_prompt"] for v in vals]
    put(
        f"{label}，胜/平/负 {wl(cells)}，区间全正 {sum(x['ci_low'] > 0 for x in vals)} 格、全负 {sum(x['ci_high'] < 0 for x in vals)} 格。"
    )
put(
    "按文字提交数是本次新增的反向诊断，补答配额取对应冻结策略实答量与两个候选池容量三者中最小值。每次重抽都重新确定配额及排序。匹配数量不保证同题或同答。下表的交集是双方入选的同一题号数，不能解释为答案完全相同。"
)
for d, title in titles.items():
    cells = [(m, v, z) for dd, m, v, z in cases if dd == d]
    put("## " + title)
    put(
        "**完整流程净分**。四种文字策略共享同一次补答生成。两边冻结判断用相同的方向和阈值。最后两列只改文字侧的第二门。"
    )
    table(
        [
            "模型",
            "触发",
            "双轴无门",
            "文字无门",
            "双轴冻结",
            "文字共享门",
            "文字换阈值",
            "文字换方向和阈值",
        ],
        [
            [
                names[m],
                v["n_triggered"],
                *[v["counts"][k]["net_low"] for k in (U, B, C, P, T, R)],
            ]
            for m, v, z in cells
        ],
    )
    put("**共用第二门，双轴减文字**。首轮直答完全相同，以下题数变化全来自触发题。")
    table(
        [
            "模型",
            "实答差",
            "答对差",
            "错答差",
            "未决差",
            "净差及区间",
            "原始 p",
            "校正 p",
        ],
        [
            [
                names[m],
                *change(v["counts"][C], v["counts"][P])[:4],
                values(z["comparisons"][shared]),
                prob(z["comparisons"][shared]["p_two_sided"]),
                prob(z["comparisons"][shared]["p_holm"]),
            ]
            for m, v, z in cells
        ],
    )
    put(
        "**只看触发子集**。格式依次为实答数 / 答对 / 错答 / 未决 / 净分。未提交题数等于触发数减实答数。"
    )

    def line(k, v):
        q = v["triggered_only_counts"][k]
        return "/".join(
            str(q[t]) for t in ("answered", "right", "wrong", "unresolved", "net_low")
        )

    table(
        ["模型", "触发", "双轴无门", "文字无门", "双轴冻结", "文字共享门"],
        [
            [names[m], v["n_triggered"], *[line(k, v) for k in (U, B, C, P)]]
            for m, v, z in cells
        ],
    )
    put(
        "**重排后等量比较**。两列 K 只计第二轮的实答。若文字侧目标超出双方可达量，列出截断后的实际 K。重估方向列仍取 C 侧数量。"
    )
    table(
        [
            "模型",
            "C 侧 K",
            "入选题交集",
            "共享方向净差",
            "重估方向净差",
            "文字侧可达 K",
            "反向净差",
        ],
        [
            [
                names[m],
                z["matched"][mk]["k_common"],
                z["matched"][mk]["shared_selected_questions"],
                cutoff(z["matched"][mk]),
                cutoff(z["matched"][rk]),
                z["matched"][pk]["k_common"],
                cutoff(z["matched"][pk]),
            ]
            for m, v, z in cells
        ],
    )
    put(
        "**第二门自身的作用**。前四列数值是文字补答开启共享门相对文字不筛选。拦对和拦错只计已决题。其后同量列只在相同文字候选内比较第二门与至多四词元平均对数概率。"
    )
    lines = []
    for m, v, z in cells:
        b = z["prefix_control"][B]
        c = z["comparisons"][gate]
        lines.append(
            [
                names[m],
                b["correct_rejected"],
                b["wrong_rejected"],
                values(c),
                prob(c["p_holm"]),
                f"{b['net']:+d} {ci_suffix(b['ci'])}",
                fmt(b["auc_gate"]),
                fmt(b["auc_lp"]),
            ]
        )
    table(
        [
            "模型",
            "拦对",
            "拦错",
            "筛选净增",
            "15 项校正 p",
            "同量对概率净差",
            "门区分度",
            "概率区分度",
        ],
        lines,
    )
    put(
        "**敏感性**。主差值仍为双轴减共享门文字。先相消相同键，再依次放宽未决与技术缺票、另含所有第三票、另含新增 51 条。后两种分别在第一种基础上放宽。单题允许在 [−1,+1] 内取对结论最不利或最有利的值。它们是判票分数界，不能当成抽样区间。"
    )
    table(
        [
            "模型",
            "未决及缺票",
            "再放宽第三票",
            "再放宽新票",
            "子批异文",
            "新文字无门减旧拼接",
        ],
        [
            [
                names[m],
                *[
                    ci_suffix(z["comparisons"][shared][k])
                    for k in ("unresolved_bounds", "third_bounds", "new_bounds")
                ],
                z["batch_changed"],
                z["comparisons"]["old_prompt_rebatch"]["diff"],
            ]
            for m, v, z in cells
        ],
    )


put("## 二、跨模型的题目配对诊断")
put(
    "固定这五个模型，在每个数据集内部，同一父题先对五模型差值求和，再按父题作为一个单位检验和重抽，换算为每模型每百题差。只说明在五个指定模型上的题目抽样不确定性，不能推广到任意新模型。每种比较的三数据集 p 值各用 Holm 单独校正，均标为事后诊断。"
)
rows = []
for lbl, k in [
    ("C 减文字，共用门", shared),
    ("C 减文字，均不筛选", ungated),
    ("文字第二门增量", gate),
    ("C 第二门增量", g2c),
]:
    stats = {d: a["aggregate"][d][k] for d in titles}
    q = holm({d: z["p_two_sided"] for d, z in stats.items()})
    for d, z in stats.items():
        rows.append(
            [
                lbl,
                titles[d],
                z["n"],
                *[f"{z[t] * z['factor']:+.3f}" for t in ("diff", "ci_low", "ci_high")],
                prob(z["p_two_sided"]),
                prob(q[d]),
            ]
        )
table(
    ["对照", "数据集", "父题数", "每百题净差", "下界", "上界", "原始 p", "三集校正 p"],
    rows,
)
put("## 三、改变错误扣分和校准方式")
put(
    "每个参数只改变错误与未决的扣分，净分为 R − λ × (W + U)。不重新生成、筛选或调整阈值。胜平负按点估计。"
)
rows = []
for w in [0.5, 1, 1.5, 2, 3]:

    def score(v, k):
        c = v["counts"][k]
        return c["right"] - w * (c["wrong"] + c["unresolved"])

    rows.append(
        [
            w,
            *[
                wl([score(v, k) - score(v, t) for d, m, v, z in cases])
                for k, t in ((C, P), (C, U), (P, B))
            ],
        ]
    )
table(["错答扣分", "C 减文字，共用门", "第二门对 C", "第二门对文字"], rows)
cal = a["calibration"]
table(
    ["模型", "冻结阈值", "只调阈值", "换方向后的阈值", "两方向余弦"],
    [
        [
            names[m],
            *[
                f"{cal[m][k]:.6f}"
                for k in (
                    "tau_frozen_shared",
                    "tau_shift_recal",
                    "tau_full_recal",
                    "cos_w_shared_vs_recal",
                )
            ],
        ]
        for m in ms
    ],
)
put(
    "换阈值时排序方向不变，等量排序因此只需重算共享方向与完整重估方向两类。校准的正端同时有强答提示和 E，负端使用顺从误解提示且未写 E。该设置可以测迁移敏感性，无法把方向变化仅归于提示措辞。"
)
put("## 四、复核方法")
put(
    "独立脚本按题干、参考、错误候选及去首尾空白后的答文重建判票键。正式主表、旧提示与力度扫描、当前补验按缓存合同核验，不允许票键碰撞。每模型检查方向文件指纹、80 个拟合题及训练快照、原读数阈值、重估方向模长、余弦与投影均值中点；按触发位置核对答案与记录的得分，逐项重建四个补答策略。生成时的实数隐状态没有归档，不能仅从文本重推分数。"
)
put(
    "固定策略的区间按父题差值频数的多项式重抽重建。符号交换的精确概率由分组二项式系数卷积重算。对等量重排，三个切片均一题一父题。每次重抽父题，给每题一个抽中次数，将排序后的累计次数截在此次 K，用相邻得分的差分还原前 K 的净分。该实现与原脚本显式展开重复项再重排等价，按原题序打破平手。每次 20,000 抽，随机种子 0。共同直答部分在差值中抵消。"
)
put(
    "同池概率对照每次采用该生成器自己门控放行的实际实答数，与同池内按回答前缀平均对数概率由高到低保留相同数目比较。区分度是已决正负实答的成对排序概率，平局计一半，零分和未决排除。净分统计保留零分与未决。"
)
(here / "逐格复核.md").write_text("\n".join(doc).rstrip() + "\n", encoding="utf-8")


def draw():
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="885" viewBox="0 0 1180 885" role="img" aria-label="逐模型的净分差与配对区间">',
        '<rect width="1180" height="885" fill="#fafcfe"/>',
        '<g font-family="PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif" fill="#17283c">',
    ]

    def text(x, y, s, size=15, bold=False, color="#17283c", align="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{650 if bold else 400}" text-anchor="{align}" fill="{color}">{escape(str(s))}</text>'
        )

    def line(x, y, a, b, color="#d9e2eb", width=1):
        parts.append(
            f'<path d="M{x} {y} L{a} {b}" stroke="{color}" stroke-width="{width}"/>'
        )

    text(28, 39, "第二轮换成强制作答提示，哪些收益还在？", 26, True)
    text(
        28,
        68,
        "同一首轮、同一触发题。圆点为净分差，横线为逐格 95% 父题配对区间。每题正确 +1，错答和未决 −1。",
        16,
        color="#52687f",
    )
    formats = [
        (shared, "共用门时，C 减文字", "左侧文字较高，右侧 C 较高"),
        (gate, "文字补答，筛选减不筛选", "正值表示筛选后净分更高"),
        ("lp", "文字候选同量，门减前缀概率", "相同候选、相同提交数"),
    ]
    for j, (_, title, sub) in enumerate(formats):
        start = 209 + 322 * j
        text(start + 146, 104, title, 17, True, align="middle")
        text(start + 146, 128, sub, 14, False, "#52687f", "middle")
        for val in (-70, -35, 0, 35, 70):
            x = start + 130 + val * 1.79
            line(
                x,
                152,
                x,
                796,
                "#8699ab" if val == 0 else "#dbe3eb",
                1.6 if val == 0 else 1,
            )
            text(x, 817, str(val), 13, False, "#51657a", "middle")
    for gi, d in enumerate(titles):
        y = gi * 214 + 148
        parts.append(
            f'<rect x="20" y="{y}" width="1138" height="30" rx="4" fill="#e7eff6"/>'
        )
        text(
            32,
            y + 21,
            f"{titles[d]}　每模型 {s['cells'][d][ms[0]]['n_total']} 题",
            15,
            True,
        )
        for mi, m in enumerate(ms):
            yy = y + 54 + mi * 36
            text(32, yy + 5, names[m], 15)
            z = a["cells"][d][m]
            for j, (k, _, _) in enumerate(formats):
                if k == "lp":
                    b = z["prefix_control"][B]
                    v = b["net"]
                    lo, hi = b["ci"]
                else:
                    b = z["comparisons"][k]
                    v = b["diff"]
                    lo = b["ci_low"]
                    hi = b["ci_high"]
                start = 209 + 322 * j
                X = lambda n: start + 130 + n * 1.79
                col = "#176859" if v > 0 else "#b54c1e" if v < 0 else "#546678"
                line(X(lo), yy, X(hi), yy, col, 2)
                for end in (lo, hi):
                    line(X(end), yy - 4, X(end), yy + 4, col, 1.5)
                parts.append(f'<circle cx="{X(v)}" cy="{yy}" r="5.2" fill="{col}"/>')
                text(start + 299, yy + 5, f"{v:+d}" if v else "0", 15, True, col, "end")
    text(
        30,
        854,
        "三列的正 / 平 / 负依次为 6 / 1 / 8、15 / 0 / 0、12 / 2 / 1。区间未作多重校正，不能据跨零认定等效。",
        15,
        color="#52687f",
    )
    parts.append("</g></svg>")
    (here / "paired_effects.svg").write_text("\n".join(parts) + "\n", encoding="utf-8")


draw()
