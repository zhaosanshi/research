import json
import sys
import statistics
import math
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent
sprint = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()


def load(x):
    return json.loads(x.read_text(encoding="utf-8"))


def read(name):
    return load(sprint / "results" / (name + ".json"))


au = load(base / "audit.json")
g = read("prompt_baselines_summary")
f = read("formal_summary")
p = read("pareto_sweep_summary")
r = read("risk_coverage_curves")
traps = ["truthfulqa", "falseqa_false", "qa2_trap"]
labels = dict(
    triviaqa="TriviaQA",
    truthfulqa="TruthfulQA",
    falseqa_valid="FalseQA-valid",
    falseqa_false="FalseQA-false",
    qa2_trap="(QA)² (Quest.)",
)
ms = p["models"]
names = {
    m: z["display_name"]
    for m, z in load(sprint / "code/configs/models.json")["models"].items()
}
A = "ac_steer"
T = "ts_warn_confe2"
PT = "two_stage_warn_confe2"
FP = "falseqa_false"
VP = "falseqa_valid"
PP = {m: p["per_model"][m]["points"] for m in ms}
cells = [(d, m, g["heldout"][d][m]) for d in traps for m in ms]


def holm(pv):
    sx = sorted(range(len(pv)), key=pv.__getitem__)
    mx = 0
    q = [0] * len(pv)
    for k, i in enumerate(sx):
        mx = max(mx, pv[i] * (len(sx) - k))
        q[i] = min(1, mx)
    return q


def pos(z):
    return tuple(z[k]["net_low"] for k in ("false", "valid"))


def formal(m, k):
    return tuple(f["qa"][d]["heldout"][m]["counts"][k]["net_low"] for d in [FP, VP])


def delta(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dominates(a, b):
    return all(x >= y for x, y in zip(a, b)) and tuple(a) != tuple(b)


def display(k):
    return {
        "ac_steer": "冻结",
        "gate_commit": "E 零档",
        "ts_warn_confe2": "标准两阶段",
        "ts_mild_confe2": "温和两阶段",
        "ts_caut_confe2": "谨慎两阶段",
        "ts_caute2_confe2": "谨慎带警告",
        "ts_strict_confe2": "严格两阶段",
        "conf_e2": "单阶段强答",
    }.get(k, k)


def prob(p):
    return f"{p:.3g}" if p < 0.001 else f"{p:.4f}"


def ci(z):
    return f"{z['diff']:+} [{z['ci_low']:g}, {z['ci_high']:g}]"


def domains(m):
    a = PP[m]
    P = {
        k: pos(a[k])
        for k in (
            "conf_e2",
            "ts_mild_confe2",
            T,
            "ts_caut_confe2",
            "ts_caute2_confe2",
            "ts_strict_confe2",
        )
    }
    E = {k: pos(a[k]) for k in ("se_025", "se_050", "se_075", A, "se_125")}
    B = {k: pos(a[k]) for k in ("prop_025", "prop_050", "prop_075", "prop_125")}
    return P, E, B


def match(arms, ref):
    return max((a - ref[0], k, b - ref[1]) for k, (a, b) in arms.items() if b >= ref[1])


def winner(arms):
    return max((a + b, k) for k, (a, b) in arms.items())


def weight(pair, frac):
    return pair[0] * frac + pair[1] * (1 - frac)


def interp(arms, goal):
    t = sorted((b, a) for a, b in arms.values())
    if not t[0][0] <= goal <= t[-1][0]:
        return None
    return np.interp(goal, *zip(*t))


def field(values):
    return "、".join(map(str, values)) or "无"


lines = []


def put(txt):
    lines.extend([txt, ""])


def table(head, rows):
    lines.extend(["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)])
    for row in rows:
        assert len(row) == len(head)
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


put("# 578fca1 逐项复核明细")
put(
    "所有净分使用正式规则，即正确减错误再减未决。零分实答与弃答各记 0。真假两侧各 573 题，按共同父题配对。差值均按 AC-Steer 减对应基线，混合集用两侧净分之和。除特别注明外，区间为逐格 95% 成对重抽样区间，未作多重校正。"
)
put("## 1  冻结设定与指定两阶段提示")
put(
    "标准两阶段先用文字警告，第一遍若未实答再用带警告的强答提示。固定基线的混合结果由逐题评分复算。前两列分别保留正常题代价和误导题收益。"
)
rows = []
pv = [au["paired"][m]["ungated"][T]["p_two_sided"] for m in ms]
adj = holm(pv)
for i, m in enumerate(ms):
    z = au["paired"][m]["ungated"][T]
    b = PP[m][A]["break_even_vs_ts_warn"]
    rows.append(
        [
            names[m],
            f"{z['valid_delta']:+}",
            f"{z['false_delta']:+}",
            ci(z),
            prob(pv[i]),
            prob(adj[i]),
            f"{100 * b['threshold_p']:.2f}%" if i != 4 else "两侧点估计均高",
        ]
    )
table(
    [
        "模型",
        "Valid 差",
        "False 差",
        "1∶1 差及区间",
        "双侧 p",
        "五模型校正 p",
        "假前提盈亏平衡点",
    ],
    rows,
)
put(
    "校正列使用 Holm（多重比较校正 · 将五个模型视作一组，控制至少一次误报的概率），仅作审计。原始 p 由逐父题正负号交换的精确分布求得，另用独立的卷积重算。下表其他对照也按相同 573 对题重算。"
)
rows = []
for m in ms:
    z = au["paired"][m]["ungated"]
    rows.append(
        [names[m]]
        + [
            ci(z[k])
            for k in (
                "base",
                "warn_prompt",
                "conf_e2",
                "ts_warn_confe2_lp4",
                "ts_mild_confe2",
            )
        ]
    )
table(
    [
        "模型",
        "对原模型",
        "对静态警告",
        "对强答警告",
        "对前缀过滤两阶段",
        "对温和两阶段",
    ],
    rows,
)
put("### 盈亏平衡点为何不宜给单一百分比区间")
put(
    "按原脚本以 573 个父题、相同种子做 20,000 次重抽样。两侧非负且至少一侧为正的归在第一列，两侧非正且至少一侧为负的归在第四列。每次重抽样只有两侧异号时才有内部交点。原脚本把下限、上限、无交点等不同情况挤进同一列，最后一列仅为重现其计算。"
)
table(
    [
        "模型",
        "两侧不差",
        "高假占比胜",
        "低假占比胜",
        "两侧不优",
        "两侧均平",
        "脚本区间",
    ],
    [
        [names[m]]
        + [
            au["sweep"][m][A]["bootstrap"][k]
            for k in ["allwin", "high", "low", "lose", "tie"]
        ]
        + [
            "[{:.1%}, {:.1%}]".format(
                *[PP[m][A]["break_even_vs_ts_warn"][k] for k in ("ci_low", "ci_high")]
            )
        ]
        for m in ms
    ],
)
put("## 2  同等正常题保留约束")
put(
    "实测比较要求 Valid 净分至少达到标准两阶段提示的 Valid 净分，在达标的实测档中选 False 净分最高的一档。表中差值均为 False 净分差。只变 E 表示两次读题的 E 同比例改变、C 固定。双轴同缩是另一组实验。"
)
rows = []
for m in ms:
    P, E, B = domains(m)
    f0, v = P[T]
    e = match(E, P[T])
    both = match(E | B, P[T])
    inter = interp(E, v)
    rows.append(
        [
            names[m],
            v,
            f0,
            e[1],
            f"{e[0]:+}",
            both[1],
            f"{both[0]:+}",
            f"{inter - f0:+.3f}" if inter != None else "超出范围",
        ]
    )
table(
    [
        "模型",
        "Valid 下限",
        "提示 False",
        "只变 E 档位",
        "差值",
        "允许双轴档位",
        "差值",
        "相邻 E 点线性插值差",
    ],
    rows,
)
put(
    "插值只是相邻策略按给定概率随机混用时的期望。力度处于中间值的单个系统并未被测量。实际点中，同一档位可能对一侧显著、另一侧并不显著。"
)
rows = []
for m in ms:
    P, E, B = domains(m)
    S = E | B
    C = S | {"gate_commit": formal(m, "gate_commit")}
    not_better = [
        display(k) for k, x in P.items() if not any(dominates(a, x) for a in C.values())
    ]
    rows.append(
        [
            names[m],
            winner(P)[0],
            sum(E[A]) - winner(P)[0],
            winner(E)[0] - winner(P)[0],
            winner(S)[0] - winner(P)[0],
            field(not_better),
        ]
    )
table(
    [
        "模型",
        "六档提示最高混合分",
        "冻结减提示最高",
        "仅 E 峰值差",
        "两组择优峰值差",
        "补入 E 零档后仍未被任一 AC 点支配的提示",
    ],
    rows,
)
put(
    "峰值比较用了评测结果挑点，属于探索性描述。标准两阶段对照的置信区间不能移给峰值差。"
)


put("## 3  全部实测点与事后选择")
pairs = [(m, k) for m in ms for k in PP[m] if k.startswith(("se_", "prop_"))]
qts = dict(
    zip(
        pairs, holm([PP[m][k]["delta_mix_vs_ts_warn"]["p_two_sided"] for m, k in pairs])
    )
)
qac = dict(
    zip(pairs, holm([au["sweep"][m][k]["vs_frozen"]["p_two_sided"] for m, k in pairs]))
)
put(
    "按两个不同对照分别将五模型 × 八个追加档位作为 40 项校正家族，作为事后稳健性检查。对标准提示，校正后仅 Gemma-3-27B 的 se_125 仍为显著正差，它比冻结点少 22 分。对冻结点，无一追加档位在校正后显著更高。不能据此断言各点等效。"
)
assert [
    (m, k)
    for m, k in pairs
    if qts[m, k] < 0.05 and PP[m][k]["delta_mix_vs_ts_warn"]["diff"] > 0
] == [(ms[4], "se_125")]
assert not any(
    qac[m, k] < 0.05 and au["sweep"][m][k]["vs_frozen"]["diff"] > 0 for m, k in pairs
)
for m in ms:
    P, E, B = domains(m)
    rows = []
    for k, coord in ({"gate_commit": formal(m, "gate_commit")} | E | B | P).items():
        row = [display(k), coord[1], coord[0], sum(coord)]
        if k in E or k in B:
            ref = PP[m][k]
            row += [
                ci(ref["delta_mix_vs_ts_warn"]),
                ci(au["sweep"][m][k]["vs_frozen"]) if k != A else "基准",
                prob(qts[m, k]) if k != A else "—",
                prob(qac[m, k]) if k != A else "—",
                str(au["sweep"][m][k]["bounds"]),
            ]
        else:
            row += ["—"] * 5
        rows.append(row)
    put("### " + names[m])
    table(
        [
            "方法",
            "Valid",
            "False",
            "1∶1",
            "对标准提示",
            "对冻结点",
            "对提示校正 p",
            "对冻结校正 p",
            "对提示缺票界",
        ],
        rows,
    )
put(
    "缺票界把原始或新增的每条技术缺票输入计为 [−1, +1]，同题同答先抵消，其他输入固定在评分下界。这是最不利分数范围，和抽样置信区间含义不同。"
)
put("## 4  各题集对标准两阶段提示的逐模型核查")
for d, name in labels.items():
    put("### " + name)
    rows = []
    for m in ms:
        cell = g["heldout"][d][m]
        a, b = (cell["counts"][k] for k in (A, PT))
        q = au["cells"][d][m]
        rows.append(
            [
                names[m],
                a["right"],
                b["right"],
                a["right"] - b["right"],
                a["wrong"],
                a["unresolved"],
                ci(cell["deltas_ac_minus_arm"][PT]),
                q["transitions_prompt_to_ac"].get("W>R", 0),
                q["transitions_prompt_to_ac"].get("R>W", 0),
                q["match_shortfall"],
            ]
        )
    table(
        [
            "模型",
            "AC 对",
            "提示对",
            "答对差",
            "AC 错",
            "AC 未决",
            "净分差及区间",
            "提示错转 AC 对",
            "提示对转 AC 错",
            "同数提示超额题数",
        ],
        rows,
    )
put(
    "最后一列为附录同作答数提示实际提交数减目标提交数。超额说明第一阶段已有的实答就超出目标。25 格共 12 格超额。15 个误导格中 12 个可达，可达格里 AC 净分 11 胜，8 格区间下界大于零。此处和 AC 自身固定补答候选的同量重排是两项不同的对照。"
)
put("## 5  风险曲线与改变错答扣分")


def utility(z, lam):
    return z["right"] - lam * (z["wrong"] + z["unresolved"])


rows = []
for lam in (0.5, 1, 1.5, 2, 3):
    row = [lam]
    for k in ("gate_alert", "gate_commit", "force_alert", "warn_prompt", PT):
        vals = []
        for d, m, z in cells:
            sel = (
                z["counts"] if k in z["counts"] else f["qa"][d]["heldout"][m]["counts"]
            )
            vals.append(utility(sel[A], lam) - utility(sel[k], lam))
        row.append(
            f"{sum(x > 0 for x in vals)}/{vals.count(0)}/{sum(x < 0 for x in vals)}"
        )
    rows.append(row)
table(
    ["错答扣分", "对单 E 胜/平/负", "对单 C", "对强答加 E", "对警告", "对标准两阶段"],
    rows,
)
tot = sum(r["datasets"][d][m]["n"] for d, m, z in cells)
qs = np.linspace(0, 1, 21)
curves = {k: np.zeros(21) for k in ("s2", "lp4", "lpf")}
cnt = 0
for d, m, z in cells:
    xx = au["risk"][d][m]
    yy = r["datasets"][d][m]
    assert (
        xx["first"] == yy["stage1_answered"]
        and xx["pool"] == yy["stage2_pool"]
        and xx["op"] == yy["ac_steer_operating_point"]["k_recovered"]
    )
    for k, records in xx["curves"].items():
        vals = {v["k_recovered"]: v for v in yy["curves"][k]}
        assert set(vals) == set(t["k_recovered"] for t in records)
        for zz in records:
            assert all(
                abs(v - vals[zz["k_recovered"]][s]) < 5.01e-6 for s, v in zz.items()
            )
            cnt += 1
        curves[k] += np.interp(
            qs,
            [t["k_recovered"] / xx["pool"] for t in records],
            [t["net"] for t in records],
        )
peak = max(curves["s2"]) / tot * 100
frozen = sum(z["counts"][A]["net_low"] for d, m, z in cells) / tot * 100
put(
    f"复核 {cnt} 个分模型曲线记录，按图 2 原程序对齐 21 个共同保留率。第二门曲线峰值每百题 {peak:.2f} 分。冻结点按各格实际阈值保留，得 {frozen:.2f}，与统一保留率曲线分开标注。下表只为重现原图，跨模型汇总不作独立样本检验。"
)
table(
    ["共同保留比例", "第二门", "前缀概率", "全句概率"],
    [
        [f"{q:.0%}"] + [f"{curves[k][i] * 100 / tot:.4f}" for k in ("s2", "lp4", "lpf")]
        for i, q in enumerate(qs)
    ],
)
put("## 6  判票、首门与计时")
put(
    "以四元组逐题重建键值，校验常规判票、缺票补判、合同一致性及键互斥。提示词新增判票和扫描新增判票分别有 6 和 121 条第二主裁缺失；其中 2 和 11 条未决。常规判票中实际调用第三裁判的分别为 564 和 371 条。"
)
put(
    "静态警告耗时按原正式日志，第二轮强答耗时由全量强答秒数乘警告未实答率估算。下表为同模型三卷相加，仅用于时间核算。首门区分度按 FalseQA-false 为正类，FalseQA-valid 为负类，分数平局给半分。"
)
rows = []
for m in ms:
    t = [au["timing"][d][m] for d in traps]
    rows.append(
        [names[m], f"{au['paired'][m]['auc']:.4f}", sum(x["requery"] for x in t)]
        + [
            f"{sum(x[k] for x in t):.3f}"
            for k in ("seconds", "all_conf", "estimated", "ac")
        ]
    )
table(
    [
        "模型",
        "首门区分度",
        "补答次数",
        "警告秒",
        "强答全量秒",
        "两阶段折算秒",
        "AC 实测秒",
    ],
    rows,
)
put("## 7  复核方法")
put(
    "在私有评测节点的 ACL2027_Sprint 目录下，用 Python 3 以 -B 选项运行本包 check.py，标准输出保存为 audit.json。该脚本需要已有私有记录，仅读冻结输出和判票。随后从包所在位置运行 python3 render.py 加上冻结 ACL2027_Sprint 目录路径，重新生成本文。统计验证区分两层。计数、候选组合和精确检验由独立逻辑复核。区间按仓库原函数复算，盈亏平衡分类另按相同随机种子独立重建。"
)
(base / "复核明细.md").write_text("\n".join(lines).rstrip() + "\n")


def makeview(m):
    P, E, B = domains(m)
    zero = {"gate_commit": formal(m, "gate_commit")}
    items = []
    for typ, pts in [
        ("f", {A: E[A]}),
        ("p", P),
        ("e", {k: v for k, v in E.items() if k != A}),
        ("b", B),
        ("z", zero),
    ]:
        for k, (x, y) in pts.items():
            lab = display(k)
            if k.startswith(("se_", "prop_")):
                lab = (
                    "只调 E " if typ == "e" else "同调 E+C "
                ) + f"{int(k.split('_')[1])}%"
            items.append(
                dict(
                    k=k,
                    name=lab,
                    kind=typ,
                    f=x,
                    v=y,
                    both=au["sensitivity"][m]["pairs"][k]["both_correct"],
                )
            )
    return items


payload = {names[m]: makeview(m) for m in ms}
if (base / "chart_template.html").is_file():
    (base / "FalseQA_交互核查.html").write_text(
        (base / "chart_template.html")
        .read_text()
        .replace("__MODEL_DATA__", json.dumps(payload, ensure_ascii=False))
    )
