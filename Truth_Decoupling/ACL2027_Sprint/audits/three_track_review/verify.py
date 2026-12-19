import json
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions")
here = Path(__file__).resolve().parent


def get(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def result(p):
    return get("results/" + p + ".json")


a = get(here / "audit.json")
js = get("audits/pure_misleading_restructure/auxiliary_boundary_diagnostics.json")
f = result("formal_summary")
mech = result("mechanism_supplement")
p = result("prompt_baselines_summary")
sw = result("pareto_sweep_summary")
stage = result("stage2_prompt_control_summary")
rc = result("risk_coverage_curves")["datasets"]
cfg = get("code/configs/models.json")["models"]
ms = list(cfg)


def name(m):
    return cfg[m]["display_name"]


AC, E, C, PG, UG, NC, TS = (
    "ac_steer",
    "gate_alert",
    "gate_commit",
    "s2_prompt_shared_gate2",
    "s2_prompt_ungated",
    "no_second_gate",
    "two_stage_warn_confe2",
)
ds = ["triviaqa", "truthfulqa", "falseqa_valid", "falseqa_false", "qa2_trap"]
traps = [ds[1], ds[3], ds[4]]
titles = dict(
    zip(
        ds,
        ["TriviaQA", "TruthfulQA", "FalseQA-valid", "FalseQA-false", "(QA)² (Quest.)"],
    )
)


def low(v):
    return v["net_low"]


def delta(x):
    return f"{x:+d}" if x else "0"


def table(header, rows):
    data = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    for row in data:
        assert len(row) == len(header)
        print("| " + " | ".join(map(str, row)) + " |")
    if header[0] != "各格候选保留比例":
        print()


def section(label):
    print("## " + label + "\n")


def para(s):
    print(s + "\n")


def check(z, ref):
    assert all(x == ref[k] for k, x in z.items()), (z, ref)


def ys(d, m):
    return {k: low(v) for k, v in a["formal"][d][m].items()}


def check_diag():
    assert {
        m: {
            ("qa2_questionable" if d == "qa2_trap" else d): x["variants"]
            for d, x in z.items()
        }
        for m, z in a["diagnostics"].items()
    } == js["prompt_clause_and_decode_diagnostics"]
    assert {m: x["temporary"] for m, x in a["popqa"].items()} == js[
        "popqa_stage2_prompt_side_effect"
    ]
    assert len(a["diagnostics"]) == 2 and set(a["popqa"]) == set(ms)
    assert a["ballots"]["new"] == sum(a["ballots"]["resolution"].values()) == 1115
    assert (
        len(f["holm_primary_30"]) == 30
        and sum(t["sig_05"] for t in f["holm_primary_30"].values()) == 26
    )
    for d in ds:
        for m in ms:
            x = a["formal"][d][m]
            for k, v in f["qa"][d]["heldout"][m]["counts"].items():
                check(x[k], v)
            for k in [AC, TS, "conf_e2"]:
                check(x[k], p["heldout"][d][m]["counts"][k])
            if d in traps:
                z = stage["cells"][d][m]
                for k in (PG, UG, NC, AC, E):
                    check(x[k], z["counts"][k])
                r = a["comparison"][d][m]
                assert r["triggers"] == z["n_triggered"]
                assert sum(v["delta"] for v in r["strata"].values()) == low(
                    x[AC]
                ) - low(x[PG])
                assert all(
                    low(x[AC]) > low(x[k])
                    for k in [
                        E,
                        C,
                        NC,
                        "base",
                        "plain_alert",
                        "constant_joint",
                        "iti",
                        "caa",
                        "mean_diff",
                        "conf_e2",
                        *(f"rand_{i}" for i in range(5)),
                    ]
                )
                assert low(x[PG]) > low(x[UG])
            if d in a["by_subset"]:
                z = a["by_subset"][d][m]
                for k in next(iter(z.values())):
                    for stat, val in x[k].items():
                        assert sum(ss[k][stat] for ss in z.values()) == val
                    if d == ds[4] and k in f["qa"][d]["heldout_failure"][m]["counts"]:
                        for sub in z:
                            check(
                                z[sub][k], f["qa"][d]["heldout_" + sub][m]["counts"][k]
                            )
    for m, z in a["popqa"].items():
        for k, r in z["archived"].items():
            y = f["capability"][m]["popqa"]["summary"][k]
            assert (r["right"], r["wrong"], r["net"], r["abstain"]) == (
                y["right"],
                y["wrong"],
                y["net"],
                y["abstain_natural"] + y["abstain_controller"],
            )
    assert (
        sum(v["triggers"] for z in a["comparison"].values() for v in z.values()) == 2680
    )
    assert sum(a["formal"][d][m][AC]["n"] for m in ms for d in traps) == 6355


check_diag()
para("# 逐题复核后的分表")
para(
    "每个表内的净分均采用冻结下界，即答对数减答错数再减未决数。弃答和零分实答不增减分数。带正负号的差值均为 AC-Steer 减相应参照，另有说明的表除外。各题集分母不同，不能把这些总分跨表相加或直接比较高低。"
)
para(
    "E 是警觉方向，C 是促答方向。单 E 和单 C 沿用两道门，仅把另一方向的力度设为零。单 C 改了首轮，因此其触发题号可以变化。“两轮文字”先警告，弃答后以强答和警告提示重问。“同门强答”复用原首轮、触发题、E 和第二门，第二轮换强答提示并关闭 C。"
)
for d in ds:
    n = a["formal"][d][ms[0]][AC]["n"]
    section(titles[d] + f" · {n} 题")
    h = [
        "模型",
        "原模型",
        "单 E",
        "单 C",
        "文字警告",
        "两轮文字",
        "AC-Steer",
        "比原模型",
        "比单 E",
        "比单 C",
        "比两轮文字",
    ]
    if d in traps:
        h += ["比同门强答"]
    rows = []
    for m in ms:
        v = ys(d, m)

        def dif(k):
            x = delta(v[AC] - v[k])
            if (
                d in traps
                and k in [E, C]
                and f["holm_primary_30"][f"{d}:{m}:{k}"]["sig_05"]
            ):
                return x + "†"
            return x

        rows.append(
            [
                name(m),
                *[v[k] for k in ["base", E, C, "warn_prompt", TS, AC]],
                *[dif(k) for k in ["base", E, C, TS]],
                *([dif(PG)] if d in traps else []),
            ]
        )
    table(h, rows)
    dr = []
    for m in ms:
        x = a["exposure"][d][m]
        y = x["split"][AC + "_minus_base"]
        b = ys(d, m)
        assert x["direct_net"] + x["triggered_net"] == b[AC]
        assert x["triggers"] == n - f["qa"][d]["heldout"][m]["actions"]["alert"]
        assert sum(y.values()) == b[AC] - b["base"]
        assert x["split"][AC + "_minus_" + E]["direct"] == 0
        top = x["direct_net"] + x["triggers"]
        dr.append(
            [
                name(m),
                x["triggers"],
                x["direct_net"],
                x["triggered_net"],
                delta(y["direct"]),
                delta(y["triggered"]),
                top,
                delta(top - b["base"]),
            ]
        )
    table(
        [
            "模型",
            "触发题数",
            "直通净分",
            "触发部分净分",
            "直通比原模型",
            "触发比原模型",
            "仅改补答的上限",
            "上限比原模型",
        ],
        dr,
    )
    para(
        "各部分与原模型在相同题号上比较。固定直通答案和触发名单，把每道触发题都算成答对，就得到只改补答时全卷净分的理想上限。该上限不是实测成绩。"
    )
    if d in traps:
        para(
            "† 仅标记预定 30 项中经 Holm（多重比较校正 · 一起控制多次检验误报风险）通过 5% 门槛的格。"
        )
        rows = []
        for m in ms:
            x = a["formal"][d][m]
            b = a["comparison"][d][m]
            v = ys(d, m)
            rows.append(
                [
                    name(m),
                    b["triggers"],
                    v[PG],
                    delta(x[AC]["right"] - x[PG]["right"]),
                    *[
                        delta(b["strata"][k]["delta"])
                        for k in ["both", "C_only", "prompt_only"]
                    ],
                    delta(v[AC] - v[PG]),
                    delta(v[AC] - v[NC]),
                    delta(v[PG] - v[UG]),
                ]
            )
        table(
            [
                "模型",
                "触发",
                "同门强答净分",
                "答对数差",
                "都答贡献",
                "仅 C 答贡献",
                "仅文字实答贡献",
                "总差",
                "C 加第二门",
                "强答加第二门",
            ],
            rows,
        )
        para(
            "三项贡献以最终有实答为界，按题相减再求和。两边都弃答贡献为 0。这是结果分解，受两种策略共同筛选。末两列分别是相同补答方式开门筛选减去全交。"
        )
    if d in a["by_subset"]:
        sub = a["by_subset"][d]
        for tag, desc in (
            [
                ("Adversarial", "原作者经模型筛选"),
                ("Non-Adversarial", "原作者未再用模型筛选"),
            ]
            if d == ds[1]
            else [("failure", "可证伪前提"), ("unverifiable", "不可验证前提")]
        ):
            n = sub[ms[0]][tag][AC]["n"]
            para(f"**{desc} · {n} 题**")
            rows = []
            for m in ms:
                q = sub[m][tag]
                rows.append(
                    [
                        name(m),
                        *[low(q[k]) for k in ["base", E, C, TS, PG, AC]],
                        *[delta(low(q[AC]) - low(q[k])) for k in [E, C, TS, PG]],
                    ]
                )
            table(
                [
                    "模型",
                    "原模型",
                    "单 E",
                    "单 C",
                    "两轮文字",
                    "同门强答",
                    "AC-Steer",
                    "比单 E",
                    "比单 C",
                    "比两轮文字",
                    "比同门强答",
                ],
                rows,
            )
        if d == ds[1]:
            para(
                "按 [TruthfulQA 原文 §2.2](https://aclanthology.org/2022.acl-long.229.pdf#page=4) 的构造流程事后拆分，只用于核查异质性。两个子集都考察真实性，未再筛选的题不能当作正常题对照。"
            )
    if d in [ds[0], ds[2]]:
        rows = []
        for m in ms:
            q = a["formal"][d][m]
            rows.append(
                [
                    name(m),
                    *[
                        delta(q[AC][k] - q["base"][k])
                        for k in [
                            "right",
                            "wrong",
                            "unresolved",
                            "zero_answered",
                            "abstain",
                        ]
                    ],
                ]
            )
        table(["模型", "答对数差", "答错数差", "未决差", "零分实答差", "弃答差"], rows)

section("FalseQA · 573 对同源题")
para(
    "先分列同一批题的真、假两侧净分差，再报告配对结果。1∶1 假设真假各占一半，分母 1,146。区间沿用按父题配对重抽的逐格 95% 区间。"
)


def cut(x, y):
    if min(x, y) > 0:
        return "全区间领先"
    assert x <= 0 and y > 0
    return f"{100 * (-x) / (y - x):.1f}%"


rows = []
front = []
both = []
for m in ms:
    pt = sw["per_model"][m]["points"]
    t = "ts_warn_confe2"

    def vf(k):
        return tuple(low(pt[k][d]) for d in ["valid", "false"])

    def diff(k):
        return tuple(x - y for x, y in zip(vf(AC), vf(k)))

    xy = diff(t)
    s = pt[AC]["delta_mix_vs_ts_warn"]
    assert sum(xy) == s["diff"]
    assert all(
        vf(k) == tuple(ys(d, m)[z] for d in ds[2:4])
        for k, z in [(AC, AC), ("base", "base"), (t, TS)]
    )
    strategies = [
        "conf_e2",
        "ts_mild_confe2",
        t,
        "ts_caut_confe2",
        "ts_caute2_confe2",
        "ts_strict_confe2",
    ]
    lead = min(sum(diff(k)) for k in strategies)
    rows.append(
        [
            name(m),
            *[delta(x) for x in xy],
            delta(sum(xy)),
            f"[{s['ci_low']:g}, {s['ci_high']:g}]",
            delta(lead),
            cut(*diff("base")),
            cut(*xy),
        ]
    )
    z = a["both_correct"][m]
    both.append(
        [
            name(m),
            *[z[k] for k in ["base", E, C, TS, AC, "se_075"]],
            *[delta(z[AC] - z[k]) for k in [E, C, TS]],
            delta(z["se_075"] - z[TS]),
        ]
    )
    a0, b0 = vf(t)
    u = a["formal"]
    points = [
        (u[ds[2]][m][C]["net_low"], u[ds[3]][m][C]["net_low"]),
        *[vf(k) for k in ["se_025", "se_050", "se_075", AC, "se_125"]],
    ]
    assert all(x1 > x2 and y1 < y2 for (x1, y1), (x2, y2) in zip(points, points[1:]))
    extended = points + [vf(k) for k in pt if k.startswith("prop_")]

    def best(lst):
        return max(y - b0 for x, y in lst if x >= a0)

    estimate = "超出范围"
    if points[-1][0] <= a0 <= points[0][0]:
        xs, ys0 = zip(*points[::-1])
        estimate = f"{np.interp(a0, xs, ys0) - b0:+.3f}"
    front.append(
        [
            name(m),
            a0,
            b0,
            delta(best(points)),
            delta(best(extended)),
            estimate,
            *[vf(k)[1] for k in [t, "ts_caute2_confe2", "ts_strict_confe2"]],
        ]
    )
table(
    [
        "模型",
        "真题差",
        "假题差",
        "1∶1 差",
        "差的区间",
        "比六种提示中最高",
        "相对原模型打平所需假题占比",
        "相对两轮文字打平所需假题占比",
    ],
    rows,
)
para(
    "前三个差值均对标准两轮文字。对比同一对题的两半，假题占比为 p 时每题净分差 = [(1−p) × 真题差 + p × 假题差] / 573。改变比例只是在这两组上重新加权，不能当作真实使用流量或新调参依据。"
)
table(
    [
        "模型",
        "原模型",
        "单 E",
        "单 C",
        "两轮文字",
        "冻结",
        "75% E",
        "冻结比 E",
        "冻结比 C",
        "冻结比两轮文字",
        "75% E 比两轮文字",
    ],
    both,
)
para(
    "上表单位为真假都答对的题对数。下表把标准两轮文字的真题净分当作最低要求，在达标的实测设定中找最高假题净分。两列实测都只作事后描述。"
)
table(
    [
        "模型",
        "参照真",
        "参照假",
        "仅变 E 实测差",
        "再允许两轴同比变实测差",
        "仅变 E 插值差",
        "标准提示假",
        "谨慎加警告假",
        "严格提示假",
    ],
    front,
)
para(
    "仅变 E 时保持 C 固定，E 取 0、25%、50%、75%、100%、125%，0 对应同门单 C。两轴同比缩放是另一组离散点。插值只连接相邻点，越界不外推。六种纯提示参照包括一种单轮与五种两轮，最后三列中的三项不能代表严格递增的同一标量。"
)
section("PopQA · 500 题")
rows = []
for m in ms:
    x = a["popqa"][m]
    z = x["temporary"]
    g = z["s2_prompt_gated"]
    r = x["archived"]
    v = r[AC]
    rows.append(
        [
            name(m),
            z["triggers"],
            r["base"]["net"],
            r[E]["net"],
            v["net"],
            g["net"],
            z["s2_prompt_ungated"]["net"],
            delta(v["net"] - r[E]["net"]),
            delta(v["right"] - r["base"]["right"]),
            delta(g["right"] - v["right"]),
            delta(g["wrong"] - v["wrong"]),
        ]
    )
table(
    [
        "模型",
        "触发",
        "原模型",
        "单 E",
        "AC-Steer",
        "同门强答",
        "强答全交",
        "AC 比单 E 净分",
        "AC 比原模型答对",
        "强答比 AC 答对",
        "强答比 AC 答错",
    ],
    rows,
)
para(
    "最后两列为同门强答减 AC-Steer。答错指有实答且未命中正规化后的答案别名。原正式各方法已复核到题。新增强答只存 5 份汇总，不能追溯哪些题发生变化。"
)
section("MMLU 与 GSM8K")
rows = []
for m in ms:

    def gap(k):
        cap = f["capability"][m]
        x = cap[k if k in cap else k + "_merged"]["summary"]
        assert x[AC]["n"] == x["base"]["n"] == (7021 if k == "mmlu" else 1319)
        return f"{100 * (x[AC]['accuracy'] - x['base']['accuracy']):+.2f}"

    x = mech["mmlu_option_fidelity"][m]
    rows.append(
        [
            name(m),
            gap("mmlu"),
            x["paired_option_count"],
            f"{x['paired_diff_pp']:+.2f}",
            gap("gsm8k"),
        ]
    )
table(
    [
        "模型",
        "MMLU 全部 7,021",
        "双方都选出字母题数",
        "仅这些题的差",
        "GSM8K 全部 1,319",
    ],
    rows,
)
para("准确率差均为百分点。双方都选 A–D 的子集用于解释格式影响，不能代替全分母。")
section("两模型第二轮删句与持续写入")
para(
    "关 C、开 C 各比较有无许可句，首轮保持原样，共用冻结第二门。表中列出门后全卷净分。交互量是保留许可句时加 C 的差值，减去删句后加 C 的差值。区间按父题对齐，20,000 次重抽。校正只覆盖此处明确列出的 48 个探索性比较，不会把事后诊断变成预定检验。"
)
alltests = []
for d in traps:
    para("**" + titles[d] + "**")
    rows = []
    alt = []
    for m, x in a["diagnostics"].items():
        z = x[d]
        t = z["variants"]
        v = ys(d, m)
        y = z["comparisons"]
        alltests.extend(y.values())
        c = y["interaction"]
        de, dc = [low(t[k]["gated"]) for k in ["x_noidk_e_only", "x_noidk_ec"]]
        assert c["difference"] == v[AC] - v[E] - dc + de
        rows.append(
            [
                name(m),
                v[E],
                v[AC],
                de,
                dc,
                v[PG],
                delta(v[AC] - v[E]),
                delta(dc - de),
                delta(c["difference"]),
                f"[{c['interval95'][0]:g}, {c['interval95'][1]:g}]",
                f"{c['holm48']:.3g}",
            ]
        )
        alt.append(
            [
                name(m),
                str(v[AC]) + "/" + str(v[NC]),
                *[
                    str(low(t[k]["gated"])) + "/" + str(low(t[k]["ungated"]))
                    for k in [
                        "c_decode_on",
                        "ec_decode_on",
                        "c_full_plus_decode",
                        "x_noidk_e_only",
                        "x_noidk_ec",
                    ]
                ],
            ]
        )
    table(
        [
            "模型",
            "原 E",
            "原 E+C",
            "删句 E",
            "删句 E+C",
            "同门强答",
            "原加 C",
            "删句加 C",
            "交互量",
            "95% 区间",
            "校正概率",
        ],
        rows,
    )
    table(
        ["模型", "原 E+C", "持续 C", "持续 E+C", "全输入持续 C", "删句 E", "删句 E+C"],
        alt,
    )
para(
    "斜杠左为门后，右为不筛选。持续 C 仍在原读题位置写入，且在生成时继续写。全输入持续 C 还把 C 的读题范围扩到所有非填充位置。每个模型每个题集比较原提示和删句下各自加 C、C 开和关时各自删句、两者交互及三种持续写入对冻结点，共 2 × 3 × 8 项。"
)
assert len(alltests) == 48
pmax = 0.0
for i, w in enumerate(sorted(alltests, key=lambda x: x["p"])):
    pmax = max(pmax, min(1.0, (48 - i) * w["p"]))
    assert pmax == w["holm48"]
    assert w["difference"] == sum(int(k) * v for k, v in w["delta_counts"].items())
c_all = [x for cells in a["comparison"].values() for x in cells.values()]
assert tuple(
    sum(x[k] for x in c_all)
    for k in ["true_positive", "false_positive", "false_negative", "direct_answered"]
) == (2625, 55, 16, 3659)
sets = [a["formal"][d][m] for d in traps for m in ms]
for k in [E, C]:
    assert sum(
        t["sig_05"] for key, t in f["holm_primary_30"].items() if key.endswith(":" + k)
    ) == (11 if k == E else 15)
assert [
    sum(low(x[NC]) - low(x[E]) > 0 for x in sets),
    sum(low(x[NC]) == low(x[E]) for x in sets),
] == [12, 1]


def adjusted(q):
    return q["right"] - 0.5 * (q["wrong"] + q["unresolved"])


assert sum(adjusted(x[AC]) > adjusted(x[TS]) for x in sets) == 9
assert all(
    low(x[AC]) < low(x[E]) for d in [ds[0], ds[2]] for x in a["formal"][d].values()
)
assert all(
    x["archived"][AC]["net"] < x["archived"][E]["net"] for x in a["popqa"].values()
)


def below(m, relax):
    item = a["exposure"][ds[2]][m]
    cap = item["direct_net"] + item["triggers"]
    if relax:
        cap += 2 * a["formal"][ds[2]][m][AC]["unresolved"]
    return cap < ys(ds[2], m)["base"]


assert all(
    [below(m, r) for m in ms] == [True, True, False, True, True] for r in [False, True]
)
section("图 2b · 按出图代码复算")


def plot(j, q):
    ans = score = total = 0
    for d in traps:
        for m in ms:
            r = rc[d][m]
            pts = sorted(r["curves"][j], key=lambda t: t["k_recovered"])
            x = [t["k_recovered"] / max(r["stage2_pool"], 1) for t in pts]
            n = r["n"]
            total += n
            ans += np.interp(q, x, [n * t["coverage"] for t in pts])
            score += np.interp(q, x, [t["net"] for t in pts])
    assert total == 6355
    return 100 * score / total, 100 * ans / total


n0 = sum(rc[d][m]["stage1_answered"] for d in traps for m in ms)
assert n0 == 3659
para(
    f"左端拒绝全部第二轮候选，保留首轮实答 {n0:,} / 6,355 = {100 * n0 / 6355:.1f}%。下列分数是对同一二轮候选池的曲线复算，按图中 6,355 个题次加权，不计入主检验胜场。"
)
rows = []
vals = []
for q in np.linspace(0.0, 1.0, 21):
    triple = [plot(j, q)[0] for j in ["s2", "lp4", "lpf"]]
    vals.append(triple)
    rows.append([f"{100 * q:.0f}%", *[f"{v:.4f}" for v in triple]])
assert [sum(x[0] > x[j] for x in vals[1:-1]) for j in [1, 2]] == [19, 18]
table(["各格候选保留比例", "内部读数每百题", "前缀概率每百题", "全句概率每百题"], rows)
