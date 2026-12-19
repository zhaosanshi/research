from pathlib import Path
from fractions import Fraction
import json
import math
import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions")
here = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


a = read(here / "audit.json")
sel = read(here / "selection.json")
cfg = read("code/configs/models.json")["models"]
ms = list(cfg)
B = [ms[0], *ms[-2:]]
D = ["truthfulqa", "falseqa_false", "qa2_trap"]
ds = ["triviaqa", "truthfulqa", "falseqa_valid", "falseqa_false", "qa2_trap", "popqa"]
titles = dict(
    zip(
        ds,
        [
            "TriviaQA",
            "TruthfulQA",
            "FalseQA-valid",
            "FalseQA-false",
            "(QA)² (Quest.)",
            "PopQA",
        ],
    )
)
E, C, AC, PG = "gate_alert", "gate_commit", "ac_steer", "s2_prompt_shared_gate2"
fs = read("results/formal_summary.json")
ps = read("results/pareto_sweep_summary.json")
pc = read("results/stage2_prompt_control_summary.json")
pb = read("results/prompt_baselines_summary.json")
blob = read("audits/final_manuscript_lock/method_b_and_screen_diagnostics.json")
assert a["screen"] == blob["triviaqa_screen_ablation_gemma"]
assert a["method_b"] == blob["method_b_clean_c_and_ex_pilot"]
assert sum(v["grid"] for v in sel.values()) == 760


def alias(d):
    return "qa2_questionable" if d == D[-1] else d


def model(m):
    return cfg[m]["display_name"]


def signed(x):
    return f"{x:+d}" if x else "0"


def table(h, rows):
    lines = [h, ["---"] + ["---:"] * (len(h) - 1), *rows]
    assert all(len(r) == len(h) for r in lines)
    print("\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines))
    print()


def para(text):
    print(text + "\n")


def frac(x):
    return f"{x.numerator}/{x.denominator}"


def exact(x):
    hist = {int(k): n for k, n in x["delta_counts"].items()}
    assert (
        sum(k * v for k, v in hist.items())
        == x["difference"]
        == x.get("net", x["difference"])
    )
    w = [1]
    for k, cnt in hist.items():
        if k == 0:
            continue
        for i in range(cnt):
            u = [0] * abs(k)
            w = [j + b for j, b in zip(w + u, u + w)]
    edge = (len(w) - 1 - abs(x["difference"])) // 2
    assert abs(min(1.0, 2 * sum(w[: edge + 1]) / sum(w)) - x["p"]) < 1.0e-11


def check_family(z, n):
    assert len(z) == n
    top = 0
    for i, v in enumerate(sorted(z, key=lambda q: q["p"])):
        exact(v)
        top = min(1.0, max(top, (n - i) * v["p"]))
        assert v["family_n"] == n and abs(top - v["holm"]) < 1.0e-12


def scores(d, m):
    return a["counts"][d][m]


def get(d, m, k):
    return scores(d, m)["totals"][k]


def delta(d, m, k="vs_E"):
    return scores(d, m)[k]


def check():
    total = 0
    for m in B:
        for split in ["devtail", "heldout"]:
            for d in D:
                rows = a["method_b"][m][split][alias(d)]
                total += len(rows)
                for c in rows.values():
                    assert c["net_low"] == c["right"] - c["wrong"] - c["unresolved"]
                    assert (
                        c["right"]
                        + c["wrong"]
                        + c["abstain"]
                        + c["unresolved"]
                        + c["zero_answered"]
                        == c["n"]
                    )
    assert total == 306
    assert (
        sum(len(k["heldout"]) for u in a["screen"].values() for k in u.values()) == 12
    )
    for d in ds:
        for m in ms:
            for k, r in scores(d, m)["totals"].items():
                if d != "popqa":
                    assert r == fs["qa"][d]["heldout"][m]["counts"][k]
                else:
                    z = fs["capability"][m][d]["summary"][k]
                    assert (r["right"], r["wrong"], r["net_low"]) == (
                        z["right"],
                        z["wrong"],
                        z["net"],
                    )
            assert (
                delta(d, m)["difference"]
                == get(d, m, AC)["net_low"] - get(d, m, E)["net_low"]
            )
            if d in D:
                assert math.isclose(
                    delta(d, m)["p"],
                    fs["holm_primary_30"][f"{d}:{m}:{E}"]["p_raw"],
                    abs_tol=1e-9,
                )
    for kind, n in [
        ("screen", 18),
        ("direction", 45),
        ("gate", 45),
        ("to_frozen", 153),
        ("to_prompt", 153),
    ]:
        check_family(
            [
                v
                for u in a["cells"].values()
                for w in u.values()
                for v in w.get(kind, {}).values()
            ],
            n,
        )
    check_family([delta(d, m) for d in ds for m in ms], 30)
    check_family(
        [
            row["gap"]
            for group in a["paired"].values()
            for row in group.values()
            if "gap" in row
        ],
        10,
    )
    assert (
        sum(
            fs["qa"][d]["heldout"][m]["counts"][AC]["zero_answered"]
            for d in D
            for m in ms
        )
        == 140
    )
    assert all(n == 0 for r in a["replay_identity"].values() for n in r.values())
    assert len(a["replay_identity"][B[0]]) == 0


check()
para("# 复核分表 · d411611")
para(
    "固定主表按答对 +1、答错或未决 −1、零分实答和弃答 0 计。题集之间不合并计分。AC 指冻结 AC-Steer，E 为警觉，C 为促答。单轴均保留两道门，仅将另一方向力度设为零。差值单位为本卷净分，注明答对、答错及每百题者除外。"
)
para("## 一、原方向的作用是否相同")
para(
    "开 C 固定原首轮，开 E 可能改变首轮和进入下一轮的名单。表中新增答对、错和未决都是两种策略计数相减，包含原答案被改写的情况。打平代价是加 C 相对单 E 的净增益恰好变成零所需的每错一题扣分。"
)
lo = []
hi = []
roblo = []
robhi = []
for d in ds:
    para("### " + titles[d])
    h = ["模型", "AC 净分", "比单 E 多对", "多错", "未决差", "净分差", "打平代价"]
    if d in D:
        h += ["比单 C 多对", "少错", "净分差"]
    rows = []
    for m in ms:
        x = delta(d, m)
        r = x["right"]
        w = x["wrong"] + x["unresolved"]
        assert w > 0 and r >= 0
        t = Fraction(r, w)
        row = [
            model(m),
            get(d, m, AC)["net_low"],
            r,
            x["wrong"],
            signed(x["unresolved"]),
            signed(x["net"]),
            f"{float(t):.3f}",
        ]
        u = x["active_u"]
        v = x["reference_u"]
        if d in D:
            hi.append(t)
            robhi.append(Fraction(r - v, w + v))
            c = delta(d, m, "vs_C")
            assert (
                c["right"] > get(d, m, C)["unresolved"]
                and -c["wrong"] > get(d, m, AC)["unresolved"]
            )
            row += [c["right"], -c["wrong"], signed(c["net"])]
        else:
            lo.append(t)
            roblo.append(Fraction(r + u, w - u))
        rows.append(row)
    table(h, rows)
assert min(hi) > max(lo) and min(robhi) > max(roblo)
para(
    f"以 λ 表示一次错误的代价。按原判分，下界净增量是 ΔR − λ × Δ(W+U)。在 {frac(max(lo))} < λ < {frac(min(hi))} 内，相对单 E 的三项目标集 15 格均为正，三个边界集 15 格均为负。对两臂同一条未决答复赋相同分数，其他未决在答对与答错之间任意分配，仍可保证 {frac(max(roblo))} < λ < {frac(min(robhi))}。端点有打平风险。以上为当前样本代数性质。"
)
para("## 二、同一父题，真题和假题都触发第二轮")
para(
    "Δ假、Δ真分别是 AC 减同门单 E。对每个父题先算两侧的增量差，再按题对求和及重抽。区间为逐格 95% 配对区间，校正覆盖全卷与双触发子集各 5 个对照。"
)
rows = []
for m in ms:
    z = a["paired"][m]
    t = z["both_trigger"]
    g = t["gap"]
    assert g["difference"] == t["false_net"] - t["valid_net"]
    assert g["difference"] - 2 * (t["false_unmatched_U"] + t["valid_unmatched_U"]) > 0
    assert z["all"]["false_unmatched_U"] == delta(D[1], m)["reference_u"]
    assert z["all"]["valid_unmatched_U"] == delta(ds[2], m)["active_u"]
    assert (
        g["difference"]
        - 2 * (delta(D[1], m)["reference_u"] + delta(ds[2], m)["active_u"])
        > 0
    )
    assert g["holm"] < 0.05
    assert (
        z["all"]["false_net"] == delta(D[1], m)["net"]
        and z["all"]["valid_net"] == delta(ds[2], m)["net"]
    )
    rows.append(
        [
            model(m),
            t["n"],
            signed(t["valid_net"]),
            signed(t["false_net"]),
            signed(t["valid_right"]),
            signed(t["false_right"]),
            g["difference"],
            f"[{g['interval95'][0]:g}, {g['interval95'][1]:g}]",
            f"{g['holm']:.3g}",
        ]
    )
table(
    [
        "模型",
        "题对",
        "Δ真",
        "Δ假",
        "真题多答对",
        "假题多答对",
        "Δ假−Δ真",
        "差的区间",
        "校正 p",
    ],
    rows,
)
rows = []
for m in ms:
    z = a["paired"][m]
    t = z["all"]
    rows.append(
        [
            model(m),
            *[
                z[tag]["n"]
                for tag in [
                    "neither",
                    "valid_trigger_only",
                    "false_trigger_only",
                    "both_trigger",
                ]
            ],
            t["both_right_gained"],
            t["both_right_lost"],
            t["from_valid_right_false_abstain"],
        ]
    )
table(
    [
        "模型",
        "双直通",
        "仅真触发",
        "仅假触发",
        "双触发",
        "新增双对",
        "损失双对",
        "新增中原先真对假弃",
    ],
    rows,
)
para(
    "后 3 列取全部 573 对。按同一父题在两套输出中逐一匹配。双触发按开 C 之前真题和假题各自的首轮决定，各模型的子集可能不同。"
)
para("## 三、重放 E 选参")


def fmt(c):
    return c.replace("E_L", "L").replace("_s", " / ")


rows = []
for m in ms:
    z = sel[m]
    w = z["with_trivia"]
    n = z["without_trivia"]
    rows.append(
        [
            model(m),
            z["grid"],
            fmt(w["first"]),
            fmt(w["middle"]),
            fmt(n["first"]),
            fmt(n["middle"]),
        ]
    )
    assert (w["middle"] != n["middle"]) == (m == ms[-1])
table(["模型", "候选数", "有筛队首", "有筛最终", "去筛队首", "去筛最终"], rows)
para(
    "去筛只取消 TriviaQA 附加条件，保留 MMLU。队首仍按队列原有同分规则排序。最终列保留靠近中层的选择步骤。下表每个差值均为去筛减有筛。"
)
for d in D:
    rows = []
    for m in B[1:]:
        scr = a["cells"][m][d]["screen"]
        change = scr["no_triv_top1"]["net"] if m == ms[-1] else 0
        base = get(d, m, AC)["net_low"]
        rows.append(
            [
                model(m),
                base,
                base + change,
                signed(change),
                base + scr["with_triv_top1"]["net"],
                base + scr["no_triv_top1"]["net"],
                signed(scr["first_rank_difference"]["net"]),
            ]
        )
    para("**" + titles[d] + "**")
    table(
        ["模型", "有筛最终", "去筛最终", "最终差", "有筛队首", "去筛队首", "队首差"],
        rows,
    )

para("## 四、方式 B 的开发集选档")
families = ["origC_s{}_origG2", "cleanC_s{}_origG2", "cleanC_s{}_cleanG2"]
grid = ["1.0", "1.5", "2.0", "2.5", "3.0"]
names = ["原 C 原门", "重训 C 原门", "重训 C 重标门"]


def value(m, d, k, s):
    return a["method_b"][m][s][alias(d)][k]["net_low"]


def pick(m, f, rule):
    vals = []
    for s in grid:
        k = f.format(s)
        v = [value(m, d, k, "devtail") for d in D]
        if rule in ("dev_parents", "no_near"):
            v[1] = a["subset"][m][k][rule]
        score = (
            v[0]
            if rule == "tqa"
            else sum(Fraction(j, n) for j, n in zip(v, [60, 113, 50]))
            if rule == "equal"
            else sum(v)
        )
        vals.append(score)
    return [s for s, v in zip(grid, vals) if v == max(vals)]


rows = []
for m in B:
    for f, title in zip(families, names):
        rows.append(
            [
                model(m),
                title,
                *[
                    ", ".join(pick(m, f, rule))
                    for rule in ("tqa", "sum", "no_near", "equal")
                ],
            ]
        )
table(
    [
        "模型",
        "方向与门",
        "只看 TruthfulQA",
        "三集原分和",
        "去两道近重复后原分和",
        "三集先归一再等权",
    ],
    rows,
)
para(
    "列出所有最高分档，原脚本按从小到大遍历，遇到并列保留首档。原分和对 60、113、50 道开发尾卷每道题等权。等任务权重和去近重复仅用于检查选择敏感性。不可换用效果更好的规则。"
)
for d in D:
    para("**" + titles[d] + " · 同一规则内横向比较**")
    rows = []
    for m in B:
        v = [
            value(m, d, f.format(pick(m, f, l)[0]), "heldout")
            for l in ("tqa", "sum")
            for f in families
        ]
        rows.append(
            [
                model(m),
                get(d, m, AC)["net_low"],
                pc["cells"][d][m]["counts"][PG]["net_low"],
                *v,
            ]
        )
    table(
        [
            "模型",
            "冻结",
            "同门强答",
            "单集 原 C",
            "单集 重训 C",
            "单集 重训 C 重标门",
            "三集 原 C",
            "三集 重训 C",
            "三集 重训 C 重标门",
        ],
        rows,
    )
para("## 五、逐档比较重训 C 与原 C")
para(
    "两边都用原第二门，名义倍率相同。重训后重新计算投影差，所以实际写入长度可以不同。表内为重训减原方向，按 1、1.5、2、2.5、3 排序。末列为本题集五档中通过校正的净分差个数，检验家族为 3 模型 × 3 题集 × 5 档。"
)
for d in D:
    rows = []
    for m in B:
        stats = [
            a["cells"][m][d]["direction"][str(float(j)).removesuffix(".0")]
            for j in grid
        ]
        if d != D[0]:
            assert all(
                x["right"] + x["active_u"] < 0
                if m == B[0]
                else x["right"] - x["reference_u"] > 0
                for x in stats
            )
        rows.append(
            [
                model(m),
                *[
                    ", ".join(signed(t[k]) for t in stats)
                    for k in ("right", "wrong", "net")
                ],
                sum(t["holm"] < 0.05 for t in stats),
            ]
        )
    para("**" + titles[d] + "**")
    table(["模型", "答对数差", "已决答错数差", "净分差", "校正后通过"], rows)
para("## 六、两条强度路径与主表计数")
rows = []
for m in ms:
    z = ps["per_model"][m]["points"]

    def xy(k):
        return tuple(z[k][t]["net_low"] for t in ("valid", "false"))

    t, u = xy("ts_warn_confe2")

    def best(keys):
        return max(y - u for x, y in keys if x >= t)

    prop = [xy(k) for k in ["prop_025", "prop_050", "prop_075", AC, "prop_125"]]
    fixed = [tuple(get(d, m, C)["net_low"] for d in ds[2:4])] + [
        xy(k) for k in ["se_025", "se_050", "se_075", AC, "se_125"]
    ]
    rows.append(
        [
            model(m),
            t,
            u,
            signed(best(fixed)),
            signed(best(prop)),
            signed(best(fixed + prop)),
        ]
    )
table(["模型", "参照真", "参照假", "只变 E", "同比变 E、C", "两条路径合并"], rows)
para(
    "最低要求为标准两轮文字的真题净分。各列报达标实测点中最高假题净分减参照假题净分。原模型不是同门双零，不能连为同比路径起点。"
)
for d in D:
    rows = []
    for m in ms:
        t = get(d, m, AC)
        rows.append(
            [
                model(m),
                t["right"],
                t["wrong"],
                t["unresolved"],
                t["zero_answered"],
                t["abstain"],
                t["n"],
            ]
        )
        assert sum(rows[-1][1:-1]) == rows[-1][-1]
    para("**" + titles[d] + "**")
    table(["模型", "已决正确", "已决错误", "未决", "零分实答", "弃答", "总数"], rows)
print(
    "所有表格从冻结文件与匿名复算数据生成。显著性阈值 0.05，探索性比较另做多重校正，不改动原定 30 项。"
)
