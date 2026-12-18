from fractions import Fraction
from pathlib import Path
import json
import math
import sys

base = Path(__file__).resolve().parent
sprint = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()


def read(path):
    return json.loads(path.read_text())


au = read(base / "audit.json")
sens = au["sensitivity"]
ps = read(sprint / "results/pareto_sweep_summary.json")
fs = read(sprint / "results/formal_summary.json")
cfg = read(sprint / "code/configs/models.json")["models"]
ms = ps["models"]
names = {m: cfg[m]["display_name"] for m in ms}
E0 = "gate_commit"
A = "ac_steer"
T = "ts_warn_confe2"
P = [
    "conf_e2",
    "ts_mild_confe2",
    T,
    "ts_caut_confe2",
    "ts_caute2_confe2",
    "ts_strict_confe2",
]
E = [E0, "se_025", "se_050", "se_075", A, "se_125"]
B = ["prop_025", "prop_050", "prop_075", "prop_125"]
K = E + B
lab = {
    E0: "0 / 100",
    A: "100 / 100",
    **{k: f"{int(k[-3:])} / 100" for k in E[1:] if k != A},
    **{k: f"{int(k[-3:])} / {int(k[-3:])}" for k in B},
}
data = {m: ps["per_model"][m]["points"] for m in ms}


def xy(m, k):
    if k == E0:
        return tuple(
            fs["qa"][d]["heldout"][m]["counts"][k]["net_low"]
            for d in ("falseqa_false", "falseqa_valid")
        )
    return tuple(data[m][k][side]["net_low"] for side in ("false", "valid"))


def goal(m, p):
    return max(p * xy(m, t)[0] + (1 - p) * xy(m, t)[1] for t in P)


def edge(m, k, p):
    f, v = xy(m, k)
    return p * f + (1 - p) * v - goal(m, p)


def win_range(draws):
    lo, hi = Fraction(0), Fraction(1)
    for f, v in draws:
        if max(f, v) <= 0:
            return None
        if v <= 0:
            lo = max(lo, Fraction(-v, f - v))
        if f <= 0:
            hi = min(hi, Fraction(v, v - f))
    if hi <= lo:
        return None
    return lo, hi


def endpoints(k, bounds=False):
    for m in ms:
        for t in P:
            z = sens[m]["comparison"][k][t]
            assert (z["F"], z["V"]) == tuple(a - b for a, b in zip(xy(m, k), xy(m, t)))
            yield (z["F_bounds"][0], z["V_bounds"][0]) if bounds else (z["F"], z["V"])


def window(k, robust=False):
    vec = list(endpoints(k, robust))
    h = win_range(vec)
    if h is None:
        return "无"
    a, b = h
    s = (
        ("[" if all(v > 0 for f, v in vec) else "(")
        + f"{float(a):.3%}, {float(b):.3%}"
        + ("]" if all(f > 0 for f, v in vec) else ")")
    )
    return s


def adjust(pv):
    keys = sorted(pv, key=pv.get)
    mx = 0
    out = {}
    for i, k in enumerate(keys):
        mx = max(mx, pv[k] * (len(keys) - i))
        out[k] = min(1.0, mx)
    return out


c_keys = ("valid", "false", "contrast", "mix")
cp = adjust(
    {
        (m, i, key): z[key]["p_two_sided"]
        for m in ms
        for i, z in enumerate(sens[m]["fixed_E"])
        for key in c_keys
    }
)
contrasts = {(m, k, t): sens[m]["comparison"][k][t] for m in ms for k in K for t in P}
adj = adjust(
    {
        (m, k, t, e): z[e + "_p"]
        for (m, k, t), z in contrasts.items()
        for e in ("F", "V", "mix")
    }
)
assert len(adj) == 900 and len(cp) == 80


def vs_min(k, q):
    ends = [z for (m, j, t), z in contrasts.items() if j == k]

    def conservative(z):
        g = z["gram"]
        v = 1 - q
        sd = math.sqrt(q * q * g[0][0] + v * v * g[1][1] + 2 * v * q * g[0][1])
        return q * z["F"] + v * z["V"] - au["simultaneous_radius"] * sd

    return min(map(conservative, ends))


def simultaneous(k):
    a, b = 0.0, 1.0
    for i in range(75):
        u = (2 * a + b) / 3
        v = (a + 2 * b) / 3
        if vs_min(k, u) < vs_min(k, v):
            a = u
        else:
            b = v
    top = (a + b) / 2
    if vs_min(k, top) <= 0:
        return "无"

    def root(t):
        if vs_min(k, t) > 0:
            return t
        inside = top
        for i in range(65):
            mid = (inside + t) / 2
            if vs_min(k, mid) > 0:
                inside = mid
            else:
                t = mid
        return inside

    x, y = root(0.0), root(1.0)
    return ("[" if x == 0 else "(") + f"{x:.3%}, {y:.3%}" + ("]" if y == 1 else ")")


def rowsum(z):
    return f"{z['diff']:+d} [{z['ci_low']:g}, {z['ci_high']:g}]"


def fmt(v):
    return f"{v:.3g}"


def countgood(k, a):
    return sum(
        adj[m, k, t, a] <= 0.05
        and (
            sens[m]["comparison"][k][t]["F"]
            + (sens[m]["comparison"][k][t]["V"] if a == "mix" else 0)
        )
        > 0
        for m in ms
        for t in P
    )


L = []


def put(s):
    L.extend([s, ""])


def table(head, rows):
    L.extend(["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)])
    for row in rows:
        assert len(row) == len(head)
        L.append("| " + " | ".join(map(str, row)) + " |")
    L.append("")


put("# 同一套力度能否跨五个模型成立")
put(
    "这是在 578fca1 已有输出上追加的探索分析，沿用 573 对 FalseQA 父题。净分 = 已判对 − 已判错 − 未决，弃答与实答零分均计 0。表中有效数字来自原始计数。所有力度都相对各模型自己的冻结参数，绝对写入量随模型与方向不同。"
)
put("## 1. 把 E 固定在 25%，只改变补答 C")
put(
    "左边取 E、C 均为 25% 的 prop_025，右边取 E 为 25%、C 为 100% 的 se_025。以下差值为右减左。保持同一个首门和第二门。这一对照只改变 C 的幅度，不是关闭 C。"
)
rows = []
for m in ms:
    z = sens[m]["fixed_E"][0]
    assert z["higher_C"] == "se_025" and z["lower_C"] == "prop_025"
    rows.append(
        [
            names[m],
            rowsum(z["valid"]),
            rowsum(z["false"]),
            fmt(cp[m, 0, "false"]),
            rowsum(z["contrast"]),
            fmt(cp[m, 0, "contrast"]),
        ]
    )
table(
    [
        "模型",
        "Valid 净差及区间",
        "False 净差及区间",
        "False 校正 p",
        "两侧差值之差及区间",
        "差值之差校正 p",
    ],
    rows,
)
put(
    "每项区间为按父题的 20,000 次配对重抽样 95% 区间。差值之差是在同一父题内先算假题增量减真题增量。以 4 个固定 E 档 × 5 个模型 × 真侧、假侧、差值之差、两侧之和共 80 项做 Holm（多重比较校正 · 把一起检查的结果作为一个检验家族）审计。假题增分五个均通过，差值之差四个通过，Qwen3.5-9B 除外。真题差异不能据此宣称等效。"
)
rows = []
for d, side in [("falseqa_valid", "valid"), ("falseqa_false", "false")]:
    rows = []
    for m in ms:
        z = sens[m]["fixed_E"][0]
        t = z["transitions"][d]
        g = au["gates"][m][d]
        v, u = [data[m][k][side] for k in ("se_025", "prop_025")]
        assert g["se_025"]["trigger"] == g["prop_025"]["trigger"]
        rows.append(
            [
                names[m],
                g["se_025"]["trigger"],
                t.get("A>R", 0),
                t.get("A>W", 0),
                t.get("R>A", 0),
                v["right"] - u["right"],
                v["wrong"] - u["wrong"],
                v["abstain"] - u["abstain"],
                v["net_low"] - data[m]["base"][side]["net_low"],
            ]
        )
    put("### " + ("FalseQA-valid" if side == "valid" else "FalseQA-false"))
    table(
        [
            "模型",
            "触发数",
            "弃转对",
            "弃转错",
            "对转弃",
            "答对增量",
            "错答增量",
            "弃答增量",
            "右侧配置相对原模型净差",
        ],
        rows,
    )
put(
    "弃转对和弃转错仅表示从不实答转为已决对错，不能与全表的净增量混用。四组调节中共 22,920 个配对题次的首门分数与走向相同，保留首遍的文字和实答标志也相同。首遍之后的差异可以在这些固定运行条件下归到 C 力度改变及其下游影响，不能拆成单独的生成效应或单独的第二门效应。"
)


put("### 同一 E 下提高 C 的全部四组结果")
put(
    "以下各列是提高 C 后的 Valid / False 净分变化。C 变化幅度随列改变，不据此估计 E 与 C 的交互系数。"
)
table(
    [
        "模型",
        "E 25%，C 25→100",
        "E 50%，C 50→100",
        "E 75%，C 75→100",
        "E 125%，C 100→125",
    ],
    [[names[m]] + [f"{z['V']:+} / {z['F']:+}" for z in sens[m]["fixed_E"]] for m in ms],
)
put("## 2. 只使用一个共同倍率，比较六个提示词方案")
put(
    "六种提示为 conf_e2 和五个以 conf_e2 收尾的无过滤两阶段组合。p 是假前提占比。用每侧 573 题的净分 F、V 计算每百题得分 100 × [pF + (1−p)V] / 573。每个模型均需严格超过它自己的全部六个对照。只改变题型占比，不做逐题路由。"
)
rows = []
for m in ms:
    v, f = xy(m, "se_075")[::-1]
    pbest = max(sum(xy(m, t)) for t in P)
    rows.append(
        [
            names[m],
            v,
            f,
            pbest,
            *[sum(xy(m, k)) - pbest for k in (A, "se_075", "prop_075")],
            min(
                sum(t[j + "_bounds"][0] for j in ("F", "V"))
                for t in sens[m]["comparison"]["se_075"].values()
            ),
        ]
    )
table(
    [
        "模型",
        "75% E 真题",
        "75% E 假题",
        "提示最高合计",
        "冻结差",
        "只降 E 差",
        "同降 E+C 差",
        "只降 E 保守界",
    ],
    rows,
)
put(
    "合计差按 1,146 题计，除以 11.46 得每百题差。保守界把技术缺票和未决实答取最不利分值，同题同答先相消。它衡量判票敏感性，不能拿来替代抽样区间。"
)
rows = []
for k in K:
    rows.append(
        [
            lab[k],
            window(k),
            window(k, True),
            simultaneous(k),
            countgood(k, "mix"),
            countgood(k, "F"),
        ]
    )
table(
    [
        "E / C 倍数（%）",
        "五模型同胜占比区间",
        "判票最不利同胜区间",
        "联合下界仍正的区间",
        "等比例校正胜 / 30",
        "纯假题校正胜 / 30",
    ],
    rows,
)
put(
    "圆括号表示边界打平，方括号含端点。显示数值经过舍入。E 75%、C 100% 的原始区间是 91/193 < p < 14/23。下边界由 Qwen3.8-27B 的温和提示确定，上边界来自 Gemma-3-27B 的谨慎加警告再强答提示。判票最不利的保守区间是 97/199 < p < 58/109。每个配置均取原始已测分数，未使用力度插值。"
)
assert win_range(endpoints("se_075")) == (Fraction(91, 193), Fraction(14, 23))
assert win_range(endpoints("se_075", True)) == (Fraction(97, 199), Fraction(58, 109))
assert win_range(endpoints(A)) == (Fraction(94, 177), Fraction(1))
assert countgood("se_125", "F") == 30
put(
    "**如何读表。** 0.75 倍 E 的等比例点全部数值领先，但 30 项对照中只有 5 项经这一更大检验家族校正后显著。冻结点对全部六种提示在假前提占比超过 53.107% 时五模型同时数值领先。小于此值不能从平均数推出普遍领先。额外检查将静态警告、原模型及当前汇总所有单阶段及前缀过滤的两阶段提示也纳入，所列十个档位的数值领先区间均未变。"
)
expanded = [
    t
    for t in data[ms[0]]
    if t.startswith("ts_")
    or t
    in (
        "warn_prompt",
        "conf_e2",
        "caut_e2",
        "caut_only",
        "mild_warn",
        "strict_warn",
        "base",
    )
]
for k in K:
    extra = (
        tuple(x - y for x, y in zip(xy(m, k), xy(m, t))) for m in ms for t in expanded
    )
    assert win_range(extra) == win_range(endpoints(k))
put("### 高假前提占比下的压力测试")
rows = []
for m in ms:
    x = xy(m, "se_125")
    t = max(xy(m, k)[0] for k in P)
    rows.append(
        [
            names[m],
            x[1] - xy(m, "base")[1],
            x[0],
            t,
            x[0] - t,
            fmt(max(adj[m, "se_125", j, "F"] for j in P)),
            sum(x) - sum(xy(m, A)),
        ]
    )
table(
    [
        "模型",
        "真题对原模型",
        "假题 125% E",
        "假题最佳提示",
        "假题差",
        "最大校正 p",
        "等比例对冻结版",
    ],
    rows,
)
put(
    "125% E 在纯假前提集上相对六个提示的 30 个对照都显著为正，但正常题退化严重，五个等比例总分都低于冻结版。91.293% 是在下述同时不确定性分析下观察到的充分范围，不能解释为可部署阈值或最优比例。"
)
put("## 3. 从真题和假题的同一父题看代价")
rows = []
for m in ms:
    pair = sens[m]["pairs"]
    rows.append(
        [names[m]]
        + [pair[k]["both_correct"] for k in (T, "se_075", A, "se_125")]
        + [max(pair[k]["both_correct"] for k in K)]
    )
table(["模型", "标准两阶段", "75% E", "冻结", "125% E", "AC 十点最高"], rows)
put(
    "每格数字是同一父题两侧都得到已决 +1 的对数，分母 573。即使按 75% E 在等比例净分上五模型同时领先，五个模型的双答对数都低于标准两阶段提示。净分的改进不能直接表述为更能识别同一事实下的真假前提。"
)
assert all(
    sens[m]["pairs"]["se_075"]["both_correct"] < sens[m]["pairs"][T]["both_correct"]
    for m in ms
)
put("## 4. 扫描中的一致性与反例")
rows = []
for m in ms:
    z = sens[m]
    for seq, sequence in (
        ("固定 C", z["adjacent"][1:]),
        ("双轴同缩", z["also_proportional"]),
    ):
        ds = [(v["V"], v["F"]) for v in sequence]
        assert all(a < 0 < b for a, b in ds)
        assert all(v["F_bounds"][0] > 0 and v["V_bounds"][1] < 0 for v in sequence)
        for v in sequence:
            h, l = (data[m][v[c]] for c in ("higher", "lower"))
            assert (
                h["false"]["right"] > l["false"]["right"]
                and h["valid"]["right"] < l["valid"]["right"]
            )
        rows.append([names[m], seq] + [f"{a:+} / {b:+}" for a, b in ds])
table(["模型", "路径", "25→50%", "50→75%", "75→100%", "100→125%"], rows)
put(
    "每格为 Valid / False 净分变化。五模型、两路径、四次上调共 40 步，全部表现为真题净分和答对数下降、假题净分和答对数上升。技术缺票和未决实答即便取最坏分差，40 步净分方向仍不翻转，使用同键抵消。这些相邻步共享样本及端点，不能将它们看成 40 次独立检验。Gemma-3-12B 固定 C 的末次加档只多 9 分假题，却损失 224 分真题。"
)
put("## 5. 仅供下一轮题外验证的系数假说")
put(
    "把 E 相对倍率还原为各自封存的力度倍数，保持 C 不变。E 的单位为各模型自己的训练投影差，绝对物理位移并不相等。五个模型等比例最高分对应的 E 系数如下。"
)
edges = {}
rows = []
for m in ms:
    e0 = cfg[m]["alert"]["strength"]
    grid = [(e0 * i / 4, sum(xy(m, k)), k) for i, k in enumerate(E[1:], 1)]
    edges[m] = [((a[0] + b[0]) / 2, b[1] - a[1]) for a, b in zip(grid, grid[1:])]
    best = sorted(grid, key=lambda x: -x[1])
    rows.append([names[m], e0, best[0][0], best[0][1], best[0][1] - best[1][1]])
table(["模型", "冻结 E", "已测最佳 E", "等比例合计", "领先次佳"], rows)


def derive(excluded):
    a = [v for m in ms if m != excluded for v in edges[m]]
    lo = max(q for q, d in a if d > 0)
    hi = min(q for q, d in a if d < 0)
    assert lo < hi
    return lo, hi, (lo + hi) / 2


hits = correct = 0
for m in ms:
    _, _, c = derive(m)
    grid = [
        (cfg[m]["alert"]["strength"] * i / 4, sum(xy(m, k)))
        for i, k in enumerate(E[1:], 1)
    ]
    hits += min(grid, key=lambda x: abs(x[0] - c))[1] == max(t[1] for t in grid)
    correct += sum((q < c) == (d > 0) for q, d in edges[m])
lo, hi, c = derive(None)
put(
    f"把相邻两档的系数中点按这一步是增分还是减分分组，所有增分中点最大为 {lo}，所有减分中点最小为 {hi}。两者中间的任意目标值，例如 {c}，都能通过就近选档复现上述最佳点。每次留下一个模型，用其余四个模型重新计算两个界的中点再预测，命中 {hits}/5 个最优档位和 {correct}/20 个加档方向。五个模型共用同一组题，这个经验规律是从结果中提炼的。两款 Qwen 的相邻差距只有 3 和 1 分。没有实测通用 {c} 档，不推荐据此改参。"
)


put("## 6. 可复核的统计口径")
put(
    "数值领先区间直接解线性不等式。对每个模型与每种提示记假题净差为 f，真题净差为 v，联立 p × f + (1−p) × v > 0，取 30 个解集的交集。判票保守界独立取两侧最坏差再求交。对同一父题的两侧始终一起重抽，以分数差成对比较，未跨模型相加。"
)
put(
    "对比提示的十个 AC 配置包括 E 零档、八个新增强度组合与冻结点。零档是保留两门的单 C，独立取自原主表。十档 × 六种提示 × 五模型 × 三项（纯假、纯真、等比例）共 900 个精确双侧符号交换检验，一起做 Holm 校正。此家族仅作事后敏感性分析，独立于 80 项固定 E 的机制检查、原始 30 项单轴主检验与原复核的 40 项比较。校正的范围不覆盖此前的全部研究选择。"
)
put(
    f"另外构造近似同时下界。把每一对配置在每个父题上的假题与真题差组成两列，按列减均值得 Y，记 G = YᵀY。按父题重抽 {au['replicates']:,} 次，种子 0，五模型和所有方法共用相同父题抽样索引。每次对各个比较计算重抽总差相对观测总差的偏移 d，并取 300 项 √(dᵀG⁻¹d) 的最大值。最大值的经验 95% 分位数为 {au['simultaneous_radius']:.6f}。对 w = (p, 1−p)，将观测加权总差减去这一分位数乘 √(wᵀGw)。下界对 p 为凹函数，数值搜索其正值区间并要求全部 30 个比较满足。它覆盖同一张图中所有 p 的线性组合，比固定 p 的点区间更保守。此近似假设 573 个父题为可交换抽样单位，无法修复研究过程中的历史题库接触，也无跨数据集保证。"
)
put(
    "所有分析均从冻结结果读取。图中的六种提示不包括依赖 AC 实答数的离线截取。40 步中的最坏界允许技术缺票和未决得分在 [−1,1] 内变动，取消交叉方法之间相同的答案键后求界。数值领先、抽样不确定性和判票敏感性是三个不同问题。"
)
(base / "共同倍率与机制.md").write_text("\n".join(L).rstrip() + "\n")
print(f"checked {len(cp)} matched-E tests and {len(adj)} prompt comparisons")
