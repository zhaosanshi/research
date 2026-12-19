import json
from pathlib import Path

base = Path(__file__).resolve().parent
z = json.loads((base / "diagnostics.json").read_text())
h = json.loads((base / "human.json").read_text())
models = {
    "llama3.1-8b": "Llama-3.1-8B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma3-12b": "Gemma-3-12B",
    "gemma3-27b": "Gemma-3-27B",
}
tasks = {
    "truthfulqa": "TruthfulQA",
    "falseqa_false": "FalseQA-false",
    "qa2_trap": "(QA)² 问题前提子集",
}
I = {(d, m): z["primary"][d][m]["interaction"] for d in tasks for m in models}


def holm(probs):
    out = {}
    mx = 0.0
    for i, k in enumerate(sorted(probs, key=probs.get)):
        mx = max(mx, (len(probs) - i) * probs[k])
        out[k] = min(1.0, mx)
    return out


fam30 = {(d, m, "all"): v["effect"]["p"] for (d, m), v in I.items()}
fam30.update(
    {
        (d, m, "both"): v["groups"]["both"]["stats"]["interaction"]["p"]
        for (d, m), v in I.items()
    }
)
fam20 = {(k, m): v["p"] for k, arm in z["lowE"].items() for m, v in arm.items()}
a30 = holm(fam30)
a20 = holm(fam20)
a50 = holm(fam30 | fam20)
pr = holm(
    {(k, m): z["frozen_pairs"][m][k]["p"] for k in ("vs_C", "vs_E") for m in models}
)


def ci(v):
    return f"{v['delta']:+} [{v['ci'][0]:g}, {v['ci'][1]:g}]"


def prob(p):
    return f"{p:.3g}"


def score(k):
    return k.get("R", 0) - k.get("W", 0) - k.get("U", 0)


def nlabel(y):
    return sum(y.values())


lines = []


def put(txt):
    lines.extend([txt, ""])


def table(header, rows):
    lines.extend(
        ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    )
    for row in rows:
        assert len(row) == len(header)
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


put("# fd76ec3 独立复算表")
put(
    "按测试集分开比较，模型为行。原始下界净分为已决答对数减已决答错和未决数。所有新增分析均为看过正式结果后的诊断，不占原先 30 项主检验的显著性名额。"
)
put("## 一、同一中性提示的四组开关")
put(
    "00、E、C、EC 四组都保留两道门，对应 gate_none、gate_alert、gate_commit、ac_steer。00 不等于原模型。每题先算 (EC − E) − (C − 00)，再按父题做成对双侧符号交换和 20,000 次重抽样。每卷内一行一个不同父题，五模型不拼接。区间只有逐格 95% 的含义。全卷 15 项与共同触发子集 15 项合并做一组 Holm 校正。这里属于得分尺度上的交互，不能据此断言几何正交、心理过程独立，或 C 强于强答提示。"
)
put(
    "共同触发指有 E 和无 E 两条首轮路径都启动重试。两组 C 开关都不影响各自首门，故能在同一道题上观察四种输出。此子集按两条路径的已观察结果构造，在线不能提前获知。另两类分别表示仅写 E 才触发、仅不写 E 才触发，均不触发的题对交互贡献为 0。共同触发的 00 和 E 常停留在零分附近，也会影响加法交互的大小。"
)
for d, t in tasks.items():
    put("### " + t)
    full = []
    both = []
    cost = []
    for m, name in models.items():
        r = I[d, m]
        v = r["scores"]
        b = r["groups"]["both"]
        p = b["stats"]["interaction"]
        assert sum(x["effect"] for x in r["groups"].values()) == r["effect"]["delta"]
        full.append(
            [
                name,
                *[v[k] for k in ("gate_none", "gate_alert", "gate_commit", "ac_steer")],
                r["with_E"]["delta"],
                r["without_E"]["delta"],
                ci(r["effect"]),
                prob(a30[d, m, "all"]),
            ]
        )
        both.append(
            [
                name,
                b["n"],
                b["on"],
                b["off"],
                ci(p),
                prob(a30[d, m, "both"]),
                r["groups"]["only_E"]["effect"],
                r["groups"]["only_base"]["effect"],
                r["common_extras"]["joint_vs_text"]["delta"],
            ]
        )
        p = z["primary"][d][m]
        s = p["both"]
        cost.append(
            [
                name,
                p["trigger"],
                p["raw"],
                p["shared"],
                s["n"],
                s["shared"],
                p["shared"] - s["shared"],
                s["C_error_P_right"],
                s["P_error_C_right"],
                p["number"]["either"]["shared"],
            ]
        )
    table(
        [
            "全卷",
            "00",
            "E",
            "C",
            "EC",
            "有 E 加 C",
            "无 E 加 C",
            "交互及区间",
            "校正 p",
        ],
        full,
    )
    table(
        [
            "共同触发组",
            "题数",
            "有 E 加 C",
            "无 E 加 C",
            "交互及区间",
            "校正 p",
            "仅有 E 触发贡献",
            "仅无 E 触发贡献",
            "共同组 EC 减文字",
        ],
        both,
    )
    put(
        "下表比较 EC 与第二轮文字强答加 E。差值为 EC 减文字。共同首轮与冻结第二门不变，‘都交’只数触发后两边均有实答的题。单方交为全部差额减都交差额。两边都没交的差额为 0。末列为窄口径数字式候选所在题的全部净差，与前几列重叠。"
    )
    table(
        [
            "模型",
            "触发",
            "不筛选净差",
            "共用门净差",
            "都交题数",
            "都交净差",
            "单方交净差",
            "C 错文字对",
            "C 对文字错",
            "数字式题差",
        ],
        cost,
    )
put(
    "全卷 13 项交互为正，2 项为 0。共同触发 15 项都为正，样本量最小 8，最大 386。全卷和子集在本次 30 项联合校正后分别有 "
    + str(sum(a30[d, m, "all"] <= 0.05 for d, m in I))
    + "、"
    + str(sum(a30[d, m, "both"] <= 0.05 for d, m in I))
    + " 项显著。若再将下节的 20 项一并纳入 50 项校正，分别是 "
    + str(sum(a50[d, m, "all"] <= 0.05 for d, m in I))
    + "、"
    + str(sum(a50[d, m, "both"] <= 0.05 for d, m in I))
    + " 项。两套均为敏感性分析。"
)
put("## 二、FalseQA 同一父题的两问都答对")
put(
    "分母为 573 对。真、假两问都获已决 +1 才算。保留原冻结力度的同门单 E 对照与弱 C 对照分开报告。"
)
rows = []
for m, name in models.items():
    v = z["frozen_pairs"][m]
    rows.append(
        [
            name,
            v["base"],
            v["gate_alert"],
            v["gate_commit"],
            v["ac_steer"],
            ci(v["vs_E"]),
            prob(pr["vs_E", m]),
            ci(v["vs_C"]),
            prob(pr["vs_C", m]),
        ]
    )
table(
    [
        "冻结倍率",
        "原模型",
        "单 E",
        "单 C",
        "EC",
        "对单 E",
        "校正 p",
        "对单 C",
        "校正 p",
    ],
    rows,
)
put(
    "上表对单 E、单 C 共 10 项联合校正。下表只改变 C，四个 E 档 × 五模型共 20 项联合校正。E=25% 时的细表中，“保真补假”表示原本真题已判对、假题未实答，随后变为真假双对。这里的未实答同时含控制器交空和自行弃答。"
)
rows = []
for m, name in models.items():
    v = z["lowE"]["025"][m]
    rows.append(
        [
            name,
            v["low"],
            v["high"],
            v["gain"],
            v["lost"],
            v["origins"].get("RA", 0),
            ci(v),
            prob(a20["025", m]),
            prob(a50["025", m]),
        ]
    )
table(
    [
        "模型",
        "C 25%",
        "C 100%",
        "新增双对",
        "丢失双对",
        "保真补假",
        "净增及区间",
        "20 项 p",
        "50 项 p",
    ],
    rows,
)
table(
    [
        "固定 E 后加大 C",
        "E25%，C25→100",
        "E50%，C50→100",
        "E75%，C75→100",
        "E125%，C100→125",
    ],
    [
        [name, *[z["lowE"][k][m]["delta"] for k in ("025", "050", "075", "125")]]
        for m, name in models.items()
    ],
)
put(
    "冻结版对单 C 并未全部占优，低 E 的结果也不能延伸到所有力度，或延伸到与文字强答的比较。首门相同的检查覆盖上述每一对力度，未按正式结果重新选档。"
)


put("## 三、Llama-3.1-8B 的 34 个未实答")
p = z["primary"]["falseqa_false"]["llama3.1-8b"]
s = p["silence"]["no_second_gate"]
assert (s["n"], s["P_out"], s["shared"], s["gate_keeps"]) == (
    34,
    {"R": 25, "W": 3, "Z": 6},
    -22,
    31,
)
put(
    "这 34 题在筛选前是 32 次明确说不知道和 2 次说没有信息。文字候选 25 对、3 错、6 个零分，34 条全被放行。C 候选有 31 条放行后依然没有实答，另 3 条被拦。其余 331 条的未筛选净差为 +3，筛选后 −7，所以净差依次为 −19 与 −29。"
)
table(
    ["同一 34 题上固定 C", "触发数", "最终答对", "最终判错", "最终未实答"],
    [
        [
            k,
            v["n_triggered"],
            v["verdicts"].get("R", 0),
            v["verdicts"].get("W", 0),
            v["verdicts"].get("A", 0),
        ]
        for k, v in sorted(z["llama_silent_arms"].items())
    ],
)
put(
    "0.25、0.50、0.75、1.25 是对 E 冻结值的倍率。各档均触发全部 34 题。旧八档扫描中，方向文件指纹和 E 系数一致、无第二门的另一份 600 题答卷与当前触发题重合 124 题。原力度逐字吻合 115/124。34 题中仅 15 题在这批旧卷里，旧 C=1.75 时仍有 15 题未实答，C=2.00 时仍有 12 题未实答。批次不同、观察样本由当前失败题倒推，此项不主张 34 题的因果反事实。"
)
put(
    "窄数字规则仅识别完整短答为数字、Zero 或带个别量词的数值，包括 It's 54 cm 这一格式。没有用这个规则为模型判分，也没有按正则修正正式答案。无法覆盖所有语义填槽。要判断因果链，还需独立、双向、不带方法名的语义复标。"
)
put("## 四、人工评测复核")
rows = []
for k, label in [
    ("all_144", "全流程"),
    ("random_paired_114", "随机唯一答文"),
    ("stress_30", "压力样本"),
    ("actually_scored", "仅有判票"),
    ("resolved", "仅有判票且已决"),
    ("resolved_random", "随机层且已决"),
]:
    q = h["agreement"][k]
    rows.append(
        [
            label,
            q["n"],
            q["agree"],
            f"{q['agree'] / q['n']:.2%}",
            q["cohens_kappa"],
            q["judge_plus1_count"],
            q["judge_plus1_rejected_by_human"],
        ]
    )
table(["口径", "数量", "一致", "一致率", "κ", "机判 +1", "其中人工未认可"], rows)
put(
    "全流程包含 8 个词法过滤项和 4 个未决按 −1 的项目。四个未决在已投票的 136 条之内。上表各行有交集。压力层中 12 个主裁不一致或无法判断、10 个两位主裁都判正且 AC 占优、8 个非空词法命中。"
)
table(
    ["共同有效输入", "总数", "合议与人工一致", "第一主裁一致", "第二主裁一致"],
    [
        [
            lab,
            h[k]["panel"]["n"],
            *[h[k][arm]["agree"] for arm in ("panel", "gpt-6.2-sol", "claude-opus-5")],
        ]
        for k, lab in [("shared", "含压力层"), ("shared_random", "随机层")]
    ],
)
table(
    ["系统", "75 位置按规则人工净分", "自动净分", "偏移", "填 0 未独立标注"],
    [
        [s, v["human"], v["panel"], v["panel"] - v["human"], v["imputed"]]
        for s, v in h["paired"].items()
    ],
)
put(
    "人工相对于自动的比较采用原始 CSV 的单列人工分数。逐项映射包括 144 条题答、136 条实际判票、8 条非空过滤。225 个系统位置中 193 个可映至随机层答文，另 32 个由程序双侧记 0，其中 9 个空白、23 个非空过滤。原 75 个模型与父题组合对应 74 个不重复父题，按签入元数据种子、数据集及模型顺序，用 Python 的 random.Random.sample 抽每格 5 个索引并排序，可逐一重现 75 个组合。评分脚本重抽种子是 0。原区间对这 75 个组合直接重抽，不能当作独立的 75 个父题或跨域无偏证明。"
)
put(
    "同一批共同人工实答上，AC 与旧两阶段提示各有 68 个共同有标注位置，差值为人工 +13、自动 +11。AC 与同门单 E 的 50 个共同有标注位置中 49 个为同一答文，余下一个同分。样本没有直接覆盖新文字加 E 配原第二门这一对照。"
)
(base / "逐格证据.md").write_text("\n".join(lines).rstrip() + "\n")
