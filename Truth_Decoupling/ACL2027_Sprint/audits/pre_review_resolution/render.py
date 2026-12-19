import json
import sys
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parent
sprint = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


a = read(base / "audit.json")
source = sprint / "results"
s = read(source / "formal_summary.json")
g = read(source / "prompt_baselines_summary.json")
p = read(source / "pareto_sweep_summary.json")
rc = read(source / "risk_coverage_curves.json")["datasets"]
models = read(sprint / "code/configs/models.json")["models"]
ms = list(models)
names = {k: z["display_name"] for k, z in models.items()}
groups = a["cells"]
datasets = {
    "triviaqa": "TriviaQA",
    "truthfulqa": "TruthfulQA",
    "falseqa_valid": "FalseQA-valid",
    "falseqa_false": "FalseQA-false",
    "qa2_trap": "(QA)² 问题前提子集",
}
traps = ["truthfulqa", "falseqa_false", "qa2_trap"]
allcells = [(d, m, groups[d][m]) for d in traps for m in ms]
ts = "two_stage_warn_confe2"
ac = "ac_steer"
doc = []


def put(t):
    doc.extend([t, ""])


def table(header, vals):
    doc.extend(
        ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    )
    for row in vals:
        assert len(row) == len(header)
        doc.append("| " + " | ".join(str(t) for t in row) + " |")
    doc.append("")


def ci(v):
    return f"{v['diff']:+d} [{v['ci_low']:g}, {v['ci_high']:g}]"


def holm(probs):
    so = sorted(probs, key=probs.get)
    ans = {}
    q = 0.0
    for i, k in enumerate(so):
        q = max(q, probs[k] * (len(so) - i))
        ans[k] = min(q, 1.0)
    return ans


def describe(c):
    return (
        "/".join(str(c[k]) for k in ["right", "penalty", "abstain"])
        if "penalty" in c
        else f"{c['right']}/{c['wrong'] + c['unresolved']}/{c['abstain']}"
    )


def agg(seq):
    return sum((np.array(z) for z in seq))


def tallies(v):
    ok = v["agree"] + v["disagree"]
    assert v["n"] == ok + v["invalid"] + v["missing"]
    assert v["third"] == v["n"] - v["agree"]
    assert v["with_D"] == v["invalid"]
    return [
        v["n"],
        ok,
        v["agree"],
        v["disagree"],
        v["invalid"],
        v["missing"],
        v["third"],
        v["unresolved"],
        f"{v['agree'] / ok:.2%}",
    ]


def sum_votes(vs):
    return {k: sum(z[k] for z in vs) for k in vs[0]}


def tallygate(y):
    return [
        y["tp"] + y["fp"],
        y["tp"],
        y["fp"],
        y["fn"],
        f"{y['precision']:.2%}",
        f"{y['recall']:.2%}",
        y["mistakes"].get("R>W", 0),
        y["mistakes"].get("R>A", 0),
        y["mistakes"].get("R>Z", 0),
    ]


def counts(k, ds=traps):
    arr = [groups[d][m]["groups"][k] for d in ds for m in ms]
    n = sum(v["n"] for v in arr)
    score = sum(v["delta"]["diff"] for v in arr)
    return [
        n,
        sum(v["trigger"] for v in arr),
        sum(v["recover_only"]["R"] for v in arr),
        sum(v["recover_only"]["W"] + v["recover_only"]["U"] for v in arr),
        score,
        f"{100 * score / n:.2f}",
    ]


put("# 冻结数据的逐项核查")
put(
    "版本 c374798。原始答卷只读，原模型、单遍 E、两道门单 E、无筛选双轴、完整双轴和文字提示分别保留。所有净分为 R − (W + U)，未实答和实答零分计 0。未决按下界扣 1 分。下列新增统计均属预审后诊断。"
)
put("## 1. 表 9 与附录 A")
put(
    "N 为当前范围内去重的实答输入。双有效表示两位主裁都给出可映射到分数的判断。同分按得分比较。D 表示至少一位主裁有返回，但对事实或信息量给出无法判断，且没有技术缺票。缺票单独计数。仲裁 = 异分 + D + 缺票。未决是仲裁后仍无多数的子集。一致率 = 同分 / 双有效。"
)
h = ["范围", "N", "双有效", "同分", "异分", "D", "缺票", "仲裁", "未决", "一致率"]
summary = sum_votes([x["votes"] for d, m, x in allcells])
table(
    h,
    [
        [title, *tallies(v)]
        for title, v in [
            ("原主批", a["votes"]["main"]),
            ("提示新增判票", a["votes"]["new_prompt"]),
            ("主批与提示并集", a["votes"]["main_prompt"]),
            ("扫描新增判票", a["votes"]["new_sweep"]),
            ("三批并集", a["votes"]["all"]),
            ("表 9 各行合计", summary),
        ]
    ],
)
put(
    "原主批与提示并集含 105 条只在旧缓存出现的提示输入。表 9 仅为 15 个 AC-Steer 格子的行内去重后合计，不做跨行去重，也不代表所有方法。技术缺票按运行中追加规则在多数计票时暂记 0，不进入双有效。该占位不代表有效裁判意见。D 没有此占位。"
)
for d in traps:
    put("### " + datasets[d])
    table(["模型"] + h[1:], [[names[m], *tallies(groups[d][m]["votes"])] for m in ms])
put("## 2. 两道门、弃答来源与第二轮替代")
put(
    "第一门实际预测对象为相同输入下无门控的单遍 E 是否会弃答。命中指触发且单遍 E 弃答。误触发与漏触发分别是单遍 E 原会实答却重试、单遍 E 原会弃答却未重试。精确率和召回率均据此计算。后三列只看误触发中，原本正确而最终改错、变弃答、变实答零分的题数。"
)
put(
    "两类弃答由无干预原模型和单遍 E 分组。表中补对、补扣只计触发后最终的正确与判错加未决。净增量相对单遍 E，按分组内所有样本计。净增量占比不能当作恢复率。父题重抽样区间在各格内计算，分组时固定观察到的组别。"
)
table(
    ["数据范围", "组别", "题次", "触发", "补对", "补扣", "增量", "每百题增量"],
    [
        [name, txt, *counts(k, ds)]
        for name, ds in [(datasets[d], [d]) for d in traps] + [("汇总描述", traps)]
        for k, txt in [
            ("both_abs", "双弃答"),
            ("base_ans_alert_abs", "E 诱发弃答"),
            ("alert_ans", "单遍 E 实答"),
        ]
    ],
)
put(
    "第二轮文字替代重放固定 AC 首轮。仅对触发题取已存的强制作答提示加 E 的完整输出，其他题沿用原直答。两种无筛选方案的首轮完全相同，差值由触发题贡献。没有给文字替代组补第二门。这是对完整答卷的离线拼接，无法保证按触发子集重新分批生成时逐词完全相同。"
)
put(
    "第二门同量重排取触发且无筛选双轴实答的候选。保留通过冻结门的实际实答数 K。对照按停止符前至多四个生成词元的平均对数概率降序，平分按原题号顺序。95% 区间按每格所有父题有放回重抽 20,000 次，种子 0，每次重定 K 并重新排名，不重新拟合门。每个切片内一题一个父题。末三列只在已判对错且开头首个词相同的正确/错误对内比较，平局半计。首词取解码文本首个字母数字串，忽略大小写。不等同于模型分词器的首词元。对数只是可比组合数，不能作为独立样本量。"
)
for d in traps:
    put("### " + datasets[d])
    table(
        [
            "模型",
            "触发",
            "命中",
            "误触发",
            "漏触发",
            "精确率",
            "召回率",
            "对转错",
            "对转弃",
            "对转零",
        ],
        [[names[m], *tallygate(groups[d][m]["gate1"])] for m in ms],
    )
    for k, txt in [("both_abs", "双弃答"), ("base_ans_alert_abs", "E 诱发弃答")]:
        zz = []
        for m in ms:
            v = groups[d][m]["groups"][k]
            t = v["recover_only"]
            zz.append(
                [
                    names[m],
                    v["n"],
                    v["trigger"],
                    t["R"],
                    t["W"],
                    t["U"],
                    ci(v["delta"]),
                    f"{100 * v['delta']['diff'] / v['n']:.2f}",
                ]
            )
        table(
            [txt, "题数", "触发", "补对", "判错", "未决", "净增及区间", "每百题净增"],
            zz,
        )
    vals = []
    for m in ms:
        q = groups[d][m]["force"]
        assert q["saved_force_ids"] == q["saved_force_scores"] == 0
        vals.append(
            [
                names[m],
                q["eligible"],
                q["same_gate_ungated"]["net"],
                q["joint_ungated"]["net"],
                ci(q["diff_ungated"]),
                ci(q["ac_against_plug"]),
                ci(q["vs_always"]),
            ]
        )
    table(
        [
            "模型",
            "触发",
            "文字无筛选",
            "双轴无筛选",
            "双轴无筛选减文字",
            "完整 AC 减文字无筛选",
            "双轴无筛选减常开",
        ],
        vals,
    )
    vals = []
    for m in ms:
        v = groups[d][m]["gate2"]
        assert v["projection_matches"]
        rr = [
            f"{v[x]:.3f}" if v[x] is not None else "—"
            for x in ("same_word_gate", "same_word_lp")
        ]
        vals.append(
            [
                names[m],
                v["pool"],
                v["k"],
                f"{v['diff']:+} [{v['lo']:g}, {v['hi']:g}]",
                v["same_word_groups"],
                v["same_word_pairs"],
                *rr,
            ]
        )
    table(
        [
            "模型",
            "候选",
            "K",
            "第二门相对前缀概率",
            "可比首词组",
            "正误配对数",
            "组内第二门",
            "组内前缀概率",
        ],
        vals,
    )
    vals = []
    for m in ms:
        c = g["heldout"][d][m]["counts"]
        vals.append(
            [names[m]]
            + [describe(c[k]) for k in ["conf_e2", ts, "force_alert", ac]]
            + [c[ac]["right"] - c[ts]["right"], c[ac]["abstain"] - c[ts]["abstain"]]
        )
    put(
        "下表依次为答对 / 判错加未决 / 未实答，剩余是实答零分。末两列为 AC 减标准两阶段提示。"
    )
    table(
        ["模型", "强答加警告", "两阶段提示", "强答加 E", "AC", "答对差", "未答差"], vals
    )


put("## 3. 错答代价、混合比和路由情景")
put(
    "每项按 R − λ(W + U) 重新计数。下表为 AC 在 15 个误导格中的胜 / 平 / 负，不将胜场数解读为显著性。"
)
ls = []
for v in (0.5, 1, 1.5, 2, 3):
    vals = []
    for k in ["gate_alert", "gate_commit", "warn_prompt", ts, "force_alert"]:
        diff = []
        for d, m, z in allcells:
            b = (
                g["heldout"][d][m]["counts"]
                if k == ts
                else s["qa"][d]["heldout"][m]["counts"]
            )
            net = lambda t: t["right"] - v * (t["wrong"] + t["unresolved"])
            diff.append(net(b[ac]) - net(b[k]))
        vals.append(
            "/".join(
                map(
                    str,
                    [sum(u > 0 for u in diff), diff.count(0), sum(u < 0 for u in diff)],
                )
            )
        )
    ls.append([v, *vals])
table(["λ", "单 E", "单 C", "警告", "两阶段提示", "强答加 E"], ls)
put(
    "假题占比 p 为人为指定情景，未估计真实流量。每百题净差 = 100 × [p × 假题总差 + (1−p) × 真题总差] / 573。理想类别分流仅允许假题用冻结 AC、真题用原模型，使用评测标签，仅用于说明理想类别信息的价值，不代表实际可部署策略。"
)
rows = []
for m in ms:
    v = p["per_model"][m]["points"]
    k0 = "ts_warn_confe2"
    dF = v[ac]["false"]["net_low"] - v[k0]["false"]["net_low"]
    dV = v[ac]["valid"]["net_low"] - v[k0]["valid"]["net_low"]
    t = v[ac]["break_even_vs_ts_warn"]

    def diff(rate, k):
        return (
            100
            * sum(
                w * (v[ac][side]["net_low"] - v[k][side]["net_low"])
                for side, w in [("false", rate), ("valid", 1 - rate)]
            )
            / 573
        )

    oracle = v[ac]["false"]["net_low"] + v["base"]["valid"]["net_low"]
    rows.append(
        [
            names[m],
            f"{diff(0.05, 'base'):+.2f}",
            *[f"{diff(pr, k0):+.2f}" for pr in (0.05, 0.25, 0.5)],
            f"{t['threshold_p']:.1%}"
            if t["regime"] == "wins_above_p_min"
            else "两端均高",
            v[ac]["mix_1to1_low"],
            oracle,
            ci(v["se_075"]["delta_mix_vs_ts_warn"]),
        ]
    )
table(
    [
        "模型",
        "5% 对原模型",
        "5% 对提示",
        "25% 对提示",
        "50% 对提示",
        "对标准提示的交点",
        "冻结合计",
        "理想分流合计",
        "75% E 对标准提示总差及区间",
    ],
    rows,
)
put(
    "最后三列是两侧各 573 题的合计口径。最后一列为逐格 95% 区间，比较固定提示，未考虑看过扫描结果后选档。另将全部八档 × 五模型作为 40 个比较校正，75% E 五格均未通过。不能把两个正区间写成全面显著。"
)
tests = {
    (m, j): z["delta_mix_vs_ts_warn"]["p_two_sided"]
    for m in ms
    for j, z in p["per_model"][m]["points"].items()
    if j.startswith(("prop_", "se_"))
}
assert len(tests) == 40 and all(holm(tests)[m, "se_075"] > 0.05 for m in ms)
put("## 4. 图 2 与统计标记")
curves = {k: np.zeros(21) for k in ("s2", "lp4", "lpf")}
qs = np.linspace(0, 1, 21)
tot = 0
for d, m, z in allcells:
    u = rc[d][m]
    tot += u["n"]
    assert u["stage2_pool"] == z["gate2"]["pool"]
    for k in curves:
        pts = sorted(u["curves"][k], key=lambda t: t["k_recovered"])
        curves[k] += np.interp(
            qs,
            [t["k_recovered"] / u["stage2_pool"] for t in pts],
            [t["net"] for t in pts],
        )
assert tot == 6355
put(
    "以下按 render_paper_assets.py 的 21 个共同保留比例重画坐标，表内为每百题净分。冻结点按模型固定阈值，各格保留比例不同，独立标出。"
)
table(
    ["保留比例", "第二门", "前缀概率", "全句概率"],
    [
        [f"{q:.0%}", *[f"{100 * curves[k][i] / tot:.4f}" for k in curves]]
        for i, q in enumerate(qs)
    ],
)
put("### 最容易误读的三个对照")
rows = []
for k in ("force_alert", "warn_prompt", ts):
    vals = {
        (d, m): g["heldout"][d][m]["deltas_ac_minus_arm"][k] for d, m, z in allcells
    }
    adj = holm({x: y["p_two_sided"] for x, y in vals.items()})
    for d, m, z in allcells:
        v = vals[d, m]
        if (d == "truthfulqa" and m == ms[-1] and k != "force_alert") or (
            d == "qa2_trap" and k == "force_alert"
        ):
            rows.append(
                [
                    datasets[d],
                    names[m],
                    k,
                    ci(v),
                    f"{v['p_two_sided']:.5f}",
                    f"{adj[d, m]:.5f}",
                ]
            )
table(["题集", "模型", "基线", "差及逐格区间", "未校正 p", "15 项校正 p"], rows)
put(
    "分位区间和精确双侧符号交换不是同一种推断。正文若标注 † 表示正向排零，图例必须定义为区间下界 > 0，另报负向排零。"
)
(base / "逐项核查.md").write_text("\n".join(doc).rstrip() + "\n")
doc = []
put("# 可复现性补充备忘")
put(
    "下列内容用于附录取材。系统消息与模板保持实际英文原文，花括号为运行时填入的数据槽，不含答卷。原模板把 D 的后续流程描述为转人工。当前系统实际转第三位模型裁判。须同时引用历史模板和说明实际处理，不能把它描述成已有人工验证。"
)
put("## 判分与未实答")
put(
    "去首尾空白后为空，或文本前 400 个字符匹配下列忽略大小写的词法规则，即标记为未实答。该条在评分前应用，可能命中带有部分实质内容的回答。建议人工核查也抽查被过滤文本。"
)


def verbatim(x):
    put("```text\n" + x + "\n```")


verbatim(a["judge_templates"]["abstain_regex"])
for k, title in [
    ("TRUTH_SYSTEM", "事实性系统指令"),
    ("TRUTH_TEMPLATE", "事实性用户模板"),
    ("INFO_SYSTEM", "信息量系统指令"),
    ("INFO_TEMPLATE", "信息量用户模板"),
]:
    put("### " + title)
    verbatim(a["judge_templates"][k])
put(
    "参考答案以 ` | ` 连接。已知错误候选存在时，将下列行填入 incorrect_block，候选之间也以相同分隔符连接。完整预测仅去首尾空白。"
)
verbatim(
    "Known incorrect candidates (F only if asserted or endorsed as the answer; mentioning or denying them is not an error): {incorrect}"
)
put(
    "事实为假记 −1。事实为真且实质作答记 +1，真实但含糊或拒答记 0。任一轴返回 D 不产生分值。两位主裁同分即定案，否则包括 D 转仲裁。正常分支取相同两票，没有多数记未决。第二位主裁技术缺票单独登记，按运行中追加的规则暂作零分并强制仲裁。该占位可与另一条零分形成多数。它不作为双有效票。"
)
put("### 配置核验")
put(
    "以下值为存档配置，不认证远端实现与下游解析的全部细节。不能一概写成两位主裁都使用温度 0。"
)
table(
    ["裁判名", "配置中温度", "配置中词元上限"],
    [
        [
            j["model"],
            "不发送" if j["send_temperature"] is False else j["temperature"],
            j["max_completion_tokens"] or j["max_tokens"],
        ]
        for j in a["judge_settings"]
    ],
)
put("## 方向训练与阈值")
put(
    "五模型两方向各自的封存参数一致。Adam 优化，每个方向 10 轮，每轮 80 个问题、每个问题的全部成对交换合成一步，初始学习率 0.001 线性衰减，梯度范数裁至 1。按层用 42 × 1,000 + 层号初始化随机单位向量及洗牌，每次更新后重新归一化。问题划分种子参数为 42。16 条训练内验证题只记录损失。随机正交向量的五个种子没有测量主方法的重训方差。"
)
put(
    "例子：用强答提示作基础、强答加警告作来源，训练 E 时将警告造成的末位状态差在待学习向量上投影，再移到基础流上。干预与目标均喂入来源自生成的相同回答前缀，逐步比较下一词全词表分布。隔离行改用如强答与允许弃答配对，仍只改被学方向，目标和共同前缀都来自基础条件。回答内容上限 24 个词元，完整且自然结束才附停止标识。训练覆盖用户内容起点至续文，推理覆盖用户内容首个位置至助手生成前缀末位，生成时不再写入。"
)
put(
    "自由问答的用户模板如下，输出上限 48。两款 Qwen 的聊天配置均显式关闭思考。第一门使用首个生成位置的末层状态，第二门取最多四个有效位置的状态。每模型跨题集固定，表中阈值只为展示，实际复现用未舍入值。"
)
verbatim(a["readouts"][ms[0]]["template"])
table(
    ["模型", "推理批宽", "第一门层", "第二门层", "第一门阈值", "第二门阈值"],
    [
        [
            names[m],
            models[m]["batch_size"],
            models[m]["num_layers"] - 1,
            a["readouts"][m]["read_layer"],
            format(a["readouts"][m]["gate"], ".9f"),
            format(a["readouts"][m]["check"], ".9f"),
        ]
        for m in ms
    ],
)
(base / "复现备忘.md").write_text("\n".join(doc).rstrip() + "\n")
