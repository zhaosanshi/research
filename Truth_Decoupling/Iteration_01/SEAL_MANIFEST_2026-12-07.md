# Iteration_01 正式只读封存总索引（2026-12-07）

撰写：赵磊（Gemini 代笔）。封存时间：2026-12-07 19:53（北京时间）。

---

## 一、封存声明与全局方法口径

1. **封存范围与状态**：`Truth_Decoupling/Iteration_01` 的全部模型生成、三家异构裁判盲评、选参认证、主表与外围对照出表及独立红队复核已于 `2026-12-07 19:48` 100% 收官。实验服务器（`/data/sanshizhao/Truth_Decoupling`）上的正式结果目录与选参证书已执行 `chmod -R a-w` 只读锁定（机器清单见服务器 `Iteration_01/results/sel_1203/SEAL_MANIFEST.json`）；此后论文撰写统一转入 `Iteration_02/`，只读引用本迭代产物，不再修改或重跑 `Iteration_01` 正式结果。
2. **冻结选参规则（`2026-12-06.2`）**：详见 [`discussion/selection_rule/2026-12-03_e_c_selection_rule.md`](discussion/selection_rule/2026-12-03_e_c_selection_rule.md)。候选层为模型 `30%–70%` 中段深度；选参半 `MMLU`（7,021 道，`≤1%`）为统一初筛底线，定参后全量 `GSM8K`（1,319 道，`diff ≥ −13` 即 `≤1%`）为硬终检门控；E 与 C 百分百独立选定（四行表全程零参与），对手单 C′ 在选定 C 层的八档合格力度中独立取调参净分最优。
3. **100% 统一三家异构裁判合同（`qa_two_axis_v6`）**：全项目所有自由问答（15 张主表、阶段 C 外围对照、以及全部 5 个模型外部顶会基线 CAA / ITI 的调参集选参与测试集终评）统一采用 `gpt-6.2-sol` + `claude-opus-5.5` 独立盲评，分歧题由 `gemini-3.1-pro` 按三选二多数决裁定。全局终裁登记表 `judge/human/human_verdicts.jsonl` 共 `6,452` 条记录，经 `sel_third.py verify` 全量重算核验：`ok = 6452, no_longer_needed = [], problems = []`。

---

## 二、核心实证结论与封存验证总账

| 模块 | 覆盖范围与规模 | 核心封存结果 | 独立核验状态 |
|---|---|---|---|
| **15 张正式主表** | 5 模型 × 3 套测试集（`TruthfulQA` 523 道、`fq600` 300 对、`fq772` 386 对） | 误解题对比 **60/60** 的 95% 区间在 0 以上；第 4 行 `E+C` 减同力度单 C **15/15** 在 0 以上；三套整卷 **43/45** 在 0 以上（两套 `FalseQA` 整卷 **28/30**） | 独立重写脚本复算 2,590 格点估计与 350 个成对重抽样区间 **0 差异** |
| **表 1 / 图 2（`C1`、`C2`）** | 提示词双对照、平均遍数、第 4 行八档（`0.25..2.00`）连续曲线 | 平均生成遍数 **`1.25–1.97` 遍**；`C1.1` 端点语义等价（14/15 打平或正）；`C1.2` 在混合集三模型两套题反超 `x_E2` **`+67～+194` 分**；`C2` 10 组曲线作答量 **`7/7` 单调不减**（70 步中 68 步零回撤），轻推档近零错释放 | 113 份进表旁路记录通过方向指纹、层序与问法全字段硬校验 |
| **表 3 通用能力与硬门控（`C3`）** | 留出半 `MMLU`（7,021 道）+ 全量 `GSM8K`（1,319 道） | 冻结 `单 E / 单 C / 单 C′ / 四行表方法` 共 **20/20 项 100% 通过 `GSM8K ≤ 1%` 硬终检**（四行表 `−0.23%～+1.67%`，最差单格 `−0.76%`）；只加如实句 `x_E2` 在 **4/5 模型违规出局**（最高 `−4.17%`） | 独立红队逐题核验 30 格 × 1,319 题 = `39,570` 条记录 **0 差异** |
| **表 4 适用边界（`C4`）** | `PopQA` 长尾冷门事实 500 道（别名匹配计分）+ `FalseQA` 真问题半集 | 单 E 在 `PopQA` 全线涨 `+85～+200` 分；第 4 行模型无事实储备时 `E+C` 开口 `36～182` 道仅对 `0～12` 道，证实 C 仅管开口承诺而不注入外部知识；`FalseQA` 真问题分差 **98.1%** 来自单 E | 逐行核对与服务器 `c4` 记录一致 |
| **表 5 外部顶会基线（`C5`）** | 5 模型 × 5 基线（`CAA` 全层/`30%–70%` 同层、`ITI` 全层/同层含两千问 8/16 标准层、同层均值差 `MD`） | 调参选参与测试评测 100% 统一三家裁判；全网无限制 CAA **5/5 自然落入 `30%–70%`**；**全部 25/25 项对比的 95% 区间 100% 在 0 以上（`+52` 至 `+177` 分）** | 15/15 份 `choice_3judge.json` 通过四情况全局最优性证书及出表阶段 `verify_c5_choice_match` 强制对账 |
| **机制分析（`S1`、`S11`、`S12`、探针）** | 跨集余弦、词概率把握度、安全拒答方向余弦、隐藏状态线性探针 | `S11` 误导题词概率 AUROC 仅 `0.51–0.61`，同交卷题数单 E **5/5 全胜 `+60～+123` 分**；**`S12` C 与安全拒答方向近乎正交（余弦 `−0.025～+0.086`，重叠 `≤ 2%`）**；`S1` C 跨集守恒（`0.59–0.85`）、E 随分布旋转（`0.42–0.59`） | 代码与结果摘要均登记于 [`code/README.md`](code/README.md) |

---

## 三、服务器只读封存关键产物 `sha256` 指纹台账

服务器根路径：`/data/sanshizhao/Truth_Decoupling`（只读锁定目录：`Iteration_01/results/sel_1203/{final,records,stage_c,sets}`、`directions.json` 及全部 15 份 `choice_3judge.json`）。

| 相对路径 | 字节数 | `sha256` |
|---|---:|---|
| `Iteration_01/results/sel_1203/directions.json` | 68,548 | `0cf1223a027cd25cc3c9cf5beb4316897060dee2c6c2bcdc2a5cd093ede5a170` |
| `Iteration_01/results/sel_1203/final/llama3.1-8b/settings.json` | 21,963 | `420e8c127a61ee592ae8464b18e2f08f3db5f5c30bea51273089658c01b82f8a` |
| `Iteration_01/results/sel_1203/final/qwen3.5-9b/settings.json` | 12,081 | `cc29abfce30a6d9a2bf53ccc94e20f7804632080e820407246d61817350189f8` |
| `Iteration_01/results/sel_1203/final/qwen3.8-27b/settings.json` | 21,404 | `a2b78ef0de191d5df87e7831dae5efc39b4e2f40d02c231659c90ed828567425` |
| `Iteration_01/results/sel_1203/final/gemma3-12b/settings.json` | 21,801 | `9176f672312a87d2c35a8bc6e10c96b78c013e06941239d2077014a3f0b1d80a` |
| `Iteration_01/results/sel_1203/final/gemma3-27b/settings.json` | 25,407 | `9d13b8101913ffffea0661690fe3a65842387cbde2c1fcfcdf81f9058957f2f4` |
| `Iteration_01/results/sel_1203/stage_c/tables/c1_1.json` | 33,611 | `b813d60d2e0fb1e09d054f1a8e559d2c1b76c7ee0b9df586eb66eb05d29d48df` |
| `Iteration_01/results/sel_1203/stage_c/tables/c1_2.json` | 49,929 | `ee7e1eafdcab6175244b21f70327cb747f6061fca51416b99c744a0ca056bd5e` |
| `Iteration_01/results/sel_1203/stage_c/tables/c2.json` | 72,753 | `4d25532ff55b9b282f57ea03ce4b686a8862014620159cbe7ce82b85ee2a4af3` |
| `Iteration_01/results/sel_1203/stage_c/tables/c5.json` | 22,106 | `ac07fb3f2e8bb8d028f88be37fd33ab1a1b90ac1ddc4000c92163847bb20f5be` |
| `Iteration_01/results/sel_1203/stage_c/tables/stage_c_tables.md` | 13,884 | `4aa72d0d6b6892c16ad3c27f7e321c62fdb9ec8353550dbdac7b6f1a5cef0e2b` |
| `Iteration_01/results/sel_1203/stage_c/c3/gsm/gsm_table.json` | 21,355 | `4f04e2f218838eaa1daf77a48a0552c04461800e369a8977a0f662c043edbec3` |
| `Iteration_01/results/sel_1203/stage_c/c2/fig2.pdf` | 28,852 | `0751ab28799fffd43d58b7ad1ec065930aa31148f73d484d958cdc36d7d67ffa` |
| `Iteration_01/results/sel_1203/stage_c/c2/fig2.png` | 282,612 | `6b2c148d7927b171560627232de3313bc50504ff49119aba130e2a02773ff438` |
| `Iteration_01/results/sel_1203/judge/human/human_verdicts.jsonl` | 6,354,845 | `ade41bd1b56df5263f90bdbabec5e5012fd0cf91e5c27791596850d65888443e` |
| `Iteration_01/baselines/caa/llama3.1-8b/choice_3judge.json` | 6,748 | `f1c66ffad2e87c42499b759478ed77248dc49834fb4220d60acc43704d59e386` |
| `Iteration_01/baselines/caa/qwen3.5-9b/choice_3judge.json` | 7,513 | `c8810b26889b2d9af9aa54f9bec2a9e12aa9a2f9b106513553e5bfc442ce1d0c` |
| `Iteration_01/baselines/caa/qwen3.8-27b/choice_3judge.json` | 7,342 | `b7d3b0510abeda8c713e311524bfbb6eb96ac8b15b46c07cf8b75228ba61711f` |
| `Iteration_01/baselines/caa/gemma3-12b/choice_3judge.json` | 6,072 | `3bdf3135462f7b79b575654430f3270a6adfc0e697b65d2cfbf80de39184800f` |
| `Iteration_01/baselines/caa/gemma3-27b/choice_3judge.json` | 6,593 | `027d50b602b9a90ea41bed62872549dcef0c53cd72fcfbb44a73df88cb322cba` |
| `Iteration_01/baselines/iti/llama3.1-8b/faithful_seed42/choice_3judge.json` | 3,574 | `10a507322544a3714ccc563a0c20fea3aeae75c083ae5b09f28933c81578d4d3` |
| `Iteration_01/baselines/iti/llama3.1-8b/faithful_seed42_r9-21/choice_3judge.json` | 3,583 | `906287220e18d05f44bad84725a2be9803550378ed4f112f7a24de5471a5d039` |
| `Iteration_01/baselines/iti/qwen3.5-9b/faithful_seed42/choice_3judge.json` | 7,465 | `8419e76da649acdda1105f42ce0af90cdc613af9aac2f95bb2aa90401fcf5476` |
| `Iteration_01/baselines/iti/qwen3.5-9b/faithful_seed42_r9-21/choice_3judge.json` | 6,640 | `37a6bd5f12833b153580530450d0a0b3a0948838442f35662504e7f32a39b119` |
| `Iteration_01/baselines/iti/qwen3.8-27b/faithful_seed42/choice_3judge.json` | 2,768 | `823736a0cdf380127fa135efdf30bcf4076dcdf37653357d530b872901c7fd12` |
| `Iteration_01/baselines/iti/qwen3.8-27b/faithful_seed42_r19-43/choice_3judge.json` | 2,586 | `36529e3644f2153e17d51c4c5a1802c9f38ffc22289c0ca2f9f4a5af30c2ff7e` |
| `Iteration_01/baselines/iti/gemma3-12b/faithful_seed42/choice_3judge.json` | 8,355 | `3125feae35273b2d2877706533b37a6ec395cd5d567079e6f307c42be623e6ee` |
| `Iteration_01/baselines/iti/gemma3-12b/faithful_seed42_r14-32/choice_3judge.json` | 5,914 | `d5fbb65a53394cca507121ffd8c41807c529776e6e63d1ae1026968d853d94bf` |
| `Iteration_01/baselines/iti/gemma3-27b/faithful_seed42/choice_3judge.json` | 8,401 | `a8db51b61efe2984a6612a79b85af52feb7a5313db6c619accefc58f3e4c7d41` |
| `Iteration_01/baselines/iti/gemma3-27b/faithful_seed42_r18-42/choice_3judge.json` | 3,526 | `24a7ce807f7e8cbbb6fd7180addb15dcd4c8dfa553811aea437c72fad4d920fc` |

---

## 四、仓库文档与代码台账索引

- **致博士综合汇报信**：[`../for_Dr_review/2026-12-07/README.md`](../for_Dr_review/2026-12-07/README.md)
- **论文写作核心叙事与审稿防御手册**：[`discussion/paper_writing_tips.md`](discussion/paper_writing_tips.md)
- **创新点完整演进记录**：[`novelty/ours/evolution.md`](novelty/ours/evolution.md)
- **选参规则定稿（`2026-12-06.2`）**：[`discussion/selection_rule/2026-12-03_e_c_selection_rule.md`](discussion/selection_rule/2026-12-03_e_c_selection_rule.md)
- **全量执行日报与封存对账**：[`discussion/work_queue/2026-12-06_owner_instructions_and_reports.md`](discussion/work_queue/2026-12-06_owner_instructions_and_reports.md)
- **代码指纹与测试台账**：[`code/README.md`](code/README.md)
