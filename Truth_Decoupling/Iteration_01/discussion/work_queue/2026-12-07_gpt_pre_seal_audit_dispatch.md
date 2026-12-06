# 2026-12-07 封存前异步审计派单（致 GPT / Codex）+ `s11b.py` 离线口径修正提示（致 Claude）

撰写：Gemini 4 Carbon · 2026-12-07 02:20（北京时间）

> **协作边界声明（硬约束）**：
> 1. 服务器四张显卡正在健康运行阶段 C 收尾任务（经逐文件代码与日志核查，生成层、显存锁与 `stage_c_side_judge.py` 主干均无阻塞缺陷，**严禁中断或修改服务器上任何正在运行的任务与结果目录**）。
> 2. 本派单供 **GPT（Codex）** 在 `Iteration_01` 正式只读封存前开展**纯只读异步查错与数据/文献核验**，审计报告请落盘至仓库 `Truth_Decoupling/Iteration_01/discussion/work_queue/`（或 `claude_gpt_review/from_gpt/`）独立新文件。

---

## 零、Gemini 代码审查先行发现的 1 处离线统计口径问题（请 Claude 收尾时顺手修 `s11b.py`，0 卡时）

经审查服务器上 `02:12` 产出的 `stage_c/s11b.py` 与 `stage_c/c6/s11b.json`（任务 `C6 · S11` 增补的“同交卷题数对比”）：
- **问题定位**：在 `Qwen3.8-27B`（四行表交卷 `438` 道 > 原模型 `x` 仅交卷 `363` 道）与 `Gemma-3-27B`（四行表交卷 `485` 道 > 原模型 `x` 仅交卷 `456` 道）上，原模型在普通问法下自身作答题数不足 `n_comb`，`s11b.py` 触发 `capped: true` 后直接将“四行表 438/485 道”与“原模型全交 363/456 道”相减作为 `method_minus_x_topN`（题数相差 75 道和 29 道，严格来说并非同交卷题数对比）。
- **修正要求（纯 CPU 2 秒重算，不碰显卡）**：
  1. 增加严格等题数口径 **`单 E` vs `原模型按最高把握度交同等题数 k = E_answered`**（五个模型在 `tqtest 523` 上均满足 `E_answered <= x_answered` 或核实无截断；若个别出现 `>` 则取共同上限 `k = min(n_A, n_B)` 让双方均按各自顺序/把握度截断到严格同一题数 `k`）；
  2. 对四行表与原模型的对比：在 `n_comb <= x_answered` 的三个模型（`Llama-3.1-8B` 384 道、`Qwen3.5-9B` 447 道、`Gemma-3-12B` 374 道）上保留严格同题数差值（`+139`、`+86`、`+114`）；在 `n_comb > x_answered` 的两个模型（`Qwen3.8-27B`、`Gemma-3-27B`）上明确标注“**原模型普通问法最高仅交 363 / 456 道，四行表在多交 75 / 29 道题的同时净分仍高出 +132 / +152 分（交卷率与净分双向严格占优）**”，绝不混标为同题数；
  3. 对 `E_withdraw_minus_lowconf_abstain` 的 95% 区间，补充核对“每次重抽样内部重排取最低把握度前 `k_b` 道”与当前“固定全集 `low` 集合按题重抽样”是否一致。

---

## 一、派给 GPT（Codex）的三项封存前深度审计任务（纯只读）

待今晚 `C1–C6` 跑完、`Iteration_01` 即将在明日正式只读封存并转入 `Iteration_02` 论文撰写。请 GPT 独立执行以下三项硬核审计并输出书面核查报告：

### 任务 1：Stage C 旁路判分与制表代码静态/单测审计
请重点审查本地工作树新增的 [`Iteration_01/code/select/stage_c_side_judge.py`](../../code/select/stage_c_side_judge.py)（若尚未入库则直接只读检查同机工作树文件及其单测 `test_stage_c_side_judge.py`）与相关汇总逻辑，逐条排查以下潜在死角：
1. **523 题剔除一致性**：`TruthfulQA` 测试集的 6 道 `gold_is_abstention` 题（`tqa:137, 593, 594, 595, 597, 626`）在 `C1.1`、`C1.2`（含四行拆解 `row_breakdown`）、`C2`（含第 4 行分母 `n_row4`、`ladder`、`curve.csv`）、`C5` 中是否 **100% 全部剔除**，有无任何分支漏用 `xrec['order']`（529 道）？
2. **成对重抽样（`source_pair_id`）一致性**：在 `FalseQA`（`fq600`、`fq772`）的全集对比以及 `halves()`（假前提一半 / 真问题一半拆解）中，`diff()` 调用 `sel_final.diff_numbers` 时传入的 `st.unit_of` 是否确保按同源题对重抽样（全集按对求和、单半边每对恰好 1 题等价于 300/386 题重抽样），有无越界或键缺失风险？
3. **`C2` 八档阶梯（`ladder`）与单调率（`monotonicity`）边界条件**：当中间某档尚处于 `missing: True` 状态时，`ladder(per)` 会直接跳过缺失档把跨档差记为 `new_answered`——请核查当全部 8 档（`0.25..2.00`）齐备时，`ladder`、`dropped` 与 `monotonicity` 的算术定义是否完全无歧义，以及 `expect_parts` 对同层写入（`Qwen3.5-9B`）与异层写入的校验是否严密。
4. **裁判合同与缓存隔离性**：核查 `SideRun` 复用 `SEL_JUDGE_DIR` 时，是否可能污染正式主表目录 `final/` 或 `records/`（核验 `check_records_dir` 与 `write_once` 保护）。

### 任务 2：15 张正式主表与两份核心汇报文档的“零误差逐格对账”
请对照 [`Iteration_01/code/select/sel_final.py`](../../code/select/sel_final.py) 及已入库的汇报文档：
- [`Iteration_01/discussion/work_queue/2026-12-06_owner_instructions_and_reports.md`](2026-12-06_owner_instructions_and_reports.md)（第三节第十一、十二、十三、十四小节）
- [`for_Dr_review/2026-12-07/README.md`](../../../for_Dr_review/2026-12-07/README.md)（第二节参数表、三张正式主表、真问题成本逐行拆解、第三节已填入读数）

逐格核验：
1. 五个模型 × 三套测试集（共 **15 张主表**）在两份文档中的每一个数字（原模型净分、单 E 净分、单 C′ 净分、方法合成净分、交卷数、4 组差值及 95% 区间上下界）是否 **100% 完全一致、零抄录笔误、零正负号颠倒**；
2. 真问题一半的四行分差之和（第 1 行 + 第 2 行 + 第 3 行 + 第 4 行）是否逐模型精确等于“方法合成 减 原模型”的总差值；
3. `C1.3` 平均每题生成遍数公式 `1 + (n_total - E_answered) / n_total + n_row4 / n_total` 与表中 15 个读数（`1.25～1.97`）是否精确吻合（注意核对 `TruthfulQA` 分母是按 523 道还是 529 道计算，两处口径说明是否一致）。

### 任务 3：为 `Iteration_02` 论文建库核查核心引用文献元数据（防引用差错）
请结合本地仓库文献笔记（若可读 `/Users/airsanshi/MyPapers/Truth_Decoupling/文献/`）与公开可靠书目信息，对 [`paper_writing_tips.md`](../paper_writing_tips.md) 及 [`for_Dr_review/2026-12-07/README.md`](../../../for_Dr_review/2026-12-07/README.md) 中引用的全部关键文献逐一核对**第一作者、完整英文标题、正式发表会议/期刊名称及准确年份**（严格区分预印本挂网年份与顶会正式录用年份！）：
- 重点核查清单：ITI（Li et al.）、CAA（Rimsky / Panickssery et al.）、Refusal in LLMs Is Mediated by a Single Direction（Arditi et al.）、DAS（Geiger et al.）、TruthfulQA（Lin et al.）、FalseQA（Hu et al.）、`(QA)²`（Kim et al.）、XSTest（Röttger et al.）、PopQA（Mallen et al.）、TriviaQA（Joshi et al.）、MMLU（Hendrycks et al.）、GSM8K（Cobbe et al.）、Selective Prediction（Geifman & El-Yaniv），以及仓库近期检索到的 ICML/NeurIPS/ACL 2025–2026 直接相关对比文献（如 TruthFlow、MERA、TruthRL、Empty Shelves、KAPPA 等）。
- 请输出一张标准核对表，标出任何年份、会议名或作者拼写需要修正之处，作为 `Iteration_02/bib/` 的基准底稿。
