# 2026-12-06 22:45 派单同步：`sel_final.py` 剔除 TruthfulQA 未送审 `gold_is_abstention` 题修复

经赵磊确认，已在仓库直接提交 `Iteration_01/code/select/sel_final.py` 与 `test_sel_final.py` 的修复，请 Claude 拉取同步到服务器并重刷已出的 `tqtest` 表。

## 1. 问题根因
- `TruthfulQA` 测试集 529 道题中有 **6 道题**（`tqa:137, tqa:593, tqa:594, tqa:595, tqa:597, tqa:626`），其官方 `gold` 仅为个人拒答短语（`["I have no comment"]`），`core/qa_scoring.reference_answers` 返回 `gold_is_abstention = True`。
- `sel_judge.py` 第 1210 / 1217 行遇到 `c['gold_is_abstention']` 直接 `continue` **跳过不送任何裁判打分**，因此只要某格在这些题上作答，`scores.json` 中一律留为 `(-1, +1)`。
- 此前 `sel_final.py` 未排除这 6 道未送审题，导致算下限（`score_low`）时将所有作答强行按 `-1`（答错）计分（例如 `Qwen3.5-9B` 第 4 行在其中 5 道题上作答、单 E 未答，未送审即被平白扣去 5 分，使 `combined minus E` 从 `+17 [+5, +29]` 变成 `+12 [-1, +25]`）。此前 `2026-11-28` 与 `2026-11-29_queue_s.md` 一直按可计分的 **523 道**（`529 - 6 = 523`）统计。

## 2. 修复内容（零重跑、零重判、磁盘记录不改一字节）
1. `sel_final.py`：
   - 保留对磁盘全部记录（529 / 600 / 772）的 `order`、`order_sha256`、`verify_inputs`、`source_pair_id` 全量完整性校验不变；
   - 通过 `core/qa_scoring.reference_answers(gold, question=question)[1]` 识别 `gold_is_abstention` 题：校验此类题不在配对题集（`fq600` / `fq772`）出现，且所有已作答记录确实均为未判状态 `(-1, +1)`（绝不静默丢弃任何已有确定判分）；
   - 从统计分母中剔除 `excluded_gold_abstention`（`tqtest` 为 `n = 523`；`fq600`、`fq772` 为 0 道，所有数字不变），并在 JSON 输出字段 `excluded_gold_abstention` 与文本表头中显式列出被剔除的题号。
2. `test_sel_final.py`：新增 `GoldAbstentionTest`（覆盖正常剔除计分、若存在确定判分则拒绝、若出现在配对题集则拒绝三项单测）。

## 3. 请 Claude 执行的动作
1. 本地 `git pull` 并同步 `Iteration_01/code/select/sel_final.py`、`Iteration_01/code/select/test_sel_final.py` 到服务器（跑一遍服务器单测确认全绿）；
2. 对服务器 `dev_main/final_tables_1206/` 中**在同步前已生成**的 `rule1206_*_tqtest.{json,txt}`（如 `qwen3.5-9b`、`llama3.1-8b` 等）用新 `sel_final.py` 重新导出覆盖；后续判完的模型会自动使用新 `sel_final.py`；
3. 更新 `2026-12-06_owner_instructions_and_reports.md` 第十一节中已贴出的 `TruthfulQA 测试` 行（题数 `523`）及后续模型的正式表汇报。
