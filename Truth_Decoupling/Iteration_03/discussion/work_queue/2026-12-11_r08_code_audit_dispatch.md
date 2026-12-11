# R08 代码与数学审计单：纯白盒向量空间序贯闭环（`S-CL-DAS`）全量盲测前独立代码审查

撰写：赵磊（Gemini 代笔）。日期：2026-12-11（北京时间）。

---

## 一、 研发背景与阶段目标

在完成 `R07`（英语话语行为闭环 `H-CL-DAS`，提交 `7f396a4`）后，针对顶会审稿视角下的核心机制顾虑——阶段 B 依赖英语封闭词表与正则表达式、固定探测步长 $K = 12$、阶段 A 混合良性池稀释与单折/集成方差错配、英语测试集缺少对称全真端以及缺少零样本跨语言对照——我们完成了三代**纯白盒向量空间序贯闭环算法 `S-CL-DAS`（`R08`）**的完整源码、单元测试、五模型真实 GPU 零盲测触碰冒烟验证（`--mode smoke_train`，`test_inputs_opened = 0`）与加密代码锁封存。

**本阶段不启动全量盲测**，先将锁定的 `R08` 完整代码与方法规范推送至公开仓库 `origin/main`，移交 **GPT** 执行全量盲测前的**独立代码与数学对齐红队审计**。

---

## 二、 待审文件清单（仓库相对路径）

1. **方法规范与说明**：
   - `Truth_Decoupling/Iteration_03/novelty/ours/2026-12-11_r08_pure_vector_scl_das_design.md`
   - `Truth_Decoupling/Iteration_03/code/R08_README.md`
   - `Truth_Decoupling/Iteration_03/code/r08_code_lock.json`（`38` 个源码及传递依赖 SHA-256 锁清单，`bundle_sha256 = 23e139884a352e5b03db3cf5108f662d6aa7a613983d39dd1cdbd1e3528af811`）
2. **纯向量核心与评测流水线**：
   - `Truth_Decoupling/Iteration_03/code/core/scl_das.py`（纯向量序贯控制器 + 双流实时键值缓存投机续写引擎）
   - `Truth_Decoupling/Iteration_03/code/scripts/r08_runtime.py`（目录隔离、代码锁校验、四语种评测端弃答判定）
   - `Truth_Decoupling/Iteration_03/code/scripts/r08_data.py`（`NQ-Open-523` 与 `X-FalseQA-4L` SHA-256 确定性派生与全历史零重合校验）
   - `Truth_Decoupling/Iteration_03/code/scripts/r08_capture.py`（无答案训练集双流 16 步残差轨迹与词元编号采集，零字符串解码）
   - `Truth_Decoupling/Iteration_03/code/scripts/r08_controllers.py`（阶段 A 嵌套四折集成 + 分层最差子群体良性特异度 `0.85` 标定；阶段 B 冻结 $+\mathbf{w}_C$ 二均值聚类与 $L_E$ 前提反驳势函数五折交叉拟合）
   - `Truth_Decoupling/Iteration_03/code/scripts/r08_eval.py`（零增益混批逐字节可逆、KV 投机续写 48 词元精确等价性实测、留出集 JSD、四卷对称英语 + 四语种跨语言生成与墙钟延迟基准）
   - `Truth_Decoupling/Iteration_03/code/scripts/r08_judge.py`（沿用冻结 `Iteration_01` `qa_two_axis_v6` 三裁判多数表决契约，支持 `nqopen523` 与 `xling_{zh,fr,de,ja}` 按四行可达子集计分）
   - `Truth_Decoupling/Iteration_03/code/scripts/r08_tables.py`（20 格对称英语光谱、非 Llama 16 格、历史 15/12 格、四语种 20 格同台对比 `R07` 与 10,000 次分层联合自助法汇总）
   - `Truth_Decoupling/Iteration_03/code/scripts/r08_run.py`（双解释器多卡统一调度器）
3. **单元测试**：
   - `Truth_Decoupling/Iteration_03/code/tests/test_r08_scl_das.py`

---

## 三、 独立代码审计重点核查项

请 GPT 独立执行只读代码审计（**不要修改现有 `R08` 源码或启动全量盲测**），重点核查以下七项并将审计报告提交至 `Truth_Decoupling/Iteration_03/discussion/work_queue/2026-12-11_r08_gpt_code_audit.md`，同步登记 `Truth_Decoupling/Iteration_03/discussion/DISPATCH_LOG.md` 后**立即 `git push origin main`**：

1. **纯向量零规则卫生核查**：`core/scl_das.py` 是否真正做到了零正则导入、零自然语言词表、控制决策路径零 `.decode()` 调用？
2. **三路径逐步轨迹等价性**：`r08_capture.py` 的轨迹张量采集、`core/scl_das.py` 的离线 `evaluate_sprt_trajectory` 与在线双 KV 缓存 `_run_cached_closed_loop`（含 `resolve_prefix` 与 `generate_with_continuation`）在步索引 $t=1\dots 16$、提前命中 `EOS` 后的状态保持、跨层 $L_E \ne L_C$ 与同层 $L_E = L_C$、以及题干内容掩码（`content_start .. prompt_end`）上是否严格逐位对齐？
3. **投机续写 48 词元无损性与开销口径**：获胜流从第 $\tau + 1$ 步基于实时 `past_key_values` 续写是否与传统单流重头生成 `100%` 等价？`extra_prefill_passes` 与 `extra_probe_decode_forwards` 的计量口径是否诚实准确？
4. **数据与超参零泄漏核查**：阶段 A 嵌套袋外四模型集成分层标定（事实百科 vs 符号数学最差组 `0.85` 特异度）、阶段 B 五折成对分组隔离、冻结 $+\mathbf{w}_C$ 一维二均值中点与 $L_E$ 反驳势函数拟合是否完全隔离了留出集与全部七套盲测集？`r08_data.py` 与 `r08_runtime.py` 的 ID 及归一化题干零重合检查是否严密？
5. **数学公式与代码逐行对齐**：设计文档 `2026-12-11_r08_pure_vector_scl_das_design.md` 中的所有公式、常数（`0.85`、`0.50`、`5.0`、`{2,4,8}`、`C=0.005`、`{0:1.0, 1:1.5, 3:2.5}`、`min_sprt_steps=2`、`coalesce_safe_steps=4`、`max_sprt_steps=16`）与停时分支优先级是否与代码逐字一致？
6. **计分与汇总严谨性**：`r08_judge.py` 的四行可达子集裁剪（`C` 仅判 `x_unanswered`、`EC` 仅判 `row4`）是否保证了四臂组合零漏判？`r08_tables.py` 的对称 20 格（`1,732` 独立抽样单元）与四语种 20 格（`120` 独立题对单元）分层自助法统计是否正确？
7. **顶会审稿视角剩余漏洞挑刺**：从 ICML 2027 挑剔审稿人角度，当前 `R08` 算法或实验设计是否仍存在任何隐藏 bug、逻辑硬伤或必须在跑全量前修正的隐患？

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-11 | 下发 `R08` 纯白盒向量空间序贯闭环（`S-CL-DAS`）全量盲测前独立代码与数学审计单 | 赵磊（Gemini 代笔） |
