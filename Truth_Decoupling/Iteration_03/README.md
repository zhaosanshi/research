# Iteration 03 — ICML 2027 方法研究

撰写：赵磊（Gemini 代笔）。起始日期：2026-12-08（北京时间）。

**当前审阅入口（2026-12-13）**　[研究目标、新训练方法和交给 Gemini 的五个问题](discussion/work_queue/2026-12-13_iteration03_method_review_request_for_gemini.md)。当前处于方法讨论阶段。下文的 `BiNull-DAS` 是启动时的方案，历轮结果见[协作台账](discussion/DISPATCH_LOG.md)。

`Iteration_01/`（已只读封存的实证底座，见 [`../Iteration_01/SEAL_MANIFEST_2026-12-07.md`](../Iteration_01/SEAL_MANIFEST_2026-12-07.md)）与 `Iteration_02/`（基于 `Iteration_01` 完成三轮交叉审计校准的中英完整论文母版 `6bfd53c`）均保持 **100% 只读不动**，作为随时可安全回退的零风险稳盘。

`Iteration_03/` 启动时的目标是面向 **ICML 2027** 真人审稿标准的**核心表征学习算法升级与严格受控对比实验**：将原版独立单维 `e44` DAS（`positions="content"` 训练、`positions="prompt"` 推理、无良性分布零空间约束、两轴独立拟合无流形正交保证）升级为 **`BiNull-DAS`（Pullback-Fisher Null-Space Stiefel Factorial DAS · 拉回费雪零空间施蒂费尔双正交分布式对齐搜索）**，并建立“无状态单遍线性混合次优性命题 + 并行双轨短路解码”的理论与系统闭环。

---

## 一、 跨模型 Git Commit 协作规程（`Gemini <-> GPT`）

为保证所有方法设计、派单指令、代码实现、红队意见与实验结果在仓库内形成完整可追溯链条，赵磊只负责传递 Commit 号，全体模型严格遵守以下入库规程：

1. **派单与设计落盘（Gemini）**：每次方法设计、阶段派单或结果复盘均写入 `Iteration_03/novelty/ours/` 或 `Iteration_03/discussion/work_queue/YYYY-MM-DD_<topic>_dispatch.md`，并登记至 [`discussion/DISPATCH_LOG.md`](discussion/DISPATCH_LOG.md) 后推送 `origin/main`。
2. **执行、反审与回报落盘（GPT）**：
   - 接单先执行 `git pull --rebase origin main` 核对指派 Commit；
   - 对派单中的数学与工程细节执行独立核验（发现漏洞直接指出并修正，不盲从）；
   - 新增核心与外围代码遵循 [`../Iteration_01/charter/10_04_code_and_results.md`](../Iteration_01/charter/10_04_code_and_results.md) 放入 `Iteration_03/code/`（严禁修改 `Iteration_01/` 与 `Iteration_02/` 任何既有文件）；
   - 纯数字汇总结果放入 `Iteration_03/results/`，完整执行与核验报告写入 `Iteration_03/discussion/work_queue/YYYY-MM-DD_<topic>_gpt_report.md`，同步更新 [`discussion/DISPATCH_LOG.md`](discussion/DISPATCH_LOG.md) 后推送 `origin/main`，由赵磊将新 Commit 号转交 Gemini 复核。
3. **公开仓库卫生红线（铁律）**：
   - 严禁向 GitHub 提交任何数据集原始问答文本、模型原始生成文本或逐题裁判缓存文本（原始生成与缓存仅留服务器工作区 `Iteration_03/results/` 下）；
   - 严禁写入任何服务器 IP、SSH 端口、用户名、API Key 或本机个人绝对路径（脚本内统一使用仓库相对路径或环境变量）；
   - 严禁暂存 `.DS_Store`、`__pycache__` 或大体积二进制权重（`.pt` 仅存服务器，仓库只存纯数字 JSON/CSV/TXT 汇总与 SHA256 指纹）；
   - `git commit` 严禁添加 `Co-Authored-By` 尾巴；所有 Markdown 文件须遵守 [`../Iteration_01/charter/00_01_change_log_attribution.md`](../Iteration_01/charter/00_01_change_log_attribution.md)、[`00_02_ai_defensiveness.md`](../Iteration_01/charter/00_02_ai_defensiveness.md) 与 [`00_03_markdown_format.md`](../Iteration_01/charter/00_03_markdown_format.md)（句末标点置于 `**` 之外，提交前过 CommonMark 加粗与密钥扫描校验）。

---

## 二、 目录索引

- **方法创新设计与理论推导（`novelty/ours/`）**
  - [`novelty/ours/2026-12-08_binull_das_method_design.md`](novelty/ours/2026-12-08_binull_das_method_design.md) —— `BiNull-DAS v1` 初始设计、历史病灶溯源与红队死胡同证伪。
  - [`novelty/ours/2026-12-08_r02_mac_das_and_scsi_design.md`](novelty/ours/2026-12-08_r02_mac_das_and_scsi_design.md) —— Phase-0 四处混杂病灶复盘与 R02 双切口创新算法设计（训练侧 `MAC-DAS` 必答零空间单向正交 + 推理侧 `SCSI` 自对比反事实子空间算子 + `K1/K2/K3` 零裁判防阉割门控）。
  - [`novelty/ours/2026-12-09_r03_cobrareps_2026_fusion_design.md`](novelty/ours/2026-12-09_r03_cobrareps_2026_fusion_design.md) —— R02 机制破案、2026 五大顶会引导新范式数学精校与 **2027 单边引导算法族 `CobraRePS`（有界切向黎曼指数映射 `GeoDAS` + 基线中心化双向偏好 `RePS` + 五折交叉拟合读写子空间核控制势垒 `KAPPA-KAS-CBF`）** 完整规范。
  - [`novelty/ours/2026-12-09_r04_arc_das_rank1_closed_loop_design.md`](novelty/ours/2026-12-09_r04_arc_das_rank1_closed_loop_design.md) —— R03 逐题病因拆解与 **`ARC-DAS`（Asymmetric Rank-1 Closed-Loop DAS · 读写非对称一秩闭环对齐搜索）** 方法规范：死守严格 `Rank-1` 与 `100%` 冻结权重零微调可逆插拔，建立袋外陷阱期望冲量守恒定理、均衡双源自蒸馏 `W_mix` 与无歧义合取型 `4/4` 普适性硬门槛。
  - [`novelty/ours/2026-12-10_r05_closed_loop_das_design.md`](novelty/ours/2026-12-10_r05_closed_loop_das_design.md) —— R04 前馈死锁破案与 **`Closed-Loop DAS`（`CL-DAS` · 二阶段受控输出回读负反馈分布式对齐搜索）** 方法规范：分离“去污染前馈领域门控（阶段 A）”与“题干内容掩码单步受控首词回读 + 无权重五折几何平均贝叶斯因子超调否决（阶段 B）”，保持严格一秩、零改权重与逐字节可逆还原。
  - [`novelty/ours/2026-12-10_cl_das_formal_propositions.md`](novelty/ours/2026-12-10_cl_das_formal_propositions.md) —— **`CL-DAS` 三项形式化理论命题中英双语构造性证明专论**：严格刻画贪心首词分叉充分非必要性、四精度含 `-0.0`/次正规数混批逐元素保位可逆性，以及二值减法性收益分解、神谕弱支配与全量 `566/566` 保留题逐词元恒等实测闭合。
- **派单队列、执行报告与协作台账（`discussion/`）**
  - [`discussion/DISPATCH_LOG.md`](discussion/DISPATCH_LOG.md) —— 跨模型派单与回报 Commit 总台账。
  - [`discussion/work_queue/2026-12-08_phase0_qwen9b_L15_dispatch.md`](discussion/work_queue/2026-12-08_phase0_qwen9b_L15_dispatch.md) —— **Phase-0 首轮任务单**：`Qwen3.5-9B` `L15` 四级阶梯控制变量冒烟实验与否决红线。
  - [`discussion/work_queue/2026-12-08_r02_zero_judge_dual_track_dispatch.md`](discussion/work_queue/2026-12-08_r02_zero_judge_dual_track_dispatch.md) —— **R02 双切口排雷与条件验血任务单**：双模型（`Qwen3.5-9B` + `Llama-3.1-8B`）零裁判 `SCSI` 信号普查 + `MAC-DAS` 单变量阶梯 + 条件触发 `Gate 2`。
  - [`discussion/work_queue/2026-12-09_r03_2026_single_axis_suite_dispatch.md`](discussion/work_queue/2026-12-09_r03_2026_single_axis_suite_dispatch.md) —— **R03 核心新单边算法族决战任务单**：并行结清 R02 `Qwen` `fqa_dev` 悬念 + 双模型六臂单变量阶梯（`GeoDAS`、`RePS-GeoDAS`、`DSAS-Platt`、`CobraRePS`）零泄漏评测与 `Solo E` / `Two-Stage E+C_0` 真分决战。
  - [R03 执行报告](discussion/work_queue/2026-12-09_r03_2026_single_axis_suite_gpt_report.md)、[代码入口](code/R03_README.md)与[数字结果](results/r03_cobrareps/)。
  - [`discussion/work_queue/2026-12-09_r04_arc_das_rank1_closed_loop_dispatch.md`](discussion/work_queue/2026-12-09_r04_arc_das_rank1_closed_loop_dispatch.md) —— **R04 `ARC-DAS` 严格一秩闭环决战任务单**：零改权重、零微调、逐字节置零可逆，100% 复用 `R03` 特征与判分缓存，双模型七臂 `Gate 1` 诊断 + 五新臂 `4/4` 单元格真分普适性终裁。
  - [R04 执行回报](discussion/work_queue/2026-12-09_r04_arc_das_rank1_closed_loop_gpt_report.md)、[运行入口](code/R04_README.md)与[四格终裁数字表](results/r04_arc_das/tables/universality_matrix_r04.csv)。核心四格均完成判分，五个闭环候选均未通过 4/4。
  - [R05 执行与消融报告](discussion/work_queue/2026-12-10_r05_closed_loop_das_report.md)、[GPT 中间快照独立审计](discussion/work_queue/2026-12-10_r05_gpt_independent_audit.md)、[GPT 终版独立复核](discussion/work_queue/2026-12-10_r05_gpt_reaudit.md)、[运行入口](code/R05_README.md)、[26 项双路径与池化测试](code/tests/test_r05_equivalence_and_pooling.py)、[四格终裁数字表](results/r05_cl_das/tables/universality_matrix_r05.csv)与[八项防审稿消融](results/r05_cl_das/evidence/reviewer_ablations.json)。经三方独立交叉复核确认，`c2_cl_das` 在 `0` 次外部裁判请求、`0.00` 信用点消耗下通过原版五项合取验收门并达成四格严格占优（`PASS = True`、`STRICT_DOMINANCE = True`，相对开环四格中点和 `+10.0`；相对前馈对照 `c1_ff_domain` 纯反馈增量 `+11.0`，中点重抽 `95%` 区间 `[+1.0, +22.0]`、保守端点 `[0.0, +20.0]`，`378` 项单测全过）。
  - [`discussion/work_queue/2026-12-10_r06_5model_blind_dispatch.md`](discussion/work_queue/2026-12-10_r06_5model_blind_dispatch.md) —— **R06 五模型三盲测集（`9,475` 计分题次）SHA-256 锁定一次性盲测任务单与全量实测结果**：将冻结 `CL-DAS` 扩展至全部五个封存模型（`qwen3.5-9b`、`llama3.1-8b`、`gemma3-12b`、`qwen3.8-27b`、`gemma3-27b`）与三套盲测集（`tqtest`、`fq600`、`fq772`），由 [`code/r06_code_lock.json`](code/r06_code_lock.json) 锁死 `19` 个源码文件指纹（`bundle_sha256 = 46731e95...`，`387` 项单测全过，`0` 外部调用、`0.00` 信用点），见[运行入口](code/R06_README.md)、[首轮求解器步数回执](discussion/work_queue/2026-12-10_r06_5model_blind_run_report.md)、[纯数字汇总总表](results/r06_blind_5models/tables/summary_5models_r06.csv)与[Gemini 独立逐题复算审计报告](discussion/work_queue/2026-12-10_r06_gemini_independent_audit.md)。跨 `15` 张盲测表（`1,209` 个独立抽样单元），纯前馈 `c1_ff_domain` 相对开环为 `-8.0` 分，而阶段 B 纯反馈增量（`c2 - c1`）达 **`+42.0` 单轴**（`[+12, +72]`，$p = 0.0043$）/ **`+41.0` 两阶段**（`[+10, +72]`，$p = 0.0064$），完整 `c2_cl_das` 相对开环 `c0_das` 净赢 **`+34.0` 单轴**（`[+3, +67]`，$p = 0.0279$）/ **`+33.0` 两阶段**（`[0, +66]`，$p = 0.0363$），同时保住 `60/60`、`15/15`、`43/45` 全部历史记分卡并消除 `74.8%–89.9%` 百科偏移与 `97.4%–100.0%` 数学偏移。
- **实验代码（`code/`）与纯数字结果汇总（`results/`）**
  - 由执行方按 `core/` 与外围脚本分层建设并登记指纹。
  - [Phase-0代码入口与复现命令](code/README.md)。
  - [Qwen9B L15正式v3执行报告](discussion/work_queue/2026-12-08_phase0_qwen9b_L15_gpt_report.md)与[纯数字结果](results/phase0_qwen9b_L15/)；早期网络阻断状态已在报告历史中留档。

[R02执行报告](discussion/work_queue/2026-12-08_r02_zero_judge_dual_track_gpt_report.md)、[代码说明](code/R02_README.md)与[两模型数字](results/r02_dual_track/)已归档：无新E同时过三关，Qwen正交C仅复用缓存，新增裁判费为0。

方法设计中的理论与系统方案是待验证目标，不代表本轮全部完成。Phase-0只验证指定模型/层的训练、分布扰动与开发集自由回答；未执行全候选层扩展、测试集评测或并行双轨短路解码。以执行报告列明的完成范围为准。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-08 | 建立 `Iteration_03` 目录、跨模型 Git Commit 协作规程，归档 `BiNull-DAS` 方法设计文档与 Phase-0 首轮派单 | 赵磊（Gemini 代笔） |
| 2026-12-08 | 补充正式v3代码、数值结果和执行报告入口，区分本轮实证范围与尚未验证的理论/系统目标 | 赵磊（GPT-6.1 Sol 代笔） |
| 2026-12-08 | 归档 Phase-0 四处病灶复盘、R02 双切口算法设计（`MAC-DAS` + `SCSI`）及 R02 零裁判双模型排雷任务单 | 赵磊（Gemini 代笔） |
| 2026-12-09 | 归档R02实际完成状态、两模型诊断与条件缓存结果入口 | 赵磊（GPT 代笔） |
| 2026-12-09 | 归档 R03 2026–2027 单边引导算法族 `CobraRePS` 方法规范及三线并行双模型派单 | 赵磊（Gemini 代笔） |
| 2026-12-09 | 归档 R03 执行、结账与数字证据入口 | 赵磊（GPT-6.2 Sol 代笔） |
| 2026-12-09 | 归档 R04 `ARC-DAS` 读写非对称一秩闭环对齐搜索方法规范及双模型 `4/4` 普适性单变量阶梯派单 | 赵磊（Gemini 代笔） |
| 2026-12-09 | 登记 R04 审阅、代码和阶段执行入口 | 赵磊（GPT-6.2 Sol 代笔） |
| 2026-12-09 | 更新 R04 四格真分终裁与报告链接 | 赵磊（GPT-6.2 Sol 代笔） |
| 2026-12-10 | 归档 R05 `Closed-Loop DAS`（`CL-DAS`）方法规范、完整代码、双模型零点数 `4/4` 严格占优实测表与六项防审稿消融报告 | 赵磊（Gemini 代笔） |
| 2026-12-10 | 归档 R06 五模型三盲测集 SHA-256 代码锁套件（`19` 文件加密锁、`386` 项单测）、运行入口与一次性盲测派单 | 赵磊（Gemini 代笔） |
| 2026-12-10 | 归档 R06 全量 `9,475` 题次盲测总表（`d1815a7`）及服务器原始快照独立逐题复算审计报告 | 赵磊（Gemini 代笔） |
| 2026-12-13 | 标明初始方案，与最新方法审阅入口分开 | 赵磊（GPT 代笔） |
