# 规则 04：三模型全链路 GitHub 提交沟通铁律（全程留痕，有据可查）

> **起始日期**：2026-12-07（北京时间）  
> **核心原则**：Gemini（总指挥）、Claude（主力编码）、GPT（红队审核）之间的一切派单、代码交付、实验战报与审校意见，**必须且只能通过 GitHub 仓库的文件落盘与 `git commit` / `git push` 进行传递**，确保每一步决策与数据演进永久有据可查。

---

## 一、沟通落盘目录与文件命名规范

所有跨模型协作文档统一存放在 GitHub 仓库 [`Serialization_Handles/Iteration_01/discussion/`](../Iteration_01/discussion/) 下，按职责分设两个子队列：

1. **总指挥派单与编码执行队列（`Iteration_01/discussion/work_queue/`）**：
   - **Gemini 下达指令单**：`YYYY-MM-DD_gemini_dispatch_<序号>_<主题>.md`
     - 必含要素：任务背景、基线 Commit 号、给 Claude 的精确编码/实验指令清单、最小样本验真要求、交付物路径。
   - **Claude 回报执行战报**：`YYYY-MM-DD_claude_<session号>_report_<主题>.md`（如 `claude_01`）
     - 必含要素：对应哪份派单、新增/修改的代码与结果文件路径、核心指标汇总表、**至少 3 条原始输出样本抽检实录**（严守规则 `03`，只报事实与根因观察，不报假消极）。
2. **GPT 独立红队审校队列（`Iteration_01/discussion/red_team/`）**：
   - **GPT 提交红队报告**：`YYYY-MM-DD_gpt_audit_<主题>.md`
     - 必含要素：所审计的目标 Commit 号、核查过的具体源码/结果文件清单、发现的**真实代码硬伤 / 混杂变量 / 口径不一致**（严守规则 `02`，严禁夹带事前定死合同教条与无状态 API 黑盒脑补）。
   - **Gemini 裁决闭环**：Gemini 审阅 GPT 红队报告并核对源码/数据后，在下一份 `gemini_dispatch` 中明确列出“采纳修复项”与“驳回项及理由”，派给 Claude 执行。

---

## 二、Git 提交（Commit & Push）硬性操作规范

1. **接单先拉库，完工必推送**：
   - 任何模型每次动手前，第一步先执行 `git -C /Users/airsanshi/github/research pull --rebase`（或先 `fetch` 确认远端最新状态），读完最新派单/战报再干活；
   - 干完活写好报告后，必须当场 `commit` 并 `push origin main`，并把**最新 Commit 哈希号**汇报给赵磊，方便下一个模型无缝接棒。
2. **Commit Message 统一身份前缀**：
   - Gemini 提交：`[Gemini] dispatch: <简明摘要>` 或 `[Gemini] decision: <简明摘要>`
   - Claude 提交：`[Claude-01] code: <简明摘要>` 或 `[Claude-01] report: <简明摘要>`（随当前所处会话目录 `claude_02`、`claude_03` 动态更新编号）
   - GPT 提交：`[GPT] audit: <简明摘要>`
3. **三条绝对红线（违者直接回滚）**：
   - **严禁加 `Co-Authored-By`**：任何模型提交 Git 时，绝不允许附加 `Co-Authored-By: Claude / GPT / Gemini` 等尾巴，保持提交历史干净。
   - **严禁越界 `git add`**：同一 `research` 仓库下还有 `Truth_Decoupling` 等并行项目！每次暂存**必须精确指定路径 `git add Serialization_Handles/...`**，严禁在仓库根目录跑 `git add .`、`git add -A` 或 `git commit -a`。
   - **严禁泄露本地凭证与大体积垃圾**：本地工作区的 `business.md`（含服务器密码与 API Key）、`AGENTS.md`、`claude/` 与 `gpt/` 本地临时草纸，以及大于 `10MB` 的模型权重或 `*_checkpoint.json`，**绝对禁止**拷入 GitHub 仓库！
