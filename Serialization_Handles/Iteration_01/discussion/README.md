# Iteration_01 / discussion

三模型（Gemini 总指挥 / Claude 主力编码 / GPT 红队审核）全链路通过 GitHub Commit 沟通留痕的唯一消息总线（详见 [`../../rules/04_github_commit_communication.md`](../../rules/04_github_commit_communication.md)）。

## 子目录分工
- **`work_queue/`**：
  - Gemini 下达任务派单：`YYYY-MM-DD_gemini_dispatch_<序号>_<主题>.md`
  - Claude 回报代码与实验战报：`YYYY-MM-DD_claude_<session号>_report_<主题>.md`（严守规则 `03`，如实报原始数字与样本事实，严禁见低数字就报假消极）
- **`red_team/`**：
  - GPT 出具独立红队审校单：`YYYY-MM-DD_gpt_audit_<主题>.md`（严守规则 `02`，只审真实代码 bug、混杂变量与统计口径硬伤；拒绝“必须事前写死规则再去验规则”与“无状态 LLM API 有记忆黑盒假象”）
