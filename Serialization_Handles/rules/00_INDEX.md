# Serialization_Handles 协作与科研规则总索引（`rules/`）

> **目录定位**：本目录是 `Serialization_Handles` 项目全体参与者（赵磊、Gemini、Claude、GPT、雨潇）必须无条件遵守的**最高优先级活规则库**。  
> **扩展方式**：规则按 `序号_主题.md` 模块化独立成篇，后续新增规矩直接按序号往后追加（`05_...`、`06_...`）并登记在本索引表中。任何模型每次开启新会话或接单前，**必须先完整通读本目录全部文件**。

---

## 现行生效规则清单

| 编号 | 规则文件 | 核心约束一句话摘要 |
|---|---|---|
| **01** | [`01_roles_and_command_chain.md`](01_roles_and_command_chain.md) | **指挥链与会话目录**：赵磊总拍板；**Gemini 任总指挥拆单调度**；**GPT 负责底层算子+钩子编码及红队审核**（单一 `gpt/` 目录）；**Claude 只跑顶层 Shell 队列、统计制表与英文润色**（`claude/claude_01, 02...` 按序开会话）。 |
| **02** | [`02_anti_gpt_dogma_and_stateless_api.md`](02_anti_gpt_dogma_and_stateless_api.md) | **专治 GPT 两大恶习**：科研是动态探索不是签死合同，拒绝“必须事前写死规则再去验规则”的教条；认清 **LLM API 单次评测纯无状态（Stateless）** 的物理事实，严禁将其拟人化营造“能记住前文/黑盒串通”的无厘头假象。 |
| **03** | [`03_anti_claude_false_pessimism.md`](03_anti_claude_false_pessimism.md) | **专治 Claude 假消极病**：严禁一见非 100% 或下跌数字就“报丧”喊失败；科研中**讲清物理/机制根因的低数字往往是刻画作用边界的强正面证据**，Claude 只准报原始数据与样本事实，正负价值由赵磊与 Gemini 定性。 |
| **04** | [`04_github_commit_communication.md`](04_github_commit_communication.md) | **全链路 GitHub 提交沟通**：Gemini 派单、GPT 交核心算子代码与红队审校、Claude 跑 Shell 交批量结果与战报，**一律落盘入库并通过 GitHub Commit 传递留痕**（严禁加 `Co-Authored-By`，严禁越目录乱暂存）。 |
| **05** | [`05_operator_hook_routing_and_claude_isolation.md`](05_operator_hook_routing_and_claude_isolation.md) | **防 Opus 5.5 降级物理隔离铁律**：一切“算子+钩子”底层代码全权交 **GPT** 写并封装成 `.sh`；**Claude 上下文中绝不提、也绝不看算子/钩子代码，只运行顶层 Shell 脚本与处理评测结果**。 |

---

## 新增规则登记规范

1. 新增规则统一命名为 `NN_<english_slug>.md`（两位数字递增，如 `05_...`）。
2. 每份规则文件必须直击具体痛点，写清**禁止什么、必须怎么做、由谁裁决**，不写空洞套话。
3. 每次新增或修改规则，同步更新上方索引表并通过 GitHub 提交留痕。
