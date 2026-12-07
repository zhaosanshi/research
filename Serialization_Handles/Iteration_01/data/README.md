# Iteration_01 / data

存放 `Iteration_01` 真实下游任务评测输入集、Schema 定义以及双自动裁判 + 双人盲审（Human Audit）标注记录。

## 任务矩阵规划
1. **推理与格式竞争集（Reasoning-to-JSON）**：多步数学/逻辑推理（如 `GSM8K` 子集）直出严格 JSON Schema；
2. **长文复杂嵌套抽取集（Nested Document Extraction）**：非结构化段落到多级嵌套 JSON 抽取；
3. **原生函数调用困难集（Native Tool-Calling）**：基于模型原生工具接口的 `BFCL` 自然格式易错子集；
4. **人工盲审裁决表（`human_audit/`）**：雨潇参与的双人独立盲审表、分歧日志与最终裁决 CSV。
