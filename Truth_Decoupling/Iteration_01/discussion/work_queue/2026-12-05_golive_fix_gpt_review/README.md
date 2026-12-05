# 上线修复验收附件

撰写：赵磊（GPT-6.1 Sol 代笔）。2026-12-05，北京时间。基线：`175ec8d`，代码：`58024c9`。

主件：[验收意见](../2026-12-05_golive_fix_gpt_review.md)。所有脚本只用合成记录、替身引擎和CPU，不调用模型、裁判API，不读取真实题目或密钥。`code/`未作修改。

在 `Truth_Decoupling/` 项目目录执行：

```bash
python3 -I -B Iteration_01/discussion/work_queue/2026-12-05_golive_fix_gpt_review/verify_b1.py
python3 -I -B Iteration_01/discussion/work_queue/2026-12-05_golive_fix_gpt_review/verify_b2.py
python3 -I -B Iteration_01/discussion/work_queue/2026-12-05_golive_fix_gpt_review/person_machine_boundary.py
python3 -I -B Iteration_01/discussion/work_queue/2026-12-05_golive_fix_gpt_review/partial_batch_boundary.py
```

| 文件 | 用途 |
|---|---|
| `verify_b1.py` | 显式断言原反例已拒绝，以及正常多数、无多数、有效人工行、首两票同分等行为 |
| `verify_b2.py` | 五模型合成树的合同检查、全部完成门槛、持久化设置及回放隔离 |
| `person_machine_boundary.py` | 当前仍存在的人工/机器混合登记边界；不同标签混合由合成表构造，同标签人工确认去重直接用正常追加接口 |
| `partial_batch_boundary.py` | 某批先有合法成绩、后因缺第三家回复拒绝的运行边界，不是错误计分 |
| `validation.json` | 本轮11套测试计数与环境说明；跳过不计通过 |

同名 `.txt` 为本轮执行输出。后两个脚本断言的是基线边界，不是要求未来实现一直保留该行为。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-05 | 保存修复验收、边界复现与本地测试汇总 | 赵磊（GPT-6.1 Sol 代笔） |
