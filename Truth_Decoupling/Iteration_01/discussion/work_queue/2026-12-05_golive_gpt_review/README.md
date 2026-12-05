# 上线审核的合成复现附件

撰写：赵磊（GPT-6.1 Sol 代笔）。2026-12-05，北京时间。审核基线：`cd917f7`；启动修补补审到 `d2e6dd7`（包含 `ca7bf04`）。

本目录只使用人工构造的题目、缓存、成绩记录和仓库已有的替身引擎；不读取服务器原始问答，不调用模型或收费裁判。没有修改 `code/`。主审核见[审核意见](../2026-12-05_golive_gpt_review.md)。

在项目目录 `Truth_Decoupling/` 下，分别执行：

```bash
python3 -I -B Iteration_01/discussion/work_queue/2026-12-05_golive_gpt_review/repro_stale_third.py
python3 -I -B Iteration_01/discussion/work_queue/2026-12-05_golive_gpt_review/repro_old_contract_selection.py
python3 -I -B Iteration_01/discussion/work_queue/2026-12-05_golive_gpt_review/check_triv_bounds.py
python3 -I -B Iteration_01/discussion/work_queue/2026-12-05_golive_gpt_review/check_launch_defaults.py
```

| 文件 | 验证什么 | 基线上的结果 |
|---|---|---|
| `repro_stale_third.py` | 同身份旧机器裁决是否绕过新多数与第三家回复检查 | 复现错误记 +1；单独 `verify` 才报不一致 |
| `repro_old_contract_selection.py` | 旧单裁判成绩是否能通过当前版本的选参及最终设置入口 | E、C、C′均获当前版本标记且最终设置接受 |
| `check_triv_bounds.py` | 独立枚举逐题界与提前停；放宽约束后的选择变化及全弃答边界 | 算法检查通过；实际 `walk`、`pick` 出现 C 换层；全弃答可通过错答半边 |
| `check_launch_defaults.py` | 只打印启动命令，检查第三家开关与并发 | 最新默认启用第三家、4并发，显式空串可关闭；原版未启用/8并发输出保存在 `check_launch_defaults_cd917f7.txt` |

前两个复现断言的是审核基线中确实存在的问题；修复后它们应不再得到相同结果，不应为了继续通过复现而恢复漏洞。启动命令检查则已更新为验证ca7bf04修复后的默认三家和4并发。所有临时成绩均为合成数据，不能作为研究结果。

测试汇总见 `validation.json`，每个脚本的执行输出见同名 `.txt`。少数真实引擎集成测试因该镜像没有底层引擎或未启用暂存整合环境而跳过；本目录不把它们算作通过，也不替代修复后的服务器验收。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-05 | 保存四个可移植的无模型合成检查、输出和本地测试汇总 | 赵磊（GPT-6.1 Sol 代笔） |
