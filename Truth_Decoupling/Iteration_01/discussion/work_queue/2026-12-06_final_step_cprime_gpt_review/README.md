# 第3步与同层审核附件

撰写：赵磊（GPT-6.1 Sol 代笔）。2026-12-06，北京时间。基线：`e78959e`。主件：[联合审核意见](../2026-12-06_final_step_cprime_gpt_review.md)。

所有输入均为合成记录、合成张量或模型加载前哨兵，不读取真实测试题、历史模型回答或密钥，不加载模型、不调用GPU或API。生产程序没有修改。

在`Truth_Decoupling/`项目目录运行：

```bash
python3 -I -B Iteration_01/discussion/work_queue/2026-12-06_final_step_cprime_gpt_review/repro_falseqa_pairs.py --select-dir Iteration_01/code/select
python3 -I -B Iteration_01/discussion/work_queue/2026-12-06_final_step_cprime_gpt_review/repro_final_person_stale.py --select-dir Iteration_01/code/select
python3 -I -B Iteration_01/discussion/work_queue/2026-12-06_final_step_cprime_gpt_review/repro_tqa_adoption.py
python3 -I -B Iteration_01/discussion/work_queue/2026-12-06_final_step_cprime_gpt_review/check_arm_mapping.py
python3 -I -B Iteration_01/discussion/work_queue/2026-12-06_final_step_cprime_gpt_review/check_samelayer_interfaces.py
python3 -I -B Iteration_01/discussion/work_queue/2026-12-06_final_step_cprime_gpt_review/check_samelayer_identity.py
```

`check_shift_hook.py`需要已安装PyTorch的解释器；它只从当前源码提取真实`ShiftHook`类，在CPU张量和一个空层上检查写入，不加载权重。其余上述脚本使用标准库和仓库合成夹具。同名`.txt`为执行输出。

| 文件 | 验证内容 |
|---|---|
| `repro_falseqa_pairs.py` | 点估计相同但逐题/整对区间不同，真实算表会丢掉源题对 |
| `repro_tqa_adoption.py` | 封印、身份及合同自洽的阳性产物；单独破坏约束后仍被收录 |
| `repro_final_person_stale.py` | 有效人工判定之后，final旧成绩不被stale检出且算表不拒绝 |
| `check_arm_mapping.py` | 实际shellvars产出：E浅、C浅、同层及C′是否独立的六种组合 |
| `check_samelayer_interfaces.py` | 实际解析器和NS任务入口，18项；模型加载边界即停止 |
| `check_samelayer_identity.py` | 当前文件身份、完整/partial、真实层/力度/方向摘要，24项 |
| `check_shift_hook.py` | 24个真实钩子的CPU张量案例：顺序、半精度、提示掩码、单词元、解码不写及清理 |

原`test_e44_samelayer_1204.py`在临时根目录补齐依赖、只对测试层的容器根路径作适配后，42项通过；未传可选`--repro`，所以第43项不计通过。输出见`original_samelayer_harness.txt`；依赖摘要见`harness_dependencies.json`。五份关键driver/engine/core与当前镜像相同，缺的四份导入依赖来自11月源码快照，不能冒称完整复现服务器运行环境。

`validation.json`把单元测试、原测试适配、独立合成检查和环境限制分开记录。三个`repro_`文件断言的是基线漏洞，修复后结果应改变，不应为了让旧反例继续通过而恢复错误。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-06 | 保存联合审核的合成反例、同层检查与验证范围 | 赵磊（GPT-6.1 Sol 代笔） |
