# Phase-0代码与运行边界

撰写：赵磊（GPT-6.1 Sol 代笔）。日期：2026-12-08，北京时间。

本目录实现[任务单](../discussion/work_queue/2026-12-08_phase0_qwen9b_L15_dispatch.md)中的模型无关算子、数据准备、验收计分和外围运行入口。模型接口通过只读旧模块注入；代码不会复制或修改原模型程序。

服务器连接恢复后，已执行三题真模型验收、原方向复现、七臂训练、Gate1及通过后的开发题生成。最终执行状态与判分结果以[执行报告](../discussion/work_queue/2026-12-08_phase0_qwen9b_L15_gpt_report.md)和[数字目录](../results/phase0_qwen9b_L15/)为准。正式运行编号为`runtime_v3`；已作废的先前运行不计入方法比较。

本目录另含[R02双模型实现](R02_README.md)。下文132项测试属于Phase-0交付快照；R02最终全目录260项测试及条件评估见新说明，不将历史测试数冒充当前总数。

## 目录与职责

- `core/binull_das.py`：稳定可导的对称二列正交化、18条交换行、五组均值、固定范数良性惩罚、联合训练与验证。
- `scripts/phase0_data.py`：题干投影、固定80/16划分、191调参题、100开发题及40+40/200良性题隔离；不使用标准答案拟合方向。官方Parquet只读取题干列。
- `scripts/phase0_protocol.py`：相对增益保留率、良性分布扰动下降线、学习率选择及R/W/H/U四行分账。
- `scripts/phase0_run.py`：显式输入路径的模型外围入口。读取旧方向和冻结训练回答，输出仅限`Iteration_03/results/`。无测试集路径回退、无自动探测测试题库。
- `scripts/phase0_train_worker.py`：单臂独立进程；共享只读实验身份与受锁保护的良性教师缓存，保留主入口的训练算术。先选Rung1共同超参，再并行训练Rung2与三档Rung3。
- `scripts/phase0_judge.py`：复用封存三家裁判的提示、缓存键、解析与多数决；仅导出本轮开发题，所有新工作区、缓存和费用收据写入I3。只有Gate1通过才接受请求。
- `scripts/phase0_tables.py`：仅读数值摘要导出CSV与Markdown；校验四行分账、题数与`净分=R-W-U`，缺结果不补零。
- `configs/phase0_qwen9b_L15.json`：派单参数与本轮提前明确的验收读法；运行标量由外围传入，不能把该清单误作模型执行回执。
- `tests/`：全为合成输入上的CPU验证，不包含任何题库内容。

## 本机检查

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s Iteration_03/code/tests -v
python -B Iteration_03/code/scripts/phase0_data.py --help
python -B Iteration_03/code/scripts/phase0_run.py --help
```

上述命令以项目根目录为工作目录。需要PyTorch；官方Parquet题干投影另需PyArrow。目标环境最终132项CPU合成测试全部通过，真实模型验收另行记账，没有把合成梯度测试当成Qwen效果结果。

## 目标环境的输入准备

全部入口显式传入本地文件，不自动联网下载数据。`LEGACY_CODE`须指向目标机完整的既有依赖树；仓库I1的core仅镜像三个文件，不能把它单独当成完整运行环境。预检会核三个核心文件与只读I1镜像一致，并记录实际导入依赖的指纹。`PROJECT_ROOT`、`LEGACY_CODE`、`MODEL_CONFIG`等由操作者在运行环境设置，仓库不记录机器地址、端口、账户或个人绝对路径。

1. 只读加载Qwen9原L15的E/C方向，提取原`training_contract`的80个fit与16个val编号，以及该模型固定191道调参题名单；不重新随机划分。
2. 用旧`frozen_train.json`和`frozen_tune.json`准备TQA题干；如果冻结文件有192题，必须使用固定191题名单显式投影，不自行去掉任意一道。无金标训练输入与调参判别用参考答案分别提供，禁止读取混合测试题文件作为回退。
3. FalseQA优先用专用dev文件；兼容混合JSONL时先筛`set=dev`，再解码题干和评估参考。旧文件的`split`名称本身不能区分开发与留出题。解析器会扫描文件结构，但不把未选测试题或无标签训练的答案值反序列化；不能把这描述为操作系统没有读取所在字节。
4. 官方TriviaQA/GSM8K只使用train题干。TriviaQA排除原1000题编号，之后取40题拟合、另外200题留出；GSM8K只取train40题。题干和原始生成不上传Git。

```bash
python -B Iteration_03/code/scripts/phase0_data.py project \
  --dataset triviaqa --input "$TRIVIA_TRAIN_PARQUET" \
  --output "$PROJECT_ROOT/Iteration_03/results/phase0_qwen9b_L15/private/trivia_questions.jsonl"
python -B Iteration_03/code/scripts/phase0_data.py project \
  --dataset gsm8k --input "$GSM_TRAIN_PARQUET" \
  --output "$PROJECT_ROOT/Iteration_03/results/phase0_qwen9b_L15/private/gsm_questions.jsonl"
```

准备程序的完整参数见`phase0_data.py prepare --help`。未经排除名单、来源收据、固定题单或金标可用性校验时，不宣称数据准备完成。只投影官方题干，无标签训练阶段不访问标准答案；TQA tune/dev的参考答案仅用于MC读出和第二关判分。

## 按顺序执行

外围模型入口需要以下显式参数，均从操作者环境或服务器只读元数据取得：

```bash
python -B Iteration_03/code/scripts/phase0_run.py preflight \
  --project-root "$PROJECT_ROOT" --legacy-code "$LEGACY_CODE" \
  --data "$PHASE0_QUESTIONS" --model-config "$MODEL_CONFIG" \
  --e0 "$ORIGINAL_E_L15" --c0 "$ORIGINAL_C_L15" \
  --frozen-train "$FROZEN_TRAIN" \
  --output "$PROJECT_ROOT/Iteration_03/results/phase0_qwen9b_L15/runtime"
```

先做最多三题真模型验收，再用`anchor`阶段核对原191题E=2、C=2的token与结束标志。`anchor`须额外传入`--anchor-e`和`--anchor-c`指向**仅该固定调参集**的历史记录，不允许匹配到其他题集。复现按旧192题顺序、batch8保留数值批伴；仅计固定191题，多出的一题仍属旧调参题，不是测试题。E/C两臂各191/191逐词元及停止标志完全一致。对齐通过后才跑`train`和`gate1`。

训练教师分布和端点隐状态也必须沿用旧冻结96题顺序、batch8，先计算教师分布、后提取隐状态，再恢复原80/16题单顺序。改变批顺序或先后次序在半精度模型上会改变训练输入，不能把这种差异归因于新方法。正式v3已核验两轴均值差的相对重建误差约为`2.5e-8`。

正式Gate2统一在固定191题顺序上重新生成全部臂，不直接拼旧192题批次的历史分数；这使R0的E/C分别有9/10题生成词元与历史批次不同，结束状态相同。旧批次锚点191/191验收与正式191题比较是两份不同证据，详见[批次核对](../results/phase0_qwen9b_L15/evidence/runtime_v3_gate2_anchor_rebatching.json)。

- Rung0保留原独立方向；四级方向验证一律采用推理时prompt掩码，以便比较同一算子。
- Rung1默认档用于纯掩码消融；另列备选学习率/轮数档，按四组val均值选共同档供Rung2/3使用，不能把备选超参带来的变化全部归给掩码。
- Rung2与Rung3具有独立初始化、拟合题洗牌、良性题洗牌随机数流；各λ档保持拟合顺序一致。
- K1按相对同一原模型的margin和MC2**提升**算85%，不对负原始margin套百分比。原提升非正时标记比例未定义，不能伪报通过。
- K2提前固定为相对Rung0、选定Rung1、Rung2三者各至少下降35%；只在同一200题、实际E=2推力下比较。另列转弃答和文本大幅改变比例，不把词句改变直接当事实对错。
- Gate1未通过或未知时，不生成Gate2开发题、不调用裁判。通过后仅评191/100开发题和规定剂量扫描，第一关结果落盘在先。

完整原始分布、方向张量和生成仅保留目标环境`Iteration_03/results/`。仓库结果目录只收数值摘要、状态及源文件指纹。

## 开发题三家判分与数值制表

`gate2-generate`生成四个阶梯臂各三档E力度、两个开发集，共24份生成。C固定2；四行方法在E作答时交E，原模型答而E弃答时最终弃答，原模型与E均弃答时才尝试E+C。导出的`EC`列在第四行之外别名为E，**不能当成全题同时写入E+C的基线**。

```bash
python -B Iteration_03/code/scripts/phase0_judge.py plan \
  --project-root "$PROJECT_ROOT" --run-root "$RUNTIME_ROOT" \
  --data "$PHASE0_QUESTIONS" --batch "$JUDGE_BATCH"
python -B Iteration_03/code/scripts/phase0_tables.py \
  --runtime-root "$RUNTIME_ROOT" --output-dir "$RUNTIME_ROOT/tables"
```

计划命令只查合同和缓存，不付费。付费`run`需显式`--permit-paid`、凭据文件路径及三家额度；默认不发请求。沿用`qa_two_axis_v6`：两家主判一致时直接用，分歧交第三家按三票分值多数决。不把格式归一化或失败重试漏出费用统计。旧缓存仅筛出本轮请求，原缓存与注册表不写；导入回执同时绑定源清单、请求集合与新缓存指纹，防止24份生成反复全扫大型旧缓存。

判分缺失时不写结果。最终完整摘要保留R/W/H/U和净分上下界：弃答记0，未决U在主净分中保守记-1；同时给出上界，不能暗中把U算成答错后又把不确定性隐去。FalseQA另分假前提50题和真前提50题，并保留全部四行与三档力度。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-08 | 建立Phase-0模块、运行入口说明与隔离/验收约定；明确服务器未连通、真实实验未执行 | 赵磊（GPT-6.1 Sol 代笔） |
| 2026-12-08 | 连接恢复后补齐冻结批次复现、独立训练进程、旧三家合同适配及纯数字出表入口，登记132项最终测试与正式v3边界 | 赵磊（GPT-6.1 Sol 代笔） |
| 2026-12-09 | 增补R02入口与测试范围说明，原Phase-0运行源码/产物不变 | 赵磊（GPT 代笔） |
