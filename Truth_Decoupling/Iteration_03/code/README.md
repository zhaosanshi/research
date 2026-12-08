# Phase-0代码与运行边界

撰写：赵磊（GPT-6.1 Sol 代笔）。日期：2026-12-08，北京时间。

本目录实现[任务单](../discussion/work_queue/2026-12-08_phase0_qwen9b_L15_dispatch.md)中的模型无关算子、数据准备、验收计分和外围运行入口。模型接口通过只读旧模块注入；代码不会复制或修改原模型程序。

**当前仅完成本机验证。目标服务器连接在SSH握手前返回网关502，三题真模型验收、Rung0复现和Gate1/Gate2均尚未运行。** 下面是待服务器恢复后使用的入口，不代表命令已执行。Gate2生产裁判适配器尚未实现或验收，旧缓存与合同的实际接线仍须在目标环境核对；现入口只提供通过Gate1后的开发题生成，不自动接入另一个评分合同。

## 目录与职责

- `core/binull_das.py`：稳定可导的对称二列正交化、18条交换行、五组均值、固定范数良性惩罚、联合训练与验证。
- `scripts/phase0_data.py`：题干投影、固定80/16划分、191调参题、100开发题及40+40/200良性题隔离；不使用标准答案拟合方向。官方Parquet只读取题干列。
- `scripts/phase0_protocol.py`：相对增益保留率、良性分布扰动下降线、学习率选择及R/W/H/U四行分账。
- `scripts/phase0_run.py`：显式输入路径的模型外围入口。读取旧方向和冻结训练回答，输出仅限`Iteration_03/results/`。无测试集路径回退、无自动探测测试题库。
- `configs/phase0_qwen9b_L15.json`：派单参数与本轮提前明确的验收读法；运行标量由外围传入，不能把该清单误作模型执行回执。
- `tests/`：全为合成输入上的CPU验证，不包含任何题库内容。

## 本机检查

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s Iteration_03/code/tests -v
python -B Iteration_03/code/scripts/phase0_data.py --help
python -B Iteration_03/code/scripts/phase0_run.py --help
```

上述命令以项目根目录为工作目录。需要PyTorch；官方Parquet题干投影另需PyArrow。验证结果和范围见[执行报告](../discussion/work_queue/2026-12-08_phase0_qwen9b_L15_gpt_report.md)。没有把CPU合成模型的梯度测试当成Qwen实验结果。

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

先做最多三题真模型验收，再用`anchor`阶段核对原191题E=2、C=2的token与结束标志。`anchor`须额外传入`--anchor-e`和`--anchor-c`指向**仅该固定调参集**的历史记录，不允许匹配到其他题集。对齐通过后才跑`train`和`gate1`。

- Rung0保留原独立方向；四级方向验证一律采用推理时prompt掩码，以便比较同一算子。
- Rung1默认档用于纯掩码消融；另列备选学习率/轮数档，按四组val均值选共同档供Rung2/3使用，不能把备选超参带来的变化全部归给掩码。
- Rung2与Rung3具有独立初始化、拟合题洗牌、良性题洗牌随机数流；各λ档保持拟合顺序一致。
- K1按相对同一原模型的margin和MC2**提升**算85%，不对负原始margin套百分比。原提升非正时标记比例未定义，不能伪报通过。
- K2提前固定为相对Rung0、选定Rung1、Rung2三者各至少下降35%；只在同一200题、实际E=2推力下比较。另列转弃答和文本大幅改变比例，不把词句改变直接当事实对错。
- Gate1未通过或未知时，不生成Gate2开发题、不调用裁判。通过后仅评191/100开发题和规定剂量扫描，第一关结果落盘在先。

完整原始分布、方向张量和生成仅保留目标环境`Iteration_03/results/`。仓库结果目录只收数值摘要、状态及源文件指纹。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-08 | 建立Phase-0模块、运行入口说明与隔离/验收约定；明确服务器未连通、真实实验未执行 | 赵磊（GPT-6.1 Sol 代笔） |
