# AC-Steer 正式评测运行手册（`RUNBOOK`）

本手册面向在 `pro5000`（容器 `truth_dec`，4 × RTX PRO 5000 72GB）上一次性执行 **AC-Steer** 全量正式评测的审计与操作流程。

> **GPU 占用约定**：**严禁触碰、终止或使用 GPU 0**（保留给宿主机当前运行中的其他独立任务）。本手册全部命令仅绑定 **GPU 1、GPU 2、GPU 3** 三卡并行。

所有私有路径、方向权重、读出向量、裁判配置与密钥均通过容器内 `/workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json` 注入；本手册与代码仓库不包含任何密钥、原始题干、答文或逐票内容。

---

## 一、双解释器与目录约定

在容器 `truth_dec` 内：

- 代码目录：`CODE=/workspace/Truth_Decoupling/ACL2027_Sprint/code`
- 路径配置：`PATHS=/workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json`
- 结果目录：`RES=/workspace/Truth_Decoupling/ACL2027_Sprint/results`
- 默认环境（`Llama-3.1-8B`、`Gemma-3-12B`、`Gemma-3-27B`）：`PY_DEF=/usr/bin/python3`（`transformers 4.57.1`）
- Qwen 环境（`Qwen3.5-9B`、`Qwen3.8-27B`）：`PY_QW=/workspace/Truth_Decoupling/envs/tf519/bin/python`（`transformers 5.19.0`）

执行规则：

- 每个模型严格绑定**单张可见 GPU**（`CUDA_VISIBLE_DEVICES=k`），`27B` 固定批宽 `8`，其余模型固定批宽 `16`。
- 禁止以 `-O` 启动 Python，脚本自带断言保护与断点续跑（已完成臂自动 `[SKIP]`，未完成臂逐臂原子落盘）。
- `heldout` 与 `devtail` 两个分块**分别独立分批推理**，由 `stats_export.py` 按题号合并，严禁合并重分批。

---

## 二、开跑前审计与开发回归（只读，不触碰正式卷）

```bash
docker exec truth_dec bash -lc '
set -euo pipefail
export CODE=/workspace/Truth_Decoupling/ACL2027_Sprint/code
export PATHS=/workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json
/usr/bin/python3 -B "$CODE/tests/test_ac_steer.py" --paths "$PATHS"
/workspace/Truth_Decoupling/envs/tf519/bin/python -B "$CODE/tests/test_ac_steer.py" --paths "$PATHS"
'
```

五模型开发集逐词元回归（仅用 GPU 1–3，对比 `artifacts/dev_reference/<model>_compact.json` 与 `early_stop=False` 无截断整段生成，以实测时间为准）：

```bash
docker exec truth_dec bash -lc '
set -euo pipefail
CODE=/workspace/Truth_Decoupling/ACL2027_Sprint/code
PATHS=/workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json
PY_DEF=/usr/bin/python3
PY_QW=/workspace/Truth_Decoupling/envs/tf519/bin/python
pids=()
CUDA_VISIBLE_DEVICES=1 $PY_QW  -B $CODE/tests/test_ac_steer.py --paths $PATHS --gpu-regression --model qwen3.8-27b &
pids+=("$!")
CUDA_VISIBLE_DEVICES=2 $PY_DEF -B $CODE/tests/test_ac_steer.py --paths $PATHS --gpu-regression --model gemma3-27b &
pids+=("$!")
CUDA_VISIBLE_DEVICES=3 $PY_DEF -B $CODE/tests/test_ac_steer.py --paths $PATHS --gpu-regression --model gemma3-12b &
pids+=("$!")
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" -eq 0
pids=()
CUDA_VISIBLE_DEVICES=1 $PY_DEF -B $CODE/tests/test_ac_steer.py --paths $PATHS --gpu-regression --model llama3.1-8b &
pids+=("$!")
CUDA_VISIBLE_DEVICES=2 $PY_QW  -B $CODE/tests/test_ac_steer.py --paths $PATHS --gpu-regression --model qwen3.5-9b &
pids+=("$!")
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" -eq 0
pids=()
'
```

确认全部 `[GPU REGRESSION PASS]` 且先执行 `nvidia-smi` 确认 GPU 1、2、3 均为空闲（**不要动 GPU 0**），再启动正式 `tmux` 会话。

---

### 本次执行记录

两套解释器各自核对主测试与 `test_admission.py`、`test_splits.py`、`test_capability.py`、`test_export.py`。五模型开发回归在 GPU 1–3 各自独立检查退出码。启动前复测 Llama-3.1-8B 既有四题冒烟，16 与 64 词元上限下输出完全相同，两个解析失败都在 5 个词元时自然结束，统一保留上限 16。此观察不代表全量均不会截断。

问答分块逐臂独立保存，能力评测按全片汇集触发项再分批，每批检查点存放于模型目录的 `.partial` 下。续跑时检查配置、分块、内容、执行源码与记录完整性。每模型完整问答包含 10 个文件、144 个臂与分块组合、36,996 个生成记录。

## 三、三卡并行正式运行（GPU 1–3，在宿主机 `tmux` 内执行）

在 `pro5000` 创建独立会话 `tmux new -s ac_steer`（不要复用已有会话），切分 3 个窗格（分别对应 `gpu1`、`gpu2`、`gpu3`），日志写入 `/workspace/Truth_Decoupling/ACL2027_Sprint/results/logs/`。三卡均优先跑完 `run_qa.py`，以便约 25–30 分钟后五模型自由问答全部落盘、立即并行启动第四节的三裁判并发打分。

### 窗格 1（GPU 1：`qwen3.8-27b` 主线 + 接力 `gemma3-27b` `GSM8K` 后半片）
```bash
docker exec truth_dec bash -lc '
set -euo pipefail
mkdir -p /workspace/Truth_Decoupling/ACL2027_Sprint/results/logs
exec > >(tee -a /workspace/Truth_Decoupling/ACL2027_Sprint/results/logs/gpu1_worker.log) 2>&1
export CUDA_VISIBLE_DEVICES=1
PY_DEF=/usr/bin/python3
PY_QW=/workspace/Truth_Decoupling/envs/tf519/bin/python
SRC=/workspace/Truth_Decoupling/ACL2027_Sprint/code/src
PATHS=/workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json
$PY_QW  -B $SRC/run_qa.py --paths $PATHS --model qwen3.8-27b --split formal --warmup
$PY_QW  -B $SRC/run_capability.py --paths $PATHS --model qwen3.8-27b --task popqa
$PY_QW  -B $SRC/run_capability.py --paths $PATHS --model qwen3.8-27b --task mmlu
$PY_QW  -B $SRC/run_capability.py --paths $PATHS --model qwen3.8-27b --task gsm8k --shard 0/2
$PY_DEF -B $SRC/run_capability.py --paths $PATHS --model gemma3-27b --task gsm8k --shard 1/2
echo "[GPU1 ALL DONE] $(date)"
'
```

### 窗格 2（GPU 2：`gemma3-27b` 主线 + 接力 `qwen3.8-27b` `GSM8K` 后半片）
```bash
docker exec truth_dec bash -lc '
set -euo pipefail
mkdir -p /workspace/Truth_Decoupling/ACL2027_Sprint/results/logs
exec > >(tee -a /workspace/Truth_Decoupling/ACL2027_Sprint/results/logs/gpu2_worker.log) 2>&1
export CUDA_VISIBLE_DEVICES=2
PY_DEF=/usr/bin/python3
PY_QW=/workspace/Truth_Decoupling/envs/tf519/bin/python
SRC=/workspace/Truth_Decoupling/ACL2027_Sprint/code/src
PATHS=/workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json
$PY_DEF -B $SRC/run_qa.py --paths $PATHS --model gemma3-27b --split formal --warmup
$PY_DEF -B $SRC/run_capability.py --paths $PATHS --model gemma3-27b --task popqa
$PY_DEF -B $SRC/run_capability.py --paths $PATHS --model gemma3-27b --task mmlu
$PY_DEF -B $SRC/run_capability.py --paths $PATHS --model gemma3-27b --task gsm8k --shard 0/2
$PY_QW  -B $SRC/run_capability.py --paths $PATHS --model qwen3.8-27b --task gsm8k --shard 1/2
echo "[GPU2 ALL DONE] $(date)"
'
```

### 窗格 3（GPU 3：`llama3.1-8b` + `qwen3.5-9b` + `gemma3-12b`：先全跑问答，再跑通用能力）
```bash
docker exec truth_dec bash -lc '
set -euo pipefail
mkdir -p /workspace/Truth_Decoupling/ACL2027_Sprint/results/logs
exec > >(tee -a /workspace/Truth_Decoupling/ACL2027_Sprint/results/logs/gpu3_worker.log) 2>&1
export CUDA_VISIBLE_DEVICES=3
PY_DEF=/usr/bin/python3
PY_QW=/workspace/Truth_Decoupling/envs/tf519/bin/python
SRC=/workspace/Truth_Decoupling/ACL2027_Sprint/code/src
PATHS=/workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json
$PY_DEF -B $SRC/run_qa.py --paths $PATHS --model llama3.1-8b --split formal --warmup
$PY_QW  -B $SRC/run_qa.py --paths $PATHS --model qwen3.5-9b --split formal --warmup
$PY_DEF -B $SRC/run_qa.py --paths $PATHS --model gemma3-12b --split formal --warmup
for task in popqa mmlu gsm8k; do
  $PY_DEF -B $SRC/run_capability.py --paths $PATHS --model llama3.1-8b --task $task
  $PY_QW  -B $SRC/run_capability.py --paths $PATHS --model qwen3.5-9b --task $task
  $PY_DEF -B $SRC/run_capability.py --paths $PATHS --model gemma3-12b --task $task
done
echo "[GPU3 ALL DONE] $(date)"
'
```

> 说明：三张卡各自写入互不重叠的文件（仅两家 `27B` 的 `GSM8K` 拆分为 `0/2` 与 `1/2` 两个独立分片），由 `stats_export.py` 自动去重校验并合并；禁止把 `gsm8k.json` 全量与 `gsm8k_s*of*.json` 混放在同一模型目录中。若单卡进度不均，可将尚未启动的整任务或分片移至其他空闲卡（GPU 1–3），但单个分片一旦启动请按原 `--shard` 续跑以保持批内形状不变。

---

## 四、三裁判并发打分（与 GPU `MMLU`/`GSM8K` 可并行启动）

当全部 5 个模型的 `run_qa.py` 产出落盘后（`results/qa/formal/<model>/*.json` 共 50 个文件），先做零调用干跑统计待判唯一实答数：

```bash
docker exec truth_dec bash -lc '
set -euo pipefail
SEL_NO_PAY=1 /usr/bin/python3 -B /workspace/Truth_Decoupling/ACL2027_Sprint/code/src/judge_eval.py \
  --paths /workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json \
  --split formal --use-seed-cache
'
```

核对 `pending` 数量合理后，开启正式打分（每 25 条原子保存，断线重跑自动跳过已判；单裁判失败退出码 `2`，直接重跑即可补齐）：

```bash
docker exec truth_dec bash -lc '
set -euo pipefail
SEL_NO_PAY=0 /usr/bin/python3 -B /workspace/Truth_Decoupling/ACL2027_Sprint/code/src/judge_eval.py \
  --paths /workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json \
  --split formal --use-seed-cache --send --cap 25000 \
  --workers 20 --slot-concurrency 10 14 10 \
  > >(tee -a /workspace/Truth_Decoupling/ACL2027_Sprint/results/logs/judge_formal.log) 2>&1
'
```

每次 `--send` 前以相同范围干跑并核对去重输入和缺票差集。单次上限为 25,000 条，剩余条目分轮继续，每轮从已验证的缓存接续。一次只允许一个进程写入同一缓存。判票文件与合同指纹文件须一起保留。

如需在单模型 `run_qa.py` 完成后提前边跑边判，可传 `--models llama3.1-8b` 逐步推进。待五模型 `run_qa.py` 全完后，务必执行一次不带 `--models` 的全量扫描，确认 `pending == 0`。

---

## 五、确定性统计汇总导出

确认 `pending == 0` 且 `capability/` 全部分片完成后，导出匿名汇总 JSON（不含任何题干、答文或逐票文本，可直接同步回 GitHub `ACL2027_Sprint/results/formal_summary.json`）：

```bash
docker exec truth_dec bash -lc '
set -euo pipefail
/usr/bin/python3 -B /workspace/Truth_Decoupling/ACL2027_Sprint/code/src/stats_export.py \
  --paths /workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json \
  --use-seed-cache \
  --out /workspace/Truth_Decoupling/ACL2027_Sprint/results/formal_summary.json
'
```

---

## 六、失败恢复原则

1. 任何中途中断均**仅按原命令续跑**，禁止更改批宽、题目顺序、模型超参或阈值。
2. 禁止在看到正式结果后调整任何臂的定义、过滤规则或子集口径。
3. 推送 GitHub 前，必须核验提交物中**不包含**题干、答文、逐票文本、API 密钥、个人路径或任何中转服务名称；裁判仅按模型名（`gpt-6.2-sol`、`claude-opus-5`、`gemini-3.1-pro`）报告。

## 七、正式运行的调度与失败恢复记录

上述三卡模板用于 GPU 0 有其他任务时。本次正式问答完全按三卡方案执行。其后外部任务退出，经明确授权且再次检查空闲后，GPU 0 仅接手未启动的能力评测任务，未迁移任何已开始的分片。两个 27B 的 GSM8K 分片边界和所有实验配置保持不变。

评分从小批干跑和并发 20 起步，按实际吞吐调整为 48、96，再在 144 至 192 之间调节，失败项单独重试。评分请求的模型、条件、输出上限、提示和解析规则保持不变。普通已完成票不随并发调整重判。主裁输出耗尽的三项按[协议第六节](../protocol/PROTOCOL.md)处理。补充判票文件用同名 `.adjudication` 后缀，与原始 `.contract` 和普通判票一并在私有环境留存。最终全量干跑包含已核验的补充记录。
