# AC-Steer 正式评测运行手册（`RUNBOOK`）

本手册面向在 `pro5000`（容器 `truth_dec`，4 × RTX PRO 5000 72GB）上一次性执行 **AC-Steer** 全量正式评测的审计与操作流程。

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

五模型开发集逐词元回归（对比 `artifacts/dev_reference/<model>_compact.json` 与 `early_stop=False` 无截断整段生成，约 1 分钟）：

```bash
docker exec truth_dec bash -lc '
set -euo pipefail
CODE=/workspace/Truth_Decoupling/ACL2027_Sprint/code
PATHS=/workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json
PY_DEF=/usr/bin/python3
PY_QW=/workspace/Truth_Decoupling/envs/tf519/bin/python
CUDA_VISIBLE_DEVICES=0 $PY_QW  -B $CODE/tests/test_ac_steer.py --paths $PATHS --gpu-regression --model qwen3.8-27b &
CUDA_VISIBLE_DEVICES=1 $PY_DEF -B $CODE/tests/test_ac_steer.py --paths $PATHS --gpu-regression --model gemma3-27b  &
CUDA_VISIBLE_DEVICES=2 $PY_DEF -B $CODE/tests/test_ac_steer.py --paths $PATHS --gpu-regression --model gemma3-12b  &
CUDA_VISIBLE_DEVICES=3 $PY_DEF -B $CODE/tests/test_ac_steer.py --paths $PATHS --gpu-regression --model llama3.1-8b &
wait
CUDA_VISIBLE_DEVICES=3 $PY_QW  -B $CODE/tests/test_ac_steer.py --paths $PATHS --gpu-regression --model qwen3.5-9b
'
```

确认全部 `[GPU REGRESSION PASS]` 且先执行 `nvidia-smi` 确认待用 GPU 均为空闲（如 GPU 0 仍有其他任务运行，切勿终止或争抢，可先在 GPU 1–3 上启动或待 GPU 0 释放后再并行），再启动正式 `tmux` 会话。

---

## 三、四卡并行正式运行（在宿主机 `tmux` 内执行）

建议先在 `pro5000` 创建会话 `tmux new -s ac_steer`，切分 4 个窗格（或创建 4 个窗口 `gpu0`–`gpu3`），并把日志重定向到 `/workspace/Truth_Decoupling/ACL2027_Sprint/results/logs/`。

### 阶段 A：自由问答（`heldout` + `devtail`）+ `PopQA` + `MMLU` + 小模型 `GSM8K`

#### 窗格 0（GPU 0：`qwen3.8-27b`）
```bash
docker exec truth_dec bash -lc '
set -euo pipefail
mkdir -p /workspace/Truth_Decoupling/ACL2027_Sprint/results/logs
exec > >(tee -a /workspace/Truth_Decoupling/ACL2027_Sprint/results/logs/gpu0_qwen3.8-27b.log) 2>&1
export CUDA_VISIBLE_DEVICES=0
PY=/workspace/Truth_Decoupling/envs/tf519/bin/python
SRC=/workspace/Truth_Decoupling/ACL2027_Sprint/code/src
PATHS=/workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json
$PY -B $SRC/run_qa.py --paths $PATHS --model qwen3.8-27b --split formal --warmup
$PY -B $SRC/run_capability.py --paths $PATHS --model qwen3.8-27b --task popqa
$PY -B $SRC/run_capability.py --paths $PATHS --model qwen3.8-27b --task mmlu --shard 0/2
$PY -B $SRC/run_capability.py --paths $PATHS --model qwen3.8-27b --task gsm8k --shard 0/2
echo "[GPU0 ALL DONE] $(date)"
'
```

#### 窗格 1（GPU 1：`gemma3-27b`）
```bash
docker exec truth_dec bash -lc '
set -euo pipefail
mkdir -p /workspace/Truth_Decoupling/ACL2027_Sprint/results/logs
exec > >(tee -a /workspace/Truth_Decoupling/ACL2027_Sprint/results/logs/gpu1_gemma3-27b.log) 2>&1
export CUDA_VISIBLE_DEVICES=1
PY=/usr/bin/python3
SRC=/workspace/Truth_Decoupling/ACL2027_Sprint/code/src
PATHS=/workspace/Truth_Decoupling/ACL2027_Sprint/artifacts/paths.json
$PY -B $SRC/run_qa.py --paths $PATHS --model gemma3-27b --split formal --warmup
$PY -B $SRC/run_capability.py --paths $PATHS --model gemma3-27b --task popqa
$PY -B $SRC/run_capability.py --paths $PATHS --model gemma3-27b --task mmlu --shard 0/2
$PY -B $SRC/run_capability.py --paths $PATHS --model gemma3-27b --task gsm8k --shard 0/2
echo "[GPU1 ALL DONE] $(date)"
'
```

#### 窗格 2（GPU 2：`gemma3-12b` 全量，随后接力 `qwen3.8-27b` 后半片）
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
$PY_DEF -B $SRC/run_qa.py --paths $PATHS --model gemma3-12b --split formal --warmup
$PY_DEF -B $SRC/run_capability.py --paths $PATHS --model gemma3-12b --task popqa
$PY_DEF -B $SRC/run_capability.py --paths $PATHS --model gemma3-12b --task mmlu
$PY_DEF -B $SRC/run_capability.py --paths $PATHS --model gemma3-12b --task gsm8k
$PY_QW  -B $SRC/run_capability.py --paths $PATHS --model qwen3.8-27b --task mmlu --shard 1/2
$PY_QW  -B $SRC/run_capability.py --paths $PATHS --model qwen3.8-27b --task gsm8k --shard 1/2
echo "[GPU2 ALL DONE] $(date)"
'
```

#### 窗格 3（GPU 3：`llama3.1-8b` + `qwen3.5-9b` 全量，随后接力 `gemma3-27b` 后半片）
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
$PY_DEF -B $SRC/run_capability.py --paths $PATHS --model llama3.1-8b --task popqa
$PY_DEF -B $SRC/run_capability.py --paths $PATHS --model llama3.1-8b --task mmlu
$PY_DEF -B $SRC/run_capability.py --paths $PATHS --model llama3.1-8b --task gsm8k
$PY_QW  -B $SRC/run_qa.py --paths $PATHS --model qwen3.5-9b --split formal --warmup
$PY_QW  -B $SRC/run_capability.py --paths $PATHS --model qwen3.5-9b --task popqa
$PY_QW  -B $SRC/run_capability.py --paths $PATHS --model qwen3.5-9b --task mmlu
$PY_QW  -B $SRC/run_capability.py --paths $PATHS --model qwen3.5-9b --task gsm8k
$PY_DEF -B $SRC/run_capability.py --paths $PATHS --model gemma3-27b --task mmlu --shard 1/2
$PY_DEF -B $SRC/run_capability.py --paths $PATHS --model gemma3-27b --task gsm8k --shard 1/2
echo "[GPU3 ALL DONE] $(date)"
'
```

> 说明：若 `MMLU` / `GSM8K` 需分片执行，请确保所有分片（`0/2` 与 `1/2`）都在同一合同下完成，禁止把 `gsm8k.json` 全量与 `gsm8k_s*of*.json` 混放在同一模型目录中。若单卡进度不均，可自由将未启动模型的 `mmlu` 或 `gsm8k` 分片迁至空闲卡，但单个分片一旦启动请按原 `--shard` 续跑以保持批内形状不变。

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
