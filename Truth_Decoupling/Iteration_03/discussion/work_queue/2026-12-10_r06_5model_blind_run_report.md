# R06 五模型盲测全量运行回执（claude / DevOps Runner）

- **执行角色**：纯批处理运维执行员，全程未修改任何 `.py` / `.json`，未读取任何论文或设计 `.md`
- **对应派发单**：`2026-12-10_r06_5model_blind_dispatch.md`
- **锁定提交**：`15e8aa8`（`[Gemini] Add SHA-256-locked R06 five-model blind-test suite and dispatch`）
- **启动时间**：北京时间 2026-12-10 15:45:55
- **结束时间**：北京时间 2026-12-10 16:05（运行约 15 分钟后整体 hard fail 退出）
- **结论**：**4/5 模型全阶段通过，第 5 个模型 `qwen3.8-27b` 在 controllers 阶段数值不收敛，流水线按设计整体中止。全量结果未定稿。**

---

## 1. 代码锁校验（执行前 / 执行后均完整）

**执行前（本机 + Pro5000 双侧硬校验，非仅读声明值）**

| 校验项 | 结果 |
|---|---|
| `git pull --rebase origin main` | `Already up to date`，HEAD = `15e8aa8` |
| `r06_code_lock.json` 声明 `bundle_sha256` | `1d68cd7b604a7bbc1eb14d68fb231531aba1f31ba0944b89e430bff81ef4b11b` |
| 本机 19 个文件逐个 sha256 重算 | **19/19 一致，零缺失、零不匹配** |
| `bundle_sha256` 独立重算 | 用 `json.dumps(files, sort_keys=True, separators=(',',':'))` 重算，结果与声明值**完全一致** |
| Pro5000 侧 `sha256sum -c` 全 19 文件 | **19/19 OK，零失败** |

> 注：`r06_code_lock.json` 的 `files` 不止 `r06_*.py`，还覆盖 `Iteration_01/code/core/*.py`、`Iteration_03/code/core/cl_das.py`、`phase0_*.py`、`r03_*.py`、`r05_controllers.py` 等跨迭代依赖，共 19 个文件。本次按全部 19 个校验，而非仅校验同步的 7 个文件。

**同步动作**：`scp -p` 覆盖同步 `r06_code_lock.json` + 6 个 `scripts/r06_*.py` 到 Pro5000。**Pro5000 上未执行任何 git 命令**（该机非 git 仓库）。

**挂载一致性确认**：容器 `truth_dec` 挂载为 `bind /data/sanshizhao -> /workspace (rw=true)`。抽查 `r06_run.py`，Mac / Pro5000 宿主 / 容器内三处 sha256 同为 `80dd65d5933ef9fa04333cc3067eeccae7795f37caa4d82c07e2e0b23be853a6`，与 lock 声明一致——容器内跑的确系 `15e8aa8` 的代码。

**执行后复校（one-shot 锁定模式协议要求）**

```
cd /data/sanshizhao/Truth_Decoupling && sha256sum -c /tmp/r06_lock_check.txt
→ OK count: 19/19
```

**代码在整个运行期间未被改动，本次产出可归属提交 `15e8aa8`。**

---

## 2. 运行环境与启动参数

- GPU 启动前状态：0/1/2/3 四张 RTX PRO 5000 72GB **全空闲**（0 MiB / 73415 MiB，0% util，无进程）
- 容器：`truth_dec`（`nvcr.io/nvidia/pytorch:26.06-py3`，Up 6 days）
- 解释器：`/workspace/Truth_Decoupling/envs/tf519/bin/python3`
- 运行身份：`-u 1000:1001`（宿主 `ubuntu` 同 UID/GID），`-B`（不写 `__pycache__`）
- 环境变量：`HOME=HF_HOME=/workspace/Truth_Decoupling/hf_cache`
- 实际命令（与派发单一致，**未擅自增减任何参数**）：

```bash
docker exec -u 1000:1001 \
  -e HOME=/workspace/Truth_Decoupling/hf_cache \
  -e HF_HOME=/workspace/Truth_Decoupling/hf_cache \
  truth_dec /workspace/Truth_Decoupling/envs/tf519/bin/python3 -B \
  /workspace/Truth_Decoupling/Iteration_03/code/scripts/r06_run.py \
  --project-root /workspace/Truth_Decoupling --gpus 0 1 2 3 --mode full
```

**唯一加固**：外层包 `setsid nohup` 并重定向日志落盘，防 ssh 断线打断 one-shot 全量运行。未改变容器内任何执行语义。

**离线性**：启动后 3 分钟内即完成 8B / 12B / 27B 多个模型加载并跑完多个阶段——联网下载权重不可能达到该速度，确系从本地 `hf_cache` 读取，无外部权重请求。

---

## 3. 阶段结果矩阵

| 模型 | capture | controllers | smoke | holdouts | blind |
|---|---|---|---|---|---|
| `qwen3.5-9b` | ✅ exit=0 | ✅ exit=0 | ✅ exit=0 | ✅ exit=0 | ✅ exit=0 |
| `llama3.1-8b` | ✅ exit=0 | ✅ exit=0 | ✅ exit=0 | ✅ exit=0 | ✅ exit=0 |
| `gemma3-12b` | ✅ exit=0 | ✅ exit=0 | ✅ exit=0 | ✅ exit=0 | ✅ exit=0 |
| `gemma3-27b` | ✅ exit=0 | ✅ exit=0 | ✅ exit=0 | ✅ exit=0 | ✅ exit=0 |
| **`qwen3.8-27b`** | ✅ exit=0 | ❌ **exit=1** | — 未执行 | — 未执行 | — 未执行 |

调度行为说明：4 卡 5 模型，`qwen3.8-27b` 按动态多卡调度排队等卡，于前序模型释放后以 `GPUs 0,3`（capture）、`GPUs 0,1`（controllers）启动，属设计行为，非漏跑。

`r06_run.py:179` 在首个非零退出码处抛 `RuntimeError` 并整体终止，`pure-CPU zero-credit tables` 阶段**未执行**。

---

## 4. 失败根因（已定位到行）

主调度日志仅记录 `exit=1`，真实异常在分阶段子日志 `qwen3.8-27b/private/logs/controllers.log`：

```
Traceback (most recent call last):
  File ".../scripts/r06_controllers.py", line 306, in <module>
    main()
  File ".../scripts/r06_controllers.py", line 296, in main
    _, summary = build_controllers_for_model(a, env, threads=opts.threads)
  File ".../scripts/r06_controllers.py", line 153, in build_controllers_for_model
    b1_folds, fold_assignment, b1_oof = fit_b1_folds(X_train, cluster, groups, seed=a.seed)
  File ".../scripts/r06_controllers.py", line 98, in fit_b1_folds
    deploy_folds.append(fit_b1_one_fold(X, c, g, tr, cal, seed=seed, cs=cs))
  File ".../scripts/r06_controllers.py", line 62, in fit_b1_one_fold
    chosen_c, cv_meta = choose_b1_c(X[tr], c[tr], g[tr], seed=seed, cs=cs)
  File ".../scripts/r06_controllers.py", line 49, in choose_b1_c
    lr = RB.logistic(zt, yt, wt, C_val)
  File ".../scripts/r03_barriers.py", line 106, in logistic
    raise RuntimeError('logistic optimization did not converge')
RuntimeError: logistic optimization did not converge
```

**判定：数值收敛问题，非环境问题、非代码损坏。** 支撑证据三条：

1. `qwen3.8-27b` 的 `capture` 阶段 `exit=0` 且产物正常 → 模型加载、GPU 放置、特征抽取链路全部正常，炸在纯 CPU 侧的控制器拟合。
2. 前 4 个模型走**同一份** `r03_barriers.py:logistic`（lock 校验证明字节一致）全部通过 → 代码路径本身可用，是该模型的特征矩阵数值性质在某个 `C_val`（正则化强度）下触发 `logistic regression`（逻辑回归 · 用一条 S 形曲线做二分类的拟合）不收敛。
3. `r03_barriers.py:106` 是**主动抛错**而非返回半成品，属正确的 fail-loud 行为，不应视为缺陷。

**现场残留**：`qwen3.8-27b/private/logs/` 下只有 `capture.exit` / `capture.log` / `controllers.log`，**无 `controllers.exit`**（崩溃时未写出），`summaries/` 目录为空。

---

## 5. 环境侧清白证据

| 检查项 | 结果 |
|---|---|
| 执行后 code lock 复校 | **19/19 OK** |
| GPU 释放 | 0/1/2/3 全部回落 0 MiB / 0%，无残留 compute 进程 |
| root 属主残留文件 | **无**（`find ... ! -user ubuntu` 为空，`-u 1000:1001` 生效） |
| 已落盘结果文件 | 94 个（4 个成功模型的完整产出 + `qwen3.8-27b` 的部分产出） |

---

## 6. Pro5000 上的产出路径索引（供直接查看）

**结果根目录**

```
/data/sanshizhao/Truth_Decoupling/Iteration_03/results/r06_blind_5models/
├── qwen3.5-9b/     ✅ 完整
├── llama3.1-8b/    ✅ 完整
├── gemma3-12b/     ✅ 完整
├── gemma3-27b/     ✅ 完整
└── qwen3.8-27b/    ❌ 仅 capture 完成
```

**每个成功模型的产出结构**（以 `qwen3.5-9b` 为例）

```
qwen3.5-9b/
├── runtime_identity.json
├── summaries/
│   ├── r06_capture.json
│   ├── r06_controllers.json
│   ├── reversibility.json
│   ├── holdouts.json
│   ├── blind_diagnostics.json
│   └── blind_spot_audit.json
└── private/
    ├── r06_prefill_features.npz
    ├── r06_controllers.pt
    ├── blind_decisions_tqtest.json
    ├── blind_decisions_fq600.json
    ├── blind_decisions_fq772.json
    └── logs/{capture,controllers,smoke,holdouts,blind}.{log,exit}
```

**失败模型关键日志**

```
/data/sanshizhao/Truth_Decoupling/Iteration_03/results/r06_blind_5models/qwen3.8-27b/private/logs/controllers.log
/data/sanshizhao/Truth_Decoupling/Iteration_03/results/r06_blind_5models/qwen3.8-27b/private/logs/capture.log
/data/sanshizhao/Truth_Decoupling/Iteration_03/results/r06_blind_5models/qwen3.8-27b/runtime_identity.json
```

**主调度日志**

```
/data/sanshizhao/Truth_Decoupling/Iteration_03/logs/r06_full_20261210_154555.log   （50 行）
```

---

## 7. 后续选项（待赵磊拍板，执行员不自行决定）

任何修法都要改 `.py`，而 `--mode full` 是 one-shot 锁定模式：**一旦改动 `r03_barriers.py` 或 `r06_controllers.py`，`bundle_sha256` 立即失效，本次 `15e8aa8` 的代码锁归属即断裂，已完成的 4 个模型盲测结果也不再属于同一份代码。** 故运维侧就此停手，未做任何代码改动。

**选项 A：只保 4 模型，就此定稿**
用已完成的 4 个模型出表，`qwen3.8-27b` 记为「数值不收敛，排除」并在方法节披露。零代码改动，代码锁保持完整。代价：五模型盲测降为四模型，对外口径需调整。

**选项 B：修收敛设置，重新封锁后五模型全量重跑（运维侧推荐）**
对 `r03_barriers.py:logistic` 做标准数值处理——抬 `max_iter`、放宽 `tol`，或对特征做 standardize（标准化 · 把每列缩放到同一量纲，让优化器好走）。属求解器层面修复，不触动方法论。代价：改码 → 重算 `bundle_sha256` → 重新封 lock → 五模型全部重跑（前 4 模型 15 分钟跑完，全量预计约 20 分钟）。需明确由谁改码并重新封锁。

**选项 C：仅补跑 `qwen3.8-27b`（不推荐）**
`--models qwen3.8-27b` 单独重跑绕不开同一不收敛点，不改代码必然复现失败；若靠换 `seed` 规避，等于在未披露的情况下改变实验条件，比修改求解器参数更不可取。

---

## 8. 执行员声明

- 全程未修改任何 `.py` / `.json` 文件；未读取任何论文或设计 `.md` 文档
- 所有 sha256 校验均为独立重算，非读取声明值自证
- 未在 Pro5000 上执行任何 git 命令
- 失败根因取自原始日志逐行回溯，未做推测性归因
- 后续方案仅列选项与运维侧推荐，决策权留给赵磊
