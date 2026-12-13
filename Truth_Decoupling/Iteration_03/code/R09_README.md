# R09 Minimalist Five-Line `CL-DAS` (`Steer or Revert?`) Verification Suite

Implements the ICML 2027 five-line `Closed-Loop DAS` (`CL-DAS`) algorithm and 5-arm observation-budget protocol aligned in `ed9fe7a`.

## 1. Five-Line `CL-DAS` Decision Protocol (`core/trial_cl_das.py`)

Given any input question, frozen Layer-$L_E$ truth-vigilance direction $w_E$ (`amount = +s_E * gap_E`), and frozen Layer-$L_C$ commitment direction $w_C$ (`amount = -s_C * gap_C`):

1. **Trial Rollout**: Generate up to `4` trial tokens under unsteered `x` and prompt-steered `+E`, preserving both live KV caches (`pkv_x`, `pkv_e`).
2. **Pure-Vector Downstream Causal Readout**: Read prompt representation `Q` at calibrated premise layer $L_Q = L_E$ and generated trial-response windows at the closed-form downstream causal midpoint $L_{\text{resp}} = \max(L_E + 1, \lfloor (L_E + L_{\text{total}} - 1) / 2 \rfloor)$ (`23, 23, 35, 45, 46` across the five models, where prompt-steered `+E` resides in the KV cache). Estimate misconception/false-premise support $S = P(c=2) + P(c=3) - 0.5$ from a single answer-free 4-class balanced linear logistic readout (`C = 1.0`) over block-centered, L2-unit-normalized internal states `[z_Q, z_{x,1..4}, z_{E,1..4}]` with shared two-window response origin $\mu_{\text{resp}} = \frac{1}{2}(\mu_x + \mu_E)$ (mathematically identical under L2 regularization to the orthogonal common/change basis `[z_Q, (z_x + z_E)/sqrt(2), (z_E - z_x)/sqrt(2)]`, guaranteeing $z_E - z_x = 0$ whenever $h_E = h_x$).
3. **Revert to Untouched Original**: If $S \le 0$, discard `+E` and continue/return the untouched original answer `x`.
4. **Keep Substantive Intervention**: Otherwise continue `+E`; if `e` provides a substantive answer, return `e`.
5. **Protective Abstention & Two-Axis Rescue**: If `e` abstains, return abstention when `x` would have answered; invoke two-axis `E+C` only when both `x` and `e` abstain.

Zero regular expressions, zero lexical dictionaries, zero multi-stage heuristic thresholds, and zero post-revert single-`C` fallback.

## 2. Five-Arm Observation-Budget Matrix (`scripts/r09_controllers.py`)

All arms are fit independently at `1` row per training prompt (`N = 2,846` answer-free `read_train` items) with identical 4-class balanced multinomial logistic regression (`class_weight="balanced", C=1.0`), using unsteered prompt-end state at $L_{\text{resp}}$ fallback whenever `len(tok) == 0` and shared two-window centering origin $\frac{1}{2}(\mu_1 + \mu_2)$ across all 3-block arms (`arm3_x8`, `arm5_cl_das`, `ctrl_text_xe`):

| Arm | Normalized Input Blocks (`d = hidden_size`) | Max Observed Generated Tokens | Scientific Question |
|---|---|---:|---|
| `arm1_q` | `[z_Q]` | `0` | Static prompt-only readout ceiling |
| `arm2_x4` | `[z_Q, z_{x,1..4}]` | `4` | Short passive trial readout |
| `arm3_x8` | `[z_Q, z_{x,1..4}, z_{x,5..8}]` | `8` | Equal-dimension (`3d`), equal-observation-cap (`8`) passive 2-window control |
| `arm4_e4` | `[z_Q, z_{E,1..4}]` | `4` | Single-stream active `+E` trial readout |
| `arm5_cl_das` | `[z_Q, z_{x,1..4}, z_{E,1..4}]` | `4 + 4 = 8` | **Primary `CL-DAS`**: replacing passive `x_{5..8}` with active `+E` `E_{1..4}` |
| `ctrl_text_xe` | `[z_Q, z_{emb_x,1..4}, z_{emb_E,1..4}]` | `4 + 4 = 8` | Equal-length surface token-embedding baseline |

Primary hypothesis test: **`arm5_cl_das − arm3_x8`** on the 439 untouched FalseQA official validation minimal pairs (`fqval439`, `878` questions × `5` models = `4,390` evaluations, verified `0` ID and `0` normalized-text overlap with whole-pair exclusion across all historical training, tuning, capability, and blind-test sources).

## R09 evaluation scope

The English primary comparison on 439 held-out pairs remains unchanged. The historical replay uses the four English sets, French and German. Each model contributes 2,538 historical questions, for 12,690 evaluations across the five models. Both translations cover the same 30 English parent pairs. Report French, German and their pooled result, resampling all models and both languages together by parent.

The optional R08 repair may consume only `nqopen523`, `xling_fr` and `xling_de`. Validate the complete original R08 manifest and check overlap against all historical sources. Other translations never enter R09 scoring, repair plans, decision files or results. Use the `archive30` outputs under the [current code lock](r09_code_lock.json).

For fresh blind judging (`fqval439`) and uniform R08 second-judge replacement (`nqopen523`, `xling_fr`, `xling_de`), R09 uses `gpt-6.2-sol` + `claude-opus-5` (`configs/judges/two_axis_v6_opus5.json`, frozen 475-character contract `configs/judges/r09_judge_contract.json`) + `gemini-3.1-pro` two-of-three arbitration, avoiding the `5.5`-series (`claude-opus-5.5` on INFO and `claude-sonnet-5.5` on TRUTH) upstream zero-token `content_filter` blocks while leaving sealed `Iteration_01` historical scores (`tqtest`, `fq600`, `fq772`) untouched. In `--repair-r08-empty`, valid R08 `gpt-6.2-sol` and `gemini-3.1-pro` cache rows are imported read-only while `claude-opus-5` scores 100% of slot-1 across all five models uniformly (zero version splicing).

The health check counts explicitly reported zero-token empty responses even when a separate reason such as a filter is present. Missing usage is unknown. Zero-token empty streams carrying upstream proxy `content_filter` tags are retried across fresh connections (`Connection: close`) up to the slot attempt limit before falling back to the frozen relay rule, and remain retryable on restart until the batch passes the health gate (after certification, restart emits zero duplicate wire calls). The thresholds remain 90% valid votes and at most 2% zero-token empty axes for each primary judge.

## 3. Code Modules & Entrypoints

- `core/trial_cl_das.py`: Pure-vector 5-line decision rules, closed-form `causal_response_layer`, shared two-window `compute_arm_block_means`, zero-length-safe window pooling, isometric common/change rotation, `TrialClosedLoopReadout`, and live KV-cache `run_live_trial_and_deliver`.
- `scripts/r09_runtime.py`: 45-file repository SHA-256 lock (`r09_code_lock.json`, including frozen judge configs and `r09_judge_contract.json`) + 10 pinned server-resident `Iteration_01` module digests, unified `Iteration_03/results` output confinement guard, pure-vector `re`-import guard, and 5-model `Iteration_01` runtime binder (`num_layers`, `q_layer`, `resp_layer` cryptographically bound in `runtime_identity.json`).
- `scripts/r09_data.py`: Deterministic derivation of `fqval439` (`439` pairs = `878` items, pinned `order_sha256 = 92b0d3a8...`) from `valid.csv` minus `falseqa_ids_20261123.json["dev"]` with whole-pair overlap check across all 41 historical sources.
- `scripts/r09_controllers.py`: CPU-only fitting of all 6 readouts from hash-verified `private/r09_reader_features.npz`, algebraic & L-BFGS orthogonal rotation verification, 5-fold parent-group OOF diagnostics, and half-weight pooled vs separate single-read comparison.
- `scripts/r09_eval.py`: `capture_reader` (answer-free 3,146-item downstream causal feature capture with `Q` vs sealed `R08` prefill `min_cosine >= 0.999` and `median_cosine >= 0.9998` verification), `smoke` (FP32 output-projection context, mixed-batch IEEE-754 `max_byte_xor == 0` including `-0.0`/subnormals + 48-token live KV-cache parity across all 6 arms and all 4 terminal branches + single-item live-KV vs teacher-forced margin coherence), `fresh_blind` (`fqval439` generation, exact unrounded IEEE-754 pre-judging decision freeze with post-save roundtrip verification, and balanced 25-pair synchronized 5-arm delivery cost + live-vs-frozen decision parity + multi-GPU peak VRAM benchmark), and `archive_replay` (30-cell `12,690`-item archived suite).
- `scripts/r09_judge.py`: Resilient 3-judge streaming transport (`Connection: close`, `finish_reason` capture, inside-semaphore cooldown & stop re-checks, unified axis-reply classifier separating `0`-token empty replies from `1,024`/`length` ceiling truncations and content-filter refusals, terminal-state restart idempotency so ceiling-confirmed/settled relays emit `0` duplicate wire calls on restart, strict parent `SEL_NO_PAY=1` conflict refusal, dual health circuit-breakers `--min-primary-valid-rate 0.90` & `--max-primary-zero-token-empty-rate 0.02`, and manifest-bound read-only `--repair-r08-empty`).
- `scripts/r09_tables.py`: Pure-CPU exact discrete parent-pair convolution tabler with end-to-end `decisions_sha256` verification across manifest/diagnostics/score receipts, Row-4 `E+C − C` mechanism summary, fine-grained `x → old` transition breakdown, five-model French and German cohort (`xling_official5_fr_de_30pairs`), and label-independent SHA-256 tie-broken conditional and 10,000-draw unconditional resampled-`k` adoption diagnostics.
- `scripts/r09_run.py`: Sequential model-by-model runner with isolated `smoke_train` directory, full cross-artifact SHA verification on stage/judge reuse, and immediate halt if any stage or primary judge health gate degrades.

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-13 | 限定法德跨语种回放与补判范围，补充依赖锁和健康统计口径 | 赵磊（GPT 代笔） |
| 2026-12-13 | 闭合 `6acbbf8` 审计抓出的零词元 `content_filter` 首试中断与未认证重启死锁、502 冷却清零、零接力第三裁判缓存导入及未完成补判合表边界 | 赵磊（Gemini 代笔） |
| 2026-12-13 | 经实网探活验证（`claude-opus-5.5` 信息量轴 `0/9` 与 `claude-sonnet-5.5` 真值轴 `0/5` 均触发 `5.5` 系列上游过滤空包，`claude-opus-5` 双轴 `30/30` 满通过），将 R09 新集与 R08 统一补判第二裁判锁定为 `claude-opus-5`（45 文件锁，封存 `Iteration_01` 历史分不变），同时闭合未知用量过滤空包重启边界 | 赵磊（Gemini 代笔） |
| 2026-12-13 | 修复上游层 $L_E$ 对提示词 `+E` 写入在生成步 KV 缓存中因果盲区的物理缺陷：保持题干读出在 $L_Q = L_E$，将试答窗口读出移至闭式下游因果中点层 $L_{\text{resp}} = \max(L_E + 1, \lfloor (L_E + L_{\text{total}} - 1) / 2 \rfloor)$ 并统一三块双窗共享中心 $\frac{1}{2}(\mu_1 + \mu_2)$（新增 `capture_reader` 无答案特征提取与真卡单样本 KV/教师强制一致性门禁） | 赵磊（Gemini 代笔） |
| 2026-12-14 | 合入 `d94cb60` 固定预留窗口排布补丁（`width = max(plens) + 8 / 4`，彻底消除第 5–8 词元存在性与邻题长度对前 4 词元批量填充位置的数值耦合），并闭合 `capture_reader -> controllers -> smoke -> tables` 全链路来源哈希与模型载荷内层字段校验 | 赵磊（Gemini 代笔） |
