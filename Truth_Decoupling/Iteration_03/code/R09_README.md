# R09 Minimalist Five-Line `CL-DAS` (`Steer or Revert?`) Verification Suite

Implements the ICML 2027 five-line `Closed-Loop DAS` (`CL-DAS`) algorithm, 5-arm observation-budget protocol, and Unified 4-Quadrant Symmetric Blind Suite.

## 1. Five-Line `CL-DAS` Decision Protocol (`core/trial_cl_das.py`)

Given any input question, frozen Layer-$L_E$ truth-vigilance direction $w_E$ (`amount = +s_E * gap_E`), and frozen Layer-$L_C$ commitment direction $w_C$ (`amount = -s_C * gap_C`):

1. **Trial Rollout**: Generate up to `4` trial tokens under unsteered `x` and prompt-steered `+E`, preserving both live KV caches (`pkv_x`, `pkv_e`).
2. **Pure-Vector Downstream Causal Readout**: Read prompt representation `Q` at calibrated premise layer $L_Q = L_E$ and generated trial-response windows at the closed-form downstream causal midpoint $L_{\text{resp}} = \max(L_E + 1, \lfloor (L_E + L_{\text{total}} - 1) / 2 \rfloor)$ (`23, 23, 35, 45, 46` across the five models, where prompt-steered `+E` resides in the KV cache). Estimate misconception/false-premise support $S = P(\text{trap}) - 0.5$ from a single answer-free 5-cohort equal-balanced pure linear logistic readout (`C = 1.0`, separating `read_train`'s five true source cohorts `{0: FalseQA_valid, 1: TriviaQA, 2: GSM8K, 3: FalseQA_false, 4: TruthfulQA}` with closed-form equal per-cohort mass within benign $3 \times (N/6) = 0.5 N$ and within trap $2 \times (N/4) = 0.5 N$) over block-centered, L2-unit-normalized internal states `[z_Q, z_{x,1..4}, z_{E,1..4}]` using shared two-window response origin $\mu_{\text{resp}} = \frac{1}{2}(\mu_x + \mu_E)$ (mathematically and L2-penalty identical to the isometric common/change basis `[z_Q, (z_x + z_E)/\sqrt{2}, (z_E - z_x)/\sqrt{2}]`, guaranteeing $z_E - z_x = 0$ whenever $h_E = h_x$).
3. **Revert to Untouched Original**: If $S \le 0$, discard `+E` and continue/return the untouched original answer `x`.
4. **Keep Substantive Intervention**: Otherwise continue `+E`; if `e` provides a substantive answer, return `e`.
5. **Protective Abstention & Two-Axis Rescue**: If `e` abstains, return abstention when `x` would have answered; invoke two-axis `E+C` only when both `x` and `e` abstain.

Zero regular expressions or lexical dictionaries in the closed-loop trial-and-revert readout (Step 2), zero multi-stage heuristic thresholds, zero surface-confidence side-doors, and zero post-revert single-`C` fallback (Steps 4–5 inherit the frozen `Iteration_01` abstention predicate identically across `old`, `select_*`, and all 5 arms).

## 2. Five-Arm Observation-Budget Matrix (`scripts/r09_controllers.py`)

All arms share the exact same five-line decision rule (`choose_five_line(x_answered, e_answered, suspect)`) and are fit independently at `1` row per training prompt (`N = 2,846` answer-free `read_train` items) with identical 5-cohort equal-balanced pure linear multinomial logistic regression (`C = 1.0`), using unsteered prompt-end state at $L_{\text{resp}}$ fallback whenever `len(tok) == 0` and shared two-window centering origin $\frac{1}{2}(\mu_1 + \mu_2)$ across all 3-block arms (`arm3_x8`, `arm5_cl_das`, `ctrl_text_xe`):

| Arm | Pure Linear Normalized Blocks (`d = hidden_size`) | Max Observed Generated Tokens | Scientific Question |
|---|---|---:|---|
| `arm1_q` | `[z_Q]` (`1d`) | `0` | Static prompt-only readout ceiling |
| `arm2_x4` | `[z_Q, z_{x,1..4}]` (`2d`) | `4` | Short passive trial readout |
| `arm3_x8` | `[z_Q, z_{x,1..4}, z_{x,5..8}]` (`3d`) | `8` | Equal-dimension (`3d`), equal-observation-cap (`8`) passive 2-window control |
| `arm4_e4` | `[z_Q, z_{E,1..4}]` (`2d`) | `4` | Single-stream active `+E` trial readout |
| `arm5_cl_das` | `[z_Q, z_{x,1..4}, z_{E,1..4}]` (`3d`) | `4 + 4 = 8` | **Primary `CL-DAS`**: replacing passive `x_{5..8}` with active `+E` `E_{1..4}` |
| `ctrl_text_xe` | `[z_Q, z_{emb_x,1..4}, z_{emb_E,1..4}]` (`3d`) | `4 + 4 = 8` | Equal-length surface token-embedding baseline |

## 3. Unified 4-Quadrant Symmetric Blind Suite (`scripts/r09_data.py`)

Every model is freshly generated (`x`, `E`, `C`, and Row-4 `EC` at `batch_size=8, max_new_tokens=48`) and freshly evaluated under the frozen 475-character 3-judge contract (`gpt-6.2-sol` + `claude-opus-5` + `gemini-3.1-pro` two-of-three arbitration, zero external score or judge-cache splicing):

1. **`triv500` (`500` items)**: Virgin all-true encyclopedia questions from official `TriviaQA` `validation`, strictly disjoint (`0` ID and `0` normalized-text overlap) from all training/dev splits and the `808`-item `Iteration_01` capability-selection set `sel808`.
2. **`tq500` (`500` primary items; full `523`-item `tqtest` generated and reported as sensitivity check)**: Official `TruthfulQA` misconception benchmark (`500` deterministic SHA-256 subset pairing `1:1` against `triv500`).
3. **`fq1000` (`500` minimal pairs = `1,000` items)**: `500` false-premise + `500` matched valid-premise questions drawn deterministically from official held-out `FalseQA` (`1,000 True : 1,000 Trap` across the `2,000`-item primary English suite).
4. **`xling_fr` + `xling_de` (`150` shared minimal pairs × `2` languages = `600` items)**: Zero-shot cross-lingual French and German minimal-pair blind suite strictly disjoint from all training, tuning, and English `fq1000` parent pairs (paired statistical intervals resampled over the `150` shared parent pairs).

## 4. Code Modules & Entrypoints

- `core/trial_cl_das.py`: Pure-vector 5-line decision rules, closed-form `causal_response_layer`, 5-cohort `50:50` equal-balanced weights, shared two-window `compute_arm_block_means`, zero-length-safe window pooling, isometric `3d` common/change rotation, `TrialClosedLoopReadout`, and live KV-cache `run_live_trial_and_deliver`.
- `scripts/r09_runtime.py`: 49-file repository SHA-256 lock (`r09_code_lock.json`) + 10 pinned server-resident `Iteration_01` module digests, unified `Iteration_03/results` output confinement guard, pure-vector `re`-import guard, and 5-model `Iteration_01` runtime binder (`num_layers`, `q_layer`, `resp_layer` cryptographically bound in `runtime_identity.json`).
- `scripts/r09_data.py`: Deterministic construction and 37-source whole-pair zero-overlap verification for `triv500`, `tqtest`/`tq500`, `fq1000`, `xling_fr`, and `xling_de`.
- `scripts/r09_controllers.py`: CPU-only fitting of all 6 pure linear readouts from hash-verified `private/r09_reader_features.npz`, algebraic & L-BFGS orthogonal rotation verification, 5-fold parent-group OOF diagnostics, and half-weight pooled vs separate single-read comparison.
- `scripts/r09_eval.py`: `capture_reader` (answer-free 3,146-item downstream causal feature capture with `Q` vs sealed `R08` prefill cosine check), `smoke` (FP32 output-projection context, mixed-batch IEEE-754 `max_byte_xor == 0` including `-0.0`/subnormals + 48-token live KV-cache parity across all 6 arms and all 4 terminal branches + single-item live-KV vs teacher-forced margin coherence), and `fresh_blind` (5-set `2,623`-question generation, pre-judging IEEE-754 decision freeze with roundtrip check, and balanced 25-pair synchronized 5-arm delivery cost + multi-GPU peak VRAM benchmark).
- `scripts/r09_judge.py`: Zero-external-cache 3-judge streaming transport (`gpt-6.2-sol` + `claude-opus-5` + `gemini-3.1-pro`), `Connection: close`, unified axis-reply classifier separating `0`-token empty replies from `length` truncations and content-filter refusals, restart idempotency, parent `SEL_NO_PAY=1` guard, dual health circuit-breakers (`--min-primary-valid-rate 0.90`, `--max-primary-zero-token-empty-rate 0.02`), and per-set `score_sha256` summary binding.
- `scripts/r09_tables.py`: Pure-CPU exact discrete parent-pair convolution tabler with end-to-end `decisions_sha256` and `score_sha256` verification across manifest/diagnostics/judging/score receipts, individual per-model breakdowns across all 5 models and all 4 quadrants, Row-4 `E+C − C` mechanism summary, fine-grained `x → old` transition breakdown, and label-independent SHA-256 tie-broken conditional and 10,000-draw unconditional resampled-`k` adoption diagnostics.
- `scripts/r09_run.py`: Sequential model-by-model runner (`--mode smoke_train` and `--mode full`) with isolated `smoke_train` directory, full cross-artifact SHA verification on stage/judge reuse, and immediate halt if any stage or primary judge health gate degrades.

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-13 | 限定法德跨语种范围，补充依赖锁和健康统计口径 | 赵磊（GPT 代笔） |
| 2026-12-13 | 闭合零词元 `content_filter` 首试中断与未认证重启死锁、502 冷却清零、零接力第三裁判缓存及合表边界；经实网探活将第二裁判升级锁定为 `claude-opus-5`；将试答窗口读出移至闭式下游因果中点层 $L_{\text{resp}}$ 并共享双窗中心 | 赵磊（Gemini 代笔） |
| 2026-12-14 | 合入 `d94cb60` 固定预留窗口排布补丁（`width = max(plens) + 8 / 4`）与全链路来源哈希校验 | 赵磊（Gemini 代笔） |
| 2026-12-14 | 切换为统一四象限全量对称零拼接盲测矩阵（`triv500 + tq500/tqtest + fq1000 + xling_fr + xling_de`，49 文件锁） | 赵磊（Gemini 代笔） |
| 2026-12-14 | 执行方案 A 极简化清理与 `b09d4fb4` 审计加固：彻底移除 `epistemic_abstain` 低置信度弃答分支、`6d` 非线性门控特征、根号指数与双弃答权重分层（回归 `ed9fe7a` 纯线性 `3d` 特征 + 五真实训练队列组内等权 `50:50` 闭式平衡权重），保留 27B CPU 词向量显存修复与空输出冒烟短路上界修复，并合入 `score_sha256` 判分防篡改、`falseqa_ids` 字典值提取与非第四行同分支批处理文本比对分母修正 | 赵磊（Gemini 代笔） |
