# R09 Incremental Code Audit Request: Downstream Causal Response Readout & Shared Two-Window Origin Fix

- **Date (Beijing Time)**: 2026-12-14
- **Author**: 赵磊（Gemini 代笔）
- **Status**: Pre-execution incremental fix for GPT independent code audit (`0` `r09_*` result directories on `pro5000`; ready for clean 5-model `--mode full --judge-paid` execution from scratch upon signoff)
- **Frozen Code Lock**: `Iteration_03/code/r09_code_lock.json` (`45` repository files + `10` pinned server `Iteration_01` modules, `bundle_sha256 = 2058dce33c63a9c195cba791b12e924fdbed5f64159c4121c173fcf3a7425fa0`)

---

## 1. Physical Bug Found in Readout Layer Geometry

Inspection of the `44a86588…` trial-response readout on answer-free `read_train` (`N = 2,846`) and archived `R08` trajectories exposed two coupled physical/algebraic defects when reading generated trial responses at `e_layer`:

1. **Upstream KV-Cache Causal Blindness at `e_layer`**:
   - Prompt-only `+E` steering attaches `ClosedLoopAddHook` via `register_forward_hook` to the **output** of `layer(e_layer)` strictly on prompt content positions (`cstart .. plen - 1`).
   - Because every pre-norm Transformer layer computes its attention `K, V` projections from its **layer input**, `past_key_values[0 .. e_layer]` contain **zero `+E` perturbation**. Only downstream layers `e_layer + 1 .. num_layers - 1` store `+E` in the prompt KV cache during trial generation (`t = 1 .. 4`).
   - Consequently, reading generated trial tokens at `e_layer` observed **literally zero internal `+E` causal shift** whenever the first 4 greedy token IDs did not flip (`tok_e[:4] == tok_x[:4]`, which holds on `57.2%` of prompts — old `r09_eval.py:173-174` even short-circuited `elif ge4 == gx4: e14[idx] = x14[idx].copy()`), and on the remaining `42.8%` only ran the unsteered bottom half of the network on surface token embeddings.
2. **Artificial Non-Zero Difference Under Separate Response-Window Centering**:
   - Old `fit_arm_state` centered `x14` by $\mu_x = \mathbb{E}[h_x]$ and `e14` by $\mu_E = \mathbb{E}[h_E]$ separately ($\mu_E \ne \mu_x$).
   - Even when the two response windows were identical ($h_E = h_x$), separate centering yielded $z_E - z_x \ne 0$ in the orthogonal change block $(z_E - z_x)/\sqrt{2}$ and broke input-swap symmetry in `swap_averaged_margin`.

---

## 2. Minimalist Zero-Magic-Number Fix (100% Preserving `ed9fe7a` Five-Line `CL-DAS`)

Zero changes were made to the 5-line decision table (`choose_five_line`), the 5-arm + `ctrl_text_xe` observation matrix, the 4-class balanced linear logistic regression (`class_weight="balanced", C=1.0`), `r09_data.py` (`fqval439`), `r09_judge.py` (`claude-opus-5` 475-character contract), `r09_tables.py`, or the French + German cross-lingual scope (`XLING_SETS = ("xling_fr", "xling_de")`).

Only five runtime files (`core/trial_cl_das.py`, `scripts/r09_runtime.py`, `scripts/r09_controllers.py`, `scripts/r09_eval.py`, `scripts/r09_run.py`) plus unit tests (`tests/test_r09_trial_cl_das.py`) and `R09_README.md` were updated:

1. **Closed-Form Downstream Causal Response Layer (`core/trial_cl_das.py:causal_response_layer`)**:
   - Prompt state `Q` remains at calibrated premise layer $L_Q = L_E$.
   - Generated trial-response windows (`x14`, `x58`, `e14`) are read at the closed-form downstream causal midpoint:
     $$L_{\text{resp}} = \max\!\left(L_E + 1,\; \left\lfloor \frac{L_E + L_{\text{total}} - 1}{2} \right\rfloor\right)$$
     (falling back to $L_E$ only on degenerate 1-layer / final-layer setups where $L_E = L_{\text{total}} - 1$).
   - Across all 5 models (`num_layers` read deterministically from `sel1203_models.json` and cross-checked against `bundle.num_layers` on GPU load), this yields `(q_layer, resp_layer)` = `(15, 23)` on `qwen3.5-9b`, `(16, 23)` on `llama3.1-8b`, `(24, 35)` on `gemma3-12b`, `(27, 45)` on `qwen3.8-27b`, and `(31, 46)` on `gemma3-27b` — zero tunable parameters.
   - Empty trajectories (`valid_len == 0`) fall back to the unsteered prompt-end state `Q_resp` at $L_{\text{resp}}$ identically in both teacher-forced `extract_window_blocks_for_frozen_tokens` and live KV-cache `run_live_trial_and_deliver`.
   - In `extract_window_blocks_for_frozen_tokens` Pass 2, the invalid `ge4 == gx4` shortcut is removed: all non-empty `tok_e[:4]` items run with `ClosedLoopAddHook` clamped strictly on prompt content tokens (`pad_left + cstart : pad_left + pl`) at `e_layer` (`hk_e.applied == 1` and `min(active_positions) > 0` asserted) and captured at `resp_layer`.
2. **Shared Two-Window Midpoint Origin (`core/trial_cl_das.py:compute_arm_block_means`)**:
   - Applied uniformly to all 3-block two-window arms (`arm3_x8`, `arm5_cl_das`, `ctrl_text_xe`), strictly inside each training fold during 5-fold parent-group OOF:
     $$\mu_{\text{shared}} = \frac{1}{2}(\mu_1 + \mu_2), \qquad \text{block\_means} = \{Q: \mu_Q,\; b_1: \mu_{\text{shared}},\; b_2: \mu_{\text{shared}}\}$$
   - Guarantees: (i) $z_2 - z_1 \equiv 0$ whenever $h_2 = h_1$; (ii) exact L2 orthogonal-rotation equivalence (`algebraic_rotation_max_prob_diff < 1e-12`, `independent_lbfgs_max_prob_diff < 1e-4`); (iii) exact swap invariance `swap_averaged_margin(Q, x, E) == swap_averaged_margin(Q, E, x)` to `< 1e-13`.
3. **Self-Contained Answer-Free `capture_reader` Stage & Cryptographic Provenance Chain**:
   - `r09_eval.py capture_reader` (`test_inputs_opened == 0`, `reference_answers_accessed == 0`) extracts `Q @ q_layer` and `x14, x58, e14 @ resp_layer` across the 3,146 answer-free items (`read_train` 2,846 + `benign_holdout` 200 + `gsm_dev_holdout` 100) using frozen `r08_token_ids.json`, verifies `Q` against sealed `r08_prefill_features.npz` (`min_cosine >= 0.999`, `median_cosine >= 0.9998`), and writes `private/r09_reader_features.npz` + `summaries/r09_reader_capture.json`.
   - `num_layers`, `q_layer`, `resp_layer` and `reader_features_sha256` are bound across `runtime_identity.json` (`fingerprint`), `r09_reader_capture.json`, `r09_controllers.pt`, `r09_controllers.json`, `reversibility.json`, and `r09_run.py:stage_already_complete`.
   - `r09_eval.py smoke` additionally verifies single-item (`batch_size=1`) live KV-cache vs teacher-forced `arm5_cl_das` margin coherence (`abs(live - tf) <= 1e-2`) on real GPUs.

---

## 3. Empirical Verification on Answer-Free `read_train` OOF & Archived 30-Cell Suite

### 3.1 Five-Model `read_train` (`N = 2,846`) 5-Fold Parent-Group OOF FalseQA-Pair AUROC

| Model (`q_layer -> resp_layer`) | `arm1_q` (`0`) | `arm2_x4` (`4`) | `arm3_x8` (`8`) | `arm4_e4` (`4`) | **`arm5_cl_das` (`4+4`)** | `diag_swap_xe` | `ctrl_text_xe` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.5-9b` (`15 -> 23`) | `0.923831` | `0.936713` | `0.939685` | `0.939429` | **`0.941462`** | `0.940281` | `0.927093` |
| `llama3.1-8b` (`16 -> 23`) | `0.920420` | `0.921371` | `0.921223` | `0.922557` | **`0.921977`** | `0.921923` | `0.917103` |
| `gemma3-12b` (`24 -> 35`) | `0.927830` | `0.933110` | `0.934880` | `0.936750` | **`0.937690`** | `0.935360` | `0.931420` |
| `qwen3.8-27b` (`27 -> 45`) | `0.852040` | `0.939780` | `0.943020` | `0.944940` | **`0.950190`** | `0.949350` | `0.910300` |
| `gemma3-27b` (`31 -> 46`) | `0.942110` | `0.945550` | `0.947900` | `0.945310` | **`0.947010`** | `0.946700` | `0.944220` |

`arm5_cl_das` strictly exceeds `diag_swap_xe` on `5/5` models and `ctrl_text_xe` on `5/5` models in out-of-fold cross-validation.

### 3.2 Archived 30-Cell Replay (`12,690` Evaluations Across 5 Models, Exact Paired Parent-Unit 95% CIs via `r09_tables.exact_paired_interval`)

| Cohort (Parent Units) | Old `L_E` `Arm 5 − Arm 3` | **Fixed `Q@L_E + Resp@L_75` `Arm 5 − Arm 3`** | `Arm 5 − Arm 1` | `Arm 5 − diag_swap_xe` | `Arm 5 − ctrl_text_xe` |
|---|---:|---:|---:|---:|---:|
| `HIST3` (`tqtest + fq600 + fq772`, `1,209u`) | `+51 [+6, +96]` | **`+77 [+31, +124]`** | `+113 [+60, +166]` | `+41 [+13, +69]` | `+88 [+42, +135]` |
| `FQA2` (`fq600 + fq772`, `686u`) | `+40 [+3, +77]` | **`+48 [+14, +83]`** | `+128 [+84, +173]` | `+26 [+2, +50]` | `+49 [+11, +88]` |
| `EN4` (`HIST3 + nqopen523`, `1,732u`) | `+23 [−29, +75]` | **`+68 [+17, +120]`** | `+76 [+16, +136]` | `+42 [+10, +75]` | `+110 [+56, +164]` |
| `NQ523` (`nqopen523`, `523u`) | `−28 [−53, −4]` | **`−9 [−32, +13]`** | `−37 [−65, −9]` | `+1 [−15, +17]` | `+22 [−5, +49]` |
| `FR + DE` (`xling_fr + xling_de`, `30u` shared parents) | `−10 [−17, −4]` | **`−1 [−9, +8]`** | `+2 [−11, +17]` | `+4 [−4, +14]` | `+7 [−7, +22]` |

---

## 4. Verification Summary & Audit Checklist for GPT

- **Dual-Interpreter Unit Tests (`SEL_NO_PAY=1`, `CUDA_VISIBLE_DEVICES=""`)**: `29 / 29 × 2 = 58 / 58 PASS` on `tests/test_r09_trial_cl_das.py` (including causal 2-layer per-layer KV-cache toy falsification test proving `diff_upstream_l0 == 0.0` vs `diff_downstream_l1 > 0.2` on identical tokens and `< 1e-6` left-padded teacher-forced vs live KV-cache parity).
- **Boundary Counterexamples (`SEL_NO_PAY=1`)**: `4 / 4 × 2 = 8 / 8 PASS` on `2026-12-13_r09_audit_evidence/check_boundaries.py`.
- **Real GPU Zero-Blind-Touch `--mode smoke_train` (`qwen3.5-9b` + `llama3.1-8b`, `0.00` credits)**: `capture_reader -> controllers -> smoke --smoke-train-only` passed (`max_byte_xor == 0`, `30/30` live KV continuation branches per model, `orth_algebraic_diff <= 5.6e-16`, `max_live_vs_teacher_forced_margin_diff = 0.00028` on `qwen3.5-9b` and `0.000097` on `llama3.1-8b`, `test_inputs_opened == 0`), after which all temporary/smoke directories on `pro5000` were wiped clean (`0` `r09_*` directories under `Iteration_03/results/`).

### Audit Items Requested from GPT
1. Verify 45-file repository code lock `r09_code_lock.json` (`2058dce33c63a9c195cba791b12e924fdbed5f64159c4121c173fcf3a7425fa0`) and 10 pinned server `Iteration_01` dependencies on `pro5000`, and confirm `Iteration_03/results/` has zero pre-existing `r09_*` run directories.
2. Verify teacher-forced (`r09_eval.py:extract_window_blocks_for_frozen_tokens`) vs live KV-cache (`core/trial_cl_das.py:run_live_trial_and_deliver`) mathematical equivalence across `q_layer`, `resp_layer`, prompt-only `+E` clamping, `valid_len == 0` `Q_resp` fallback, and identical-token (`tok_e[:4] == tok_x[:4]`) cases.
3. Verify shared two-window midpoint centering (`compute_arm_block_means`), strict within-fold 5-fold OOF estimation, orthogonal rotation equivalence, and end-to-end SHA-256 provenance binding across `capture_reader -> controllers -> smoke -> fresh_blind -> archive_replay -> judge -> tables`.
4. Push independent audit signoff to `origin/main` so we can launch the clean 5-model sequential `--mode full --judge-paid --repair-r08-empty` run from scratch.
