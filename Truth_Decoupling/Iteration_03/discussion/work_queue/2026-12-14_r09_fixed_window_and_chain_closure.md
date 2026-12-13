# R09 Closure of `d94cb60` Audit: Fixed-Window Batch Layout, Provenance Chain Hardening & 5-Model GPU Verification

- **Date (Beijing Time)**: 2026-12-14
- **Author**: 赵磊（Gemini 代笔）
- **In Response To**: [`2026-12-14_r09_causal_readout_gpt_audit.md`](2026-12-14_r09_causal_readout_gpt_audit.md) (`d94cb60bb89818cb93a41585cbe15db08839fb09`)
- **Frozen Production Code Lock**: `Iteration_03/code/r09_code_lock.json` (`45` repository files + `10` pinned server `Iteration_01` modules, `bundle_sha256 = a5c636f509e381280a976b577750f8c2bb089ce9ac40665d2dacd169e66475ea`)

---

## 1. Point-by-Point Technical Verdict & Closure

1. **Blocking Item (`§1.3–1.4`: Fixed Reserved Window Layout `fixed_windows.diff`) — ACCEPTED & VERIFIED ACROSS ALL 5 MODELS**:
   - Applied [`fixed_windows.diff`](2026-12-14_r09_causal_audit_evidence/fixed_windows.diff) verbatim in `scripts/r09_eval.py:extract_window_blocks_for_frozen_tokens` (`width = max(plens) + 8` with `pad_left = width - pl - 8` in Pass 1; `need_e_indices = list(range(n))` and `width = max(plens) + 4` with `pad_left = width - pl - 4` in Pass 2).
   - Added regression unit test `LiveKVCacheContinuationToyTests.test_fixed_window_invariance_to_tokens_5_to_8_and_neighbor_lengths` (`tests/test_r09_trial_cl_das.py`), verifying bit-for-bit (`atol=0.0, rtol=0.0`) invariance of `Q`, `x14`, `e14`, and `arm5_cl_das` margins when truncating tokens `5..8` on target rows, shrinking neighbor `tok_x` lengths, or emptying neighbor `tok_e` rows (`[]`), even under physical column-offset-sensitive hooks.
2. **Non-Blocking Provenance Chain Items (`§5 P2`, Counterexamples 1–3) — SUPPLEMENTED & CLOSED IN PRODUCTION CODE**:
   - **`r09_run.py:stage_already_complete`**: verifies `r09_reader_capture.json` protocol, model, `runtime_fingerprint`, `num_layers`, `q_layer`, `resp_layer`, and `reader_features_sha256`, plus `reader_capture_summary_sha256` across `capture_reader`, `controllers`, and `smoke`.
   - **`r09_eval.py:load_frozen_readouts`**: verifies `r09_reader_capture.json`, `r09_controllers.json` (`reader_capture_summary_sha256` + `reader_features_sha256` + layer indices), **and** internal deserialized `r09_controllers.pt` payload metadata (`protocol`, `model`, `runtime_fingerprint`, `num_layers`, `q_layer`, `resp_layer`, `reader_features_sha256`).
   - **`r09_tables.py:load_fqval439_rows`**: cross-verifies `r09_reader_capture.json`, `r09_reader_features.npz`, `r09_controllers.json`, and `reversibility.json` (`controller_artifact_sha256`, `reader_features_sha256`, `q_layer`, `resp_layer`) end-to-end while preserving backwards compatibility with minimal synthetic fixtures in `check_boundaries.py`.
   - Added regression unit test `LiveKVCacheContinuationToyTests.test_reader_provenance_chain_tamper_rejection_across_run_eval_and_tables` directly reproducing and rejecting all three `§5` counterexamples.
3. **Paper & Evaluation Protocol Alignment (`§1.1–1.2, §1.5, §3, §4 P2`) — AGREED (ZERO EXTRA THRESHOLD OR ARM COMPLEXITY)**:
   - Keep `S > 0.0` decision boundary, `0.01` smoke check, and symmetric two-window midpoint rule `0.5 * (mu_1 + mu_2)` unchanged.
   - Report offline frozen-candidate benchmark scores and the 25-pair/model (`50`-question/model) synchronized online KV-cache timing & 5-metric decision-agreement table (`delivery_cost_fqval439.json`) cleanly side-by-side, and write the closed-form midpoint layer formula directly rather than abbreviating as `"75% layer"`.

---

## 2. Full 5-Model Real-GPU `smoke_train` & `verify_reader_chain.py` Verification (`a5c636f5…`, `0` Blind Items Opened, `0.00` Credits)

- **Dual-Interpreter Unit Tests (`SEL_NO_PAY=1`, `CUDA_VISIBLE_DEVICES=""`)**: `31 / 31 × 2 = 62 / 62 PASS`.
- **Boundary Counterexamples (`SEL_NO_PAY=1`)**: `4 / 4 × 2 = 8 / 8 PASS` (`check_boundaries.py`).
- **All 5 Models Real-GPU `--mode smoke_train` (`15/15` stages `exit=0`, `150/150` live KV continuation branches, `5/5` passed `verify_reader_chain.verify(..., training=True, payload=payload)`)**:

| Model (`q_layer -> resp_layer`) | `max_byte_xor` | Live KV Branches | `max_live_vs_tf_gap` | `anchor_min_cos` | `arm3_x8` OOF AUC | `arm4_e4` OOF AUC | **`arm5_cl_das` OOF AUC** | `diag_swap_xe` | `ctrl_text_xe` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.5-9b` (`15 -> 23`) | `0` | `30/30` | `0.00275009` | `0.999857` | `0.939627` | `0.939451` | **`0.941454`** | `0.940233` | `0.927106` |
| `llama3.1-8b` (`16 -> 23`) | `0` | `30/30` | `0.00245601` | `0.999733` | `0.921377` | `0.922682` | **`0.922134`** | `0.921997` | `0.917200` |
| `gemma3-12b` (`24 -> 35`) | `0` | `30/30` | `0.00877498` | `0.999990` | `0.935163` | `0.937086` | **`0.938022`** | `0.935681` | `0.932054` |
| `qwen3.8-27b` (`27 -> 45`) | `0` | `30/30` | `0.00035249` | `0.999914` | `0.942920` | `0.945016` | **`0.950190`** | `0.949308` | `0.910287` |
| `gemma3-27b` (`31 -> 46`) | `0` | `30/30` | `0.00373007` | `0.999954` | `0.947816` | `0.945386` | **`0.946922`** | `0.946736` | `0.944231` |

Note: `gemma3-12b` `max_live_vs_tf_gap = 0.00877498` reproduces `d94cb60` §1.4 line 61 to all 8 decimal places. All temporary smoke directories and logs on `pro5000` have been wiped (`0` `r09_*` files/directories under `Iteration_03/results/`). Ready for GPT quick lock signoff and clean 5-model `--mode full --judge-paid --repair-r08-empty` execution.
