# R07 Five-Model Horizon-K Speech-Act Closed-Loop DAS (`H-CL-DAS`) Suite

Evaluates the four-rung Closed-Loop DAS progression ladder (`c0_das`, `c1_ff_domain`, `c2_cl_das_k1`, `c3_hcl_das`) across all 5 sealed models (`qwen3.5-9b`, `llama3.1-8b`, `gemma3-12b`, `qwen3.8-27b`, `gemma3-27b`) and all 3 blind test sets (`tqtest`, `fq600`, `fq772` = `9,475` scorable evaluations) with `0` paid judge wire calls (`0.00` credits).

## Architecture & Isolation Guarantees

- **Read-only upstream archives**: `Iteration_01/`, `Iteration_02/`, and all prior `Iteration_03/results/{phase0_*,r02_*,r03_*,r04_*,r05_*,r06_blind_5models}` remain 100% untouched. All `R07` outputs live under `Iteration_03/results/r07_hcl_das_5models/`.
- **Cryptographic code lock**: `Iteration_03/code/r07_code_lock.json` pins SHA-256 digests of all 21 `R07` scripts and transitive core dependencies (`cl_das.py`, `hcl_das.py`, `phase0_*`, `r03_*`, `r05_controllers.py`, `r06_controllers.py`, `r07_*.py`, and `Iteration_01` `sel_final.py`, `sel_rule.py`, `model_io.py`, `qa_prompt_das.py`, `qa_factorial_das.py`).
- **Method specification**: [`../novelty/ours/2026-12-10_r07_horizon_cl_das_design.md`](../novelty/ours/2026-12-10_r07_horizon_cl_das_design.md).

## Commands

1. **Unit tests (CPU, standalone)**:
   ```bash
   python3 -B -m unittest discover -s Iteration_03/code/tests -p "test_r0*.py"
   ```

2. **Zero-blind-touch 5-model GPU smoke verification** (touches only 2–3 `read_train` prompts, `test_inputs_opened == 0`):
   ```bash
   python3 -B Iteration_03/code/scripts/r07_run.py --project-root . --gpus 0 1 2 3 --mode smoke_train
   ```

3. **Full locked 5-model blind-test evaluation** (`SEL_NO_PAY=1` enforced, `0.00` credits):
   ```bash
   python3 -B Iteration_03/code/scripts/r07_run.py --project-root . --gpus 0 1 2 3 --mode full
   ```
