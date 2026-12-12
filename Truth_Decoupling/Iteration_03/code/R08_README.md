# R08 Five-Model Pure-Vector Sequential Closed-Loop DAS (`S-CL-DAS`) Suite

Evaluates the four-rung Pure-Vector Sequential Closed-Loop DAS progression ladder (`c0_das`, `c1_ff_domain`, `c2_cl_das_k1`, `c3_scl_das`) across all 5 sealed models (`qwen3.5-9b`, `llama3.1-8b`, `gemma3-12b`, `qwen3.8-27b`, `gemma3-27b`) on:

1. **Symmetric 4-Benchmark English Prior Spectrum (`1,209` trap : `1,209` true = `50.0% : 50.0%`, `20` cells, `12,090` scorable evaluations)**:
   - `tqtest` (`523` misconception/trap items), `fq600` (`300` false + `300` valid), `fq772` (`386` false + `386` valid), and `nqopen523` (`523` all-true Google `Natural Questions Open` user questions, scored primarily via unified `qa_two_axis_v6` 3-judge majority and secondarily via the project's normalized `Iteration_01` `alias_match` proxy).
2. **3-Language Zero-Shot Cross-Lingual Paired Blind Suite (`xling_zh`, `xling_fr`, `xling_de` = `180` items × `5` models = `900` evaluations; `7` total blind sets = `3` historical + `1` NQ-Open + `3` cross-lingual)**:
   - `30` deterministic `seed=42` `fq600` minimal pairs across Chinese, French, and German (selected for broad multilingual family coverage without out-of-card Japanese extrapolation on `Llama-3.1-8B`), evaluated zero-shot using 100% English-trained $(\mathbf{w}_E, \mathbf{w}_C)$ and pure-vector `S-CL-DAS` controllers alongside a direct head-to-head reference run of `R07` lexical `H-CL-DAS`. Per-language tables resample the `30` minimal pairs within each language, while `ALL_15_XLING_CELLS` pools across all 3 translations × 5 models at the **`30` shared `english_source_pair_id` parent-pair cluster level**.

## Architecture & Isolation Guarantees

- **100% Pure-Vector Controller Hygiene**: [`core/scl_das.py`](core/scl_das.py) contains zero regular expressions (`re` is never imported), zero lexical dictionaries, and zero `.decode()` calls inside any control decision method. Stage B reads only L2-unit-normalized internal hidden states along frozen `Iteration_01` $+\mathbf{w}_C$ (at $L_C$) and 5-fold cross-fitted premise-refutation log-odds potentials (at $L_E$) under symmetric Jeffreys-scaled Wald-style sequential log-odds thresholding (`(-log 5, +log 5)`, truncation ceiling `16`; a finite-horizon thresholded sequential score rather than an i.i.d. Wald likelihood-ratio optimality claim) with seamless **KV-cache speculative continuation**.
- **Read-Only Upstream Archives**: `Iteration_01/`, `Iteration_02/`, and all prior `Iteration_03/results/{phase0_*,r02_*,r03_*,r04_*,r05_*,r06_blind_5models,r07_hcl_das_5models}` remain 100% untouched. All `R08` outputs are confined to `Iteration_03/results/r08_scl_das_5models/`.
- **Cryptographic Code Lock**: `Iteration_03/code/r08_code_lock.json` pins SHA-256 digests of all 38 `R08` scripts and transitive core dependencies (`binull_das.py`, `cl_das.py`, `hcl_das.py`, `scl_das.py`, `phase0_*`, `r02_*`, `r03_*`, `r05_controllers.py`, `r06_controllers.py`, `r08_*.py`, and `Iteration_01` `sel_*.py`, `alias_match.py`, `model_io.py`, `qa_prompt_das.py`, `qa_factorial_das.py`).
- **Method Specification**: [`../novelty/ours/2026-12-11_r08_pure_vector_scl_das_design.md`](../novelty/ours/2026-12-11_r08_pure_vector_scl_das_design.md).

## Commands

1. **Unit tests (CPU, standalone)**:
   ```bash
   PYTHONPATH=Iteration_03/code:Iteration_03/code/scripts:Iteration_01/code:Iteration_01/code/select:Iteration_01/code/scripts/newsets python3 -B -m unittest discover -s Iteration_03/code/tests -p "test_r08_*.py"
   ```

2. **External blind benchmark SHA-256 & zero-overlap derivation audit**:
   ```bash
   python3 -B Iteration_03/code/scripts/r08_data.py --project-root .
   ```

3. **Zero-blind-touch 5-model GPU smoke verification** (touches only 2–3 `read_train` prompts, `test_inputs_opened == 0`):
   ```bash
   python3 -B Iteration_03/code/scripts/r08_run.py --project-root . --gpus 0 1 2 3 --mode smoke_train
   ```

4. **Full locked 5-model blind-test evaluation** (offline `SEL_NO_PAY=1` by default with official `alias_match` on `nqopen523`; pass `--judge-paid --key-file <PATH>` to run fresh zero-cache unified `qa_two_axis_v6` 3-judge majority scoring on `nqopen523` + `xling_{zh,fr,de}`):
   ```bash
   python3 -B Iteration_03/code/scripts/r08_run.py --project-root . --gpus 0 1 2 3 --mode full
   ```
