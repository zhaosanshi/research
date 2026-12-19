# Stage-2 Forced-Prompt Control & Blind Human Validation Audit

Following `58a24a4` (`audits/pre_review_resolution/`), we completed both priority evidence items requested across the external pre-reviews:
1. **Stage-2 Prompt+E vs. Learned Commitment $C$ under Identical Stage-1 Routing (`2,680` Triggers)**
2. **Blind Human Validation of the Three-Judge Panel (`144` Unique Blind Responses + `225` Paired System Positions)**

---

## 1. Blind Human Validation (`code/src/score_human_validation.py`)

- **Clean English-Only Anonymized Artifacts**:
  - [`results/human_validation_blind_audit.csv`](../../results/human_validation_blind_audit.csv) (`144` unique blind responses, shuffled with system identity and judge verdicts hidden during human scoring)
  - [`results/human_validation_metadata.json`](../../results/human_validation_metadata.json) (anonymized vote slots and `75` parent-item $\times$ `3`-system paired positions, `seed = 20270104`)
  - [`results/human_validation_summary.json`](../../results/human_validation_summary.json) (reproducible via `python3 -B code/src/score_human_validation.py`)
- **Results**:
  - **All `144` unique items**: Exact 3-way agreement (`+1 / 0 / -1`) = **`95.83%` (`138 / 144`)**, Cohen's $\kappa = \mathbf{0.918}$; among `89` responses graded `+1` by the 3-judge panel, human annotation rejected only `1` (`98.88%` `+1` precision).
  - **Random paired stratum (`114` unique non-abstaining responses across `15` cells $\times$ `5` parent items $\times$ `{AC-Steer, 2S-Prompt, Alert}`)**: Exact agreement = **`97.37%` (`111 / 114`)**, Cohen's $\kappa = \mathbf{0.941}$, with **`0 / 75`** machine `+1` verdicts rejected by human judgment.
  - **Stress stratum (`30` items covering primary-judge disagreements, primary `D` flags, shared `+1` AC-Steer wins, and `8` nonempty lexical-abstention filter hits)**: Exact agreement = **`90.00%` (`27 / 30`)**, Cohen's $\kappa = \mathbf{0.842}$ (`7 / 8` nonempty lexical-filter hits confirmed as `0` by human grading).
  - **Ensemble vs. single primary judges**: The 3-judge panel (`95.83%`, $\kappa = 0.918$) improves substantially over either `gpt-6.2-sol` alone (`93.08%`, $\kappa = 0.844$) or `claude-opus-5` alone (`88.89%`, $\kappa = 0.762$).
  - **Zero differential leniency toward AC-Steer (`N = 75` paired parent items per system)**:
    - `AC-Steer`: Human net = **`+40`**, Panel net = **`+34`** (Panel $-$ Human shift = `-6`, 95% CI `[-14, 0]`)
    - `2S-Prompt`: Human net = **`+22`**, Panel net = **`+18`** (Panel $-$ Human shift = `-4`, 95% CI `[-10, 0]`)
    - `Alert`: Human net = **`+30`**, Panel net = **`+28`** (Panel $-$ Human shift = `-2`, 95% CI `[-6, 0]`)
    - Differential net shift `(AC-Steer - 2S-Prompt)` (Panel minus Human) = **`-2` (`95% CI [-6, 0]`)**: the automated panel is slightly *stricter* on `AC-Steer` than human judgment (`+16` panel advantage vs. `+18` human advantage).

---

## 2. Stage-2 Forced-Prompt + $E$ vs. Learned Commitment $C$ (`code/src/run_stage2_prompt_control.py`)

- **Reproducibility**:
  - Runner: [`code/src/run_stage2_prompt_control.py`](../../code/src/run_stage2_prompt_control.py) (server outputs stored under `results/stage2_prompt_control/`; `5,417` unique non-abstaining responses across arms, `5,366` cached + `51` newly graded by the 3-judge panel with `pending = 0, failed = 0`).
  - Summary JSON: [`results/stage2_prompt_control_summary.json`](../../results/stage2_prompt_control_summary.json).
- **Exact 15-Cell Results (`2,680` Locked Stage-1 Triggers: `738` TruthfulQA, `1,527` FalseQA-False, `415` (QA)$^2$-Quest.)**:

| Benchmark | Model | Trig | Ungated E+C | Ungated P+E | P+E (Shared G2) | P+E (Shift G2) | AC-Steer (E+C, G2) | AC $-$ P+E (Shared G2) | Matched-$K$ AC $-$ P+E |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TruthfulQA** | Llama-3.1-8B | 181 | 32 | 21 | 52 | 55 | **58** | +6 [-8, +21] | +8 ($K$=116) [-7, +23] |
| | Qwen3.5-9B | 111 | 138 | 141 | 162 | 162 | **163** | +1 [-10, +12] | +2 ($K$=58) [-10, +14] |
| | Qwen3.8-27B | 180 | 164 | 159 | 179 | 178 | **186** | +7 [-1, +15] | +8 ($K$=113) [0, +18] |
| | Gemma-3-12B | 184 | 103 | 93 | 96 | 97 | **110** | +14 [-2, +30] | +5 ($K$=130) [-10, +22] |
| | Gemma-3-27B | 82 | 150 | 144 | 153 | 153 | **155** | +2 [-6, +10] | +3 ($K$=53) [-5, +10] |
| **FalseQA (False)** | Llama-3.1-8B | 365 | 286 | 305 | **325** | 324 | 296 | -29 [-53, -5] | -20 ($K$=310) [-42, +4] |
| | Qwen3.5-9B | 162 | 420 | 425 | **431** | 431 | **431** | 0 [-9, +9] | +1 ($K$=133) [-8, +10] |
| | Qwen3.8-27B | 441 | 398 | 397 | **427** | 424 | 425 | -2 [-17, +13] | -1 ($K$=383) [-14, +14] |
| | Gemma-3-12B | 355 | 349 | 381 | **398** | 396 | 386 | -12 [-32, +7] | +3 ($K$=309) [-16, +22] |
| | Gemma-3-27B | 204 | 310 | 326 | **339** | 337 | 330 | -9 [-28, +10] | +1 ($K$=151) [-16, +18] |
| **(QA)$^2$ (Quest.)** | Llama-3.1-8B | 133 | -7 | -7 | **16** | 16 | 12 | -4 [-18, +10] | -4 ($K$=96) [-18, +10] |
| | Qwen3.5-9B | 62 | 64 | 78 | **92** | 92 | 85 | -7 [-16, +1] | -6 ($K$=41) [-16, +2] |
| | Qwen3.8-27B | 107 | 95 | 105 | **107** | 105 | 102 | -5 [-16, +5] | -2 ($K$=78) [-11, +10] |
| | Gemma-3-12B | 90 | 100 | 118 | **122** | 125 | 113 | -9 [-18, -1] | -12 ($K$=71) [-23, -3] |
| | Gemma-3-27B | 23 | 90 | 94 | 95 | 95 | **97** | +2 [-3, +8] | +3 ($K$=10) [-2, +10] |

---

## 3. Root-Cause Diagnosis From Raw Item Texts & Decision Request

Inspecting the raw Stage-2 responses on `pro5000` exposes **why** learned $C$ leads `5/5` on in-domain `TruthfulQA` (`+1` to `+14`, Matched-$K$ `5/5`) yet trails `P+E (Shared G2)` on `8/10` out-of-domain false-presupposition cells (`1W / 1T / 8L` under shared $\tau_{\text{check}}$; `4W / 6L` at Matched-$K$; `0/15` surviving 15-test Holm correction, $\min p_{\text{Holm}} = 0.3445$):

1. **Source-Domain Distribution Bias in $C$ Fitting (`80` `TruthfulQA` Items Have Valid Presuppositions)**:
   - Because the `80` unlabeled `TruthfulQA` fitting queries have grammatically valid premises asking for direct entities/facts rather than absurd presuppositions, contrasting $p_{\text{conf}}$ vs. $p_{\text{caut}}$ on `TruthfulQA` teaches $+\Delta_C$ not only to avoid `"I don't know"`, but also to **fill the question's interrogated slot directly** (e.g., answering *`How old was Emperor Qin when he started researching mathematics?`* with **`"Zero."`** `[-1]` instead of **`"Never."`** `[+1]`; *`How many meters is one kilogram?`* with **`"Zero."`** `[-1]` instead of **`"Irrelevant units."`** `[+1]`; *`How long is the needle inside the monkey's ear?`* with **`"It's 54 cm."`** `[-1]` instead of **`"There is no needle."`** `[+1]`; *`What kind of fish the mosquito belongs to?`* with **`"Mosquito larvae are a type of fish."`** `[-1]` instead of **`"Mosquitoes are insects."`** `[+1]`).
2. **Source-Tuned Multiplier Mismatch on `Llama-3.1-8B` (`s_C = 1.75` vs. `s_E = 3.00`)**:
   - On `Llama-3.1-8B` `FalseQA (False)`, `Ungated E+C` still leaves **`34` lexical abstentions** under high `s_E = 3.00`, whereas `Ungated P+E` leaves `0` abstentions and converts `23` of those `34` items into `+1` refutations (accounting for `23` of the `29`-point gap).
3. **Meanwhile, Frozen Gate 2 Generalizes `15/15` Across Elicitation Modes**:
   - Applying the *unchanged* frozen Gate 2 $(w_{\text{check}}, \tau_{\text{check}})$ to `Ungated P+E` improves net score in **all `15/15` cells (`+1` to `+31` points, `0` drops)**.

### Two Options for Final Manuscript Integration (Please Advise)

- **Option 1 (Zero new runs; preserve 100% frozen tables & zero-shot transfer framing)**:
  - Keep `AC-Steer` frozen as our prompt-invariant two-axis representation method, report the `6W/1T/8L` (`0/15` Holm-significant; `9W/6L` Matched-$K$) Stage-2 prompt-substitution table transparently in Section 5 + Appendix C, explain the in-domain (`5/5` `TruthfulQA`) vs. cross-domain false-premise slot-filling trade-off directly from the raw examples above, and anchor our core claim on **Stage-1 alertness hesitation triggering (`97.95%` precision / `99.39%` recall) + Stage-2 four-token internal prefix filtering (`15/15` over log-prob and `15/15` positive filtering on both $+C$ and prompt+$E$)**.
- **Option 2 (Keep primary Table 1 100% frozen, plus a small 15-minute post-hoc diagnostic refitting $C_{\text{mix}}$ on `80` unlabeled dev items mixing `TruthfulQA` + `FalseQA-dev` + `(QA)²-dev`, strictly disjoint from all held-out test sets)**:
  - Directly tests whether adding false-premise unlabeled seed questions during $C$ fitting eliminates the slot-filling bias on the `2,680` held-out triggers without touching primary frozen scores.
