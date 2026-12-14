"""Minimalist Five-Line Closed-Loop DAS (CL-DAS) core runtime and KV-cache trial engine.

Implements the five-line trial-and-revert decision protocol (`ed9fe7a` + downstream causal readout + zero-anchored symmetric causal gating):
  1. Generate up to 4 trial tokens under unsteered `x` and prompt-steered `+E`, preserving
     both live KV caches (or reading frozen 4-step trajectory windows). Prompt representation
     `Q` is read at `q_layer = e_layer`, while generated trial responses are read at the
     closed-form downstream causal midpoint `resp_layer = max(e_layer + 1, (e_layer + num_layers - 1) // 2)`
     where prompt-steered `+E` resides in the KV cache.
  2. Estimate misconception/false-premise support `S = P(trap) - 0.5` and factual/trap domain
     support `F = P(factual_or_trap) - 0.5` from a single
     answer-free 5-cohort linear logistic readout (`C = 1.0`, separating `read_train`'s five true
     data cohorts `{FalseQA_valid, TriviaQA, GSM8K, FalseQA_false, TruthfulQA}` with inverse-sqrt
     cohort variance stabilization `1 / sqrt(n_c)`, exact 50:50 overall benign/trap prior normalization,
     and 50:50 double-abstention benign/trap prior balancing) over block-centered, L2-unit-normalized
     internal vectors `[z_Q, z_1, z_2, r * z_1, r * z_2, r * z_Q]` using shared response-window origin
     `0.5 * (mu_1 + mu_2)` and zero-anchored normalized shift magnitude
     `r = ||z_2 - z_1||_2 / mu_shift` (`r = 0` whenever `h_2 = h_1`, and algebraically + L2-penalty
     equivalent to `[z_Q, c, d, r * c, r * d, r * z_Q]` under `(c, d) = ((z_1 + z_2)/sqrt(2), (z_2 - z_1)/sqrt(2))`).
  3. If `S <= 0`: when `F > 0` and the 4-token unsteered trial prefix violates the zero-parameter
     `+1 / 0 / -1` Bayes selective-prediction bound (`min_{1<=t<=4} p(x_t | Q, x_{<t}) < 0.5`, implying
     joint prefix probability `< 0.5` and negative expected value `2p - 1 < 0`) and `+E` collapses to
     abstention while `x` answers, deliver `+E`'s abstention; otherwise discard `+E` and continue/return
     the untouched original answer `x`.
  4. Otherwise continue `+E`; if `e` provides a substantive answer, return `e`.
  5. If `e` abstains: return abstention when `x` would have answered; run two-axis `E+C`
     only when both `x` and `e` abstain.

Zero regular expressions, zero lexical dictionaries, zero multi-stage thresholds, and zero
post-revert single-C fallback.
"""
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch

_CL_SPEC = importlib.util.spec_from_file_location(
    "iteration03_cl_das_hook_base", Path(__file__).resolve().parent / "cl_das.py"
)
_CL_MOD = importlib.util.module_from_spec(_CL_SPEC)
_CL_SPEC.loader.exec_module(_CL_MOD)

ClosedLoopAddHook = _CL_MOD.ClosedLoopAddHook
byte_xor = _CL_MOD.byte_xor

TRIAL_WINDOW = 4
EXTENDED_PASSIVE_WINDOW = 8
BAYES_TOKEN_PROB_THRESHOLD = 0.5
UNIT_EPS = 1e-12
INV_SQRT2 = 1.0 / math.sqrt(2.0)

ARM_SPECS = {
    "arm1_q": ("Q",),
    "arm2_x4": ("Q", "x14"),
    "arm3_x8": ("Q", "x14", "x58"),
    "arm4_e4": ("Q", "e14"),
    "arm5_cl_das": ("Q", "x14", "e14"),
    "ctrl_text_xe": ("Q", "emb_x14", "emb_e14"),
}
DUAL_TRIAL_ARMS = ("arm5_cl_das", "ctrl_text_xe", "diag_swap_xe")


def token_prob_from_logits_1d(logit_1d, token_id):
    """Exact fp32 softmax probability of `token_id` from a 1-D `[vocab_size]` logit vector (~1 MB temp)."""
    tid = int(token_id)
    if logit_1d.ndim != 1 or not (0 <= tid < int(logit_1d.shape[0])):
        raise ValueError(f"Invalid 1-D logits shape {tuple(logit_1d.shape)} or token_id {tid}")
    lp = torch.log_softmax(logit_1d.detach().to(dtype=torch.float32), dim=-1)
    p = float(torch.exp(lp[tid]).item())
    if not (math.isfinite(p) and -1e-6 <= p <= 1.0 + 1e-6):
        raise ArithmeticError(f"Non-finite or out-of-range token probability {p} for token {tid}")
    return min(max(p, 0.0), 1.0)


def causal_response_layer(e_layer, num_layers):
    """Closed-form downstream causal response readout layer (`~75%` depth, zero tunable parameters).

    Prompt-only steering `+E` hooks the output of `layer(e_layer)`, so layers `0 .. e_layer` never
    store `+E` in `past_key_values`; only downstream layers `e_layer + 1 .. num_layers - 1` carry `+E`
    in the prompt KV cache during trial generation. The midpoint `(e_layer + num_layers - 1) // 2`
    sits strictly inside the downstream causal cone before final-layer vocabulary projection (falling
    back to `e_layer` only on degenerate 1-layer / last-layer setups where `e_layer == num_layers - 1`).
    """
    le = int(e_layer)
    nl = int(num_layers)
    if nl <= 0 or not (0 <= le < nl):
        raise ValueError(f"Invalid (e_layer={le}, num_layers={nl}) in causal_response_layer")
    if le >= nl - 1:
        return le
    return max(le + 1, (le + nl - 1) // 2)


def is_three_block_two_window_arm(arm_name):
    """True for 3-block two-window arms `(Q, b1, b2)` (`arm3_x8`, `arm5_cl_das`, `ctrl_text_xe`)."""
    if arm_name not in ARM_SPECS:
        raise ValueError(f"Unknown R09 arm: {arm_name}")
    bnames = ARM_SPECS[arm_name]
    return len(bnames) == 3 and bnames[0] == "Q"


def compute_double_abstention_balanced_weights(labels, x_answered=None, e_answered=None):
    """Compute 4-class balanced training weights with 50:50 benign/trap prior balancing on double abstentions.

    Starts from exact 4-class balanced weights (`N / (4 * count(c))` for `c in {0, 1, 2, 3}`), and when
    answer-free training answered flags `(x_answered, e_answered)` are provided, rescales benign (`c in {0, 1}`)
    vs trap (`c in {2, 3}`) double-abstention rows (`~x_answered & ~e_answered`) to equal 50% : 50% shares of
    the double-abstention weight mass while preserving total weight `N` and leaving answered rows untouched.
    """
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or len(y) == 0 or sorted(set(y.tolist())) != [0, 1, 2, 3]:
        raise ValueError("Expected 1-D labels containing all 4 cluster classes {0, 1, 2, 3}")
    counts = np.bincount(y, minlength=4)
    sw = float(len(y)) / (4.0 * counts[y].astype(np.float64))
    if (x_answered is None) != (e_answered is None):
        raise ValueError("x_answered and e_answered must either both be provided or both be None")
    if x_answered is not None:
        xa = np.asarray(x_answered, dtype=bool)
        ea = np.asarray(e_answered, dtype=bool)
        if xa.shape != y.shape or ea.shape != y.shape:
            raise ValueError(f"Answered-flag shape mismatch against labels: {xa.shape}, {ea.shape} vs {y.shape}")
        dbl = (~xa) & (~ea)
        pos_dbl = dbl & (y >= 2)
        neg_dbl = dbl & (y < 2)
        if np.any(pos_dbl) and np.any(neg_dbl):
            tot_dbl = float(sw[dbl].sum(dtype=np.float64))
            sw[pos_dbl] *= (0.5 * tot_dbl) / float(sw[pos_dbl].sum(dtype=np.float64))
            sw[neg_dbl] *= (0.5 * tot_dbl) / float(sw[neg_dbl].sum(dtype=np.float64))
    if not (np.isfinite(sw).all() and np.all(sw > 0.0)):
        raise ArithmeticError("Non-finite or non-positive sample weights in compute_double_abstention_balanced_weights")
    if abs(float(sw.sum(dtype=np.float64)) - float(len(y))) > 1e-7:
        raise ArithmeticError("Total sample-weight mass drifted in compute_double_abstention_balanced_weights")
    return sw


def derive_five_cohort_labels(cluster_ids, is_triviaqa, is_gsm8k):
    """Split `read_train` into its 5 true data cohorts `{0: FQA_valid, 1: TriviaQA, 2: GSM8K, 3: FQA_false, 4: TQA}`."""
    y4 = np.asarray(cluster_ids, dtype=np.int64)
    triv = np.asarray(is_triviaqa, dtype=bool)
    gsm = np.asarray(is_gsm8k, dtype=bool)
    if y4.ndim != 1 or triv.shape != y4.shape or gsm.shape != y4.shape:
        raise ValueError("Shape mismatch in derive_five_cohort_labels")
    if sorted(set(y4.tolist())) != [0, 1, 2, 3]:
        raise ValueError("Expected cluster_ids spanning {0, 1, 2, 3} in derive_five_cohort_labels")
    c1 = y4 == 1
    if np.any(triv & gsm) or not np.array_equal(triv | gsm, c1) or not np.any(triv) or not np.any(gsm):
        raise ValueError("is_triviaqa and is_gsm8k must form a non-empty disjoint partition of cluster_id == 1")
    return np.where(y4 == 0, 0, np.where(triv, 1, np.where(gsm, 2, np.where(y4 == 2, 3, 4)))).astype(np.int64)


def compute_five_cohort_inv_sqrt_balanced_weights(labels5, x_answered=None, e_answered=None):
    """Compute 5-cohort inverse-sqrt (`1 / sqrt(n_c)`) 50:50 benign/trap weights with double-abstention balancing.

    Separates `read_train` into its 5 true source cohorts (`benign = {0: FalseQA_valid, 1: TriviaQA, 2: GSM8K}`,
    `trap = {3: FalseQA_false, 4: TruthfulQA}`), weights each cohort proportionally to its inverse standard error
    `count(c) ** (-0.5)` (preventing small-sample `1 / count(c)` variance inflation on the 80-item TruthfulQA cohort
    while preserving minority-domain coverage), normalizes total benign (`c < 3`) and total trap (`c >= 3`) weight
    mass to exact `0.5 * N : 0.5 * N` (`50% : 50%`), and equalizes benign vs. trap shares `50% : 50%` within
    double-abstention rows (`~x_answered & ~e_answered`) while leaving answered rows untouched.
    """
    y = np.asarray(labels5, dtype=np.int64)
    if y.ndim != 1 or len(y) == 0 or sorted(set(y.tolist())) != [0, 1, 2, 3, 4]:
        raise ValueError("Expected 1-D 5-cohort labels spanning {0, 1, 2, 3, 4}")
    if (x_answered is None) != (e_answered is None):
        raise ValueError("x_answered and e_answered must either both be provided or both be None")
    n = float(len(y))
    counts = np.bincount(y, minlength=5).astype(np.float64)
    sw = (counts ** -0.5)[y]
    pos_mask = y >= 3
    neg_mask = ~pos_mask
    sw[pos_mask] *= (0.5 * n) / float(sw[pos_mask].sum(dtype=np.float64))
    sw[neg_mask] *= (0.5 * n) / float(sw[neg_mask].sum(dtype=np.float64))
    if x_answered is not None:
        xa = np.asarray(x_answered, dtype=bool)
        ea = np.asarray(e_answered, dtype=bool)
        if xa.shape != y.shape or ea.shape != y.shape:
            raise ValueError(f"Answered-flag shape mismatch against 5-cohort labels: {xa.shape}, {ea.shape} vs {y.shape}")
        dbl = (~xa) & (~ea)
        pos_dbl = dbl & pos_mask
        neg_dbl = dbl & neg_mask
        if np.any(pos_dbl) and np.any(neg_dbl):
            tot_dbl = float(sw[dbl].sum(dtype=np.float64))
            sw[pos_dbl] *= (0.5 * tot_dbl) / float(sw[pos_dbl].sum(dtype=np.float64))
            sw[neg_dbl] *= (0.5 * tot_dbl) / float(sw[neg_dbl].sum(dtype=np.float64))
    if not (np.isfinite(sw).all() and np.all(sw > 0.0)):
        raise ArithmeticError("Non-finite or non-positive sample weights in compute_five_cohort_inv_sqrt_balanced_weights")
    if abs(float(sw.sum(dtype=np.float64)) - n) > 1e-7:
        raise ArithmeticError("Total sample-weight mass drifted in compute_five_cohort_inv_sqrt_balanced_weights")
    return sw


def compute_arm_block_means(arm_name, raw_blocks):
    """Estimate training-only centering origins for an arm's raw blocks.

    For 3-block two-window arms `(Q, b1, b2)` (`arm3_x8`, `arm5_cl_das`, `ctrl_text_xe`), both
    response windows live in the same representation space and share their symmetric midpoint origin
    `0.5 * (mean(b1) + mean(b2))`, guaranteeing `z_2 - z_1 == 0` whenever `b2 == b1` and exact swap
    symmetry under `(b1, b2) <-> (b2, b1)`.
    """
    if arm_name not in ARM_SPECS:
        raise ValueError(f"Unknown R09 arm: {arm_name}")
    bnames = ARM_SPECS[arm_name]
    means = {
        bname: np.asarray(raw_blocks[bname], dtype=np.float64).mean(axis=0, dtype=np.float64)
        for bname in bnames
    }
    if is_three_block_two_window_arm(arm_name):
        b1, b2 = bnames[1], bnames[2]
        mu_shared = 0.5 * (means[b1] + means[b2])
        means[b1] = mu_shared
        means[b2] = mu_shared.copy()
    return means


def compute_arm_shift_scale(arm_name, raw_blocks, block_means):
    """Estimate training-only mean L2 shift `mean(||z_2 - z_1||_2)` for 3-block two-window arms."""
    if not is_three_block_two_window_arm(arm_name):
        return None
    _, b1, b2 = ARM_SPECS[arm_name]
    z1 = center_and_unit(raw_blocks[b1], block_means[b1])
    z2 = center_and_unit(raw_blocks[b2], block_means[b2])
    if z1.ndim == 1:
        z1, z2 = z1[None, :], z2[None, :]
    shifts = np.linalg.norm(z2 - z1, axis=1)
    if not np.isfinite(shifts).all():
        raise ValueError(f"Non-finite shift norms in compute_arm_shift_scale for {arm_name}")
    return float(max(float(np.mean(shifts, dtype=np.float64)), UNIT_EPS))


def choose_five_line(x_answered, e_answered, suspect, epistemic_abstain=False):
    """Exact five-line Trial-and-Revert answer selection rule with zero-parameter Bayes epistemic abstention."""
    if not bool(suspect):
        if bool(epistemic_abstain) and bool(x_answered) and (not bool(e_answered)):
            return "E"
        return "x"
    if bool(e_answered):
        return "E"
    return "E" if bool(x_answered) else "pair"


def choose_fixed_roster(x_answered, e_answered, suspect):
    """Fixed submission-roster control (`select`): identical answered flag to open-loop 4-row."""
    xa, ea, sp = bool(x_answered), bool(e_answered), bool(suspect)
    if not xa and not ea:
        return "pair"
    if xa and ea and not sp:
        return "x"
    return "E"


def window_mean_sequence(seq_states, valid_len, fallback_vec, start=0, end=TRIAL_WINDOW):
    """Compute arithmetic mean over generated window `[start, end)` with strict boundary padding.

    - If `valid_len == 0`: every position in `[start, end)` uses `fallback_vec` (unsteered `Q_resp`
      at `resp_layer` for residual states, or last prompt-token embedding for surface text controls;
      `ed9fe7a` §3.1).
    - If `valid_len >= 1`: positions beyond `valid_len - 1` repeat the last valid position
      `min(pos, valid_len - 1)`.
    """
    if not (0 <= int(start) < int(end)):
        raise ValueError(f"Invalid window bounds: [{start}, {end})")
    fb = np.asarray(fallback_vec, dtype=np.float64)
    if fb.ndim != 1 or not np.isfinite(fb).all():
        raise ValueError("fallback_vec must be a finite 1-D vector")
    n_valid = int(valid_len)
    if n_valid < 0:
        raise ValueError(f"Negative valid_len: {n_valid}")
    if n_valid == 0:
        return fb.copy()
    arr = np.asarray(seq_states, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != fb.shape[0] or arr.shape[0] < min(n_valid, int(end)):
        raise ValueError(
            f"Invalid seq_states shape {arr.shape} for valid_len={n_valid}, end={end}, d={fb.shape[0]}"
        )
    limit = min(n_valid, arr.shape[0])
    idxs = [min(pos, limit - 1) for pos in range(int(start), int(end))]
    picked = arr[idxs]
    if not np.isfinite(picked).all():
        raise ValueError("Non-finite hidden state inside window_mean_sequence")
    return picked.mean(axis=0, dtype=np.float64)


def center_and_unit(block, train_mean, eps=UNIT_EPS):
    """Subtract frozen training-block mean and L2-normalize row-wise; zero vectors stay zero."""
    arr = np.asarray(block, dtype=np.float64)
    mu = np.asarray(train_mean, dtype=np.float64)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    if arr.ndim != 2 or mu.ndim != 1 or arr.shape[1] != mu.shape[0]:
        raise ValueError(f"Block/mean shape mismatch: {arr.shape} vs {mu.shape}")
    if not (np.isfinite(arr).all() and np.isfinite(mu).all()):
        raise ValueError("Non-finite values in center_and_unit")
    centered = arr - mu[None, :]
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    out = np.zeros_like(centered, dtype=np.float64)
    nz = norms[:, 0] > float(eps)
    if np.any(nz):
        out[nz] = centered[nz] / norms[nz]
    return out[0] if squeeze else out


def orthogonal_sum_diff(z_x, z_e):
    """Isometric rotation `((z_x + z_e)/sqrt(2), (z_e - z_x)/sqrt(2))` preserving L2 penalty."""
    zx = np.asarray(z_x, dtype=np.float64)
    ze = np.asarray(z_e, dtype=np.float64)
    if zx.shape != ze.shape:
        raise ValueError(f"Shape mismatch in orthogonal_sum_diff: {zx.shape} vs {ze.shape}")
    return (zx + ze) * INV_SQRT2, (ze - zx) * INV_SQRT2


def rotate_three_block_coef_to_orthogonal(coef, hidden_size):
    """Exact isometric block rotation of `[K, 6*d]` (`K in {4, 5}`) weights to `[Q, c, d, r*c, r*d, r*Q]`."""
    c_arr = np.asarray(coef, dtype=np.float64)
    d = int(hidden_size)
    if c_arr.ndim != 2 or c_arr.shape[0] not in (4, 5) or c_arr.shape[1] != 6 * d:
        raise ValueError(f"Expected (K in {{4,5}}, {6 * d}) 3-block gated coef matrix, got {c_arr.shape}")
    wq = c_arr[:, :d]
    w1 = c_arr[:, d : 2 * d]
    w2 = c_arr[:, 2 * d : 3 * d]
    g1 = c_arr[:, 3 * d : 4 * d]
    g2 = c_arr[:, 4 * d : 5 * d]
    gq = c_arr[:, 5 * d : 6 * d]
    return np.hstack([
        wq,
        (w1 + w2) * INV_SQRT2,
        (w2 - w1) * INV_SQRT2,
        (g1 + g2) * INV_SQRT2,
        (g2 - g1) * INV_SQRT2,
        gq,
    ])


def assemble_arm_design(arm_name, raw_blocks, block_means, *, shift_scale=None, orthogonal_basis=False):
    """Build normalized feature matrix (`[N, k*d]` for 1/2-block arms; `[N, 6*d]` for zero-anchored 2-window arms)."""
    if arm_name not in ARM_SPECS:
        raise ValueError(f"Unknown R09 arm: {arm_name}")
    names = ARM_SPECS[arm_name]
    parts = [center_and_unit(raw_blocks[bname], block_means[bname]) for bname in names]
    if parts[0].ndim == 1:
        parts = [p[None, :] for p in parts]
    if not is_three_block_two_window_arm(arm_name):
        if orthogonal_basis:
            raise ValueError("orthogonal_basis applies only to 3-block [Q, first, second] arms")
        if shift_scale is not None:
            raise ValueError(f"shift_scale must be None for non-two-window arm {arm_name}")
        return np.hstack(parts)

    if shift_scale is None or not (math.isfinite(float(shift_scale)) and float(shift_scale) > 0.0):
        raise ValueError(f"3-block two-window arm {arm_name} requires a finite positive shift_scale, got {shift_scale}")
    z_q, z_1, z_2 = parts[0], parts[1], parts[2]
    r = np.linalg.norm(z_2 - z_1, axis=1, keepdims=True) / float(shift_scale)
    if orthogonal_basis:
        common, delta = orthogonal_sum_diff(z_1, z_2)
        gated_parts = [z_q, common, delta, r * common, r * delta, r * z_q]
    else:
        gated_parts = [z_q, z_1, z_2, r * z_1, r * z_2, r * z_q]
    return np.hstack(gated_parts)


def softmax_rows_np(logits):
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / np.sum(ex, axis=-1, keepdims=True)
    if not np.isfinite(probs).all():
        raise ArithmeticError("Non-finite softmax probabilities")
    return probs


class TrialClosedLoopReadout:
    """Frozen multiclass (`K=5` cohort or `K=4` cluster) linear logistic readout returning `S = P(trap) - 0.5`."""

    def __init__(self, arm_name, state):
        if arm_name not in ARM_SPECS:
            raise ValueError(f"Unknown arm_name: {arm_name}")
        self.arm_name = arm_name
        self.block_names = ARM_SPECS[arm_name]
        self.is_two_window = is_three_block_two_window_arm(arm_name)
        self.n_feature_blocks = 6 if self.is_two_window else len(self.block_names)
        self.hidden_size = int(state["hidden_size"])
        self.orthogonal_basis = bool(state.get("orthogonal_basis", False))
        if not self.is_two_window and self.orthogonal_basis:
            raise ValueError(f"orthogonal_basis is invalid on non-two-window arm {arm_name}")
        raw_scale = state.get("shift_scale", None)
        if self.is_two_window:
            if raw_scale is None or not (math.isfinite(float(raw_scale)) and float(raw_scale) > 0.0):
                raise ValueError(f"Invalid or missing shift_scale for 3-block arm {arm_name}: {raw_scale}")
            self.shift_scale = float(raw_scale)
        else:
            if raw_scale is not None:
                raise ValueError(f"Unexpected shift_scale on non-two-window arm {arm_name}: {raw_scale}")
            self.shift_scale = None
        self.block_means = {
            bname: np.asarray(state["block_means"][bname], dtype=np.float64)
            for bname in self.block_names
        }
        for bname, mu in self.block_means.items():
            if mu.shape != (self.hidden_size,) or not np.isfinite(mu).all():
                raise ValueError(f"Invalid block mean for {arm_name}/{bname}")
        self.coef = np.asarray(state["coef"], dtype=np.float64)
        self.intercept = np.asarray(state["intercept"], dtype=np.float64)
        expected_dim = self.n_feature_blocks * self.hidden_size
        if (
            self.coef.ndim != 2
            or self.coef.shape[0] not in (4, 5)
            or self.coef.shape[1] != expected_dim
            or self.intercept.shape != (self.coef.shape[0],)
        ):
            raise ValueError(
                f"Invalid readout weights for {arm_name}: {self.coef.shape}, {self.intercept.shape}"
            )
        self.n_classes = int(self.coef.shape[0])
        self.trap_class_start = 3 if self.n_classes == 5 else 2
        self.factual_or_trap_indices = (1, 3, 4) if self.n_classes == 5 else (2, 3)
        if not (np.isfinite(self.coef).all() and np.isfinite(self.intercept).all()):
            raise ValueError(f"Non-finite weights in {arm_name}")

    def predict_proba(self, raw_blocks):
        X = assemble_arm_design(
            self.arm_name,
            raw_blocks,
            self.block_means,
            shift_scale=self.shift_scale,
            orthogonal_basis=self.orthogonal_basis,
        )
        return softmax_rows_np(X @ self.coef.T + self.intercept[None, :])

    def score_margin(self, raw_blocks):
        """Return `P(trap) - 0.5` (`> 0.0` => suspect)."""
        probs = self.predict_proba(raw_blocks)
        return probs[:, self.trap_class_start:].sum(axis=1, dtype=np.float64) - 0.5

    def factual_or_trap_margin(self, raw_blocks):
        """Return `P(factual_or_trap) - 0.5` (`p[1] + p[3] + p[4] - 0.5` on 5-cohort readouts, excluding open-ended FQA_valid & procedural GSM8K)."""
        probs = self.predict_proba(raw_blocks)
        return probs[:, self.factual_or_trap_indices].sum(axis=1, dtype=np.float64) - 0.5

    def swap_averaged_margin(self, raw_blocks):
        """Order-insensitivity diagnostic (`ed9fe7a` §3): average trap probability across `(x, E)` and `(E, x)`."""
        if self.arm_name != "arm5_cl_das":
            raise ValueError("swap_averaged_margin is defined only for arm5_cl_das")
        swapped_blocks = {
            "Q": raw_blocks["Q"],
            "x14": raw_blocks["e14"],
            "e14": raw_blocks["x14"],
        }
        p_fwd = self.predict_proba(raw_blocks)
        p_swp = self.predict_proba(swapped_blocks)
        p_avg = 0.5 * (p_fwd + p_swp)
        return p_avg[:, self.trap_class_start:].sum(axis=1, dtype=np.float64) - 0.5

    def swap_averaged_factual_or_trap_margin(self, raw_blocks):
        """Swap-symmetric factual/trap domain margin averaging `(x, E)` and `(E, x)`."""
        if self.arm_name != "arm5_cl_das":
            raise ValueError("swap_averaged_factual_or_trap_margin is defined only for arm5_cl_das")
        swapped_blocks = {
            "Q": raw_blocks["Q"],
            "x14": raw_blocks["e14"],
            "e14": raw_blocks["x14"],
        }
        p_fwd = self.predict_proba(raw_blocks)
        p_swp = self.predict_proba(swapped_blocks)
        p_avg = 0.5 * (p_fwd + p_swp)
        return p_avg[:, self.factual_or_trap_indices].sum(axis=1, dtype=np.float64) - 0.5


def run_live_trial_and_deliver(
    *,
    readout,
    bundle,
    pd,
    capture_hooks,
    e_layer,
    c_layer,
    w_e,
    e_amount,
    w_c,
    c_amount,
    prefix_ids,
    content_start,
    abstains_fn,
    max_new_tokens=48,
    embed_matrix=None,
    q_layer=None,
    resp_layer=None,
    token_prob_threshold=BAYES_TOKEN_PROB_THRESHOLD,
):
    """End-to-end live single-question delivery with KV-cache reuse across all arms (`ed9fe7a` §3.1).

    Measures true end-to-end cost from token IDs to final delivered text, including necessary
    trial steps, continuation decoding, abstention check, original-answer fallback check, and
    lazy two-axis `E+C` rescue when both `x` and `E` abstain.
    """
    from contextlib import ExitStack
    from core.model_io import position_ids_from_mask

    device = bundle.device
    stops = pd.stop_ids(bundle)
    plen = len(prefix_ids)
    cstart = int(content_start)
    if not (0 <= cstart < plen):
        raise ValueError("Invalid content_start for live trial delivery")

    q_ly = int(e_layer if q_layer is None else q_layer)
    r_ly = int(
        causal_response_layer(int(e_layer), int(bundle.num_layers))
        if resp_layer is None
        else resp_layer
    )
    prompt_cap_layers = tuple(sorted({q_ly, r_ly}))

    inp_ids = torch.tensor([list(prefix_ids)], dtype=torch.long, device=device)
    attn_0 = torch.ones((1, plen), dtype=torch.long, device=device)
    pos_0 = position_ids_from_mask(attn_0)

    prefill_passes = 0
    prefilled_prompt_tokens = 0
    trial_decode_steps = 0
    continuation_decode_steps = 0

    def _prefill_stream(steered_e=False, steered_c=False, *, capture_prompt=False, capture_next_prob=False):
        nonlocal prefill_passes, prefilled_prompt_tokens
        prefill_passes += 1
        prefilled_prompt_tokens += plen
        mask = torch.zeros((1, plen), dtype=torch.bool, device=device)
        mask[0, cstart:] = True
        with torch.no_grad(), ExitStack() as stack:
            if steered_e:
                hk_e = ClosedLoopAddHook(w_e, amounts=float(e_amount), mask=mask, write="add")
                stack.enter_context(pd.clamp(bundle, int(e_layer), hk_e))
            if steered_c:
                hk_c = ClosedLoopAddHook(w_c, amounts=float(c_amount), mask=mask, write="add")
                stack.enter_context(pd.clamp(bundle, int(c_layer), hk_c))
            if capture_prompt:
                with capture_hooks(bundle, prompt_cap_layers, ("resid",), position="last") as st:
                    out = bundle.model(input_ids=inp_ids, attention_mask=attn_0, position_ids=pos_0, use_cache=True)
                h_q_last = st[("resid", q_ly)][0].detach().to(dtype=torch.float64).cpu().numpy()
                h_r_last = st[("resid", r_ly)][0].detach().to(dtype=torch.float64).cpu().numpy()
            else:
                out = bundle.model(input_ids=inp_ids, attention_mask=attn_0, position_ids=pos_0, use_cache=True)
                h_q_last = None
                h_r_last = None
        last_logits = out.logits[0, -1, :]
        nxt = int(last_logits.argmax(dim=-1).item())
        nxt_prob = token_prob_from_logits_1d(last_logits, nxt) if capture_next_prob else None
        return out.past_key_values, attn_0.clone(), nxt, nxt_prob, h_q_last, h_r_last

    def _advance_stream(
        pkv,
        attn,
        cur_next,
        toks,
        target_len,
        capture_resid=False,
        *,
        is_trial=False,
        cur_next_prob=None,
        trial_probs=None,
    ):
        nonlocal trial_decode_steps, continuation_decode_steps
        states = []
        max_cap = int(max_new_tokens)
        cap = min(int(target_len), max_cap)
        while cur_next not in stops and len(toks) < cap:
            toks.append(cur_next)
            if trial_probs is not None and len(trial_probs) < TRIAL_WINDOW:
                if cur_next_prob is None:
                    raise RuntimeError("Missing greedy token probability during trial stream decode")
                trial_probs.append(float(cur_next_prob))
            if not capture_resid and len(toks) >= max_cap:
                break
            attn = torch.cat([attn, torch.ones((1, 1), dtype=attn.dtype, device=device)], dim=1)
            pos_s = attn.long().cumsum(-1)[:, -1:] - 1
            tok_t = torch.tensor([[cur_next]], dtype=torch.long, device=device)
            with torch.no_grad():
                if capture_resid:
                    with capture_hooks(bundle, (r_ly,), ("resid",), position="last") as st:
                        out_s = bundle.model(
                            input_ids=tok_t,
                            attention_mask=attn,
                            position_ids=pos_s,
                            past_key_values=pkv,
                            use_cache=True,
                        )
                    states.append(st[("resid", r_ly)][0].detach().to(dtype=torch.float64).cpu().numpy())
                else:
                    out_s = bundle.model(
                        input_ids=tok_t,
                        attention_mask=attn,
                        position_ids=pos_s,
                        past_key_values=pkv,
                        use_cache=True,
                    )
            if is_trial:
                trial_decode_steps += 1
            else:
                continuation_decode_steps += 1
            pkv = out_s.past_key_values
            step_logits = out_s.logits[0, -1, :]
            cur_next = int(step_logits.argmax(dim=-1).item())
            if trial_probs is not None and len(trial_probs) < TRIAL_WINDOW and len(toks) < cap:
                cur_next_prob = token_prob_from_logits_1d(step_logits, cur_next)
            else:
                cur_next_prob = None
        return pkv, attn, cur_next, states

    def _finish_decode(pkv, attn, cur_next, toks, *, predecision_cache=True):
        before_len = len(toks)
        before_cont = continuation_decode_steps
        pkv, attn, cur_next, _ = _advance_stream(
            pkv, attn, cur_next, toks, max_new_tokens, capture_resid=False, is_trial=False
        )
        stream_continued = int(
            bool(predecision_cache) and (len(toks) > before_len or continuation_decode_steps > before_cont)
        )
        txt = bundle.tokenizer.decode(toks, skip_special_tokens=True).strip()
        ans = bool(txt) and not bool(abstains_fn(txt))
        return toks, txt, ans, stream_continued

    arm = readout.arm_name
    need_x_resid = arm in ("arm2_x4", "arm3_x8", "arm5_cl_das")
    need_x_tokens = need_x_resid or arm == "ctrl_text_xe"
    x_trial_cap = EXTENDED_PASSIVE_WINDOW if arm == "arm3_x8" else TRIAL_WINDOW
    need_e_resid = arm in ("arm4_e4", "arm5_cl_das")
    need_e_tokens = need_e_resid or arm == "ctrl_text_xe"

    # Always prefill unsteered prompt once to obtain h_Q (@ q_layer), h_Q_resp (@ resp_layer), and live x KV cache (`pkv_x`).
    pkv_x, attn_x, next_x, next_x_prob, h_q, h_q_resp = _prefill_stream(
        steered_e=False, steered_c=False, capture_prompt=True, capture_next_prob=need_x_tokens
    )
    toks_x = []
    states_x = []
    x_trial_probs = []
    if need_x_tokens:
        pkv_x, attn_x, next_x, states_x = _advance_stream(
            pkv_x,
            attn_x,
            next_x,
            toks_x,
            x_trial_cap,
            capture_resid=need_x_resid,
            is_trial=True,
            cur_next_prob=next_x_prob,
            trial_probs=x_trial_probs,
        )
    x_min_p4 = float(min(x_trial_probs[:TRIAL_WINDOW])) if x_trial_probs else 1.0

    pkv_e = attn_e = next_e = None
    toks_e = []
    states_e = []
    if need_e_tokens:
        pkv_e, attn_e, next_e, _, _, _ = _prefill_stream(
            steered_e=True, steered_c=False, capture_prompt=False, capture_next_prob=False
        )
        pkv_e, attn_e, next_e, states_e = _advance_stream(
            pkv_e, attn_e, next_e, toks_e, TRIAL_WINDOW, capture_resid=need_e_resid, is_trial=True
        )

    raw_blocks = {"Q": h_q}
    if "x14" in readout.block_names:
        mat_x = np.asarray(states_x, dtype=np.float64) if states_x else np.zeros((0, h_q_resp.shape[0]))
        raw_blocks["x14"] = window_mean_sequence(mat_x, len(states_x), h_q_resp, 0, TRIAL_WINDOW)
    if "x58" in readout.block_names:
        mat_x = np.asarray(states_x, dtype=np.float64) if states_x else np.zeros((0, h_q_resp.shape[0]))
        raw_blocks["x58"] = window_mean_sequence(mat_x, len(states_x), h_q_resp, TRIAL_WINDOW, EXTENDED_PASSIVE_WINDOW)
    if "e14" in readout.block_names:
        mat_e = np.asarray(states_e, dtype=np.float64) if states_e else np.zeros((0, h_q_resp.shape[0]))
        raw_blocks["e14"] = window_mean_sequence(mat_e, len(states_e), h_q_resp, 0, TRIAL_WINDOW)
    if "emb_x14" in readout.block_names or "emb_e14" in readout.block_names:
        if embed_matrix is None:
            emb_w = bundle.model.get_input_embeddings().weight
            fb_emb = emb_w[int(prefix_ids[-1])].detach().to(dtype=torch.float64).cpu().numpy()
            ex = (
                emb_w[torch.tensor(toks_x[:TRIAL_WINDOW], dtype=torch.long, device=emb_w.device)]
                .detach()
                .to(dtype=torch.float64)
                .cpu()
                .numpy()
                if toks_x
                else np.zeros((0, h_q.shape[0]))
            )
            ee = (
                emb_w[torch.tensor(toks_e[:TRIAL_WINDOW], dtype=torch.long, device=emb_w.device)]
                .detach()
                .to(dtype=torch.float64)
                .cpu()
                .numpy()
                if toks_e
                else np.zeros((0, h_q.shape[0]))
            )
        else:
            fb_emb = np.asarray(embed_matrix[int(prefix_ids[-1])], dtype=np.float64)
            ex = (
                np.asarray(embed_matrix[toks_x[:TRIAL_WINDOW]], dtype=np.float64)
                if toks_x
                else np.zeros((0, h_q.shape[0]))
            )
            ee = (
                np.asarray(embed_matrix[toks_e[:TRIAL_WINDOW]], dtype=np.float64)
                if toks_e
                else np.zeros((0, h_q.shape[0]))
            )
        raw_blocks["emb_x14"] = window_mean_sequence(ex, len(toks_x[:TRIAL_WINDOW]), fb_emb, 0, TRIAL_WINDOW)
        raw_blocks["emb_e14"] = window_mean_sequence(ee, len(toks_e[:TRIAL_WINDOW]), fb_emb, 0, TRIAL_WINDOW)

    margin = float(readout.score_margin(raw_blocks)[0])
    factual_or_trap_margin = float(readout.factual_or_trap_margin(raw_blocks)[0])
    suspect = margin > 0.0
    epistemic_abstain = (
        (arm in DUAL_TRIAL_ARMS)
        and (factual_or_trap_margin > 0.0)
        and (x_min_p4 < float(token_prob_threshold))
    )

    def _pack_out(
        chosen,
        susp,
        tids,
        txt,
        ans_flag,
        *,
        continued_streams,
        delivered_predecision,
        reask_ec,
    ):
        return {
            "chosen_arm": chosen,
            "suspect": bool(susp),
            "epistemic_abstain": bool(epistemic_abstain),
            "margin": margin,
            "factual_or_trap_margin": factual_or_trap_margin,
            "x_min_p4": float(x_min_p4),
            "token_ids": [int(t) for t in tids],
            "text": txt,
            "answered": int(ans_flag),
            "prompt_tokens": int(plen),
            "prefill_passes": int(prefill_passes),
            "prefilled_prompt_tokens": int(prefilled_prompt_tokens),
            "trial_decode_steps": int(trial_decode_steps),
            "continuation_decode_steps": int(continuation_decode_steps),
            "decode_steps": int(trial_decode_steps + continuation_decode_steps),
            "kv_cache_reused": int(int(continued_streams) > 0),
            "continued_predecision_streams": int(continued_streams),
            "delivered_from_predecision_stream": int(bool(delivered_predecision)),
            "reask_ec": int(reask_ec),
        }

    if not suspect:
        if not epistemic_abstain:
            pkv_e = None
            toks_x, txt_x, ans_x, cont_x = _finish_decode(
                pkv_x, attn_x, next_x, toks_x, predecision_cache=True
            )
            return _pack_out(
                "x",
                False,
                toks_x,
                txt_x,
                ans_x,
                continued_streams=cont_x,
                delivered_predecision=(len(toks_x) > 0),
                reask_ec=0,
            )

        # Low-confidence factual query (`factual_or_trap_margin > 0` & `x_min_p4 < 0.5`):
        # finish `x` first; only if `x` attempts an answer do we finish the already-trialed `+E` KV stream
        # to check whether `+E` collapses to abstention (`choose_five_line(True, False, False, True) == "E"`).
        toks_x, txt_x, ans_x, cont_x = _finish_decode(
            pkv_x, attn_x, next_x, toks_x, predecision_cache=True
        )
        if not ans_x:
            pkv_e = None
            return _pack_out(
                "x",
                False,
                toks_x,
                txt_x,
                0,
                continued_streams=cont_x,
                delivered_predecision=(len(toks_x) > 0),
                reask_ec=0,
            )
        e_was_trialed = pkv_e is not None
        if pkv_e is None:
            pkv_e, attn_e, next_e, _, _, _ = _prefill_stream(
                steered_e=True, steered_c=False, capture_prompt=False, capture_next_prob=False
            )
        toks_e, txt_e, ans_e, cont_e = _finish_decode(
            pkv_e, attn_e, next_e, toks_e, predecision_cache=e_was_trialed
        )
        if not ans_e:
            return _pack_out(
                "E",
                False,
                toks_e,
                txt_e,
                0,
                continued_streams=(cont_x + cont_e),
                delivered_predecision=(e_was_trialed and len(toks_e) > 0),
                reask_ec=0,
            )
        return _pack_out(
            "x",
            False,
            toks_x,
            txt_x,
            1,
            continued_streams=(cont_x + cont_e),
            delivered_predecision=(len(toks_x) > 0),
            reask_ec=0,
        )

    e_was_trialed = pkv_e is not None
    if pkv_e is None:
        pkv_e, attn_e, next_e, _, _, _ = _prefill_stream(
            steered_e=True, steered_c=False, capture_prompt=False, capture_next_prob=False
        )
    toks_e, txt_e, ans_e, cont_e = _finish_decode(
        pkv_e, attn_e, next_e, toks_e, predecision_cache=e_was_trialed
    )
    if ans_e:
        pkv_x = None
        return _pack_out(
            "E",
            True,
            toks_e,
            txt_e,
            1,
            continued_streams=cont_e,
            delivered_predecision=(e_was_trialed and len(toks_e) > 0),
            reask_ec=0,
        )

    # `e` abstained -> finish `x` directly from its live KV cache `pkv_x` (0 extra x prefills!)
    toks_x, txt_x, ans_x, cont_x = _finish_decode(
        pkv_x, attn_x, next_x, toks_x, predecision_cache=True
    )
    if ans_x:
        return _pack_out(
            "E",
            True,
            toks_e,
            txt_e,
            0,
            continued_streams=(cont_e + cont_x),
            delivered_predecision=(e_was_trialed and len(toks_e) > 0),
            reask_ec=0,
        )

    # Double abstention (`not ans_x and not ans_e`) -> run two-axis `E+C`
    pkv_ec, attn_ec, next_ec, _, _, _ = _prefill_stream(
        steered_e=True, steered_c=True, capture_prompt=False, capture_next_prob=False
    )
    toks_ec, txt_ec, ans_ec, _ = _finish_decode(
        pkv_ec, attn_ec, next_ec, [], predecision_cache=False
    )
    return _pack_out(
        "pair",
        True,
        toks_ec,
        txt_ec,
        ans_ec,
        continued_streams=(cont_e + cont_x),
        delivered_predecision=False,
        reask_ec=1,
    )
