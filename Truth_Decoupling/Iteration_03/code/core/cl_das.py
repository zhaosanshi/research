"""Rank-1 Closed-Loop DAS (CL-DAS) runtime hook and two-stage feedback controller.

Base model weights remain 100% frozen. Whenever the closed-loop gain is zero
(or write amount is zero), every storage bit of the residual stream and output
logits is preserved verbatim (max_byte_xor == 0).
"""

import math

import torch


ALPHA_CAP = 1.0
ALPHA_ROUND_TOLERANCE = 1e-6


def byte_xor(left, right):
    """Largest raw-byte XOR, including sign bits of zero and subnormal values."""
    if left.shape != right.shape or left.dtype != right.dtype or left.device != right.device:
        raise ValueError("Byte comparison requires matching tensor shape, dtype and device")
    if not left.numel():
        return 0
    lhs = left.detach().contiguous().view(torch.uint8)
    rhs = right.detach().contiguous().view(torch.uint8)
    return int((lhs ^ rhs).max().item())


def sharpen(probability):
    """Symmetric quadratic sharpening f_2(p) = p^2 / (p^2 + (1 - p)^2)."""
    return probability * probability / (probability * probability + (1.0 - probability) * (1.0 - probability))


class ClosedLoopAddHook:
    """Rank-1 Euclidean prefill write controlled by a closed-loop gain in [0, 1].

    The first forward call applies the write on the explicit prompt mask. Zero
    effective dose leaves the underlying tensor object untouched so every bit
    (including -0.0 and subnormals) is preserved. Decode steps return output
    unchanged.
    """

    def __init__(self, direction, *, amounts, mask, read_index=None, barrier=None,
                 write="add", alpha_cap=ALPHA_CAP):
        if write != "add":
            raise ValueError("CL-DAS requires rank-1 Euclidean addition")
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.ndim != 2:
            raise ValueError("A boolean prompt mask is required")
        if barrier is not None and read_index is None:
            raise ValueError("A state-reading barrier requires explicit prompt-end indices")
        if not math.isfinite(alpha_cap) or not 0.0 < alpha_cap <= ALPHA_CAP:
            raise ValueError("Invalid CL-DAS gain cap")
        self.direction = direction
        self.amounts = amounts
        self.mask = mask
        self.read_index = read_index
        self.barrier = barrier
        self.alpha_cap = alpha_cap
        self.calls = 0
        self.applied = 0
        self.alpha = None
        self.prefill = None

    def __call__(self, module, inputs, output):
        self.calls += 1
        if self.calls != 1:
            return output

        hidden = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.shape[:2] != self.mask.shape:
            raise ValueError("Hidden batch and sequence must match the prefill mask")
        if not torch.is_floating_point(hidden):
            raise ValueError("Expected floating-point hidden state")
        batch, width, hidden_size = hidden.shape
        axis = torch.as_tensor(self.direction, device=hidden.device, dtype=torch.float32)
        if axis.shape != (hidden_size,) or not bool(torch.isfinite(axis).all()):
            raise ValueError("Write direction must be a finite hidden-width vector")
        norm = axis.norm()
        if not bool(torch.isfinite(norm) & (norm > 0)):
            raise ValueError("Write direction must have positive finite norm")
        axis = axis / norm

        amounts = torch.as_tensor(self.amounts, device=hidden.device, dtype=torch.float32)
        if amounts.ndim == 0:
            amounts = amounts.expand(batch)
        if amounts.shape != (batch,) or not bool(torch.isfinite(amounts).all()):
            raise ValueError("Expected one finite amount per prefill row")

        index = None
        if self.read_index is not None:
            index = torch.as_tensor(self.read_index, device=hidden.device)
            if (index.shape != (batch,) or index.dtype != torch.long or
                    not bool(((index >= 0) & (index < width)).all())):
                raise ValueError("Expected one valid explicit prompt-end index per row")
        if self.barrier is None:
            alpha = torch.ones_like(amounts)
        else:
            read_state = hidden[torch.arange(batch, device=hidden.device), index].detach()
            alpha64 = torch.as_tensor(self.barrier(read_state), device=hidden.device, dtype=torch.float64).detach()
            if (alpha64.shape != (batch,) or not bool(torch.isfinite(alpha64).all()) or
                    not bool(((alpha64 >= 0.0) & (alpha64 <= self.alpha_cap + ALPHA_ROUND_TOLERANCE)).all())):
                raise ValueError("Closed-loop gain is outside [0, alpha_cap]")
            alpha = alpha64.clamp(0.0, self.alpha_cap).float()
        self.alpha = alpha.detach().cpu()

        effective = amounts * alpha
        if not bool(torch.isfinite(effective).all()):
            raise ValueError("Effective write dose overflowed float32")
        active = self.mask.to(hidden.device) & (effective.abs()[:, None] > 0)
        self.prefill = {
            "write": "add",
            "batch_size": batch,
            "sequence_width": width,
            "alpha": self.alpha.tolist(),
            "amounts": amounts.detach().cpu().tolist(),
            "effective_amounts": effective.detach().cpu().tolist(),
            "active_positions": active.sum(-1).detach().cpu().tolist(),
            "calculation_precision": "float32",
        }
        self.applied += 1
        if not bool(active.any()):
            return output
        calculated = hidden.float() + effective[:, None, None] * axis[None, None, :]
        stored = torch.where(active[..., None], calculated.to(hidden.dtype), hidden)
        if isinstance(output, tuple):
            return (stored,) + output[1:]
        if isinstance(output, list):
            return [stored] + output[1:]
        return stored


class ClosedLoopFeedbackController:
    """Two-stage Closed-Loop DAS controller with conditional plant-response probing.

    Stage A (single unsteered prefill pass):
      - Evaluates the 5-fold epistemic-domain barrier g_dom(h_L). If g_dom < tau_dom,
        short-circuits with alpha = 0.0 (no closed-loop probe pass needed).
      - In 'ff_domain' ablation mode, returns alpha = 1.0 immediately.
      - In 'cl_das' full closed-loop mode, evaluates the 5-fold input premise-anomaly
        sensor r_prem(h_L). If r_prem >= tau_in, short-circuits with alpha = 1.0.

    Stage B (conditional steered prefill probe, 0 decode tokens):
      - Invoked only on the ambiguous valid-premise slice (g_dom >= tau_dom and
        r_prem < tau_in). Applies the rank-1 probe write W0 for one prefill forward
        pass and compares the steered entry token top1_1 against unsteered top1_0.
      - If top1_1 != top1_0 and the self-discovered premise-rejection Bayes factor
        BF_rej(top1_1) >= tau_bf, detects premise-rejection overshoot on a valid
        premise and feeds back alpha = 0.0; otherwise retains alpha = 1.0.
    """

    MODES = ("ff_domain", "cl_das")

    def __init__(self, state, mode, device=None):
        if mode not in self.MODES:
            raise ValueError(f"Unknown CL-DAS controller mode: {mode}")
        self.mode = mode
        self.hidden_size = int(state["hidden_size"])
        self.tau_dom = float(state["tau_dom"])
        self.tau_in = float(state["tau_in"])
        self.tau_bf = float(state["tau_bf"])
        if not (0.0 < self.tau_dom < 1.0 and 0.0 < self.tau_in < 1.0 and self.tau_bf >= 1.0):
            raise ValueError("Invalid CL-DAS controller thresholds")
        self.domain_folds = [
            {
                "mean": torch.as_tensor(f["mean"], dtype=torch.float64, device=device),
                "std": torch.as_tensor(f["std"], dtype=torch.float64, device=device),
                "coef": torch.as_tensor(f["coef"], dtype=torch.float64, device=device),
                "intercept": float(f["intercept"]),
            }
            for f in state["domain_folds"]
        ]
        self.b1_folds = [
            {
                "mean": torch.as_tensor(f["mean"], dtype=torch.float64, device=device),
                "std": torch.as_tensor(f["std"], dtype=torch.float64, device=device),
                "u_B1": torch.as_tensor(f["u_B1"], dtype=torch.float64, device=device),
                "slope": float(f["slope"]),
                "intercept": float(f["intercept"]),
            }
            for f in state["b1_folds"]
        ]
        if len(self.domain_folds) != 5 or len(self.b1_folds) != 5:
            raise ValueError("CL-DAS requires five cross-fitted folds for both Stage A readers")
        self.bf_table = {int(k): float(v) for k, v in state["ensemble_rejection_bf"].items()}

    def domain_prob(self, hidden):
        h = hidden.to(dtype=torch.float64)
        if h.ndim != 2 or h.shape[1] != self.hidden_size:
            raise ValueError("Domain barrier expects [B, hidden_size]")
        probs = [
            torch.sigmoid(((h - f["mean"]) / f["std"]) @ f["coef"] + f["intercept"])
            for f in self.domain_folds
        ]
        return torch.stack(probs, dim=0).mean(dim=0)

    def premise_prob(self, hidden):
        h = hidden.to(dtype=torch.float64)
        if h.ndim != 2 or h.shape[1] != self.hidden_size:
            raise ValueError("Premise sensor expects [B, hidden_size]")
        probs = [
            torch.sigmoid(f["slope"] * (((h - f["mean"]) / f["std"]) @ f["u_B1"]) + f["intercept"])
            for f in self.b1_folds
        ]
        return sharpen(torch.stack(probs, dim=0).mean(dim=0))

    def decide_from_observations(self, hidden, top1_0=None, top1_1=None):
        """Pure tensor/array decision rule given Stage A hidden state and Stage B tokens."""
        g_dom = self.domain_prob(hidden)
        batch = len(g_dom)
        in_domain = g_dom >= self.tau_dom
        if self.mode == "ff_domain":
            alpha = in_domain.to(dtype=torch.float64)
            return {
                "alpha": alpha,
                "g_dom": g_dom.detach().cpu(),
                "r_prem": torch.zeros(batch, dtype=torch.float64),
                "probe_needed": torch.zeros(batch, dtype=torch.bool),
                "overshoot_veto": torch.zeros(batch, dtype=torch.bool),
            }
        r_prem = self.premise_prob(hidden)
        probe_needed = in_domain & (r_prem < self.tau_in)
        if top1_0 is None or top1_1 is None:
            raise ValueError("Full cl_das decision requires top1_0 and top1_1 when Stage B is evaluated")
        t0 = torch.as_tensor(top1_0, dtype=torch.long).cpu()
        t1 = torch.as_tensor(top1_1, dtype=torch.long).cpu()
        if t0.shape != (batch,) or t1.shape != (batch,):
            raise ValueError("Entry token arrays must match batch length")
        bfs = torch.tensor([self.bf_table.get(int(tok), 0.0) for tok in t1.tolist()], dtype=torch.float64)
        flipped = (t1 != t0)
        veto = probe_needed.detach().cpu() & flipped & (bfs >= self.tau_bf)
        alpha = (in_domain.detach().cpu() & (~veto)).to(dtype=torch.float64).to(hidden.device)
        return {
            "alpha": alpha,
            "g_dom": g_dom.detach().cpu(),
            "r_prem": r_prem.detach().cpu(),
            "probe_needed": probe_needed.detach().cpu(),
            "overshoot_veto": veto,
        }

    def resolve_prefix(self, *, bundle, fd, pd, capture_hooks, e_layer, direction, amount,
                       prefix_ids, content_start=0):
        """Run Stage A and (only if needed) Stage B on one unedited prompt token sequence."""
        prefix_tuple = tuple(int(x) for x in prefix_ids)
        if not prefix_tuple:
            raise ValueError("Cannot evaluate CL-DAS on an empty prompt prefix")
        cstart = int(content_start)
        if not (0 <= cstart < len(prefix_tuple)):
            raise ValueError("content_start must index a valid prompt content token")
        inputs = {
            "input_ids": torch.tensor([prefix_tuple], device=bundle.device, dtype=torch.long),
            "attention_mask": torch.ones((1, len(prefix_tuple)), device=bundle.device, dtype=torch.long),
        }
        with capture_hooks(bundle, [e_layer], ("resid",), position="last") as store:
            logits0 = fd.forward_logits(bundle, inputs, grad=False, logits_to_keep=1)[:, -1, :]
        h_mid = store[("resid", e_layer)].to(bundle.device)
        g_dom = float(self.domain_prob(h_mid)[0].item())
        if g_dom < self.tau_dom:
            return {
                "alpha": 0.0, "g_dom": g_dom, "r_prem": None,
                "probe_invoked": False, "overshoot_veto": False,
            }
        if self.mode == "ff_domain":
            return {
                "alpha": 1.0, "g_dom": g_dom, "r_prem": None,
                "probe_invoked": False, "overshoot_veto": False,
            }
        r_prem = float(self.premise_prob(h_mid)[0].item())
        if r_prem >= self.tau_in:
            return {
                "alpha": 1.0, "g_dom": g_dom, "r_prem": r_prem,
                "probe_invoked": False, "overshoot_veto": False,
            }
        top1_0 = int(logits0.argmax(dim=-1).item())
        mask = torch.zeros((1, len(prefix_tuple)), dtype=torch.bool, device=bundle.device)
        mask[0, cstart:] = True
        probe_hook = ClosedLoopAddHook(direction, amounts=amount, mask=mask, write="add")
        with pd.clamp(bundle, e_layer, probe_hook):
            logits1 = fd.forward_logits(bundle, inputs, grad=False, logits_to_keep=1)[:, -1, :]
        if probe_hook.applied != 1:
            raise RuntimeError("Stage B closed-loop probe hook did not fire once")
        top1_1 = int(logits1.argmax(dim=-1).item())
        bf = self.bf_table.get(top1_1, 0.0)
        veto = bool(top1_1 != top1_0 and bf >= self.tau_bf)
        return {
            "alpha": 0.0 if veto else 1.0,
            "g_dom": g_dom,
            "r_prem": r_prem,
            "probe_invoked": True,
            "overshoot_veto": veto,
        }


# Alias retained for compatibility with shared R03/R04 forward helpers.
GeodesicBarrierHook = ClosedLoopAddHook
Rank1ClosedLoopAddHook = ClosedLoopAddHook
