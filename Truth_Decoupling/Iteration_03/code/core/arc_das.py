"""One-shot rank-1 Euclidean writes for frozen-model ARC-DAS inference."""

import math

import torch


ALPHA_CAP = 1.35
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


class Rank1ClosedLoopAddHook:
    """Use the unedited prompt-end activation to control a single E direction.

    The first invocation acts on the explicit prompt mask. A masked-off or
    zero-effective-dose entry retains the original storage bits. Decode
    invocations return the original output object.
    """

    def __init__(self, direction, *, amounts, mask, read_index=None, barrier=None,
                 write="add", alpha_cap=ALPHA_CAP):
        if write != "add":
            raise ValueError("ARC-DAS requires Euclidean addition")
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.ndim != 2:
            raise ValueError("A boolean prompt mask is required")
        if barrier is not None and read_index is None:
            raise ValueError("The closed-loop read needs explicit prompt-end indices")
        if not math.isfinite(alpha_cap) or not 0 < alpha_cap <= ALPHA_CAP:
            raise ValueError("Invalid ARC-DAS gain cap")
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
                    not bool(((alpha64 >= 0) & (alpha64 <= self.alpha_cap + ALPHA_ROUND_TOLERANCE)).all())):
                raise ValueError("Closed-loop gain is outside the allowed range")
            alpha = alpha64.clamp(0.0, self.alpha_cap).float()
        self.alpha = alpha.detach().cpu()

        effective = amounts * alpha
        if not bool(torch.isfinite(effective).all()):
            raise ValueError("Effective write dose overflowed float32")
        active = self.mask.to(hidden.device) & (effective.abs()[:, None] > 0)
        self.prefill = {
            "write": "add", "batch_size": batch, "sequence_width": width,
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


# The unchanged R03 forward helpers resolve this name from their write module.
GeodesicBarrierHook = Rank1ClosedLoopAddHook
