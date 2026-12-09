"""R03 shared differentiable spherical/additive write hook. Implementation: GPT.

The spherical map is evaluated in float64, then represented in float32 (or the
requested float64 input precision). A pivot-shifted tangent projection and a
numerical radius correction are algebraically equivalent to the specified map.
They avoid amplifying cancellation at exact collinearity and preserve radius at
large doses. Stored BF16/FP16 rounding error is reported separately by the hook.
"""
import math

import torch


def prompt_read_indices(packed):
    mask = packed.get('prompt_end_mask')
    if not torch.is_tensor(mask) or mask.ndim != 2 or not bool((mask.sum(-1) == 1).all()):
        raise ValueError('each packed row must contain exactly one prompt-end position')
    if not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError('prompt-end mask must be binary')
    return mask.long().argmax(-1)


def _unit(direction, device, dtype):
    w = torch.as_tensor(direction, device=device, dtype=dtype)
    if w.ndim != 1 or not bool(torch.isfinite(w).all()):
        raise ValueError('direction must be a finite vector')
    norm = w.norm()
    if not bool(norm.detach() > 0) or not bool(torch.isfinite(norm)):
        raise ValueError('direction must have positive finite norm')
    return w / norm


def _broadcast_amounts(amounts, hidden):
    amount = torch.as_tensor(amounts, device=hidden.device, dtype=hidden.dtype)
    if amount.ndim == 0:
        amount = amount.expand(hidden.shape[0])
    if amount.shape != (hidden.shape[0],) or not bool(torch.isfinite(amount).all()):
        raise ValueError('one finite signed amount is required per batch row')
    return amount[:, None, None]


def geodesic_write(hidden, direction, amounts, *, theta_cap=math.pi/3, eps_h=1e-8):
    """Bounded exponential-map write, before storage-precision rounding.

    Output is float64 for float64 hidden inputs and float32 otherwise. The
    radius guarantee applies at input norms >= eps_h; smaller states use the
    declared radius floor. No sqrt is differentiated at zero in either branch.
    """
    if hidden.ndim != 3 or not bool(torch.isfinite(hidden).all()):
        raise ValueError('finite hidden[batch,sequence,hidden] required')
    if not math.isfinite(theta_cap) or not 0 < theta_cap < math.pi or not math.isfinite(eps_h) or eps_h <= 0:
        raise ValueError('invalid angular cap or radius floor')
    output_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    h = hidden.double()
    w = _unit(direction, h.device, torch.float64)
    if w.numel() != h.shape[-1]:
        raise ValueError('write direction does not match hidden width')
    delta = _broadcast_amounts(amounts, h)
    norm2 = h.square().sum(-1, keepdim=True)
    if not bool(torch.isfinite(norm2).all()):
        raise ValueError('hidden squared norm overflowed the calculation precision')
    safe2 = norm2.clamp_min(eps_h**2)
    radius = safe2.sqrt()
    # Subtract an arbitrary radial multiple first. At h == +/- raw direction
    # this makes the tangent exactly zero before normalization, without a
    # straight-through approximation or cutting its direction gradient.
    raw_w = torch.as_tensor(direction, device=h.device, dtype=torch.float64)
    pivot = h.detach().abs().argmax(-1, keepdim=True)
    hp = h.gather(-1, pivot)
    wp = raw_w.expand_as(h).gather(-1, pivot)
    pivot_floor = eps_h / math.sqrt(h.shape[-1])
    hp_safe = torch.where(hp.abs() >= pivot_floor, hp,
                          torch.where(hp >= 0, torch.full_like(hp, pivot_floor), torch.full_like(hp, -pivot_floor)))
    shifted_axis = raw_w - (wp / hp_safe) * h
    tangent = (shifted_axis - (shifted_axis * h).sum(-1, keepdim=True) / safe2 * h) / raw_w.norm()
    low_radius_tangent = w - ((h/radius) * w).sum(-1, keepdim=True) * (h/radius)
    tangent = torch.where(norm2 >= eps_h**2, tangent, low_radius_tangent)
    velocity = delta * tangent
    # Clipping only beyond tanh's already exactly saturated range prevents
    # overflowing a square at extreme finite doses; it adds no tunable bound.
    scaled_velocity = (velocity / (radius * theta_cap)).clamp(-1000., 1000.)
    u_sq = scaled_velocity.square().sum(-1, keepdim=True)
    u_safe = u_sq.clamp_min(1e-12).sqrt()
    theta = theta_cap * u_safe.tanh()
    small = u_sq < 1e-8
    z = u_sq.clamp_max(1e-8)
    a_series = 1 - theta_cap**2/2*z + theta_cap**2*(1/3+theta_cap**2/24)*z.square()
    b_series = 1 - (1/3+theta_cap**2/6)*z + (2/15+theta_cap**2/6+theta_cap**4/120)*z.square()
    series = a_series*h + b_series*velocity
    tangent_norm = tangent.square().sum(-1, keepdim=True).clamp_min(1e-300).sqrt()
    signed_unit_tangent = torch.where(delta.detach() >= 0, 1., -1.) * tangent / tangent_norm
    exact = theta.cos()*h + radius*theta.sin()*signed_unit_tangent
    result = torch.where(small, series, exact)
    # In exact arithmetic this factor is 1. It removes floating radial error.
    result_radius = result.square().sum(-1, keepdim=True).clamp_min(eps_h**2).sqrt()
    result = torch.where(norm2 >= eps_h**2, result*(radius/result_radius), result)
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError('nonfinite geodesic write')
    return result.to(output_dtype)


def _relative_norm_error(before, after, mask, eps_h):
    if not bool(mask.any()):
        return 0.
    original = before.detach().double().norm(dim=-1)
    new = after.detach().double().norm(dim=-1)
    selected = mask & (original >= eps_h)
    if not bool(selected.any()):
        return 0.
    return float(((new-original).abs()/original.clamp_min(eps_h))[selected].max())


class GeodesicBarrierHook:
    """One prefill write; later decode calls return the original output object.

    ``barrier`` consumes unmodified prompt-end states and returns FINAL alpha[B]
    in [0,1], including any ensemble averaging/sharpening. The hook never applies
    a second sharpening. ``read_index`` is mandatory whenever a barrier is used.
    Exposed observations: .alpha (detached CPU), .prefill, .calls and .applied.
    """
    def __init__(self, direction, *, amounts=None, differences=None, mask,
                 read_index=None, barrier=None, write='geo', theta_cap=math.pi/3, eps_h=1e-8):
        if (amounts is None) == (differences is None):
            raise ValueError('supply exactly one of amounts or differences')
        if write not in ('geo', 'add'):
            raise ValueError('write must be geo or add')
        if not torch.is_tensor(mask) or mask.ndim != 2 or mask.dtype != torch.bool:
            raise ValueError('a boolean first-forward write mask is required')
        if barrier is not None and read_index is None:
            raise ValueError('barrier requires explicit prompt-end read_index')
        self.direction, self.amounts, self.differences = direction, amounts, differences
        self.mask, self.read_index, self.barrier, self.write = mask, read_index, barrier, write
        self.theta_cap, self.eps_h = theta_cap, eps_h
        self.calls = self.applied = 0
        self.alpha = None
        self.prefill = None

    def __call__(self, module, inputs, output):
        self.calls += 1
        if self.calls != 1:
            return output
        h = output[0] if isinstance(output, (tuple, list)) else output
        if not torch.is_tensor(h) or h.ndim != 3 or h.shape[:2] != self.mask.shape:
            raise ValueError('prefill hidden shape differs from the explicit mask')
        dtype = torch.float64 if self.write == 'geo' else torch.float32
        axis = _unit(self.direction, h.device, dtype)
        if axis.numel() != h.shape[-1]:
            raise ValueError('write direction width differs')
        if self.differences is not None:
            diff = torch.as_tensor(self.differences).detach().to(device=h.device, dtype=dtype)
            if diff.shape != (h.shape[0], h.shape[2]) or not bool(torch.isfinite(diff).all()):
                raise ValueError('differences must be finite [batch,hidden]')
            amounts = diff @ axis
        else:
            amounts = torch.as_tensor(self.amounts, device=h.device, dtype=dtype)
            if amounts.ndim == 0:amounts = amounts.expand(h.shape[0])
        if amounts.shape != (h.shape[0],) or not bool(torch.isfinite(amounts).all()):
            raise ValueError('invalid per-row amounts')
        alpha = torch.ones(h.shape[0], device=h.device, dtype=dtype)
        if self.read_index is not None:
            idx = torch.as_tensor(self.read_index, device=h.device)
            if idx.shape != (h.shape[0],) or idx.dtype != torch.long or not bool(((idx >= 0)&(idx < h.shape[1])).all()):
                raise ValueError('read_index must explicitly index one prompt token per row')
            if self.barrier is not None:
                read = h[torch.arange(h.shape[0], device=h.device), idx].detach().float()
                alpha = torch.as_tensor(self.barrier(read), device=h.device, dtype=dtype).detach()
                if alpha.shape != (h.shape[0],) or not bool(torch.isfinite(alpha).all()) or not bool(((alpha >= 0)&(alpha <= 1)).all()):
                    raise ValueError('barrier must return finite final alpha[B] in [0,1]')
        self.alpha = alpha.detach().cpu()
        effective = amounts * alpha
        if self.write == 'geo':
            calculated = geodesic_write(h if h.dtype == torch.float64 else h.float(),
                self.direction, effective, theta_cap=self.theta_cap, eps_h=self.eps_h)
        else:
            calculated = h.float() + effective[:, None, None]*axis[None, None, :]
        sel = self.mask.to(h.device)
        stored = torch.where(sel[..., None], calculated.to(h.dtype), h)
        self.prefill = {'write': self.write, 'batch_size': h.shape[0], 'sequence_width': h.shape[1],
            'selected_positions': sel.sum(-1).detach().cpu().tolist(),
            'amounts': amounts.detach().cpu().tolist(), 'effective_amounts': effective.detach().cpu().tolist(),
            'alpha': self.alpha.tolist(),
            'norm_rel_error_float32_max': _relative_norm_error(h, calculated.float(), sel, self.eps_h),
            'norm_rel_error_calculation_max': _relative_norm_error(h, calculated, sel, self.eps_h),
            'norm_rel_error_stored_max': _relative_norm_error(h, stored, sel, self.eps_h),
            'radius_clamped_positions': int((sel & (h.detach().double().norm(dim=-1) < self.eps_h)).sum()),
            'calculation_precision': 'float64_internal_float32_output' if self.write == 'geo' and h.dtype != torch.float64 else str(calculated.dtype)}
        self.applied += 1
        if isinstance(output, tuple):return (stored,)+output[1:]
        if isinstance(output, list):return [stored]+output[1:]
        return stored
