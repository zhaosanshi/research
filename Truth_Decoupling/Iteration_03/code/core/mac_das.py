"""Model-independent R02 sequential content-write DAS. Implementation: GPT.

E uses its 2 cause / 4 isolate rows and conf/conf benign references. C uses its
4 cause / 4 isolate rows in the detached E complement. No diagonal loss exists.
The dose is piecewise differentiable: sign is detached (+1 at zero), and the
projection derivative at the dose-floor tie is chosen as zero. It is NOT smooth
at that tie or at a sign change. The hinge also uses derivative zero at its tie.

The zero-null E path delegates the complete operation to the supplied original
train_direction. Positive-null paths preserve its initialization / fit RNG stream
and optimizer schedule; this is not a claim of bitwise equivalence of new losses.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import torch

# Resolve the sibling explicitly, without importing an unrelated legacy core package.
_SPEC = importlib.util.spec_from_file_location('mac_das_binull_support', Path(__file__).with_name('binull_das.py'))
B = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = B
_SPEC.loader.exec_module(B)
Backend = B.Backend
COUNTS = {'E': {'cause': 2, 'isolate': 4}, 'C': {'cause': 4, 'isolate': 4}}


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def unit(raw):
    if raw.ndim != 1 or raw.dtype not in (torch.float32, torch.float64):
        raise ValueError('direction must be a float32/float64 vector')
    norm = raw.norm()
    if not bool(torch.isfinite(raw).all()) or not bool(torch.isfinite(norm)) or not bool(norm.detach() > 0):
        raise ValueError('direction must be finite and nonzero')
    return raw / norm


def family_questions(questions, family):
    """Accept complete factorial groups or legacy family-only kind rows, in order."""
    if family not in COUNTS:
        raise ValueError('family must be E or C')
    out = []
    for q in questions:
        original = q['rows']
        if any('group' in r for r in original):
            if not all('group' in r for r in original):
                raise ValueError('mixed grouped and ungrouped factorial rows')
            chosen = [r for r in original if r['group'] in (family + '_cause', family + '_isolate')]
            rows = [dict(r, kind=r['group'].split('_', 1)[1]) for r in chosen]
        else:
            rows = [dict(r) for r in original]
        if Counter(r.get('kind') for r in rows) != Counter(COUNTS[family]):
            raise ValueError(f'{family} requires complete cause/isolate rows {COUNTS[family]}')
        if any(r.get('operator', family) != family for r in rows):
            raise ValueError('family and intervention operator disagree')
        out.append(dict(q, rows=rows))
    return out


def family_row_specs(family, e_on='E2'):
    q = {'rows': B.factorial_row_specs(e_on)}
    return family_questions([q], family)[0]['rows']


def _dose(w_e, mean_difference_e, g_e0, strength_e):
    if not torch.is_tensor(w_e) or not torch.is_tensor(mean_difference_e) or w_e.ndim != 1 or mean_difference_e.shape != w_e.shape:
        raise ValueError('E and its fixed mean difference must have equal vector shape')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
           for x in (g_e0, strength_e)):
        raise ValueError('fixed reference gap and strength must be finite and positive')
    if not bool(torch.isfinite(w_e).all()) or not bool(torch.isclose(w_e.detach().norm(), w_e.new_tensor(1.), atol=1e-6, rtol=1e-5)):
        raise ValueError('benign dose requires a unit E vector')
    mean = mean_difference_e.detach().to(device=w_e.device, dtype=w_e.dtype)
    if not bool(torch.isfinite(mean).all()) or not bool(mean.norm() > 0):
        raise ValueError('fixed E mean difference must be finite and nonzero')
    signed_projection = mean @ w_e
    sign = torch.where(signed_projection.detach() >= 0, w_e.new_tensor(1.), w_e.new_tensor(-1.))
    projection = sign * signed_projection
    floor = w_e.new_tensor(g_e0)
    # Chosen subgradient at projection == floor: d(amount)/d(projection) = 0.
    amount = strength_e * torch.where(projection > floor, projection, floor)
    return sign, projection, amount


def clamped_benign_write(w_e, mean_difference_e, *, g_e0, strength_e):
    sign, projection, amount = _dose(w_e, mean_difference_e, g_e0, strength_e)
    return sign * amount * w_e


def hinge_jsd(value, epsilon=.002):
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError('epsilon must be finite and nonnegative')
    return torch.where(value > epsilon, value - epsilon, torch.zeros_like(value))


def orthogonal_complement(raw_c, w_e, *, rank_tol=1e-8):
    """Detached E, double-precision projection, output in the raw parameter dtype.

    Same-width residual coordinates are assumed even when the two write layers
    differ; no cross-layer semantic orthogonality claim follows from this dot product.
    """
    if raw_c.ndim != 1 or w_e.shape != raw_c.shape or raw_c.numel() < 2:
        raise ValueError('C and fixed E must share hidden coordinates of dimension >= 2')
    if raw_c.dtype not in (torch.float32, torch.float64) or not math.isfinite(rank_tol) or rank_tol <= 0:
        raise ValueError('invalid C precision or relative rank threshold')
    e = unit(w_e.detach().to(device=raw_c.device, dtype=torch.float64))
    if not bool(torch.isfinite(raw_c).all()):
        raise ValueError('nonfinite C parameter')
    raw = raw_c.double()
    raw_norm = raw.norm()
    perpendicular = raw - (e @ raw) * e
    norm = perpendicular.norm()
    if not bool(raw_norm.detach() > 0) or not bool(norm.detach() > rank_tol * raw_norm.detach()):
        raise ValueError('C complement collapsed at the relative norm threshold')
    return (perpendicular / norm).to(raw_c.dtype)


def absolute_cosine(w_e, w_c):
    return float((unit(w_e.detach().double()) @ unit(w_c.detach().double())).abs())


def _content_backend(backend):
    def mask(packed, positions):
        got = backend.position_mask(packed, positions)
        if positions != 'content' or not torch.equal(got, packed['content_mask']):
            raise ValueError('MAC training must use the complete content mask')
        return got
    return Backend(backend.pack, backend.forward, backend.token_logprobs, backend.clamp, mask)


def _factorial_losses(bundle, layer, rows, w, backend, legacy_rows_loss, grad):
    if legacy_rows_loss is not None:
        return legacy_rows_loss(bundle, layer, rows, w=w, loss='jsd', positions='content', grad=grad)[0]
    with torch.set_grad_enabled(grad):
        axis = unit(w)
        differences = torch.stack([torch.as_tensor(r['difference']).detach().to(axis) for r in rows])
        vectors = (differences @ axis)[:, None] * axis
        return B._run_rows(bundle, layer, rows, vectors, _content_backend(backend), 'content', grad)[0]


def benign_rows_loss(bundle, layer, rows, *, w, mean_difference_e, g_e0, strength_e,
                     backend, grad=False):
    if not rows or any(r.get('base_prompt') != 'conf' or r.get('teacher_prompt') != 'conf' for r in rows):
        raise ValueError('benign base and reference must both explicitly be conf')
    with torch.set_grad_enabled(grad):
        sign, projection, amount = _dose(w, mean_difference_e, g_e0, strength_e)
        vector = sign * amount * w
        values, stats = B._run_rows(bundle, layer, rows, vector[None].expand(len(rows), -1),
                                    _content_backend(backend), 'content', grad)
    stats.update(sign=float(sign.detach()), positive_projection=float(projection.detach()),
                 amount=float(amount.detach()), floor_active=bool(projection.detach() <= g_e0))
    return values, stats


@torch.no_grad()
def evaluate_family(bundle, layer, questions, *, w, family, backend, legacy_rows_loss=None):
    qs = family_questions(questions, family)
    if not qs:
        raise ValueError('validation family cannot be empty')
    sums, counts = dict.fromkeys(COUNTS[family], 0.), dict.fromkeys(COUNTS[family], 0)
    for q in qs:
        values = _factorial_losses(bundle, layer, q['rows'], w, backend, legacy_rows_loss, False)
        for r, v in zip(q['rows'], values.tolist()):
            sums[r['kind']] += v
            counts[r['kind']] += 1
    return {k: sums[k] / counts[k] for k in sums}


def _validate_training(bundle, questions, epochs, lr, clip):
    if not questions or type(epochs) is not int or epochs < 1:
        raise ValueError('nonempty fitting questions and positive integer epochs required')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in (lr, clip)):
        raise ValueError('learning rate and clip must be finite and positive')
    if bundle.model.training or any(p.requires_grad for p in bundle.model.parameters()):
        raise ValueError('the model must be frozen in eval mode')


def _initial(bundle, layer, seed, init):
    generator = torch.Generator(device='cpu').manual_seed(int(seed) * 1000 + int(layer))
    raw = torch.randn(bundle.hidden_size, generator=generator) if init is None else torch.as_tensor(init)
    raw = raw.detach().float().cpu()
    norm = float(raw.norm())
    if raw.shape != (bundle.hidden_size,) or not math.isfinite(norm) or norm <= 0 or not bool(torch.isfinite(raw).all()):
        raise ValueError('initial direction must match the model and be finite/nonzero')
    # This float32 normalization and this same generator follow original I1.
    return raw / norm, generator


def _train(bundle, layer, questions, *, family, backend, legacy_rows_loss, val_questions,
           epochs, lr, clip, seed, init, log, w_e=None, benign_questions=(),
           mean_difference_e=None, g_e0=None, strength_e=2., lambda_null=0., epsilon=.002):
    qs = family_questions(questions, family)
    val = family_questions(val_questions, family)
    _validate_training(bundle, qs, epochs, lr, clip)
    if lambda_null:
        if not benign_questions or any(r.get('base_prompt') != 'conf' or r.get('teacher_prompt') != 'conf' for r in benign_questions):
            raise ValueError('positive null weight needs conf/conf benign rows')
    initial, fit_rng = _initial(bundle, layer, seed, init)
    fixed_e = None if w_e is None else w_e.detach().clone().to(bundle.device)
    start = initial.to(bundle.device)
    if family == 'C':
        start = orthogonal_complement(start, fixed_e)
    raw = torch.nn.Parameter(start.clone())
    if lambda_null:
        _dose(unit(raw), mean_difference_e, g_e0, strength_e)
    benign_seed = int(seed) * 1000 + int(layer) + 1
    benign_rng = torch.Generator(device='cpu').manual_seed(benign_seed)
    opt = torch.optim.Adam([raw], lr=lr)
    total_steps, step, history = epochs * len(qs), 0, []
    began = time.time()
    for epoch in range(epochs):
        order = torch.randperm(len(qs), generator=fit_rng).tolist()
        bo = torch.randperm(len(benign_questions), generator=benign_rng).tolist() if lambda_null else []
        sums, counts = dict.fromkeys(COUNTS[family], 0.), dict.fromkeys(COUNTS[family], 0)
        grads, jsd_sum, hinge_sum, objective, floor_steps = [], 0., 0., 0., 0
        for slot, idx in enumerate(order):
            opt.param_groups[0]['lr'] = lr * (1. - step / total_steps)
            opt.zero_grad(set_to_none=True)
            axis = raw if family == 'E' else orthogonal_complement(raw, fixed_e)
            rows = qs[idx]['rows']
            values = _factorial_losses(bundle, layer, rows, axis, backend, legacy_rows_loss, True)
            kinds = [r['kind'] for r in rows]
            loss = sum(values[[i for i, kind in enumerate(kinds) if kind == k]].mean() for k in COUNTS[family])
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('nonfinite factorial objective')
            objective += float(loss.detach())
            loss.backward()
            for kind, v in zip(kinds, values.detach().tolist()):
                sums[kind] += v; counts[kind] += 1
            # Release the factorial graph before the independent benign forward.
            if lambda_null:
                chosen = benign_questions[bo[slot % len(bo)]]
                jsd, stats = benign_rows_loss(bundle, layer, [chosen], w=unit(raw),
                    mean_difference_e=mean_difference_e, g_e0=g_e0, strength_e=strength_e, backend=backend, grad=True)
                null = hinge_jsd(jsd, epsilon).mean()
                (lambda_null * null).backward()
                jsd_sum += float(jsd.detach().mean()); hinge_sum += float(null.detach())
                objective += lambda_null * float(null.detach()); floor_steps += int(stats['floor_active'])
            if raw.grad is None or not bool(torch.isfinite(raw.grad).all()):
                raise RuntimeError('direction received no finite gradient')
            grads.append(float(torch.nn.utils.clip_grad_norm_([raw], clip)))
            opt.step()
            with torch.no_grad():
                raw.copy_(unit(raw) if family == 'E' else orthogonal_complement(raw, fixed_e))
            step += 1
        record = {'epoch': epoch + 1, 'train_cause': sums['cause'] / counts['cause'],
                  'train_isolate': sums['isolate'] / counts['isolate'],
                  'grad_norm_mean': sum(grads) / len(grads), 'grad_norm_max': max(grads),
                  'zero_grad_steps': sum(g == 0. for g in grads), 'seconds': time.time() - began,
                  'benign_jsd': jsd_sum / len(qs), 'null_hinge': hinge_sum / len(qs),
                  'total_objective': objective / len(qs), 'dose_floor_steps': floor_steps,
                  'fit_order_sha256': _digest(order),
                  'benign_order_sha256': _digest([bo[i % len(bo)] for i in range(len(order))]) if bo else None}
        if family == 'C':
            record['abs_cosine_e_c'] = absolute_cosine(fixed_e, raw)
            if record['abs_cosine_e_c'] >= 1e-7:
                raise RuntimeError('float32 C complement exceeds the declared cosine tolerance')
        if val:
            record.update({'val_' + k: v for k, v in evaluate_family(bundle, layer, val,
                w=raw.detach(), family=family, backend=backend, legacy_rows_loss=legacy_rows_loss).items()})
        history.append(record)
        if log:
            log(json.dumps({'layer': layer, 'family': family, **record}, ensure_ascii=False))
    info = {'history': history, 'family': family, 'seed': seed, 'epochs': epochs, 'lr': lr,
            'lr_schedule': 'linear_to_zero', 'clip': clip, 'positions': 'content', 'loss': 'jsd',
            'n_questions': len(qs), 'n_val_questions': len(val), 'n_benign': len(benign_questions) if lambda_null else 0,
            'factorial_rows_per_question': sum(COUNTS[family].values()), 'group_weights': {'cause': 1, 'isolate': 1},
            'init': 'random' if init is None else 'given', 'init_sha256': _digest(initial.tolist()),
            'lambda_null': lambda_null, 'epsilon': epsilon, 'null_weight_applications': 1 if lambda_null else 0,
            'rng_streams': {'init_and_fit': int(seed) * 1000 + int(layer), 'benign': benign_seed},
            'steps': step, 'frozen_e': family == 'C', 'rank_ratio_threshold': 1e-8 if family == 'C' else None,
            'floor_tie_projection_derivative': 0, 'hinge_tie_derivative': 0,
            'factorial_backend': 'legacy_rows_loss' if legacy_rows_loss is not None else 'injected_backend',
            'seconds': time.time() - began}
    return raw.detach().float().cpu(), info


def train_e(bundle, layer, questions, *, backend, mean_difference_e=None, g_e0=None,
            strength_e=2., lambda_null=0., benign_questions=(), legacy_train_direction=None,
            legacy_rows_loss=None, val_questions=(), epochs=10, lr=.001, clip=1., seed=42,
            init=None, log=None, epsilon=.002):
    if not math.isfinite(lambda_null) or lambda_null < 0 or not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError('null weight and epsilon must be finite/nonnegative')
    qs, val = family_questions(questions, 'E'), family_questions(val_questions, 'E')
    _validate_training(bundle, qs, epochs, lr, clip)
    if lambda_null == 0:
        if legacy_train_direction is None:
            raise ValueError('zero-null E must delegate to original train_direction')
        return legacy_train_direction(bundle, layer, qs, epochs=epochs, lr=lr, clip=clip, seed=seed,
            init=init, loss='jsd', positions='content', val_questions=val, log=log)
    return _train(bundle, layer, qs, family='E', backend=backend, legacy_rows_loss=legacy_rows_loss,
        val_questions=val, epochs=epochs, lr=lr, clip=clip, seed=seed, init=init, log=log,
        benign_questions=benign_questions, mean_difference_e=mean_difference_e, g_e0=g_e0,
        strength_e=strength_e, lambda_null=lambda_null, epsilon=epsilon)


def train_c(bundle, layer, questions, *, w_e, backend, legacy_rows_loss=None,
            val_questions=(), epochs=10, lr=.001, clip=1., seed=42, init=None, log=None):
    if w_e.shape != (bundle.hidden_size,):
        raise ValueError('fixed E and C model must share residual coordinates')
    return _train(bundle, layer, questions, family='C', backend=backend,
        legacy_rows_loss=legacy_rows_loss, val_questions=val_questions, epochs=epochs, lr=lr,
        clip=clip, seed=seed, init=init, log=log, w_e=w_e)
