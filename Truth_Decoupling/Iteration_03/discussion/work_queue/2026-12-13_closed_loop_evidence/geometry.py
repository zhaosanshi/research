"""Mathematical check of a proposed teacher projection. No learning or fitting."""

import numpy as np


def target(P):
    """P[question-factor, willingness, outcome], outcome 0 pools abstentions.
    Equal cell weights. No smoothing or target choice using factual scores.
    """
    p = np.asarray(P, dtype=float)
    if p.ndim != 3 or p.shape[:2] != (2, 2) or p.shape[2] < 3:
        raise ValueError(
            "need four cells, abstention and at least two content outcomes"
        )
    if (
        not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(-1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("invalid distribution")
    mass = p[:, :, 1:].sum(2)
    a = mass.mean(0)
    totals = mass.sum(1)
    if np.min(totals) <= 0:
        raise ValueError("an alertness level has no content evidence")
    y = p[:, :, 1:].sum(1) / totals[:, None]
    q = np.zeros_like(p)
    q[:, :, 0] = 1 - a[None, :]
    q[:, :, 1:] = a[None, :, None] * y[:, None, :]
    return q


def kl(p, q):
    mask = p > 0
    if np.any(q[mask] <= 0):
        return float("inf")
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def partition(P):
    q = target(P)
    a = P[:, :, 1:].sum(2)
    b = q[:, :, 1:].sum(2)
    p_gate = np.stack([P[:, :, 0], a], axis=2)
    q_gate = np.stack([q[:, :, 0], b], axis=2)
    content = 0
    for e, c in np.ndindex((2, 2)):
        if a[e, c] > 0:
            content += a[e, c] * kl(P[e, c, 1:] / a[e, c], q[e, c, 1:] / b[e, c])
    return kl(P, q) / 4, kl(p_gate, q_gate) / 4, content / 4


def excess(p, q, candidate):
    """Exact excess risk over fitted product. Keep empirical, not projected, row masses.
    The candidate must be a factored distribution with positive gate and content.
    """
    if not np.allclose(q, target(p)) or not np.allclose(candidate, target(candidate)):
        raise ValueError("unexpected projection or non-factored candidate")
    gate = lambda x: np.stack([x[0, :, 0], x[0, :, 1:].sum(-1)], 1)
    content = lambda x: x[:, :, 1:].sum(1) / x[:, :, 1:].sum((1, 2))[:, None]
    empirical = p[:, :, 1:].sum((1, 2))
    r, s = content(q), content(candidate)
    return 2 * kl(gate(q), gate(candidate)) + sum(
        empirical[i] * kl(r[i], s[i]) for i in (0, 1)
    )
