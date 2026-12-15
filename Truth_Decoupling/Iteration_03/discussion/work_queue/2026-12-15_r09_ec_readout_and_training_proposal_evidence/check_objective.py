"""Algebra and CPU gradient checks on synthetic logits. No model benchmark."""

import json
import torch

NAMES = ("no_write", "E", "C", "EC")


def working_terms(z):
    """Axis order ... x 4 x vocabulary. The first factor is alertness."""
    x, e, c, ec = z.unbind(dim=-2)
    return torch.stack((e - x, c - x, ec - e - c + x), dim=-2)


def comparison_terms(z):
    return z[..., 1:, :] - z[..., :1, :]


def loss(student, teacher, terms=working_terms):
    """Both objectives have the same fixed teacher weights and all the same prefixes."""
    assert student.shape == teacher.shape and teacher.shape[-2] == len(NAMES)
    teacher = teacher.detach()
    p = teacher.softmax(-1).mean(dim=-2, keepdim=True)
    d = terms(student) - terms(teacher)
    d = d - (p * d).sum(dim=-1, keepdim=True)
    return (p * d.square()).sum(dim=-1).mean()


def factor_gains(states, e, bias, slope):
    # Increasing, continuous gain in (0,1). The read axis is also used for writing.
    return torch.sigmoid(slope.exp() * (states.mean(dim=-2) @ e - bias))


def check():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(20261215)
    t = torch.randn(3, 4, 7)
    s = torch.randn_like(t)
    l = loss(s, t)
    assert loss(t, t) == 0
    torch.testing.assert_close(loss(s.log_softmax(-1), t.log_softmax(-1)), l)
    torch.testing.assert_close(loss(s + torch.randn(3, 4, 1), t), l)
    weights = t.softmax(-1).mean(-2)
    d = (working_terms(s) - working_terms(t))[:, 2]
    explicit = 0.5 * (
        (d[:, :, None] - d[:, None, :]).square()
        * weights[:, :, None]
        * weights[:, None, :]
    ).sum((1, 2))
    torch.testing.assert_close(
        explicit, (weights * (d - (weights * d).sum(-1, keepdim=True)).square()).sum(-1)
    )
    # An additive logit map has zero interaction even when the probabilities do not.
    additive = t.clone()
    additive[:, 3] = t[:, 1] + t[:, 2] - t[:, 0]
    assert working_terms(additive)[:, 2].abs().max() < 1e-12
    assert working_terms(additive.softmax(-1))[:, 2].abs().max() > 1e-4
    # Compare errors in the single-E and joint cells. Teachers are uniform.
    teacher = torch.zeros(1, 4, 2)
    exact = teacher.clone()
    exact[:, 3, :] = torch.tensor([1.0, -1.0])
    a = teacher.clone()
    b = teacher.clone()
    a[:, 1] = b[:, 1] = exact[:, 3]
    a[:, 3] = exact[:, 3]
    b[:, 3] = -exact[:, 3]

    def pair(x):
        return [float(loss(x, teacher, f)) for f in (comparison_terms, working_terms)]

    va, vb, ve = [pair(x) for x in (a, b, exact)]
    assert abs(va[0] - vb[0]) < 1e-12 and va[1] < vb[1] and ve[0] == ve[1]
    # Show a risk. Degrading single E can shrink the combined objective.
    cheat = exact.clone()
    cheat[:, 1] = 0.5 * exact[:, 3]
    assert loss(cheat, teacher) < loss(exact, teacher)
    # One tied read/write axis, second direction acts conditionally. Nonlinear proxy only.
    h = torch.randn(3, 4, 5)
    theta = torch.randn(2, 5, requires_grad=True)
    bias = torch.tensor(0.0, requires_grad=True)
    slope = torch.tensor(0.0, requires_grad=True)
    readout = torch.randn(5, 7)

    def grad_case(theta, bias, slope):
        e, c = torch.nn.functional.normalize(theta, dim=-1).unbind()
        u = factor_gains(h, e, bias, slope)[:, None]
        shifts = torch.stack(
            (torch.zeros_like(u * e), u * e, -u * c, u * (e - c)), dim=1
        )
        z = (h[:, -1, None, :] + shifts).tanh() @ readout
        return loss(z, t)

    inputs = (theta, bias, slope)
    assert torch.autograd.gradcheck(grad_case, inputs, eps=1e-6, atol=1e-5)
    grads = torch.autograd.grad(grad_case(*inputs), inputs)
    assert all(g.isfinite().all() and g.norm() > 0 for g in grads)
    assert (grads[0].norm(dim=-1) > 0).all()
    print(
        json.dumps(
            dict(
                direct_then_interaction_A=va,
                direct_then_interaction_B=vb,
                exact_singles=ve,
                damaged_E=pair(cheat),
                gradient_check=True,
                normalization_invariance=True,
                additive_null=True,
                odds_identity=True,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    check()
