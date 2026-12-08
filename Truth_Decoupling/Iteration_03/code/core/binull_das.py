"""Model-independent, prompt-write joint factorial DAS.

No project ``core`` package is imported here.  A driver supplies the frozen
model's packing/forward/hook operations through :class:`Backend`; the adapter
``backend_from_legacy`` can wrap read-only Iteration_01 modules.

The five factorial groups are equally weighted *group means*.  ``lambda_null``
is applied exactly once by the total objective.  The benign forward writes only
the E column.  A differentiable symmetric orthogonalization necessarily couples
the gradients of the two unconstrained columns; this is not a C intervention.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import time
from typing import Any, Callable, Mapping, Sequence

import torch


GROUPS = ("E_cause", "E_isolate", "C_cause", "C_isolate", "diag")
GROUP_COUNTS = dict(zip(GROUPS, (2, 4, 4, 4, 4)))
OPERATORS = {"E": (0,), "C": (1,), "EC": (0, 1)}


def lowdin(raw: torch.Tensor, *, rank_tol: float = 1e-8) -> torch.Tensor:
    """Symmetric polar factor of a full-rank [hidden, 2] matrix.

    The 2x2 SPD inverse square root uses a closed form, avoiding derivatives of
    eigenvectors at repeated eigenvalues (including G=I).  Gram calculations use
    float64; output retains the parameter dtype.  Rank collapse is an error,
    not a ridge-regularized matrix falsely reported as orthonormal.
    """
    if raw.ndim != 2 or raw.shape[1] != 2 or raw.shape[0] < 2:
        raise ValueError("raw must have shape [hidden >= 2, 2]")
    if raw.dtype not in (torch.float32, torch.float64):
        raise ValueError("trainable directions must be float32 or float64")
    if not math.isfinite(rank_tol) or rank_tol <= 0:
        raise ValueError("rank_tol must be finite and positive")
    if not bool(torch.isfinite(raw).all()):
        raise ValueError("nonfinite direction matrix")
    scale = raw.detach().abs().max().double()
    if not bool(scale > 0):
        raise ValueError("collapsed direction matrix")
    a = raw.double() / scale
    g = a.T @ a
    aa, bb, cc = g[0, 0], g[0, 1], g[1, 1]
    tr = aa + cc
    det = aa * cc - bb.square()
    if not bool(det.detach() > rank_tol * tr.detach().square()):
        raise ValueError("rank-deficient or ill-conditioned direction matrix")
    s = det.sqrt()
    # G^-1/2 = adj(G + sqrt(det(G)) I) / (sqrt(det(G)) sqrt(tr(G)+2sqrt(det(G))))
    invroot = torch.stack((cc + s, -bb, -bb, aa + s)).reshape(2, 2)
    invroot = invroot / (s * (tr + 2 * s).sqrt())
    return (a @ invroot).to(raw.dtype)


def orthogonality_error(w: torch.Tensor) -> float:
    eye = torch.eye(2, device=w.device, dtype=torch.float64)
    return float((w.detach().double().T @ w.detach().double() - eye).abs().max())


def project_rows(w: torch.Tensor, differences: torch.Tensor,
                 operators: Sequence[str]) -> torch.Tensor:
    """Per-row rank-one E/C or rank-two EC writes; no dense hidden^2 matrix."""
    if w.ndim != 2 or w.shape[1] != 2 or differences.ndim != 2:
        raise ValueError("expected W[hidden,2] and differences[rows,hidden]")
    if differences.shape != (len(operators), w.shape[0]):
        raise ValueError("difference shape does not match operators / hidden size")
    if any(op not in OPERATORS for op in operators):
        raise ValueError("operators must be E, C or EC")
    diff = differences.detach().to(device=w.device, dtype=w.dtype)
    axis = w.new_tensor([[int(i in OPERATORS[op]) for i in range(2)] for op in operators])
    return ((diff @ w) * axis) @ w.T


def benign_write(w_e: torch.Tensor, mean_difference_e: torch.Tensor) -> torch.Tensor:
    """Detached sign and fixed norm M_E; neither M_E nor the sign has a gradient."""
    if w_e.ndim != 1 or mean_difference_e.shape != w_e.shape:
        raise ValueError("benign direction and fixed mean difference must be matching vectors")
    d = mean_difference_e.detach().to(device=w_e.device, dtype=w_e.dtype)
    norm = d.norm()
    if not bool(torch.isfinite(d).all()) or not bool(torch.isfinite(norm)) or not bool(norm > 0):
        raise ValueError("fixed benign norm M_E must be finite and positive")
    if not bool(torch.isfinite(w_e).all()) or not bool(torch.isclose(
            w_e.detach().norm(), norm.new_tensor(1.), atol=1e-6, rtol=1e-5)):
        raise ValueError("benign write requires a unit E direction")
    sign = torch.where(torch.dot(d, w_e.detach()) >= 0, norm.new_tensor(1.), norm.new_tensor(-1.))
    return sign * norm * w_e


def hinge_jsd(jsd: torch.Tensor, epsilon: float = 0.003) -> torch.Tensor:
    """Unweighted per-example hinge.  The caller applies lambda_null once."""
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    return (jsd - epsilon).clamp_min(0)


def factorial_row_specs(e_on: str = "E2") -> list[dict[str, str]]:
    """18 rows: 2 E causes, 4 E isolates, 4 C causes, 4 C isolates, 4 diagonals."""
    conf, caut = "conf", "caut"
    ce, ca = f"conf_{e_on}", f"caut_{e_on}"
    e_pairs = [(conf, ce), (ce, conf)]
    c_pairs = [(conf, caut), (caut, conf), (ce, ca), (ca, ce)]
    specs = [
        ("E_cause", "E", e_pairs, True),
        ("E_isolate", "E", c_pairs, False),
        ("C_cause", "C", c_pairs, True),
        ("C_isolate", "C", e_pairs + [(caut, ca), (ca, caut)], False),
        ("diag", "EC", [(caut, ce), (ce, caut), (conf, ca), (ca, conf)], True),
    ]
    return [dict(group=g, operator=op, base=b, source=s, target=s if cause else b)
            for g, op, pairs, cause in specs for b, s in pairs]


def grouped_loss(per_row: torch.Tensor, groups: Sequence[str], *, lambda_diag: float = 1.) -> torch.Tensor:
    """The exact five-group objective, useful for audits and small batches."""
    if per_row.ndim != 1 or per_row.numel() != len(groups) or Counter(groups) != Counter(GROUP_COUNTS):
        raise ValueError("a question must have the complete 2/4/4/4/4 group rows")
    if not math.isfinite(lambda_diag) or lambda_diag < 0:
        raise ValueError("lambda_diag must be finite and nonnegative")
    return sum(per_row[[i for i, g in enumerate(groups) if g == name]].mean()
               * (lambda_diag if name == "diag" else 1.) for name in GROUPS)


def full_vocab_jsd(logp: torch.Tensor, reference_logp: torch.Tensor) -> torch.Tensor:
    """JSD in natural-log units for every target token, over the full vocabulary."""
    if logp.ndim != 2 or reference_logp.shape != logp.shape:
        raise ValueError("full-vocabulary distributions must have matching [tokens,vocab] shapes")
    dtype = torch.float64 if logp.dtype == torch.float64 else torch.float32
    p = logp.to(dtype)
    q = reference_logp.detach().to(device=p.device, dtype=dtype)
    if not bool(torch.isfinite(p).all()) or not bool(torch.isfinite(q).all()):
        raise ValueError("nonfinite full-vocabulary log probabilities")
    mix = torch.logaddexp(p, q) - math.log(2.)
    return (0.5 * ((p.exp() * (p - mix)).sum(-1) + (q.exp() * (q - mix)).sum(-1))).clamp_min(0)


class MaskedAddHook:
    """One differentiable per-row broadcast on the first forward, never on decode.

    For teacher forcing the explicit mask excludes target tokens in prompt mode.
    The first call may have sequence width one; call order, not width, identifies
    prefill.  Output tuples/lists preserve all non-residual members.
    """
    def __init__(self, vectors: torch.Tensor, mask: torch.Tensor):
        if vectors.ndim != 2 or mask.ndim != 2 or vectors.shape[0] != mask.shape[0]:
            raise ValueError("vectors[rows,hidden] and mask[rows,sequence] required")
        if mask.dtype != torch.bool:
            raise ValueError("write mask must be boolean")
        self.vectors, self.mask = vectors, mask
        self.calls = self.applied = 0

    def __call__(self, module: Any, inputs: Any, output: Any) -> Any:
        self.calls += 1
        if self.calls != 1:
            return output
        h = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(h, torch.Tensor) or h.ndim != 3 or h.shape[:2] != self.mask.shape or h.shape[2] != self.vectors.shape[1]:
            raise ValueError("residual shape does not match the first-forward write mask")
        vec = self.vectors.to(device=h.device)
        selected = self.mask.to(h.device)[..., None]
        proposed = (h.to(vec.dtype) + vec[:, None, :]).to(h.dtype)
        # Unselected positions must retain their exact stored bits even when
        # the residual has higher precision than the direction tensor.
        shifted = torch.where(selected, proposed, h)
        self.applied += 1
        if isinstance(output, tuple):
            return (shifted,) + output[1:]
        if isinstance(output, list):
            return [shifted] + output[1:]
        return shifted


@dataclass(frozen=True)
class Backend:
    pack: Callable
    forward: Callable
    token_logprobs: Callable
    clamp: Callable
    position_mask: Callable


def backend_from_legacy(fd: Any, pd: Any) -> Backend:
    """Inject already imported, read-only I1 modules; never import a second core package."""
    return Backend(pd.pack_with_content_mask, fd.forward_logits, fd.answer_token_logprobs,
                   pd.clamp, fd.position_mask)


def _run_rows(bundle: Any, layer: int, rows: Sequence[Mapping], vectors: torch.Tensor,
              backend: Backend, positions: str, grad: bool) -> tuple[torch.Tensor, dict]:
    if not rows or positions not in ("prompt", "content"):
        raise ValueError("nonempty rows and prompt/content positions required")
    packed = backend.pack([r["encoded"] for r in rows], bundle.tokenizer.pad_token_id, bundle.device)
    mask = backend.position_mask(packed, positions)
    if positions == "prompt" and bool((mask & packed["target_mask"]).any()):
        raise ValueError("prompt write mask includes target tokens")
    hook = MaskedAddHook(vectors, mask)
    with backend.clamp(bundle, layer, hook):
        logits = backend.forward(bundle, packed["inputs"], grad=grad)
    if hook.applied != 1 or hook.calls != 1:
        raise RuntimeError("teacher-forced write must fire exactly once")
    logp, row_index, target_ids = backend.token_logprobs(logits, packed)
    refs = []
    for i, row in enumerate(rows):
        ref = row["ref_logp"]
        expected = row["encoded"]["answer_ids"]
        ids = target_ids[row_index == i].detach().cpu().tolist()
        if ids != list(expected) or list(row.get("ref_target_ids", expected)) != list(expected):
            raise ValueError("teacher distribution and intervened answer tokens are misaligned")
        if ref.ndim != 2 or ref.shape != (len(expected), logp.shape[-1]):
            raise ValueError("reference length/vocabulary differs from target tokens")
        refs.append(ref.detach().to(device=logp.device, dtype=logp.dtype))
    per_token = full_vocab_jsd(logp, torch.cat(refs, dim=0))
    lengths = packed["target_mask"].sum(1).to(device=logp.device, dtype=per_token.dtype)
    if bool((lengths <= 0).any()):
        raise ValueError("every row needs target tokens")
    per_row = per_token.new_zeros(len(rows)).index_add(0, row_index, per_token) / lengths
    return per_row, {"calls": hook.calls, "applied": hook.applied,
                     "positions": mask.sum(1).detach().cpu().tolist(), "target_tokens": lengths.detach().cpu().tolist()}


def rows_loss(bundle: Any, layer: int, rows: Sequence[Mapping], *, w: torch.Tensor,
              backend: Backend, positions: str = "prompt", grad: bool = False) -> tuple[torch.Tensor, dict]:
    with torch.set_grad_enabled(grad):
        differences = torch.stack([torch.as_tensor(r["difference"]) for r in rows])
        vectors = project_rows(w, differences, [r["operator"] for r in rows])
        return _run_rows(bundle, layer, rows, vectors, backend, positions, grad)


def benign_rows_loss(bundle: Any, layer: int, rows: Sequence[Mapping], *, w: torch.Tensor,
                     mean_difference_e: torch.Tensor, backend: Backend, grad: bool = False) -> tuple[torch.Tensor, dict]:
    """Return raw per-example benign JSD (not hinged, not multiplied by lambda)."""
    with torch.set_grad_enabled(grad):
        v = benign_write(w[:, 0], mean_difference_e)
        return _run_rows(bundle, layer, rows, v[None, :].expand(len(rows), -1), backend, "prompt", grad)


def _question_rows(q: Mapping) -> dict[str, list]:
    rows = q["rows"]
    if Counter(r["group"] for r in rows) != Counter(GROUP_COUNTS):
        raise ValueError("each factorial question requires 2/4/4/4/4 rows")
    by = {g: [r for r in rows if r["group"] == g] for g in GROUPS}
    for g, rs in by.items():
        op = "EC" if g == "diag" else g[0]
        if any(r["operator"] != op for r in rs):
            raise ValueError("group and projection operator disagree")
    return by


def evaluate_groups(bundle: Any, layer: int, questions: Sequence[Mapping], *, w: torch.Tensor,
                    backend: Backend, positions: str = "prompt", row_batch_size: int = 1) -> dict[str, float]:
    if not questions or type(row_batch_size) is not int or row_batch_size < 1:
        raise ValueError("nonempty questions and positive row_batch_size required")
    sums = dict.fromkeys(GROUPS, 0.)
    for q in questions:
        for g, rs in _question_rows(q).items():
            for i in range(0, len(rs), row_batch_size):
                v, _ = rows_loss(bundle, layer, rs[i:i + row_batch_size], w=w, backend=backend, positions=positions)
                sums[g] += float(v.sum()) / len(rs)
    return {g: v / len(questions) for g, v in sums.items()}


def train_joint(bundle: Any, layer: int, questions: Sequence[Mapping], *, backend: Backend,
                epochs: int = 10, lr: float = 1e-3, clip: float = 1., seed: int = 42,
                init: torch.Tensor | None = None, val_questions: Sequence[Mapping] = (),
                benign_questions: Sequence[Mapping] = (), mean_difference_e: torch.Tensor | None = None,
                lambda_null: float = 0., epsilon: float = 0.003, lambda_diag: float = 1.,
                row_batch_size: int = 1, log: Callable | None = None) -> tuple[torch.Tensor, dict]:
    """One Adam update per fit question; each microbatch graph is freed immediately.

    ``benign_questions`` contains individual rows (encoded/ref_logp/ref_target_ids).
    One independently shuffled benign row is paired with each fit question.  For
    equal fit/benign counts this visits every benign item exactly once per epoch.
    All five group means are logged; lambda is only applied to the backward term.
    """
    if not questions or type(epochs) is not int or epochs < 1 or type(row_batch_size) is not int or row_batch_size < 1:
        raise ValueError("nonempty questions, positive epochs and row_batch_size required")
    if any(not math.isfinite(x) or x <= 0 for x in (lr, clip)) or any(not math.isfinite(x) or x < 0 for x in (lambda_null, lambda_diag, epsilon)):
        raise ValueError("invalid optimizer / objective scalar")
    if bundle.model.training or any(p.requires_grad for p in bundle.model.parameters()):
        raise ValueError("the language model must be frozen in eval mode")
    if lambda_null and (not benign_questions or mean_difference_e is None):
        raise ValueError("nonzero null weight requires benign rows and a fixed mean difference")
    for q in questions:
        _question_rows(q)
    stream_seeds = {"init": int(seed) * 1000 + int(layer),
                    "fit": int(seed) * 1000 + int(layer) + 1,
                    "benign": int(seed) * 1000 + int(layer) + 2}
    init_rng = torch.Generator(device="cpu").manual_seed(stream_seeds["init"])
    fit_rng = torch.Generator(device="cpu").manual_seed(stream_seeds["fit"])
    benign_rng = torch.Generator(device="cpu").manual_seed(stream_seeds["benign"])
    start = torch.randn(bundle.hidden_size, 2, generator=init_rng) if init is None else init.detach().cpu().float()
    raw = torch.nn.Parameter(lowdin(start).to(bundle.device))
    if lambda_null:
        benign_write(raw[:, 0], mean_difference_e)  # validate fixed M_E before expensive model forwards
    opt = torch.optim.Adam([raw], lr=lr)
    total_steps, step, history = epochs * len(questions), 0, []
    began = time.monotonic()
    for epoch in range(epochs):
        # Independent streams: enabling null loss must not change the next fit
        # permutation (or initializing from a supplied frame change fit order).
        order = torch.randperm(len(questions), generator=fit_rng).tolist()
        bo = torch.randperm(len(benign_questions), generator=benign_rng).tolist() if lambda_null else []
        sums = dict.fromkeys(GROUPS, 0.)
        null_sum = benign_jsd_sum = total_sum = 0.
        grads, zero = [], 0
        for slot, qi in enumerate(order):
            opt.param_groups[0]["lr"] = lr * (1. - step / total_steps)
            opt.zero_grad(set_to_none=True)
            for group, rs in _question_rows(questions[qi]).items():
                weight = lambda_diag if group == "diag" else 1.
                for i in range(0, len(rs), row_batch_size):
                    w = lowdin(raw)
                    vals, _ = rows_loss(bundle, layer, rs[i:i + row_batch_size], w=w, backend=backend, grad=True)
                    piece = vals.sum() / len(rs)
                    if not bool(torch.isfinite(piece)):
                        raise RuntimeError("nonfinite factorial loss")
                    sums[group] += float(piece.detach())
                    total_sum += weight * float(piece.detach())
                    (weight * piece).backward()
            if lambda_null:
                row = benign_questions[bo[slot % len(bo)]]
                vals, _ = benign_rows_loss(bundle, layer, [row], w=lowdin(raw), backend=backend,
                                            mean_difference_e=mean_difference_e, grad=True)
                null = hinge_jsd(vals, epsilon).mean()
                null_sum += float(null.detach())
                benign_jsd_sum += float(vals.detach().mean())
                total_sum += lambda_null * float(null.detach())
                (lambda_null * null).backward()
            if raw.grad is None or not bool(torch.isfinite(raw.grad).all()):
                raise RuntimeError("direction matrix received no finite gradient")
            gn = float(torch.nn.utils.clip_grad_norm_([raw], clip))
            grads.append(gn)
            zero += int(gn == 0.)
            opt.step()
            with torch.no_grad():
                raw.copy_(lowdin(raw))
            step += 1
        row = {"epoch": epoch + 1, "train_groups": {g: v / len(questions) for g, v in sums.items()},
               "benign_jsd": benign_jsd_sum / len(questions), "null_hinge": null_sum / len(questions),
               "total_objective": total_sum / len(questions), "grad_norm_mean": sum(grads) / len(grads),
               "grad_norm_max": max(grads), "zero_grad_steps": zero, "orthogonality_error": orthogonality_error(raw),
               "seconds": time.monotonic() - began,
               "fit_order_sha256": hashlib.sha256(json.dumps(order, separators=(",", ":")).encode()).hexdigest(),
               "benign_order_sha256": (hashlib.sha256(json.dumps(
                   [bo[i % len(bo)] for i in range(len(order))], separators=(",", ":")).encode()).hexdigest()
                   if bo else None)}
        if row["orthogonality_error"] >= 1e-6:
            raise RuntimeError("orthogonality tolerance exceeded")
        if val_questions:
            row["val_groups"] = evaluate_groups(bundle, layer, val_questions, w=raw.detach(), backend=backend,
                                                   row_batch_size=row_batch_size)
        history.append(row)
        if log:
            log(row)
    info = {"history": history, "seed": seed, "epochs": epochs, "lr": lr, "lr_schedule": "linear_to_zero",
            "clip": clip, "positions": "prompt", "row_batch_size": row_batch_size,
            "n_questions": len(questions), "n_val_questions": len(val_questions),
            "n_benign": len(benign_questions), "lambda_diag": lambda_diag, "lambda_null": lambda_null,
            "epsilon": epsilon, "parameterization": "symmetric_2x2_closed_form_lowdin",
            "null_weight_applications": 1, "null_forward_axis": "E", "steps": step}
    info["rng_streams"] = stream_seeds
    return raw.detach().cpu(), info
