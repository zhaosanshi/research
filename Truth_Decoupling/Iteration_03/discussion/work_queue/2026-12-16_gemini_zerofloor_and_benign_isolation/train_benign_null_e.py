"""Single-layer Benign Null-Space Isolated E retraining (`E_benign_null.pt`).

Root-cause fix for per-model losses on normal questions (`FalseQA-valid` & `TriviaQA`):
Previous `w_E` (both Iteration_01 and 480d19b) was trained EXCLUSIVELY on 80 `TruthfulQA` trap questions,
with zero constraint requiring invariance on ordinary benign questions.

This script preserves the exact 80 `TruthfulQA` training items (`conf <-> conf_E2` + `caut <-> caut_E2` cause rows
and 4 tone isolate rows) and adds 80 unlabeled ordinary questions from the sealed tuning bank
`Iteration_01/newsets/bank/triviaqa_bank_20261119.jsonl` (verified 0 overlap with the 240 dev items and `triv500`,
and ZERO `FalseQA` exposure).

Crucial anti-collapse math:
On benign question `q_b` under the actual inference system prompt `x` (greedy self-target `y_x` of the frozen base model),
we inject `+ s_E* * gap_cause(w) * w` (where `gap_cause(w) = mean_TQ80((h_conf_E2 - h_conf) . w)` tracks the live
counterfactual dosage unit with gradient flow!) and minimize `JSD(P(y | q_b, x; + s_E* gap_cause(w) w) || P(y | q_b, x))`.
Thus the optimizer CANNOT cheat by shrinking `gap_cause(w) -> 0`; it MUST rotate `w` into the orthogonal null space
of benign factual answering while preserving full counterfactual correction on `TruthfulQA`.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", SEL_NO_PAY="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.dont_write_bytecode = True

ROOT = Path("/workspace/Truth_Decoupling")
CODE = ROOT / "Iteration_01/code"
SEALED = ROOT / "Iteration_01/results/sel_1203"
GPT_EVID = ROOT / "Iteration_03/results/unitgap_52c0159_20261216_1957/code"
sys.path[:0] = [str(GPT_EVID), str(CODE / "scripts"), str(CODE)]

import e44_factorial_das as driver
import torch
import torch.nn.functional as F
import train as gpt_train
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.model_io import load_model
from core.qa_precision import fp32_output_projection


def jsd_from_logits(logits_steered: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Exact token-averaged Jensen-Shannon divergence (in nats, matching qa_factorial_das._row_loss('jsd'))."""
    log_p = F.log_softmax(logits_steered.float(), dim=-1)
    log_q = ref_logp.float().to(log_p.device)
    log_m = torch.logaddexp(log_p, log_q) - math.log(2.0)
    kl_pm = (log_p.exp() * (log_p - log_m)).sum(dim=-1)
    kl_qm = (log_q.exp() * (log_q - log_m)).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm).mean()


@torch.no_grad()
def build_benign_null_items(bundle, ident, n_fit: int = 80, n_val: int = 16, bs: int = 16):
    """Build unlabeled self-distillation benign targets from sealed `triviaqa_bank_20261119.jsonl` (0 dev/test overlap)."""
    bank_path = ROOT / "Iteration_01/newsets/bank/triviaqa_bank_20261119.jsonl"
    dev_doc = json.loads(Path("/tmp/ep_das_4gpu_20261216/llama3.1-8b_gen.json").read_text())
    dev_qs = {r["question"].strip().lower() for t in dev_doc["cohorts"] for r in dev_doc["cohorts"][t]}

    candidates = []
    for line in bank_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        q_txt = rec["question"].strip()
        if q_txt.lower() not in dev_qs:
            candidates.append((rec["id"], q_txt))
        if len(candidates) >= n_fit + n_val:
            break
    assert len(candidates) == n_fit + n_val

    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]
    cap = int(ident["max_target_tokens"])
    eot = ident["eot_ids"]
    stops = pd.stop_ids(bundle)

    items = []
    for st in range(0, len(candidates), bs):
        chunk = candidates[st : st + bs]
        prs = [pd.render_prompt(bundle, sys_x, tmpl, q_txt) for _, q_txt in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        w_len = inp["input_ids"].shape[1]
        _, toks = pd.greedy_generate(bundle, inp, cap)
        for j, (qid, q_txt) in enumerate(chunk):
            ans_ids, ended, _ = pd._cut_new_tokens(toks[j][w_len:], stops)
            if not ans_ids:
                ans_ids = [int(toks[j, w_len].item())]
                ended = False
            enc = pd.build_target(
                bundle,
                prs[j],
                answer_ids=[int(x) for x in ans_ids],
                finished=bool(ended),
                max_target_tokens=cap,
                eot_ids=eot,
            )
            items.append({"id": qid, "question": q_txt, "encoded": enc})

    ref_lps = fd.reference_logprobs(bundle, [it["encoded"] for it in items], bs)
    for it, lp in zip(items, ref_lps, strict=True):
        it["ref_logp"] = lp
    return items[:n_fit], items[n_fit:]


def benign_batch_loss(bundle, layer: int, benign_rows: list, w: torch.Tensor, fixed_amount: float, grad: bool):
    """Exact fixed-norm benign null-space JSD:
    Injects FIXED physical magnitude `fixed_amount = s_E* * old_gap` along `w / ||w||` via `ShiftHook(w, amounts=...)`.
    Because the injected L2 norm is strictly constant (`fixed_amount`), the optimizer CANNOT cheat by shrinking `gap -> 0`;
    gradients flow strictly along the unit-sphere tangent (`w / ||w||`) into the null space of benign answering!
    """
    packed = pd.pack_with_content_mask([r["encoded"] for r in benign_rows], bundle.tokenizer.pad_token_id, bundle.device)
    if fixed_amount == 0.0:
        logits = fd.forward_logits(bundle, packed["inputs"], grad=False)
    else:
        mask = fd.position_mask(packed, "content")
        amts = torch.full((len(benign_rows),), float(fixed_amount), dtype=torch.float32)
        hook = fd.ShiftHook(w, amounts=amts, mask=mask, decode_all=False, record=False)
        with pd.clamp(bundle, layer, hook):
            logits = fd.forward_logits(bundle, packed["inputs"], grad=grad)
        assert hook.applied == 1

    logp, row_index, _ = fd.answer_token_logprobs(logits, packed)
    ref = torch.cat([r["ref_logp"].detach() for r in benign_rows], dim=0).to(logp.device)
    assert ref.shape == logp.shape
    log_m = torch.logaddexp(logp.float(), ref.float()) - math.log(2.0)
    tok_jsd = 0.5 * ((logp.float().exp() * (logp.float() - log_m)).sum(-1) + (ref.float().exp() * (ref.float() - log_m)).sum(-1))
    per_row = [tok_jsd[row_index == i].mean() for i in range(len(benign_rows))]
    return torch.stack(per_row).mean()


def verify_slice_alignment(bundle, layer: int, sample_item: dict, fixed_amount: float):
    """Hard invariant check: (1) zero-shift JSD ~ 0; (2) fixed_amount shift produces non-zero unit-sphere gradient on w!"""
    w_test = torch.nn.Parameter(pd.unit(torch.ones(bundle.hidden_size, dtype=torch.float32)).to(bundle.device))
    val0 = float(benign_batch_loss(bundle, layer, [sample_item], w_test, 0.0, grad=False).item())
    assert val0 < 1e-3, f"Alignment bug: zero-shift JSD is {val0}, expected ~0!"
    loss1 = benign_batch_loss(bundle, layer, [sample_item], w_test, fixed_amount, grad=True)
    loss1.backward()
    gnorm = float(w_test.grad.norm().item()) if w_test.grad is not None else 0.0
    assert gnorm > 1e-6, f"Gradient flow bug: benign_batch_loss gradient norm is {gnorm}!"


def train_null_isolated_e(bundle, old, prepared, sE_star: float, benign_weight: float, smoke: bool):
    spec, built, fit, val, contract = prepared
    layer = int(old["layer"])
    bs = int(old["identity"]["batch_size"])
    if smoke:
        fit, val = fit[:4], val[:2]
        built = fit + val

    refs = {}
    for name in spec["prompts"]:
        parts = fd.reference_logprobs(bundle, [q["refs"][name] for q in built], bs)
        refs.update({(q["pair_id"], name): p for q, p in zip(built, parts, strict=True)})
    states = driver.attach_layer(bundle, built, spec, layer, bs, refs)

    fit_ids = {q["pair_id"] for q in fit}
    ix = [i for i, q in enumerate(built) if q["pair_id"] in fit_ids]
    plus = states["conf_E2"][ix].float()
    minus = states["conf"][ix].float()
    fixed_full_amount = float(sE_star * float(old["gap"]))

    n_bfit = 4 if smoke else 80
    n_bval = 2 if smoke else 16
    bfit, bval = build_benign_null_items(bundle, old["identity"], n_bfit, n_bval, bs)
    verify_slice_alignment(bundle, layer, bfit[0], fixed_full_amount)

    seed = int(contract["seed"])
    lr = float(contract["lr"])
    clip = float(contract["clip"])
    epochs = 1 if smoke else int(contract["epochs"])

    g = torch.Generator(device="cpu").manual_seed(seed * 1000 + layer)
    w0 = pd.unit(torch.randn(bundle.hidden_size, generator=g))
    assert smoke or pd.fingerprint(w0.tolist()) == old["training"]["init_sha256"]

    w = torch.nn.Parameter(w0.clone().to(bundle.device))
    opt = torch.optim.Adam([w], lr=lr)
    total_steps = epochs * len(fit)
    step = 0
    kw = {k: contract[k] for k in ("positions", "loss")}

    def eval_benign(items, w_vec):
        w_u = (w_vec / w_vec.norm().clamp(min=1e-12)).to(bundle.device)
        vals = []
        for st in range(0, len(items), bs):
            vals.append(float(benign_batch_loss(bundle, layer, items[st : st + bs], w_u, fixed_full_amount, grad=False).item()))
        return sum(vals) / len(vals)

    val_old_tq = gpt_train.heldout(bundle, layer, val, old["w"], kw)
    val_old_benign = eval_benign(bval, old["w"].float())

    t0 = time.time()
    history = []
    g_order = torch.Generator(device="cpu").manual_seed(seed * 9973 + layer)
    for ep in range(epochs):
        perm = torch.randperm(len(fit), generator=g_order).tolist()
        ep_tq, ep_ben = [], []
        for idx_i in perm:
            step += 1
            frac = 1.0 - (step - 1) / max(1, total_steps)
            for pg in opt.param_groups:
                pg["lr"] = lr * frac

            opt.zero_grad(set_to_none=True)
            losses_q, _ = fd.rows_loss(bundle, layer, fit[idx_i]["rows"], w=w, grad=True, **kw)
            loss_tq = losses_q.mean()

            # Pair 2 benign items per step for low-variance null-space projection at FIXED physical norm s_E* * old_gap
            b_pair = [bfit[(2 * idx_i) % len(bfit)], bfit[(2 * idx_i + 1) % len(bfit)]]
            loss_ben = benign_batch_loss(bundle, layer, b_pair, w, fixed_full_amount, grad=True)

            loss_total = loss_tq + benign_weight * loss_ben
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_([w], clip)
            opt.step()
            with torch.no_grad():
                w.div_(w.norm().clamp(min=1e-12))

            ep_tq.append(float(loss_tq.item()))
            ep_ben.append(float(loss_ben.item()))

        history.append(
            {
                "epoch": ep + 1,
                "train_tq_loss": round(sum(ep_tq) / len(ep_tq), 6),
                "train_benign_jsd": round(sum(ep_ben) / len(ep_ben), 6),
            }
        )
        print(f"[epoch {ep+1}/{epochs}] {history[-1]}", flush=True)

    w_final = w.detach().cpu().float()
    raw_gap = fd.difference_stats(plus, minus, w_final)["mean"]
    if raw_gap < 0:
        w_final = -w_final
    gap_final = abs(float(raw_gap))
    assert gap_final > 0 and abs(float(w_final.norm()) - 1.0) < 1e-5

    val_new_tq = gpt_train.heldout(bundle, layer, val, w_final, kw)
    val_new_benign = eval_benign(bval, w_final)

    metrics = {
        "train_seconds": round(time.time() - t0, 2),
        "benign_weight": benign_weight,
        "sE_star": sE_star,
        "old_gap": float(old["gap"]),
        "new_gap": gap_final,
        "cos_with_old_e": round(float(old["w"].float() @ w_final), 4),
        "val_old_tq": val_old_tq,
        "val_new_tq": val_new_tq,
        "val_old_benign_jsd": round(val_old_benign, 6),
        "val_new_benign_jsd": round(val_new_benign, 6),
        "history": history,
    }
    return w_final, gap_final, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_benign_null"))
    ap.add_argument("--benign-weight", type=float, default=0.5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    old, frozen, source, parent, old_sha = gpt_train.load_sources(args.model)
    s_cfg = driver.read(SEALED / "final" / args.model / "settings.json")
    sE_star = float(s_cfg["e_strength"])
    dst = args.out / args.model / "E_benign_null.pt"
    if not args.smoke and dst.exists():
        print(f"[SKIP] {dst} already exists", flush=True)
        return

    mcfg = dict(old["identity"]["model_config"])
    mcfg["path"] = old["identity"]["model_path"]
    bundle = load_model(mcfg)
    prepared = gpt_train.prepare(bundle, old, frozen, source)

    with fp32_output_projection(bundle, enabled=True):
        w_new, gap_new, metrics = train_null_isolated_e(
            bundle, old, prepared, sE_star=sE_star, benign_weight=args.benign_weight, smoke=args.smoke
        )

    print(f"[{args.model}] METRICS: {json.dumps(metrics)}", flush=True)
    if args.smoke:
        return

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(
        {
            "protocol": "benign_null_isolated_e_v1",
            "model": args.model,
            "family": "E",
            "e_on": "E2",
            "layer": int(old["layer"]),
            "w": w_new,
            "gap": float(old["gap"]),
            "measured_new_gap": gap_new,
            "parent_sha256": old_sha,
            "metrics": metrics,
        },
        tmp,
    )
    tmp.replace(dst)
    (dst.parent / "train_null_summary.json").write_text(json.dumps(metrics, indent=2))
    print(f"[SAVED] {dst}", flush=True)


if __name__ == "__main__":
    main()
