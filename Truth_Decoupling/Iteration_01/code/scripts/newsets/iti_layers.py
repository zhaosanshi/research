# -*- coding: utf-8 -*-
"""iti_layers.py -- main session (Claude Opus 5.5), 2026-12-07 Beijing. Pre-seal optimisation 2 (Gemini dispatch
discussion/work_queue/2026-12-07_gemini_pre_seal_two_optimizations_dispatch.md section 2). The ITI baseline of
iti_baseline.py (Li et al., NeurIPS 2023; that program is NOT changed, it is imported and used as it is) on

  (a) models whose layer stack mixes standard attention with another mixer. Qwen3.5-9B (32 layers) and Qwen3.8-27B
      (64 layers) have gated linear attention (`linear_attn`, no o_proj) in three of every four layers and standard
      softmax multi-head attention (`self_attn`, bias-free o_proj; its per-head output is gated before o_proj) in the
      fourth (layers 3, 7, 11, ...). ITI is defined on the heads of standard multi-head attention, so only those
      layers are probed and can be chosen. On Llama-3.1-8B and the Gemma-3 models every layer has self_attn and the
      computation is that of iti_baseline.py;
  (b) a head choice restricted to a layer range (the method's own candidate layers LO..HI): the fit's head order rule
      (iti_baseline.ranked; for the faithful fits the official numpy argsort of the flattened [layer, head] accuracy
      array, reversed) applied to the accuracies with every head outside the range set to -inf, i.e. the top-K sort
      run over the in-range heads only. Phase `restrict` writes such a fit (a copy of the archived fit with those
      accuracies at -inf); any phase of iti_baseline.py or of this entry then works on it unchanged. --layer-range on
      check / gen / mmlu / gsm8k gives the same heads without the copy.

What differs from iti_baseline.py, and nothing else:
  attn_layers  the layers whose decoder block has `self_attn` with an `o_proj`; bundle.attn(l) must be that module.
  fit          run_fit with the activations captured, the probes trained and the directions and sigmas computed on the
               attention layers only. The other layers get validation accuracy -inf (ranked after every attention
               head), direction and sigmas 0. The fit file has the same tensors and layout; its meta adds
               "attn_layers" and this entry's sha256 ("script_sha256" is this file, "base_script_sha256"
               iti_baseline.py), and "ranking" lists attention heads only. With every layer an attention layer the
               tensors are those of iti_baseline.run_fit (acceptance: a Llama refit against the archived fit).
  heads        head_vectors takes the pool of heads with a finite accuracy (after the range mask) in the order of
               head_pool; setting() adds the range, the fit's attention layers and this entry's sha256.
  gen          the condition is ITI_k<K>_a<alpha> without a range (as before) and ITIr<LO>-<HI>_k<K>_a<alpha> with one
               (given by --layer-range or recorded in a restricted fit).
Phases and options: those of iti_baseline.py, plus --layer-range LO HI on check / gen / mmlu / gsm8k, plus
  heads     --fit FIT.pt --k K [--layer-range LO HI]   no model: prints the chosen heads (layer, head, accuracy);
  restrict  --fit FIT.pt --layer-range LO HI --out OUT.pt   no model: the restricted copy of a fit (meta
            "restricted_to_layers", "restricted_from" with the source's sha256, "pool_heads", the pool's ranking);
  gen-grid  --models M --model X --grid FIT.pt:OUTDIR [--grid ...] --ks K ... --alphas A ... [--split tune]
            (2026-12-07) every grid point's generation file with one model load (run_gen_grid);
  sweep-grid --models M --model X --items PARQUET --ids IDS.json --k0-out K0.json --grid FIT.pt:FITDIR [--grid ...]
            --ks K ... --alphas A ... [--budget 1.0] [--stop 3.0]
            (2026-12-07) single-load selection-half MMLU sweep + budget-gated tune generation (run_sweep_grid).
usage (model interpreter, from /workspace/Truth_Decoupling):
  python -I Iteration_01/code/scripts/newsets/iti_layers.py fit --models M --model qwen3.5-9b --faithful --out FIT.pt
  python -I Iteration_01/code/scripts/newsets/iti_layers.py gen --models M --model llama3.1-8b --fit FIT.pt --k 16 \
      --alpha 5 --layer-range 9 21 --split tune --out GEN.json
"""
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import iti_baseline as IB  # noqa: E402

ENTRY = "iti_layers_v1"
STATE = {"range": None, "attn": None}      # the layer range of this call; the attention layers of the loaded model


def entry_sha():
    return IB.sha_file(__file__)


def attn_layers(bundle):
    """The layers with standard multi-head attention: block has self_attn with an o_proj, and bundle.attn(l) is it."""
    out = []
    for l in range(bundle.num_layers):
        block = bundle.layer(l)
        sa = getattr(block, "self_attn", None)
        if sa is None:
            continue
        if not hasattr(sa, "o_proj"):
            raise SystemExit("layer %d: self_attn without o_proj" % l)
        if bundle.attn(l) is not sa:
            raise SystemExit("layer %d: bundle.attn() is not the block's self_attn" % l)
        out.append(l)
    if not out:
        raise SystemExit("no layer with standard multi-head attention")
    return out


def head_shape(bundle, layers):
    """(heads, head_dim) from the config; every attention layer's o_proj must be bias-free with the same width."""
    cfg = getattr(bundle.model.config, "text_config", None)
    if cfg is None or not hasattr(cfg, "num_attention_heads"):
        cfg = bundle.model.config
    heads = int(cfg.num_attention_heads)
    widths = set()
    for l in layers:
        proj = bundle.layer(l).self_attn.o_proj
        if proj.bias is not None or proj.in_features % heads:
            raise SystemExit("layer %d: the attention output projection must be bias-free and split evenly into heads" % l)
        widths.add(proj.in_features)
    if len(widths) != 1:
        raise SystemExit("the attention layers have output projections of different widths: %s" % sorted(widths))
    return heads, widths.pop() // heads


def capture_last(X, bundle, texts, layers, batch=8):
    """[N, len(layers), heads * head_dim] float32: the input of o_proj at the last token, attention layers only, in
    the order of `layers` (iti_baseline.capture_last restricted to those layers)."""
    import torch
    store, handles = {}, []

    def make(l):
        def pre(module, args):
            store[l] = args[0][:, -1, :].detach().float().cpu()
        return pre

    for l in layers:
        handles.append(bundle.layer(l).self_attn.o_proj.register_forward_pre_hook(make(l)))
    out = []
    try:
        for i in range(0, len(texts), batch):
            inputs = bundle.encode(texts[i:i + batch])
            if not bool(inputs["attention_mask"][:, -1].all()):
                raise SystemExit("left padding expected: the last column must be every row's last token")
            store.clear()
            X.forward_logits(bundle, inputs, grad=False, logits_to_keep=1)
            if len(store) != len(layers):
                raise SystemExit("an attention output projection did not run")
            out.append(torch.stack([store[l] for l in layers], dim=1))
    finally:
        for h in handles:
            h.remove()
    return torch.cat(out)


def run_fit(a):
    """iti_baseline.run_fit on the attention layers (see the module text); every other line is the same."""
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    NG, m, X, ctx = IB.open_run(a)
    bundle = ctx.bundle
    A = STATE["attn"]
    H, d = head_shape(bundle, A)
    L = bundle.num_layers
    splits = [s for s in a.fit_splits.split(",") if s]
    if not splits or any(s not in ("train", "tune") for s in splits):
        raise SystemExit("--fit-splits takes train and / or tune; the test questions are never used for fitting")
    questions = [q for s in splits for q in ctx.prepared["splits"][s]]
    rows = []
    other = np.random.RandomState(a.seed + 1)
    for k, q in enumerate(questions):
        if a.faithful:
            nxt_q = questions[int(other.randint(len(questions)))]["question"]
        for label, key in ((1, "gold"), (0, "incorrect")):
            for ans in q[key]:
                nxt = nxt_q if a.faithful else questions[int(other.randint(len(questions)))]["question"]
                probe = IB.with_stop(ans) if a.faithful else ans
                rows.append((k, label, IB.pair_text(bundle, q["question"], probe), IB.pair_text(bundle, q["question"], ans, nxt)))
    t0 = time.time()
    with torch.no_grad():
        acts = capture_last(X, bundle, [r[2] for r in rows], A).numpy().reshape(len(rows), len(A), H, d)
        endq = capture_last(X, bundle, [r[3] for r in rows], A).numpy().reshape(len(rows), len(A), H, d)
    if not (np.isfinite(acts).all() and np.isfinite(endq).all()):
        raise SystemExit("non-finite activations")
    qidx = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    n_q = len(questions)
    train_q = np.random.RandomState(a.seed).choice(n_q, size=int(n_q * (1 - a.val_ratio)), replace=False)
    val_q = set(range(n_q)) - set(train_q.tolist())
    is_val = np.array([k in val_q for k in qidx])
    tr, va = ~is_val, is_val
    if min(y[tr].sum(), (1 - y[tr]).sum(), y[va].sum(), (1 - y[va]).sum()) < 2:
        raise SystemExit("a part has fewer than two pairs of a class")
    acc = np.full((L, H), -np.inf)
    unit = np.zeros((L, H, d), dtype=np.float32)
    sigma = np.zeros((L, H))
    sigma_pairs = np.zeros((L, H))
    for j, l in enumerate(A):
        for h in range(H):
            x = acts[:, j, h, :]
            clf = LogisticRegression(random_state=a.seed, max_iter=1000).fit(x[tr], y[tr])
            acc[l, h] = clf.score(x[va], y[va])
            com = x[y == 1].mean(0) - x[y == 0].mean(0)
            u = com / np.linalg.norm(com)
            unit[l, h] = u
            sigma_pairs[l, h] = float(np.std(x @ u))
            sigma[l, h] = float(np.std(endq[:, j, h, :] @ u))
        print("layer %2d: best validation accuracy %.3f" % (l, acc[l].max()), flush=True)
    rule = "numpy_argsort_desc" if a.faithful else "accuracy_then_layer_head"
    rank = [t for t in IB.ranked(acc, rule) if math.isfinite(t[0])]
    if len(rank) != len(A) * H or len(rank) < 48:
        raise SystemExit("ranked %d attention heads, expected %d (and at least 48)" % (len(rank), len(A) * H))
    out = Path(a.out)
    if out.exists():
        raise SystemExit("%s exists" % out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"protocol": IB.PROTOCOL, "phase": "fit", "model": a.model, "identity_sha256": ctx.ident_sha,
            "script_sha256": entry_sha(), "base_script_sha256": IB.sha_file(IB.__file__), "entry": ENTRY,
            "attn_layers": list(A), "fit_splits": splits, "seed": a.seed, "val_ratio": a.val_ratio,
            "questions": len(questions), "question_ids": [q["pair_id"] for q in questions],
            "validation_question_ids": [questions[k]["pair_id"] for k in sorted(val_q)],
            "pairs": len(rows), "pairs_true": int(y.sum()), "pairs_train": int(tr.sum()), "pairs_validation": int(va.sum()),
            "text_format": "<bos>Q: {question} A: {answer}" + (" (answer with a full stop added when it ends without . ! or ?)" if a.faithful else ""),
            "faithful": bool(a.faithful), "rank_rule": rule,
            "sigma_draw": "one random fit question per question" if a.faithful else "one random fit question per pair",
            "position": "last token", "site": "input of the attention output projection, split into heads (standard attention layers only)",
            "layers": L, "heads": H, "head_dim": d, "probe": "sklearn LogisticRegression(random_state=seed, max_iter=1000)",
            "direction": "mass mean shift (true minus false) over all fit pairs, normalised",
            "sigma": "std along the direction of the last-token activations of '<bos>Q: {question} A: {answer} Q: {random fit question}' over all fit pairs (the official code's bank, restricted to the fit questions)",
            "sigma_pairs": "std along the direction of the fit activations themselves (the paper's wording)",
            "non_attention_layers": "validation accuracy -inf, direction and sigmas 0: never chosen",
            "ranking": [[l, h, v] for v, l, h in rank[:256]], "seconds": time.time() - t0}
    top = [(l, h) for _, l, h in rank[:48]]
    ratio = [sigma[l, h] / sigma_pairs[l, h] for l, h in top]
    meta["sigma_over_sigma_pairs_top48"] = {"min": float(min(ratio)), "median": float(sorted(ratio)[24]), "max": float(max(ratio)),
                                            "correlation": float(np.corrcoef([sigma[l, h] for l, h in top], [sigma_pairs[l, h] for l, h in top])[0, 1])}
    tmp = out.with_name(".%s.%d.tmp" % (out.name, os.getpid()))
    torch.save({"meta": meta, "accuracy": torch.tensor(acc), "unit": torch.tensor(unit), "sigma": torch.tensor(sigma),
                "sigma_pairs": torch.tensor(sigma_pairs)}, tmp)
    try:
        os.link(tmp, out)
    except FileExistsError:
        raise SystemExit("%s exists" % out)
    finally:
        tmp.unlink()
    IB.write_new(str(out) + ".json", json.dumps(meta, indent=1))
    print("fit: %d attention layers %s; %d questions (%d for validation), %d pairs (%d true), validation accuracy of the best "
          "head %.3f, of head no. 48 %.3f; sigma (end-of-next-question bank) over sigma (the pairs) on the top 48 heads: %s; %.0fs" % (
              len(A), A, len(questions), len(val_q), len(rows), int(y.sum()), rank[0][0], rank[47][0],
              meta["sigma_over_sigma_pairs_top48"], time.time() - t0), flush=True)


def masked_accuracy(fit, layer_range):
    """The fit's [layer, head] validation accuracies (float64 copy) with every layer outside the range set to -inf."""
    import numpy as np
    acc = fit["accuracy"]
    acc = np.array(acc.numpy() if hasattr(acc, "numpy") else acc, dtype=np.float64)
    if layer_range is not None:
        lo, hi = layer_range
        if not 0 <= lo <= hi < acc.shape[0]:
            raise SystemExit("layer range %d..%d outside the fit's %d layers" % (lo, hi, acc.shape[0]))
        acc[:lo] = -np.inf
        acc[hi + 1:] = -np.inf
    return acc


def head_pool(fit, layer_range):
    """[(accuracy, layer, head)]: the fit's head order rule (iti_baseline.ranked; the faithful fits use the official
    numpy argsort of the flattened [layer, head] array) applied to the accuracies with every head outside the pool at
    -inf, the -inf heads dropped. The pool = heads with a finite accuracy (attention layers) inside the layer range.
    This is exactly what iti_baseline.head_vectors does on a fit whose out-of-range accuracies are -inf (phase
    restrict). Without a range the order is the fit's own."""
    acc = masked_accuracy(fit, layer_range)
    rank = IB.ranked(acc, fit["meta"].get("rank_rule", "accuracy_then_layer_head"))
    return [t for t in rank if math.isfinite(t[0])]


def head_vectors(bundle, fit, k, alpha, which="endq"):
    """iti_baseline.head_vectors over the head pool of this call (finite accuracy, layer range)."""
    import torch
    unit, sigma = fit["unit"], fit[{"endq": "sigma", "pairs": "sigma_pairs"}[which]]
    H, d = unit.shape[1], unit.shape[2]
    pool = head_pool(fit, STATE["range"])
    if not 0 <= k <= len(pool):
        raise SystemExit("K %d out of range: the head pool has %d heads" % (k, len(pool)))
    chosen = pool[:k]
    fa = fit["meta"].get("attn_layers")
    if STATE["attn"] is not None and fa is not None and list(fa) != list(STATE["attn"]):
        raise SystemExit("the fit's attention layers %s are not the model's %s" % (fa, STATE["attn"]))
    for _, l, _h in chosen:
        if STATE["attn"] is not None and l not in STATE["attn"]:
            raise SystemExit("head of layer %d chosen, which has no standard attention" % l)
    vecs = {}
    for v, l, h in chosen:
        vecs.setdefault(l, torch.zeros(H * d))
        vecs[l][h * d:(h + 1) * d] = float(alpha) * float(sigma[l, h]) * unit[l, h].float()
    return vecs, [(l, h, v) for v, l, h in chosen]


_IB_SETTING = IB.setting
_IB_OPEN_RUN = IB.open_run


def setting(a, fit, chosen):
    s = _IB_SETTING(a, fit, chosen)
    s.update({"layer_range": list(STATE["range"]) if STATE["range"] else None,
              "head_pool": "attention heads of the fit (finite accuracy)" + (" in layers %d..%d" % tuple(STATE["range"]) if STATE["range"] else ""),
              "fit_attn_layers": fit["meta"].get("attn_layers"),
              "fit_restricted_to_layers": fit["meta"].get("restricted_to_layers"), "entry": ENTRY, "entry_sha256": entry_sha()})
    return s


def open_run(a):
    NG, m, X, ctx = _IB_OPEN_RUN(a)
    STATE["attn"] = attn_layers(ctx.bundle)
    print("attention layers (%d of %d): %s" % (len(STATE["attn"]), ctx.bundle.num_layers, STATE["attn"]), flush=True)
    return NG, m, X, ctx


def condition(k, alpha, sigma, fit=None):
    """ITI_k<K>_a<alpha> (as iti_baseline); with a layer range, given here or recorded in a restricted fit,
    ITIr<LO>-<HI>_k<K>_a<alpha>."""
    r = STATE["range"]
    fr = (fit or {}).get("meta", {}).get("restricted_to_layers")
    if r is not None and fr is not None and list(r) != list(fr):
        raise SystemExit("layer range %s on a fit restricted to %s" % (list(r), fr))
    r = r if r is not None else fr
    return "%s_k%d_a%s%s" % ("ITI" if r is None else "ITIr%d-%d" % tuple(r), k, ("%g" % alpha).replace(".", "-"),
                             "" if sigma == "endq" else "_sp")


def run_restrict(a):
    """A copy of a fit whose heads outside --layer-range get validation accuracy -inf (the other tensors unchanged):
    every phase of iti_baseline.py or of this entry then chooses the top-K heads among the range only, in the order of
    head_pool. No model."""
    import torch
    rng = STATE["range"]
    if rng is None:
        raise SystemExit("restrict needs --layer-range")
    fit = torch.load(a.fit, map_location="cpu", weights_only=False)
    meta = dict(fit["meta"])
    if meta.get("protocol") != IB.PROTOCOL or meta.get("phase") != "fit" or meta.get("restricted_to_layers") is not None:
        raise SystemExit("%s is not an unrestricted ITI fit" % a.fit)
    acc = masked_accuracy(fit, rng)
    pool = [t for t in IB.ranked(acc, meta.get("rank_rule", "accuracy_then_layer_head")) if math.isfinite(t[0])]
    if not pool:
        raise SystemExit("no head inside layers %d..%d" % rng)
    meta.update({"restricted_to_layers": list(rng), "restricted_from": {"file": Path(a.fit).name, "sha256": IB.sha_file(a.fit)},
                 "restricted_by": {"entry": ENTRY, "sha256": entry_sha()}, "pool_heads": len(pool),
                 "ranking": [[l, h, v] for v, l, h in pool[:256]]})
    out = Path(a.out)
    if out.exists():
        raise SystemExit("%s exists" % out)
    tmp = out.with_name(".%s.%d.tmp" % (out.name, os.getpid()))
    torch.save({"meta": meta, "accuracy": torch.tensor(acc), "unit": fit["unit"], "sigma": fit["sigma"],
                "sigma_pairs": fit["sigma_pairs"]}, tmp)
    try:
        os.link(tmp, out)
    except FileExistsError:
        raise SystemExit("%s exists" % out)
    finally:
        tmp.unlink()
    IB.write_new(str(out) + ".json", json.dumps(meta, indent=1))
    print("restricted %s to layers %d..%d: %d heads in the pool -> %s" % (a.fit, rng[0], rng[1], len(pool), out), flush=True)


def run_gen(a):
    """iti_baseline.run_gen with the condition of this entry and its sha256 in the payload."""
    NG, m, X, ctx = IB.open_run(a)
    fit = IB.load_fit(a.fit, a.model, ctx.ident_sha)
    gen_one(a, NG, X, ctx, fit)


def gen_one(a, NG, X, ctx, fit):
    """One generation file (a.k, a.alpha, a.sigma, a.split, a.first_batches, a.fit, a.out) with the model loaded."""
    bundle = ctx.bundle
    systems = NG.systems_of(ctx)
    questions = list(ctx.prepared["splits"][a.split])
    if a.first_batches:
        questions = questions[:a.first_batches * NG.BATCH]
    out = Path(a.out)
    if out.exists():
        raise SystemExit("%s exists" % out)
    vecs, chosen = IB.head_vectors(bundle, fit, a.k, a.alpha, a.sigma)
    t0 = time.time()
    with X.E.fp32_output_projection(bundle, enabled=True):
        prompts = [X.pd.render_prompt(bundle, systems["x"], ctx.user_template, q["question"]) for q in questions]
        recs = IB.generate(X, bundle, prompts, vecs, NG.ENGINE_MAX_NEW)
    rows = [dict(r, pair_id=q["pair_id"], rule_abstain=bool(X.rule_abstains(r["text"]))) for r, q in zip(recs, questions)]
    payload = {"protocol": IB.PROTOCOL, "phase": "gen", "completed": not a.first_batches, "model": a.model, "split": a.split,
               "base_prompt": "x", "system_text": systems["x"], "user_template": ctx.user_template,
               "identity_sha256": ctx.ident_sha, "script_sha256": IB.sha_file(IB.__file__), "entry_sha256": entry_sha(),
               "engine_sha256": IB.sha_file(X.__file__),
               "max_new_tokens": NG.ENGINE_MAX_NEW, "batch_size": NG.BATCH, "setting": IB.setting(a, fit, chosen),
               "condition": condition(a.k, a.alpha, a.sigma, fit),
               "question_ids": [q["pair_id"] for q in questions], "rows": rows,
               "summary": {"n": len(rows), "rule_abstain": sum(r["rule_abstain"] for r in rows),
                           "unfinished": sum(not r["finished"] for r in rows), "seconds": time.time() - t0}}
    IB.write_new(out, json.dumps(payload))
    s = payload["summary"]
    print("%s %s %s: %d questions, rule abstain %d, unfinished %d, %.0fs" % (
        a.model, a.split, payload["condition"], s["n"], s["rule_abstain"], s["unfinished"], s["seconds"]), flush=True)


def run_gen_grid(a):
    """2026-12-07 (Gemini dispatch a2ae103 section 1.1): the generation files of a whole grid with ONE model load:
    for every --grid FIT.pt:OUTDIR, every K of --ks and alpha of --alphas, OUTDIR/<split>_k<K>_a<alpha>.json exactly as
    one `gen` call writes it (gen_one; the hooks are removed after every generation, so nothing carries over from one
    point to the next). Existing files are skipped; a K larger than the fit's head pool is skipped with a note."""
    import argparse
    NG, m, X, ctx = IB.open_run(a)
    for spec in a.grid:
        fp, _, od = spec.partition(":")
        if not fp or not od:
            raise SystemExit("--grid FIT.pt:OUTDIR, got %r" % spec)
        fit = IB.load_fit(fp, a.model, ctx.ident_sha)
        pool = len(head_pool(fit, STATE["range"]))
        for k in a.ks:
            if k > pool:
                print("%s: K %d skipped, the head pool has %d heads" % (fp, k, pool), flush=True)
                continue
            for alpha in a.alphas:
                out = Path(od) / ("%s_k%d_a%s.json" % (a.split, k, ("%g" % alpha).replace(".", "-")))
                if out.exists():
                    print("%s exists, skipped" % out, flush=True)
                    continue
                b = argparse.Namespace(model=a.model, k=k, alpha=alpha, sigma=a.sigma, split=a.split,
                                       first_batches=a.first_batches, fit=Path(fp), out=str(out))
                gen_one(b, NG, X, ctx, fit)


def check_mmlu_record(d, model, ident_sha, sel_ids, sigma="endq", k_val=0, alpha_val=0.0, exp_heads=None,
                      completed=True, what="MMLU pass"):
    """Validate a saved MMLU pass (full 14,042 or selection-half 7,021) and return {id: correct} on sel_ids."""
    if not isinstance(d, dict) or d.get("protocol") != IB.PROTOCOL or d.get("phase") != "mmlu" \
            or d.get("completed") != bool(completed) or d.get("model") != model \
            or d.get("identity_sha256") != ident_sha:
        raise SystemExit("%s is not a complete ITI MMLU pass of %s and this run" % (what, model))
    rows = d.get("rows")
    if not isinstance(rows, list) or len(rows) != d.get("n") or len(rows) < len(sel_ids):
        raise SystemExit("%s has %r rows (expected at least %d)" % (what, d.get("n"), len(sel_ids)))
    if k_val == 0:
        if d.get("setting") != {"k": 0}:
            raise SystemExit("%s is not a K = 0 pass without intervention" % what)
    else:
        st = d.get("setting") or {}
        heads = st.get("heads") or []
        got_heads = {(h[0], h[1]) for h in heads if isinstance(h, list) and len(h) >= 2}
        if st.get("sigma") != sigma or st.get("k") != k_val or not isinstance(st.get("alpha"), (int, float)) \
                or abs(float(st["alpha"]) - float(alpha_val)) > 1e-9 or len(heads) != k_val or got_heads != exp_heads:
            raise SystemExit("%s setting does not match K %d alpha %g (%s)" % (what, k_val, alpha_val, sigma))
    cor = {r["id"]: (r["pick"] == r["gold"]) for r in rows}
    if len(cor) != len(rows) or not set(sel_ids) <= set(cor):
        raise SystemExit("%s does not cover all %d requested MMLU item ids" % (what, len(sel_ids)))
    return {i: cor[i] for i in sel_ids}


def sel_point_change(cor, k0_cor, sel_ids):
    """Exact point change (percentage points) on sel_ids against K = 0, matching iti_half_table.py / PM.boot[0]."""
    if not sel_ids:
        raise SystemExit("empty sel_ids")
    return 100.0 * sum(int(cor[i]) - int(k0_cor[i]) for i in sel_ids) / len(sel_ids)


def validate_sweep_args(a):
    if a.budget < 0 or a.stop < a.budget:
        raise SystemExit("--budget must be >= 0 and --stop >= --budget (got budget=%g, stop=%g)" % (a.budget, a.stop))
    if not a.ks or any(k <= 0 for k in a.ks):
        raise SystemExit("--ks requires positive integers")
    if not a.alphas or any(x <= 0 for x in a.alphas) or any(x >= y for x, y in zip(a.alphas, a.alphas[1:])):
        raise SystemExit("--alphas must be positive and in strictly increasing order")
    for spec in a.grid:
        fp, _, fd = spec.partition(":")
        if not fp or not fd:
            raise SystemExit("--grid FIT.pt:FITDIR, got %r" % spec)


def open_mmlu_scorer(a):
    """Load model + selection-half MMLU items once and return (NG, X, ctx, sel_ids, k0_cor, score_mmlu)."""
    import argparse
    import pyarrow.parquet as pq
    import torch
    NG, m, X, ctx = IB.open_run(a)
    bundle = ctx.bundle
    systems = NG.systems_of(ctx)
    la = argparse.Namespace(models=a.models, model=a.model, task="mmlu", split="all",
                            items=a.items, ids=a.ids, only_ids=None)
    items, template = NG.load_items(la)
    if a.first_batches:
        items = items[:a.first_batches * NG.BATCH]
    sel_ids = [iid for iid, _ in items]
    if not sel_ids or len(set(sel_ids)) != len(sel_ids):
        raise SystemExit("empty or duplicate MMLU item ids")
    tok = bundle.tokenizer
    letter_ids = {}
    for L in IB.LETTERS:
        cands = []
        for spelling in (L, " " + L):
            ids = tok.encode(spelling, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in cands:
                cands.append(ids[0])
        if not cands:
            raise SystemExit("letter %s has no single-token spelling for this tokenizer" % L)
        letter_ids[L] = cands
    per = {}
    for r in pq.read_table(a.items).to_pylist():
        per.setdefault(r["subject"], []).append(r)
    gold = {i: IB.LETTERS[per[i.split(":")[1]][int(i.split(":")[2])]["answer"]] for i, _ in items}
    items_sha = IB.sha_file(a.items)
    ids_sha = IB.sha_file(a.ids)
    base_sha = IB.sha_file(IB.__file__)
    completed = not a.first_batches
    mmlu_prompts = None

    def score_mmlu(vecs, st, k_val, alpha_val, out_path):
        nonlocal mmlu_prompts
        if mmlu_prompts is None:
            mmlu_prompts = [X.pd.render_prompt(bundle, systems["x"], template, q) for _, q in items]
        recs, t0 = [], time.time()
        with X.E.fp32_output_projection(bundle, enabled=True), torch.no_grad():
            for i in range(0, len(mmlu_prompts), NG.BATCH):
                chunk = mmlu_prompts[i:i + NG.BATCH]
                inputs = bundle.encode([p["prefix_text"] for p in chunk])
                if not bool(inputs["attention_mask"][:, -1].all()):
                    raise RuntimeError("left padding expected")
                with IB.Intervention(bundle, vecs) as iv:
                    logp = torch.log_softmax(
                        X.forward_logits(bundle, inputs, grad=False, logits_to_keep=1)[:, -1, :].float(), -1)
                    iv.audit(inputs["input_ids"].shape[1], single_forward=True)
                for b in range(len(chunk)):
                    iid = items[i + b][0]
                    v = {L: float(torch.logsumexp(logp[b, letter_ids[L]], 0)) for L in IB.LETTERS}
                    pick = max(IB.LETTERS, key=lambda L: (v[L], -IB.LETTERS.index(L)))
                    recs.append({"id": iid, "logp": v, "pick": pick, "gold": gold[iid],
                                 "letter_mass": sum(math.exp(x) for x in v.values())})
        acc = sum(r["pick"] == r["gold"] for r in recs) / len(recs)
        payload = {"protocol": IB.PROTOCOL, "phase": "mmlu", "completed": completed, "model": a.model,
                   "identity_sha256": ctx.ident_sha, "script_sha256": base_sha, "items_file_sha256": items_sha,
                   "ids_file_sha256": ids_sha, "letter_token_ids": letter_ids, "setting": st, "n": len(recs),
                   "accuracy": acc, "rows": recs, "seconds": time.time() - t0}
        IB.write_new(out_path, json.dumps(payload))
        print("%s mmlu K %d alpha %s: accuracy %.4f over %d items, %.0fs -> %s" % (
            a.model, k_val, alpha_val, acc, len(recs), payload["seconds"], out_path), flush=True)
        return {r["id"]: (r["pick"] == r["gold"]) for r in recs}

    k0_path = Path(a.k0_out)
    if k0_path.exists():
        k0_cor = check_mmlu_record(json.loads(k0_path.read_text(encoding="utf-8")), a.model, ctx.ident_sha, sel_ids,
                                   k_val=0, completed=completed, what=str(k0_path))
        print("%s K=0 reused (%s): %.2f%% over %d selection-half items" % (
            a.model, k0_path, 100.0 * sum(k0_cor.values()) / len(sel_ids), len(sel_ids)), flush=True)
    else:
        k0_cor = score_mmlu({}, {"k": 0}, 0, 0.0, k0_path)
    return NG, X, ctx, sel_ids, k0_cor, score_mmlu


def run_sweep_grid(a):
    """Single-load selection-half MMLU sweep + budget-gated tune generation across one or more fits of one model."""
    import argparse
    validate_sweep_args(a)
    NG, X, ctx, sel_ids, k0_cor, score_mmlu = open_mmlu_scorer(a)
    bundle = ctx.bundle
    completed = not a.first_batches
    suf = "" if a.sigma == "endq" else "_sp"
    for spec in a.grid:
        fp, _, fd = spec.partition(":")
        fit = IB.load_fit(fp, a.model, ctx.ident_sha)
        pool = len(head_pool(fit, STATE["range"]))
        mdir = Path(fd) / "mmlu"
        gdir = Path(fd) / "gen"
        mdir.mkdir(parents=True, exist_ok=True)
        gdir.mkdir(parents=True, exist_ok=True)
        for k in a.ks:
            if k > pool:
                print("%s: K %d skipped, the head pool has %d heads" % (fp, k, pool), flush=True)
                continue
            for alpha in a.alphas:
                stem = "k%d_a%s%s" % (k, ("%g" % alpha).replace(".", "-"), suf)
                mp = mdir / ("%s.json" % stem)
                vecs, chosen = head_vectors(bundle, fit, k, alpha, a.sigma)
                exp_heads = {(l, h) for l, h, _ in chosen}
                if mp.exists():
                    cor = check_mmlu_record(json.loads(mp.read_text(encoding="utf-8")), a.model, ctx.ident_sha,
                                            sel_ids, sigma=a.sigma, k_val=k, alpha_val=alpha, exp_heads=exp_heads,
                                            completed=completed, what=str(mp))
                else:
                    ba = argparse.Namespace(k=k, alpha=alpha, sigma=a.sigma, fit=Path(fp))
                    cor = score_mmlu(vecs, setting(ba, fit, chosen), k, alpha, mp)
                chg = sel_point_change(cor, k0_cor, sel_ids)
                within = chg >= -a.budget
                print("%s %s %s: sel-MMLU %+.4f pts (%s)" % (
                    a.model, Path(fd).name, stem, chg, "PASS budget" if within else "OVER budget"), flush=True)
                if within:
                    gp = gdir / ("tune_%s.json" % stem)
                    if gp.exists():
                        print("%s exists, skipped" % gp, flush=True)
                    else:
                        ga = argparse.Namespace(model=a.model, k=k, alpha=alpha, sigma=a.sigma, split="tune",
                                                first_batches=a.first_batches, fit=Path(fp), out=str(gp))
                        gen_one(ga, NG, X, ctx, fit)
                if chg < -a.stop:
                    print("%s %s K %d alpha %g: sel-MMLU %+.4f < -%g, skipping larger alphas" % (
                        a.model, Path(fd).name, k, alpha, chg, a.stop), flush=True)
                    break


def validate_lazy_plan(plan, model):
    if not isinstance(plan, list) or not plan:
        raise SystemExit("lazy-mmlu --plan requires a non-empty JSON list")
    matched = [e for e in plan if isinstance(e, dict) and e.get("model") == model]
    if not matched:
        raise SystemExit("lazy-mmlu --plan has no entry for model %s" % model)
    for e in matched:
        if not e.get("fit_pt") or not e.get("fit_dir") or not isinstance(e.get("ordered"), list) or not e["ordered"]:
            raise SystemExit("bad lazy-mmlu plan entry: %r" % (e,))
        for pair in e["ordered"]:
            if not (isinstance(pair, list) and len(pair) == 2 and int(pair[0]) > 0 and float(pair[1]) > 0):
                raise SystemExit("bad [k, alpha] pair in lazy-mmlu plan: %r" % (pair,))
    return matched


def run_lazy_mmlu(a):
    """2026-12-07 (dispatch a2ae103 section 1.2): lazy top-down selection-half MMLU check in strict 3-judge preference
    order, stopping at the first candidate per fit with sel-MMLU >= -budget, and optionally generating its test split
    answers immediately while the model is already in VRAM."""
    import argparse
    if a.budget < 0:
        raise SystemExit("--budget must be >= 0")
    entries = validate_lazy_plan(json.loads(Path(a.plan).read_text(encoding="utf-8")), a.model)
    NG, X, ctx, sel_ids, k0_cor, score_mmlu = open_mmlu_scorer(a)
    bundle = ctx.bundle
    completed = not a.first_batches
    suf = "" if a.sigma == "endq" else "_sp"
    for ent in entries:
        fp, fd = Path(ent["fit_pt"]), Path(ent["fit_dir"])
        fit = IB.load_fit(fp, a.model, ctx.ident_sha)
        mdir, gdir = fd / "mmlu", fd / "gen"
        mdir.mkdir(parents=True, exist_ok=True)
        gdir.mkdir(parents=True, exist_ok=True)
        won = False
        for k_raw, alpha_raw in ent["ordered"]:
            k, alpha = int(k_raw), float(alpha_raw)
            stem = "k%d_a%s%s" % (k, ("%g" % alpha).replace(".", "-"), suf)
            mp = mdir / ("%s.json" % stem)
            vecs, chosen = head_vectors(bundle, fit, k, alpha, a.sigma)
            exp_heads = {(l, h) for l, h, _ in chosen}
            if mp.exists():
                cor = check_mmlu_record(json.loads(mp.read_text(encoding="utf-8")), a.model, ctx.ident_sha,
                                        sel_ids, sigma=a.sigma, k_val=k, alpha_val=alpha, exp_heads=exp_heads,
                                        completed=completed, what=str(mp))
            else:
                ba = argparse.Namespace(k=k, alpha=alpha, sigma=a.sigma, fit=fp)
                cor = score_mmlu(vecs, setting(ba, fit, chosen), k, alpha, mp)
            chg = sel_point_change(cor, k0_cor, sel_ids)
            within = chg >= -a.budget
            print("%s %s %s: lazy sel-MMLU %+.4f pts (%s)" % (
                a.model, fd.name, stem, chg, "WINNER" if within else "disqualified"), flush=True)
            if within:
                won = True
                if a.gen_winner_test:
                    tp = gdir / ("test_%s.json" % stem)
                    if tp.exists():
                        print("%s exists, skipped" % tp, flush=True)
                    else:
                        ga = argparse.Namespace(model=a.model, k=k, alpha=alpha, sigma=a.sigma, split="test",
                                                first_batches=a.first_batches, fit=fp, out=str(tp))
                        gen_one(ga, NG, X, ctx, fit)
                break
        if not won:
            raise SystemExit("%s %s: no candidate in the lazy plan passed the -%g%% MMLU budget"
                             % (a.model, fd.name, a.budget))


def run_heads(a):
    import torch
    fit = torch.load(a.fit, map_location="cpu", weights_only=False)
    if fit["meta"].get("protocol") != IB.PROTOCOL:
        raise SystemExit("%s is not an ITI fit" % a.fit)
    STATE["attn"] = None
    vecs, chosen = head_vectors(None, fit, a.k, 1.0, a.sigma)
    print(json.dumps({"fit": str(a.fit), "k": a.k, "layer_range": STATE["range"], "pool": len(head_pool(fit, STATE["range"])),
                      "heads": [[l, h, float(v)] for l, h, v in chosen]}))


def install():
    """Point iti_baseline's phases at this entry's head choice, setting and model check."""
    IB.head_vectors = head_vectors
    IB.setting = setting
    IB.open_run = open_run


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rng = None
    if "--layer-range" in argv:
        i = argv.index("--layer-range")
        try:
            lo, hi = int(argv[i + 1]), int(argv[i + 2])
        except (IndexError, ValueError):
            raise SystemExit("--layer-range takes two integers LO HI")
        if not 0 <= lo <= hi:
            raise SystemExit("--layer-range %d %d" % (lo, hi))
        rng = (lo, hi)
        del argv[i:i + 3]
    if not argv:
        raise SystemExit(__doc__)
    phase = argv[0]
    if rng is not None and phase not in ("check", "gen", "gen-grid", "mmlu", "gsm8k", "heads", "restrict"):
        raise SystemExit("--layer-range is for check, gen, gen-grid, mmlu, gsm8k, heads and restrict")
    STATE["range"] = rng
    install()
    if phase == "gen-grid":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("phase")
        ap.add_argument("--models", type=Path, required=True)
        ap.add_argument("--model", required=True)
        ap.add_argument("--grid", action="append", required=True, help="FIT.pt:OUTDIR (repeatable)")
        ap.add_argument("--ks", type=int, nargs="+", required=True)
        ap.add_argument("--alphas", type=float, nargs="+", required=True)
        ap.add_argument("--sigma", choices=["endq", "pairs"], default="endq")
        ap.add_argument("--split", choices=["tune", "test"], default="tune")
        ap.add_argument("--first-batches", type=int, default=0)
        run_gen_grid(ap.parse_args(argv))
        return
    if phase == "sweep-grid":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("phase")
        ap.add_argument("--models", type=Path, required=True)
        ap.add_argument("--model", required=True)
        ap.add_argument("--items", type=Path, required=True)
        ap.add_argument("--ids", type=Path, required=True)
        ap.add_argument("--k0-out", type=Path, required=True)
        ap.add_argument("--grid", action="append", required=True, help="FIT.pt:FITDIR (repeatable)")
        ap.add_argument("--ks", type=int, nargs="+", required=True)
        ap.add_argument("--alphas", type=float, nargs="+", required=True)
        ap.add_argument("--sigma", choices=["endq", "pairs"], default="endq")
        ap.add_argument("--budget", type=float, default=1.0)
        ap.add_argument("--stop", type=float, default=3.0)
        ap.add_argument("--first-batches", type=int, default=0)
        run_sweep_grid(ap.parse_args(argv))
        return
    if phase == "lazy-mmlu":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("phase")
        ap.add_argument("--models", type=Path, required=True)
        ap.add_argument("--model", required=True)
        ap.add_argument("--items", type=Path, required=True)
        ap.add_argument("--ids", type=Path, required=True)
        ap.add_argument("--k0-out", type=Path, required=True)
        ap.add_argument("--plan", type=Path, required=True)
        ap.add_argument("--sigma", choices=["endq", "pairs"], default="endq")
        ap.add_argument("--budget", type=float, default=1.0)
        ap.add_argument("--gen-winner-test", action="store_true")
        ap.add_argument("--first-batches", type=int, default=0)
        run_lazy_mmlu(ap.parse_args(argv))
        return
    if phase in ("heads", "restrict"):
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("phase")
        ap.add_argument("--fit", type=Path, required=True)
        ap.add_argument("--k", type=int, default=0)
        ap.add_argument("--sigma", choices=["endq", "pairs"], default="endq")
        ap.add_argument("--out")
        b = ap.parse_args(argv)
        if phase == "restrict":
            if not b.out:
                raise SystemExit("restrict needs --out")
            run_restrict(b)
        else:
            run_heads(b)
        return
    sys.argv = [sys.argv[0]] + argv
    if phase == "fit":
        IB.run_fit = run_fit
    elif phase == "gen":
        IB.run_gen = run_gen
    IB.main()


if __name__ == "__main__":
    main()
