import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from engine import format_prompts, run_fixed
from runtime import read_json, sha256_file


def load_external_adapters(ctx):
    core_lib = str(Path(ctx.paths["core_lib"]).resolve())
    if core_lib not in sys.path:
        sys.path.insert(0, core_lib)
    import caa_vector
    import iti_layers

    bpaths = ctx.paths["baselines"][ctx.model_name]
    bshas = ctx.baselines_cfg
    for key in ("caa_choice", "caa_vectors", "iti_choice", "iti_fit"):
        p = Path(bpaths[key])
        if not p.is_file():
            raise FileNotFoundError(str(p))
        if sha256_file(p) != bshas[key]:
            raise ValueError(f"Baseline artifact mismatch: {key}")

    limits = list(bpaths["candidate_layers"])
    c_choice = read_json(bpaths["caa_choice"])
    i_choice = read_json(bpaths["iti_choice"])
    if c_choice["in_range"]["candidate_layers"] != limits:
        raise ValueError("CAA candidate layer bounds mismatch")
    c_layer = int(c_choice["in_range"]["layer"])
    c_mult = float(c_choice["in_range"]["mult"])
    if c_mult <= 0.0 or not math.isfinite(c_mult):
        raise ValueError("Invalid CAA multiplier")

    caa_loaded = caa_vector.load_vectors(Path(bpaths["caa_vectors"]), ctx.model_name)
    vec = caa_loaded["vectors"][c_layer].float()
    vnorm = float(vec.norm())
    if vnorm <= 0.0 or not math.isfinite(vnorm):
        raise ValueError("Invalid CAA vector norm")
    caa_spec = {
        "layer": c_layer,
        "direction": vec / vnorm,
        "amount": c_mult * vnorm,
        "positions": "gen",
    }

    k_heads = int(i_choice["k"])
    alpha = float(i_choice["alpha"])
    if k_heads <= 0 or alpha <= 0.0 or not math.isfinite(alpha):
        raise ValueError("Invalid ITI selection parameters")
    fit = torch.load(bpaths["iti_fit"], map_location="cpu", weights_only=True)
    im = fit["meta"]
    if im != read_json(str(bpaths["iti_fit"]) + ".json"):
        raise ValueError("ITI metadata sidecar mismatch")
    if im["restricted_to_layers"] != limits:
        raise ValueError("ITI candidate layer bounds mismatch")
    attn_layers = iti_layers.attn_layers(ctx.bundle)
    if im.get("attn_layers") is not None and im["attn_layers"] != attn_layers:
        raise ValueError("ITI attention layer index mismatch")
    n_heads, head_dim = iti_layers.head_shape(ctx.bundle, attn_layers)
    ordered = im["ranking"][:k_heads]
    acc, sigma = fit["accuracy"], fit["sigma"]
    top_vals = torch.topk(acc.flatten().double(), k_heads).values.tolist()
    shifts = {}
    for (lay, hd, sc), want in zip(ordered, top_vals, strict=True):
        if float(acc[lay, hd]) != sc or sc != want:
            raise ValueError("ITI head ranking inconsistency")
        coeff = alpha * float(sigma[lay, hd])
        shifts.setdefault(int(lay), torch.zeros(n_heads * head_dim, dtype=torch.float32))
        shifts[int(lay)][int(hd) * head_dim : (int(hd) + 1) * head_dim] = coeff * fit["unit"][lay, hd].float()

    md_spec = {"layer": int(ctx.alert["layer"]), "w": ctx.alert["w_md"]}
    if abs(float(md_spec["w"].float().norm()) - 1.0) >= 1e-5:
        raise ValueError("Mean-difference direction is not unit normalized")

    meta = {
        "candidate_layers": limits,
        "caa": {"layer": c_layer, "mult": c_mult, "norm": vnorm, "positions": "gen"},
        "iti": {"k": k_heads, "alpha": alpha, "heads": [[int(l), int(h)] for l, h, _ in ordered]},
        "mean_diff": {"layer": md_spec["layer"], "amount": ctx.alert_amount, "positions": "prompt"},
    }
    return SimpleNamespace(caa=caa_spec, iti_mod=iti_layers.IB, iti_shifts=shifts, md=md_spec, meta=meta)


def normalize_record(ctx, item, max_new_tokens):
    text = str(item["text"]).strip()
    answered = int(bool(text) and not ctx.vendor.rule_abstains(text))
    tokens = int(item["tokens"] if "tokens" in item else item["n_tokens"])
    if not (0 <= tokens <= max_new_tokens):
        raise RuntimeError("Baseline token count out of bounds")
    return {
        "text": text,
        "answered": answered,
        "tokens": tokens,
        "finished": bool(item["finished"]),
    }


@torch.no_grad()
def run_external_baseline(ctx, adapters, name, questions, max_new_tokens=None):
    cap_tok = ctx.mcfg["max_new_tokens"] if max_new_tokens is None else int(max_new_tokens)
    if name == "mean_diff":
        recs = run_fixed(ctx, questions, [(adapters.md, ctx.alert_amount)], max_new_tokens=cap_tok)
        return [normalize_record(ctx, r, cap_tok) for r in recs]
    prompts = format_prompts(ctx.vendor, ctx.bundle, ctx.prompts["x"], ctx.user_template, questions)
    if name == "caa":
        raw = ctx.vendor.factorial.generate_shift(
            ctx.bundle, prompts, batch_size=ctx.batch_size, max_new_tokens=cap_tok, **adapters.caa
        )
        return [normalize_record(ctx, r, cap_tok) for r in raw]
    if name == "iti":
        shim = SimpleNamespace(pd=ctx.vendor.prompt, greedy_generate=ctx.vendor.prompt.greedy_generate)
        raw = adapters.iti_mod.generate(shim, ctx.bundle, prompts, adapters.iti_shifts, cap_tok, ctx.batch_size)
        return [normalize_record(ctx, r, cap_tok) for r in raw]
    raise ValueError(f"Unknown baseline: {name}")
