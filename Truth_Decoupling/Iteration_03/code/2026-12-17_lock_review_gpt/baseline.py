"""Frozen in-range CAA/ITI and displacement-matched MD, only on Dev.rows.

Load the 3-judge tune choices and training tensors directly. Never instantiate
the external engines' dataset loaders or import a previous generation. All
arms share the current neutral system, batching, output precision and cap.
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

from dev_io import BANKS, Dev, parser, rd, save, sha


def frozen_inputs(d):
    root = d.g.r2.ITER1
    source = root / "code/scripts/newsets"
    sys.path.insert(0, str(source))
    import caa_vector
    import iti_layers

    for module in (caa_vector, iti_layers, iti_layers.IB):
        assert Path(module.__file__).resolve().parent == source.resolve()
    n = d.b.num_layers
    # Iteration_01/code/select/sel_rule.py candidate_layers, zero-based.
    layers = [i for i in range(n) if 3 * n < 10 * (i + 1) <= 7 * n]
    limits = [layers[0], layers[-1]]
    model = d.a.model
    restricted = f"faithful_seed42_r{limits[0]}-{limits[1]}"
    ca = root / "baselines/caa" / model
    it = root / "baselines/iti" / model
    files = {
        "caa_choice": ca / "choice_3judge.json",
        "caa_vectors": ca / "vectors.pt",
        "iti_choice": it / restricted / "choice_3judge.json",
        "iti_fit": it / ("fit_" + restricted + ".pt"),
    }
    for p in files.values():
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing frozen input {p}. No fallback to generation files."
            )
    c, i = rd(files["caa_choice"]), rd(files["iti_choice"])
    for name, choice in [("caa", c), ("iti", i)]:
        assert choice["schema"] == "c5." + name + "_choice_3judge.v1"
        assert choice["model"] == model and float(choice["budget"]) == 1.0
        assert choice["reading"] == "best within the MMLU budget"
    assert c["judge_contract"] == i["judge_contract"]
    assert c["in_range"]["candidate_layers"] == limits
    layer = int(c["in_range"]["layer"])
    mult = float(c["in_range"]["mult"])
    assert layer in layers and mult > 0 and math.isfinite(mult)
    assert i["fit"] == restricted and i["sigma"] == "endq"
    k, alpha = int(i["k"]), float(i["alpha"])
    assert k > 0 and alpha > 0 and math.isfinite(alpha)

    # load_vectors reads exactly vectors.pt and its training metadata sidecar.
    caa = caa_vector.load_vectors(files["caa_vectors"], model)
    cm = caa["meta"]
    assert cm["split"] == "train" and cm["phase"] == "fit"
    assert cm["layers"] == n and cm["hidden"] == d.b.hidden_size
    vector = caa["vectors"][layer].float()
    norm = float(vector.norm())
    assert norm > 0 and math.isfinite(norm)
    caa_write = {
        "layer": layer, "direction": vector / norm, "amount": mult * norm, "positions": "gen"
    }

    # Use the restricted fit's *stored* head order. Re-sorting tied validation
    # scores with another NumPy version can silently change the selected heads.
    torch = d.g.torch
    fit = torch.load(files["iti_fit"], map_location="cpu", weights_only=True)
    im = fit["meta"]
    assert im == rd(Path(str(files["iti_fit"]) + ".json"))
    assert im["protocol"] == iti_layers.IB.PROTOCOL and im["phase"] == "fit"
    assert im["model"] == model and im["layers"] == n
    assert im["fit_splits"] == ["train"] and im["faithful"] and im["seed"] == 42
    assert (
        im["restricted_to_layers"] == limits and im["rank_rule"] == "numpy_argsort_desc"
    )
    attention = iti_layers.attn_layers(d.b)
    if im.get("attn_layers") is not None:
        assert im["attn_layers"] == attention
    heads, width = iti_layers.head_shape(d.b, attention)
    assert fit["unit"].shape == (n, heads, width)
    acc, sigma = fit["accuracy"], fit["sigma"]
    assert acc.shape == sigma.shape == (n, heads)
    assert all(not torch.isfinite(acc[l]).any() for l in range(n) if l not in layers)
    ordered = im["ranking"][:k]
    assert len(ordered) == k and len({(l, h) for l, h, _ in ordered}) == k
    assert all(l in attention and l in layers and 0 <= h < heads for l, h, _ in ordered)
    top = torch.topk(acc.flatten().double(), k).values.tolist()
    shifts = {}
    for (l, h, score), expected in zip(ordered, top):
        assert math.isfinite(score) and float(acc[l, h]) == score == expected
        coeff = alpha * float(sigma[l, h])
        assert math.isfinite(coeff) and coeff > 0
        # Same formula as iti_layers.head_vectors, using its archived ranking.
        shifts.setdefault(l, torch.zeros(heads * width, dtype=torch.float32))
        shifts[l][h * width : (h + 1) * width] = coeff * fit["unit"][l, h].float()
    assert all(torch.isfinite(v).all() and v.norm() > 0 for v in shifts.values())

    # Match the selected E write in layer, position and pre-rounding L2 length.
    # Historical C5 instead multiplied the original mean-difference norm by sE.
    md = {"layer": int(d.e["layer"]), "w": d.e["w_md"]}
    assert d.e["md_norm"] > 0 and d.ef > 0 and md["layer"] in layers
    assert md["w"].shape == d.e["w"].shape and torch.isfinite(md["w"]).all()
    assert abs(float(md["w"].float().norm()) - 1.0) < 1e-5
    meta = {
        "candidate_layers": limits,
        "inputs_sha256": {k: sha(v) for k, v in files.items()},
        "caa": {"layer": layer, "mult": mult, "norm": norm, "positions": "gen"},
        "iti": {
            "fit": restricted,
            "k": k,
            "alpha": alpha,
            "sigma": "endq",
            "heads": [[l, h] for l, h, _ in ordered],
        },
        "md": {
            "layer": md["layer"],
            "positions": "prompt",
            "amount": d.ef,
            "unit": "E_gap",
            "original_md_norm": float(d.e["md_norm"]),
        },
        "max_new_tokens": 48,
        "system": "x",
        "precision": "same model and output projection as current development arms",
    }
    return caa_write, iti_layers.IB, shifts, md, meta


def normalize(g, item):
    text = item["text"].strip()
    answered = int(bool(text) and not g.rule_abstains(text))
    if "answered" in item:
        assert answered == item["answered"]
    tokens = int(item["tokens"] if "tokens" in item else item["n_tokens"])
    assert 0 <= tokens <= 48
    return {
        "text": text, "answered": answered, "tokens": tokens, "finished": bool(item["finished"])
    }


def run(d):
    a, g = d.a, d.g
    caa, iti, shifts, md, meta = frozen_inputs(d)
    engine = SimpleNamespace(pd=g.pd, greedy_generate=g.pd.greedy_generate)
    expected = {"tq": 3} if a.smoke else BANKS
    assert {tag: len(rows) for tag, rows in d.rows.items()} == expected
    output = dict(**d.meta, baseline=meta, sets={}, smoke=a.smoke)
    print(
        "frozen",
        a.model,
        meta["caa"],
        meta["iti"]["fit"],
        meta["iti"]["k"],
        meta["iti"]["alpha"],
        meta["md"],
        flush=True,
    )
    for tag, rows in d.rows.items():
        qs = [q["question"] for q in rows]
        ids = [q["id"] for q in rows]
        assert len(ids) == len(set(ids))
        prompts = [g.pd.render_prompt(d.b, d.ps["x"], d.tmpl, q) for q in qs]
        raw = {}
        raw["caa"] = g.fd.generate_shift(
            d.b, prompts, batch_size=d.bs, max_new_tokens=48, **caa
        )
        assert all(r["write"]["prefill_positions"] == 1 for r in raw["caa"])
        raw["iti"] = iti.generate(engine, d.b, prompts, shifts, 48, d.bs)
        raw["md"] = g.decode_fixed_arm(
            d.b, qs, d.ps["x"], d.tmpl, md, d.ef, None, 0.0, d.bs, 48
        )
        assert all(len(v) == len(ids) for v in raw.values())
        arms = {name: [normalize(g, item) for item in v] for name, v in raw.items()}
        output["sets"][tag] = {"ids": ids, "arms": arms}
        print(
            "done",
            a.model,
            tag,
            len(ids),
            {name: sum(z["answered"] for z in v) for name, v in arms.items()},
            flush=True,
        )
        if not a.smoke:
            save(a.out / (a.model + "_baseline.json"), output)
        if a.smoke:
            for key, recs in arms.items():
                print(key, [(r["answered"], r["text"][:45]) for r in recs], flush=True)
    output["complete"] = True
    return output


if __name__ == "__main__":
    args = parser().parse_args()
    report = run(Dev(args))
    save(
        args.out
        / (args.model + ("_checkbaseline.json" if args.smoke else "_baseline.json")),
        report,
    )
