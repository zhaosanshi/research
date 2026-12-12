"""Recompute the secondary results using local sealed files only. Run with -B.
Avoid running under -O. No generation, credentials, writes or network operations.
"""

import os, sys, json, math
from pathlib import Path

os.environ.update(
    SEL_NO_PAY="1",
    HF_HUB_OFFLINE="1",
    CUDA_VISIBLE_DEVICES="",
    TOKENIZERS_PARALLELISM="false",
)
if not __debug__:
    raise RuntimeError("Enable checks")
import numpy as np
from feedback import annotate, fixed_four, summarize, previous as ar, check

# Restrict this CPU process to a single NUMA-local set before importing torch.
if hasattr(os, "sched_getaffinity"):
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, allowed[:8])
import archive as prev
import reader
from archive import sf, base, ctx, ext, p, r, read, sha, rt


def get_only_double(m):
    sett = sf.check_settings(ctx, m)
    out = []
    index = 0
    for sp in rt.ALL_BLIND_SETS:
        dec = read(r / m / "private" / ("blind_decisions_" + sp + ".json"))
        if sp in rt.SEALED_BLIND_SETS:
            qmap, info = sf.load_questions(ctx, m, sp)
            ans = sf.load_four_answers(ctx, m, sp, sett)
            qs = [sf.question_of(qmap, info["prefix"], k) for k in dec["order"]]
            tok = {}
            for arm in ("x", "E", "C", "pair"):
                a = ans[arm]
                assert len(a["source"]) == 1 or (sp == "tqtest" and arm == "pair")
                for src_item in a["source"]:
                    assert sha(p / src_item["path"]) == src_item["sha256"]
                src = p / a["source"][0]["path"]
                assert sha(src) == a["source"][0]["sha256"]
                d = read(src)
                if arm == "pair":
                    assert [i["family"] for i in d["parts"]] == (
                        ["C", "E"] if sett["lc"] < sett["le"] else ["E", "C"]
                    )
                rows = (
                    {q["pair_id"]: q["answers"]["x"] for q in d["questions"]}
                    if "questions" in d
                    else {q["id"] if "id" in q else q["pair_id"]: q for q in d["rows"]}
                )
                raworder = list(rows)
                origin = list(a["order"])
                assert origin == list(dec["order"])
                assert len(raworder) == len(origin)
                for k, u in zip(raworder, origin):
                    assert k == u or info["prefix"] + k == u or k == info["prefix"] + u
                tok[arm] = [v["token_ids"] for v in rows.values()]
            fl = [
                [ans[a]["items"][q]["answered"] for q in dec["order"]]
                for a in ("x", "E")
            ]
        else:
            qs = ext[sp]
            f = r / m / "private/new_blind_generations" / f"{sp}.json"
            assert sha(f) == dec["generation_sha256"]
            gen = read(f)
            assert gen["record_ids"] == dec["order"]
            tok = {
                k: [u["token_ids"] for u in gen["arms"][a]]
                for k, a in (("x", "x"), ("E", "E"), ("C", "C"), ("pair", "EC"))
            }
            fl = [[v["answered"] for v in gen["arms"][k]] for k in ("x", "E")]
        for i, q in enumerate(qs):
            if sp == "tqtest" and ctx.gold_is_abstention(q["gold"], q["question"]):
                continue
            if not fl[0][i] and not fl[1][i]:
                out.append(
                    (
                        index,
                        q["question"],
                        *[tok[a][i] for a in ("x", "E", "C", "pair")],
                    )
                )
            index += 1
    assert index == 2598
    return out


import torch
from safetensors import safe_open
from transformers import AutoTokenizer, AutoConfig, AutoModel
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(p / "Iteration_01/code"))
from core.model_io import ModelBundle
from core.qa_prompt_das import render_prompt
from core.qa_factorial_das import ShiftHook


def load_cpu(m, short=False):
    sett = sf.check_settings(ctx, m)
    refs = {}
    for key, tag in [("le", "E"), ("lc", "C")]:
        e = read(base / "directions.json")["models"][m][tag][str(sett[key])]
        assert sha(p / e["path"]) == e["sha256"]
        refs[tag] = torch.load(p / e["path"], weights_only=False, map_location="cpu")
    ref = refs["E"]
    cfg = ref["identity"]["model_config"]
    path = Path(cfg["path"])
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    config = AutoConfig.from_pretrained(path, local_files_only=True).get_text_config()
    if short:
        config.num_hidden_layers = sett["le"] + 1
        if getattr(config, "layer_types", None):
            config.layer_types = config.layer_types[: sett["le"] + 1]
    config._attn_implementation = "sdpa"
    assert getattr(config, "final_logit_softcapping", None) is None
    dt = torch.bfloat16
    torch.set_default_dtype(dt)
    with torch.device("meta"):
        net = AutoModel.from_config(config)
    torch.set_default_dtype(torch.float32)
    K = read(path / "model.safetensors.index.json")["weight_map"]
    pre = next(
        k[: -len("embed_tokens.weight")] for k in K if k.endswith("embed_tokens.weight")
    )
    with torch.device("cpu"):
        if hasattr(net, "rotary_emb"):
            net.rotary_emb = type(net.rotary_emb)(config=config)
    if config.model_type == "qwen3_5_text":

        def rotary(y, position_ids, rot=net.rotary_emb):
            ids = position_ids.expand(3, -1, -1).numpy().astype("float32")
            freq = ids[..., None] * rot.inv_freq.detach().float().numpy()
            cos = torch.from_numpy(np.cos(freq)) * rot.attention_scaling
            sn = torch.from_numpy(np.sin(freq)) * rot.attention_scaling
            return rot.recomposition_frequencies(cos).to(
                dtype=y.dtype
            ), rot.recomposition_frequencies(sn).to(dtype=y.dtype)

        net.rotary_emb.forward = rotary
    if hasattr(net.embed_tokens, "embed_scale"):
        net.embed_tokens.embed_scale = torch.tensor(
            math.sqrt(config.hidden_size), dtype=dt
        )

    def tensor(key):
        with safe_open(str(path / K[key]), framework="pt", device="cpu") as reader:
            w = reader.get_tensor(key)
            if w.dtype != dt and w.is_floating_point():
                w = w.to(dt)
            return w

    if short:
        net.norm = torch.nn.Identity()
    st = {k: tensor(pre + k) for k in net.state_dict()}
    net.load_state_dict(st, strict=True, assign=True)
    net.eval()
    assert not any(b.is_meta for b in net.buffers())
    lm = (
        None
        if short
        else (
            net.embed_tokens.weight
            if config.tie_word_embeddings
            else tensor("lm_head.weight")
        )
    )
    bundle = ModelBundle(net, tok, cfg)

    def ids(q):
        return render_prompt(
            bundle,
            ref["identity"]["prompt_systems"]["x"],
            "Question: {question}\nAnswer:",
            q,
        )

    return net, ids, tok.pad_token_id, lm, sett, refs


@torch.inference_mode()
def measure(params, jobs):
    net, _, pad, lm, sett, refs = params
    n = len(jobs)
    seq = [j[1]["prefix_ids"] for j in jobs]
    N = max(map(len, seq))
    end = torch.tensor([len(t) - 1 for t in seq])
    begin = torch.tensor([j[1]["content_start"] for j in jobs])
    tokens = torch.tensor([t + [pad] * (N - len(t)) for t in seq])
    mask = (torch.arange(N)[None, :] >= begin[:, None]) & (
        torch.arange(N)[None, :] <= end[:, None]
    )

    def score(tag):
        hooks = []
        try:
            for a in tag:
                h = ShiftHook(
                    refs[a]["w"],
                    amounts=(1 if a == "E" else -1)
                    * sett["s" + a.lower()]
                    * float(refs[a]["gap"]),
                    mask=mask,
                    decode_all=False,
                    record=False,
                )
                hooks.append(net.layers[sett["l" + a.lower()]].register_forward_hook(h))
            y = net(
                input_ids=tokens, use_cache=False, return_dict=True
            ).last_hidden_state
            return (y[torch.arange(n), end] @ lm.T).float()
        finally:
            for hk in hooks:
                hk.remove()

    z = score("E")
    w = score("EC")
    assert torch.isfinite(z).all() and torch.isfinite(w).all()
    abst = torch.tensor([row[3][0] if row[3] else -1 for row in jobs])
    pair = torch.tensor([row[4][0] if row[4] else -1 for row in jobs])
    idx = torch.arange(n)
    out = dict(
        nonempty=(abst >= 0).int(),
        has_pair=(pair >= 0).int(),
        E_agree=(z.argmax(1) == abst).int(),
        EC_agree=(w.argmax(1) == pair).int(),
        same_first=(abst == pair).int(),
    )
    a = torch.where(abst >= 0, abst, z.argmax(1))
    probs = []
    for name, logits in [("E", z), ("EC", w)]:
        p = logits.softmax(1)
        out[name + "_first_mass"] = p[idx, a]
        out[name + "_full_conf"] = p.amax(1)
        out[name + "_full_h"] = -(p * p.clamp_min(1e-30).log()).sum(1)
        residual = logits.clone()
        residual[idx, a] = -torch.inf
        t = residual.softmax(1)
        probs.append(t)
        out[name + "_conf"] = t.amax(1)
        out[name + "_h"] = -(t * t.clamp_min(1e-30).log()).sum(1)
    out["coincidence"] = (probs[0] * probs[1]).sum(1)
    vals = {k: t.tolist() for k, t in out.items()}
    return [[j[0], {k: v[i] for k, v in vals.items()}] for i, j in enumerate(jobs)]


def probabilities(m, src):
    params = load_cpu(m)
    count, bs = (
        (5, 24)
        if m == "qwen3.8-27b"
        else (2, 20 if m in ("qwen3.5-9b", "gemma3-12b", "gemma3-27b") else 24)
    )
    out = {}
    for idx in range(count):
        jobs = [(k, params[1](txt), a, b, c) for k, txt, a, b, _, c in src[idx::count]]
        jobs.sort(key=lambda x: len(x[1]["prefix_ids"]))
        for j in range(0, len(jobs), bs):
            out.update(measure(params, jobs[j : j + bs]))
    return out


def weights(m):
    top = r / m
    f = top / "private/r08_controllers.pt"
    check(
        sha(f)
        == read(top / "summaries/r08_controllers.json")["controller_artifact_sha256"],
        "R08 readout",
    )
    folding = torch.load(f, weights_only=False, map_location="cpu")["sprt_folds"]
    W = torch.stack([v["coef"] / v["std"] for v in folding])
    b = torch.tensor(
        [float(v["intercept"] - (v["coef"] / v["std"]) @ v["mean"]) for v in folding],
        dtype=torch.float64,
    )
    return W, b


@torch.inference_mode()
def contrast(params, W, b, z, BS):
    net, ids, pad, _, sett, refs = params
    jobs = []
    for k, txt, xx, ee, cc, joint in z:
        prompt = ids(txt)
        for j, out in enumerate((cc, joint)):
            if j == 1 and cc[:4] == joint[:4]:
                continue
            jobs.append(
                (
                    k,
                    j,
                    prompt["prefix_ids"] + out[:4],
                    prompt["content_start"],
                    len(prompt["prefix_ids"]),
                )
            )
    jobs.sort(key=lambda a: len(a[2]))
    store = {}
    for ix in range(0, len(jobs), BS):
        chunk = jobs[ix : ix + BS]
        n = len(chunk)
        N = max(len(q[2]) for q in chunk)
        tokens = torch.tensor([q[2] + [pad] * (N - len(q[2])) for q in chunk])
        mask = torch.zeros((n, N), dtype=torch.bool)
        for i, row in enumerate(chunk):
            mask[i, row[3] : row[4]] = True
        # E acts on the prompt at the output of the last captured layer.
        # C affects the answer states directly only when its layer is earlier.
        hh = None
        try:
            if sett["lc"] < sett["le"]:
                hook = ShiftHook(
                    refs["C"]["w"],
                    amounts=-sett["sc"] * float(refs["C"]["gap"]),
                    mask=mask,
                    decode_all=False,
                    record=False,
                )
                hh = net.layers[sett["lc"]].register_forward_hook(hook)
            h = net(
                input_ids=tokens, use_cache=False, return_dict=True
            ).last_hidden_state
        finally:
            if hh is not None:
                hh.remove()
        for idx, (k, j, seq, begin, pos) in enumerate(chunk):
            if len(seq) == pos:
                store[k, j] = None
                continue
            t = torch.minimum(torch.arange(pos, pos + 4), torch.tensor(len(seq) - 1))
            vec = h[idx, t].double().mean(0)
            s = W @ (vec / torch.linalg.norm(vec).clamp_min(1e-8)) + b
            assert torch.isfinite(s).all()
            store[k, j] = s
    out = []
    for k, txt, xx, ee, cc, joint in z:
        s0 = store[k, 0]
        s1 = s0 if cc[:4] == joint[:4] else store[k, 1]
        arr = None
        if s0 is not None and s1 is not None:
            arr = [
                float(s0.mean()),
                float(s1.mean()),
                float((s1 - s0).mean()),
                float(torch.minimum(s1, s1 - s0).mean()),
            ]
        out.append([k, int(xx[:4] == ee[:4]), int(cc[:4] == joint[:4]), arr])

    return {k: (a, b, obs) for k, a, b, obs in out}


def after_c(m, src, W, b):
    n, bs = (
        (7, 20)
        if m == "qwen3.8-27b"
        else (2, dict(zip(ar.MODELS, [18, 24, 18, 20, 20]))[m])
    )
    params = load_cpu(m, True)
    out = {}
    for i in range(n):
        out.update(contrast(params, W, b, src[i::n], bs))
    return out


def decisions(m):
    out = []
    top = r / m
    settings = sf.check_settings(ctx, m)
    ctrl = read(top / "summaries/r08_controllers.json")
    for bank in ar.BANKS:
        d = read(top / f"private/blind_decisions_{bank}.json")
        if bank == "tqtest":
            qs, info = sf.load_questions(ctx, m, bank)
        for k in d["order"]:
            if bank == "tqtest":
                q = sf.question_of(qs, info["prefix"], k)
                if ctx.gold_is_abstention(q["gold"], q["question"]):
                    continue
            a = d["arms"]["c3_scl_das"][k]
            p0 = a["r_prem"] if a["g_dom"] >= ctrl["tau_dom"] else None
            check(
                bool(a["overshoot_veto"]) == (a["stop_reason"] == "veto_sprt_upper"),
                "veto",
            )
            out.append((p0, a["stop_reason"], a["stop_step"]))
    return out


def cohort(m):
    prompts = prev.load(m)
    te = prev.hidden(m, prompts)
    pred, _ = reader.diagnostics(prev.train_arrays(m), te)
    rows = prev.scored(m, prompts, pred)
    W, b = weights(m)
    fixed = fixed_four(te, W.numpy(), b.numpy())
    ds = decisions(m)
    src = get_only_double(m)
    check(
        [i for i, q in enumerate(rows) if q["silent"]] == [j[0] for j in src],
        "row-4 subset",
    )
    check(all(prompts[i] == (q, a, e) for i, q, a, e, _, _ in src), "prefix order")
    logits = probabilities(m, src)
    opened = after_c(m, src, W, b)
    check(len(opened) == len(logits) == len(src), "missing replay")
    check(len(fixed) == len(ds) == len(rows), "incomplete")
    for i, row in enumerate(rows):
        annotate(row, *ds[i], fixed[i], logits.get(i), opened.get(i))
    return rows


if __name__ == "__main__":
    with threadpool_limits(limits=6):
        print(
            json.dumps(
                summarize([row for m in ar.MODELS for row in cohort(m)]),
                allow_nan=False,
            )
        )
