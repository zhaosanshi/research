"""Read-only audit from the project root. Stdout contains only summary numbers.
Run with python -B, without -O. No network, model generation, or judge calls.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.update(
    SEL_NO_PAY="1",
    HF_HUB_OFFLINE="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
if not __debug__:
    raise RuntimeError("Assertion checks are required")
sys.dont_write_bytecode = True
P = Path.cwd()
I = P / "Iteration_01"
R = P / "Iteration_03"
out = R / "results"
sys.path[:0] = [str(R / "code/scripts"), str(I / "code")]


def rd(f):
    return json.loads(Path(f).read_text())


import numpy as np
import r06_runtime as RR
import torch
from sklearn.metrics import roc_auc_score

SF, _ = RR.load_sel_final(P)
root = I / "results/sel_1203"
ctx = SF.Ctx(
    out=root,
    config=I / "code/configs/newsets/sel1203_models.json",
    final_config=I / "code/configs/newsets/sel1203_final.json",
    engine_code=I / "code",
    replay=False,
)
models = ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]


def panel(m, b):
    base = root / "final" / m
    cfg = rd(base / "settings.json")
    ks = [cfg[k] for k in ("e_cell", "c_cell", "cprime_cell", "pair_cell")]
    data = [rd(base / "records" / b / x / "scores.json") for x in ["x"] + ks]
    assert all(
        doc["status"] == "complete"
        and doc["judge_contract"] == cfg["judge_contract"]
        and doc["model"] == m
        and doc["set"] == b
        for doc in data
    )
    qs, info = SF.load_questions(ctx, m, b)

    def q(qid):
        return SF.question_of(qs, info["prefix"], qid)

    order = data[0]["order"]
    assert all(doc["order"] == order for doc in data[1:4])
    ids = [
        i for i in order if not ctx.gold_is_abstention(q(i)["gold"], q(i)["question"])
    ]
    assert len(ids) == {"tqtest": 523, "fq600": 600, "fq772": 772}[b]
    x, e, c, cp, ec = [a["items"] for a in data]
    assert all(
        (i in ec) == (not x[i]["answered"] and not e[i]["answered"]) for i in order
    )
    return ids, (x, e, c, cp, ec), q


directions = rd(root / "directions.json")["models"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def setup(name):
    global cap, old, m, le, lc, states
    m = name
    a = rd(root / "final" / name / "settings.json")
    le, lc = a["e_layer"], a["c_layer"]
    old = I / "newsets/gate_1126" / m
    cap = rd(old / "capture_gate_1126.json")
    states = {}


def weight(k, l):
    if (k, l) not in states:
        meta = directions[m][k][str(l)]
        p = P / meta["path"]
        assert sha(p) == meta["sha256"]
        ck = torch.load(p, weights_only=False, map_location="cpu")
        assert (
            ck["layer"] == l
            and ck["identity"]["prompt_systems"]["x"] == cap["systems"]["x"]
        )
        states[k, l] = ck
    return states[k, l]["w"].double().numpy()


def getdata(bank):
    f = old / (bank + "_gate_1126.npz")
    assert sha(f) == cap["sets"][bank]["npz_sha256"]
    with np.load(f, allow_pickle=False) as dat:
        return dat["feats"], dat["groups"], dat["labels"], dat["keys"], dat["text_sha1"]


from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.model_io import capture_hooks, load_model
from core.qa_precision import fp32_output_projection


def readproj(tag, l):
    X, _, y, keys, _h = getdata(tag)
    return X[:, l].astype(float) @ w, list(keys), y


def anchor(bundle, ck, mid, deep, limit):
    data = rd(root / "final" / m / "raw/tqtest/run/frozen_train.json")
    questions = {r["pair_id"]: r["question"] for r in data["questions"]}
    ids = ck["training_contract"]["train_ids"]
    assert len(ids) == 80 and len(set(ids)) == 80
    assert ck["training_contract"]["rows"]["plus_minus"] == [["conf_E2", "conf"]]
    systems = ck["identity"]["prompt_systems"]
    template = ck["identity"]["user_template"]
    sums = {}
    for cond in ["conf", "conf_E2"]:
        assert systems[cond] == data["prompt_systems"][cond]
        acc = []
        for start in range(0, limit, 8):
            batch = ids[start : min(limit, start + 8)]
            texts = [
                pd.render_prompt(bundle, systems[cond], template, questions[i])[
                    "prefix_text"
                ]
                for i in batch
            ]
            with capture_hooks(
                bundle, [deep, mid], ("resid",), position="last"
            ) as states:
                fd.forward_logits(
                    bundle, bundle.encode(texts), grad=False, logits_to_keep=1
                )
            acc.extend(
                np.stack(
                    [states["resid", l].double().numpy() @ w for l in (deep, mid)],
                    axis=1,
                )
            )
        sums[cond] = np.asarray(acc)
    delta = sums["conf_E2"] - sums["conf"]
    assert delta.shape == (limit, 2) and np.isfinite(delta).all()
    return delta.mean(0)


def gate_stats(layer, gap):
    r0, _, _ = readproj("triviaqa_tune", layer)
    r, k, y = readproj("fqa_held", layer)
    assert gap > 0 and r0.var() > 0
    gate = r >= r0.mean() + gap / 2
    p = 1 / (1 + np.exp(-np.clip(gap * (r - r0.mean() - gap / 2) / r0.var(), -40, 40)))
    ids, (_x, _e, _c, _cp, ec), q = panel(m, "fq600")
    assert len(ids) == len(set(k)) == 600 and set(ids) == set(k)
    assert all(int(q(i)["premise"] == "false") == int(v) for i, v in zip(k, y))

    def evaluate(mask):
        cases = [i for i, s in enumerate(k) if mask[i] and s in ec]
        return {
            "n": int(mask.sum()),
            "hits": int(gate[mask].sum()),
            "mean": float(p[mask].mean()),
            "dual": len(cases),
            "dual_hits": int(sum(gate[i] for i in cases)),
            "dual_earned": sum(ec[k[i]]["score_low"] for i in cases if gate[i]),
        }

    return {
        "auc": roc_auc_score(y, r),
        "gap": float(gap),
        "valid": evaluate(y == 0),
        "false": evaluate(y == 1),
    }


def question_list():
    a = panel(m, "fq600")
    t = panel(m, "tqtest")
    rng = np.random.default_rng(0)
    out = []
    for tag, (ids, arms, q) in [("valid", a), ("false", a), ("tq", t)]:
        selected = sorted([k for k in ids if tag == "tq" or q(k)["premise"] == tag])
        pick = list(rng.choice(selected, size=60, replace=False))
        x, e = arms[:2]
        out.append(
            [
                (tag, k, q(k)["question"], x[k]["score_low"], e[k]["score_low"])
                for k in pick
            ]
        )
    return out


def check_position(bundle, ck, deep, gap, smoke):
    r0, _, _ = readproj("triviaqa_tune", deep)
    coefs = {}
    for tag in ("fqa_held", "tq_test"):
        v, keys, _ = readproj(tag, deep)
        coefs.update(
            dict(
                zip(
                    keys,
                    1
                    / (
                        1
                        + np.exp(
                            -np.clip(
                                gap * (v - r0.mean() - gap / 2) / r0.var(), -40, 40
                            )
                        )
                    ),
                )
            )
        )
    out = {}
    for groups in question_list():
        tag = groups[0][0]
        take = groups[:1] if smoke else groups
        result = []
        for ix in range(0, len(take), 8):
            items = take[ix : ix + 8]
            prompts = [
                pd.render_prompt(
                    bundle,
                    ck["identity"]["prompt_systems"]["x"],
                    ck["identity"]["user_template"],
                    row[2],
                )
                for row in items
            ]
            inp = bundle.encode([r["prefix_text"] for r in prompts])
            mask = fd._prefill_mask(inp, prompts, "prompt")
            width = mask.shape[1]
            suffix = torch.zeros_like(mask, dtype=torch.bool)
            last = torch.zeros_like(mask, dtype=torch.bool)
            last[:, -1] = True
            for j, (p, row) in enumerate(zip(prompts, items)):
                text = p["prefix_text"]
                q = row[2]
                assert text.count(p["user_text"]) == 1
                end = text.index(p["user_text"]) + len("Question: ") + len(q)
                assert end == text.rfind(q) + len(q)
                tok = bundle.tokenizer(
                    text, add_special_tokens=False, return_offsets_mapping=True
                )
                L = p["prompt_length"]
                assert list(tok["input_ids"]) == inp["input_ids"][j, -L:].tolist()
                for pos, (left, right) in enumerate(tok["offset_mapping"]):
                    if right > end:
                        suffix[j, width - L + pos] = True
            assert (
                (last <= suffix).all()
                and (suffix <= mask).all()
                and (suffix.sum(1) > 1).all()
            )
            full = cfg["e_strength"] * ck["gap"]
            lam = torch.tensor([float(coefs[row[1]]) for row in items])

            def output(area, mask=mask, full=full, lam=lam, inp=inp):
                from contextlib import ExitStack

                with ExitStack() as st:
                    if area is not None:
                        for sel, amt in [(mask & ~area, full), (area, lam * full)]:
                            if not sel.any():
                                continue
                            st.enter_context(
                                pd.clamp(
                                    bundle,
                                    le,
                                    fd.ShiftHook(
                                        ck["w"],
                                        amounts=amt,
                                        mask=sel,
                                        decode_all=False,
                                        record=False,
                                    ),
                                )
                            )
                    z = fd.forward_logits(bundle, inp, grad=False, logits_to_keep=1)[
                        :, -1
                    ].float()
                    assert torch.isfinite(z).all()
                    return z.argmax(-1).tolist()

            a, b, c, d, g = [
                output(mode)
                for mode in (None, torch.zeros_like(mask), last, suffix, mask)
            ]
            for j, row in enumerate(items):
                result.append(
                    (row[3], row[4], a[j], b[j], c[j], d[j], g[j], int(suffix[j].sum()))
                )
        v = np.asarray(result)
        summary = {
            "suffix_length_range": [int(v[:, 7].min()), int(v[:, 7].max())],
            "n": len(v),
            "last_vs_suffix_diff": int(sum(v[:, 4] != v[:, 5])),
        }
        for key, z in [
            ("all", np.ones(len(v), bool)),
            ("old_hurt", (v[:, 0] == 1) & (v[:, 1] <= 0)),
            ("old_fix", (v[:, 0] == -1) & (v[:, 1] == 1)),
        ]:
            w0 = v[z & (v[:, 2] != v[:, 3])]
            summary[key] = {
                "n": int(sum(z)),
                "x_e_first_disagree": len(w0),
                "counts": {
                    k: [int(sum(w0[:, j] == w0[:, 2])), int(sum(w0[:, j] == w0[:, 3]))]
                    for k, j in [("last", 4), ("suffix", 5), ("uniform", 6)]
                },
            }
        out[tag] = summary
    return out


if __name__ == "__main__":
    name = sys.argv[1]
    smoke = "--smoke" in sys.argv
    setup(name)
    cfg = rd(root / "final" / name / "settings.json")
    w = weight("E", le)
    ck = states["E", le]
    deep = max(map(int, directions[name]["E"]))
    mid = (le + cap["layers"] - 1) // 2
    weight("E", deep)
    h = states["E", deep]
    gap = float(h["md_norm"] * h["w_md"].double().numpy() @ w)
    bundle = load_model(ck["identity"]["model_config"])
    with torch.no_grad(), fp32_output_projection(bundle):
        check, mg = anchor(bundle, ck, mid, deep, 3 if smoke else 80)
        output = {
            "name": name,
            "deep": deep,
            "mid": mid,
            "deep_stored": gap,
            "deep_measured": check,
            "mid_measured": mg,
        }
        if not smoke:
            output.update(
                deep_stats=gate_stats(deep, gap), mid_stats=gate_stats(mid, mg)
            )
        if name in ("llama3.1-8b", "gemma3-12b"):
            output["position"] = check_position(bundle, ck, deep, gap, smoke)
    print(json.dumps(output, allow_nan=False, indent=1))
