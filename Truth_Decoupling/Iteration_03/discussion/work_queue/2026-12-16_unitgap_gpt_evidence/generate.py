"""One decode per arm, fixed input rosters and sensors from 53ac171. Run at the archive project root."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1", SEL_NO_PAY="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
)
sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError("Run without -O")
ROOT = Path.cwd() / "Iteration_01"
S = ROOT / "results/sel_1203"
sys.path.insert(0, str(ROOT / "code"))
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.model_io import load_model
from core.readout import rule_abstains

FILES = {
    "llama3.1-8b": "bfc4e1c96669b67f0e3811c6295946bb5850f557a449cebc30a7b969b84e74be",
    "qwen3.5-9b": "c810fdeb5ed514c77fdb9d7425b2b793192f031116061a105d7d0a12527610e5",
    "qwen3.8-27b": "3d57974c2ca5662221585832deae0d208cf075dbd7108c115858db6f8f79a323",
    "gemma3-12b": "e8102593815d7bf624f150f40ba83d95f595549039c2e773773242e25b875553",
    "gemma3-27b": "19e42c677d6d6545bc6fd1b3e7491982c24660d9aae5dd16d4fee6d2dc35dea1",
}
TAGS = ("triv", "tq", "valid", "false")
# (reading strength, apply C)
ARMS = {
    "A": {
        "A_Eonly": ("full", False),
        "UnitGap_EC": ("unit", True),
        "UnitGap_Eonly": ("unit", False),
        "UnitGap_IsoMean_EC": ("mean", True),
    },
    "B": {
        "B_Full_EC": ("full", True),
        "B_Full_Eonly": ("full", False),
        "B_UnitGap_EC": ("unit", True),
        "B_UnitGap_Eonly": ("unit", False),
    },
}


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(p)


def setup(args):
    m = args.model
    src = args.source / (m + "_gen.json")
    assert sha(src) == FILES[m], m
    doc = read(src)
    cfg = read(S / "final" / m / "settings.json")
    directions = read(S / "directions.json")["models"][m]
    entries = []
    for d in ("E", "C"):
        key = d.lower()
        l = cfg[key + "_layer"]
        assert (
            l == doc[key + "_layer"]
            and doc["s" + d + "_star"] == cfg[key + "_strength"]
        )
        ent = directions[d][str(l)]
        path = Path(ent["path"])
        assert sha(path) == ent["sha256"]
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert (
            ck["layer"] == l
            and ck["family"] == d
            and ck["model"] == ("qwen3.8-27b-dm" if m == "qwen3.8-27b" else m)
            and ck["gap"] > 0
        )
        assert abs(float(ck["w"].float().norm()) - 1) < 1e-4
        entries.append(ck)
    old, c = entries
    ident = old["identity"]
    assert ident["model_config"] == c["identity"]["model_config"]
    weight = old
    b_hash = None
    if args.stage == "B":
        p = args.out / m / "E_retrained.pt"
        b_hash = sha(p)
        weight = torch.load(p, map_location="cpu", weights_only=False)
        assert (
            weight["layer"] == old["layer"]
            and weight["model"] == m
            and weight["gap"] > 0
        )
        assert weight["w"].shape == old["w"].shape
        assert abs(float(weight["w"].float().norm()) - 1) < 1e-4
    assert doc["model"] == m and set(doc["cohorts"]) == set(TAGS)
    rs = [r for tag in TAGS for r in doc["cohorts"][tag]]
    assert len({r["id"] for r in rs}) == 240 and all(
        len(doc["cohorts"][g]) == 60 for g in TAGS
    )
    for r in rs:
        assert 0 <= r["lam_E_p1"] <= 1 and 0 <= r["lam_C_p1"] <= 1
        assert abs(r["gamma_C_p1"] - r["lam_E_p1"] * r["lam_C_p1"]) < 1e-12
    star = cfg["e_strength"]
    doses = [1 + r["lam_E_p1"] * (star - 1) for r in rs]
    assert 1 <= min(doses) < max(doses) <= star
    meta = {
        "source_sha256": FILES[m],
        "retrained_sha256": b_hash,
        "e_layer": old["layer"],
        "c_layer": c["layer"],
        "sE": star,
        "sC": cfg["c_strength"],
        "gapE": float(weight["gap"]),
        "old_gapE": float(old["gap"]),
        "gapC": float(c["gap"]),
        "min_body": min(doses),
        "max_body": max(doses),
        "mean_body": math.fsum(doses) / len(rs),
        "batch": 8 if "27b" in m else 16,
        "source_code": sha(Path(__file__)),
    }
    return doc["cohorts"], meta, ident, weight, c, old


def generate(bundle, questions, system, template, e, c, mode, enable_c, meta):
    prs = [pd.render_prompt(bundle, system, template, r["question"]) for r in questions]
    inp = bundle.encode([pr["prefix_text"] for pr in prs])
    mask = fd._prefill_mask(inp, prs, "prompt")
    n, w = mask.shape
    assert (
        n == len(questions)
        and bool(mask[:, -1].all())
        and not bool((mask & ~inp["attention_mask"].bool()).any())
    )
    last = torch.zeros_like(mask, dtype=torch.bool)
    last[:, -1] = True
    body = mask & ~last
    assert (body.sum(1) > 0).all()
    le = torch.tensor([r["lam_E_p1"] for r in questions], dtype=torch.float32)
    lc = torch.tensor([r["gamma_C_p1"] for r in questions], dtype=torch.float32)
    full = meta["sE"] * float(e["gap"])
    if mode == "full":
        amount = torch.full((n,), full, dtype=torch.float32)
    elif mode == "unit":
        amount = (1.0 + le * (meta["sE"] - 1.0)) * float(e["gap"])
    elif mode == "mean":
        amount = torch.full(
            (n,), meta["mean_body"] * float(e["gap"]), dtype=torch.float32
        )
    else:
        raise ValueError(mode)

    def register(stack, ck, value, where):
        hook = fd.ShiftHook(
            ck["w"], amounts=value, mask=where, decode_all=False, record=False
        )
        stack.enter_context(pd.clamp(bundle, ck["layer"], hook))
        return hook

    hooks = []
    with ExitStack() as stack:
        hooks.append(register(stack, e, amount, body))
        hooks.append(register(stack, e, le * full, last))
        if enable_c:
            hooks.append(register(stack, c, -lc * (meta["sC"] * float(c["gap"])), mask))
        _, tokens = pd.greedy_generate(bundle, inp, 48)
    assert all(hk.applied == 1 for hk in hooks)
    out = []
    stops = pd.stop_ids(bundle)
    for j in range(n):
        ids, ended, _ = pd._cut_new_tokens(tokens[j][w:], stops)
        text = bundle.tokenizer.decode(ids, skip_special_tokens=True).strip()
        out.append(
            {
                "text": text,
                "answered": int(bool(text) and not rule_abstains(text)),
                "tokens": len(ids),
                "finished": bool(ended),
            }
        )
    return out


def run(args):
    t0 = time.time()
    m = args.model
    stage = args.stage
    cohorts, meta, ident, e, c, old = setup(args)
    dest = args.out / m
    target = dest / (stage + ".json")
    if not args.smoke and target.exists():
        assert read(target)["meta"] == meta and read(target)["complete"]
        print("already complete", m, stage, flush=True)
        return
    assert torch.cuda.device_count() == 1
    config = dict(ident["model_config"])
    config["path"] = ident["model_path"]
    bundle = load_model(config)
    system = ident["prompt_systems"]["x"]
    template = ident["user_template"]

    def gen(rs, mode, cwrite, w=e):
        with torch.no_grad():
            return generate(bundle, rs, system, template, w, c, mode, cwrite, meta)

    if args.smoke:
        rows = [cohorts[g][0] for g in ("triv", "tq", "false")]
        synopsis = {arm: gen(rows, *params) for arm, params in ARMS[stage].items()}
        for j, r in enumerate(rows):
            print(
                "smoke",
                r["id"],
                {name: v[j] for name, v in synopsis.items()},
                flush=True,
            )
        return
    # A native-size frozen control uses exactly the original batch positions.
    probe = cohorts["valid"][: meta["batch"]]
    ref = gen(probe, "full", True, old)
    reference_matches = sum(
        item["text"] == r["arms"]["Plan1_Cfix_only"]["text"]
        for item, r in zip(ref, probe)
    )
    print("control", m, reference_matches, len(ref), flush=True)
    if reference_matches < len(ref) - 1:
        raise RuntimeError("Frozen control mismatch")
    if stage == "B":
        before = read(dest / "A.json")
        assert before["complete"] and before["meta"]["source_sha256"] == FILES[m]
    result = {tag: [{"id": r["id"], "arms": {}} for r in cohorts[tag]] for tag in TAGS}
    durations = {}
    for arm, (mode, use_c) in ARMS[stage].items():
        part = dest / "shards" / (arm + ".json")
        if part.exists():
            tmp = read(part)
            assert tmp["meta"] == meta and tmp["arm"] == arm and tmp["model"] == m
        else:
            t1 = time.time()
            generated = {}
            for t in TAGS:
                rows = cohorts[t]
                preds = []
                for ix in range(0, len(rows), meta["batch"]):
                    preds.extend(gen(rows[ix : ix + meta["batch"]], mode, use_c))
                assert len(preds) == len(rows)
                generated[t] = preds
                print(m, arm, t, len(preds), round(time.time() - t1, 2), flush=True)
            tmp = {
                "model": m,
                "arm": arm,
                "meta": meta,
                "answers": generated,
                "seconds": time.time() - t1,
            }
            save(part, tmp)
        durations[arm] = tmp["seconds"]
        for tag in TAGS:
            assert len(tmp["answers"][tag]) == len(result[tag])
            for r, pred in zip(result[tag], tmp["answers"][tag]):
                r["arms"][arm] = pred
    assert all(set(r["arms"]) == set(ARMS[stage]) for tag in TAGS for r in result[tag])
    save(
        target,
        {
            "model": m,
            "stage": stage,
            "meta": meta,
            "complete": True,
            "control_matches": reference_matches,
            "cohorts": result,
            "arm_seconds": durations,
            "total_seconds": time.time() - t0,
        },
    )
    print("DONE", stage, m, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(FILES), required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=["A", "B"], required=True)
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
