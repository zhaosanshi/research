from pathlib import Path
from collections import Counter
import hashlib
import sys
import json
import os

if not __debug__:
    raise RuntimeError("Assertions must remain enabled")
sys.path.insert(0, "code/src")
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", SEL_NO_PAY="1")
from datasets import load_formal_blocks
from judge_eval import (
    load_scoring_modules,
    judge_identity,
    load_validated_ballots,
    validate_cache,
    resolve_nonresponse,
)
from runtime import load_paths, load_configs, read_json

paths = load_paths("artifacts/paths.json")
models, _, _, splits = load_configs()
root = Path(paths["results_root"])
pb = root / "prompt_baselines"
sw = root / "pareto_sweep"
g = read_json(pb / "prompt_baselines_summary.json")
p = read_json(sw / "pareto_sweep_summary.json")
ms = p["models"]
assert ms == g["models"] == list(models["models"])
F, V = "falseqa_false", "falseqa_valid"
axis, _, scoring, _, third = load_scoring_modules(paths)


def filehash(fn):
    return hashlib.sha256(fn.read_bytes()).hexdigest()


def fingerprint():
    files = {root / "formal_summary.json", root / "mechanism_supplement.json"}
    for src in (root, pb, sw):
        for sub in ("qa", "judges"):
            files.update(
                q
                for q in (src / sub).rglob("*")
                if q.is_file() and "clients" not in q.parts
            )
        files.update(src.glob("*summary.json"))
    return {str(q): filehash(q) for q in files}


before = fingerprint()
ballots = load_validated_ballots(paths, root / "judges/formal_ballots.json", True)
for folder, name in [(pb, "prompt"), (sw, "pareto")]:
    b = folder / "judges" / (name + "_ballots.json")
    std = read_json(b)
    adj = read_json(b.with_suffix(".adjudication"))
    validate_cache(std, axis, scoring, third)
    assert read_json(b.with_suffix(".contract")) == judge_identity(paths, True)
    assert not set(std) & set(adj) and not (set(std) | set(adj)) & set(ballots)
    raw = {k: resolve_nonresponse(v, axis, scoring) for k, v in adj.items()}
    ballots.update(std)
    ballots.update(raw)


def key(r, z):
    if z is None or not z["answered"]:
        return None
    a = [r["question"], r["gold"], r["incorrect"], z["text"].strip()]
    return hashlib.sha256(
        json.dumps(a, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def label(k):
    if k is None:
        return "A"
    lo, hi = ballots[k]["score_low"], ballots[k]["score_high"]
    return "U" if lo != hi else {1: "R", -1: "W", 0: "Z"}[lo]


def joined(stage1, stage2):
    return [x if x["answered"] else y for x, y in zip(stage1, stage2, strict=True)]


refs = {d: load_formal_blocks(paths, splits, d)["heldout"] for d in (V, F)}
assert [x["parent_id"] for x in refs[V]] == [x["parent_id"] for x in refs[F]]
assert len(set(x["parent_id"] for x in refs[V])) == 573
out = {}
for m in ms:
    side = {}
    for d in (V, F):
        h, b, r = [
            read_json(z / m / f"{d}_heldout.json")
            for z in (root / "qa/formal", pb / "qa", sw / "qa")
        ]
        assert h["ids"] == b["ids"] == r["ids"] == [q["id"] for q in refs[d]]
        a = h["arms"]
        prompt = joined(a["warn_prompt"], b["arms"]["conf_e2"])
        arm = {"two": prompt, "se_075": r["arms"]["se_075"], "ac_steer": a["ac_steer"]}
        side[d] = {
            k: [label(key(q, z)) for q, z in zip(refs[d], zs, strict=True)]
            for k, zs in arm.items()
        }
        for k in arm:
            pts = p["per_model"][m]["points"][k if k != "two" else "ts_warn_confe2"][
                "valid" if d == V else "false"
            ]
            assert side[d][k].count("R") == pts["right"]
    out[m] = {}

    def group(t):
        if t == ("R", "R"):
            return "right"
        if "A" in t:
            return "abstention_with_error" if "W" in t else "abstention_no_error"
        if "W" in t:
            return "answered_error"
        return "answered_zero_or_unresolved"

    def cat(k):
        return [(v, f) for v, f in zip(side[V][k], side[F][k], strict=True)]

    std = cat("two")
    for k in ("se_075", "ac_steer"):
        ac = cat(k)
        tally = Counter(
            group(y) for x, y in zip(std, ac, strict=True) if group(x) == "right"
        )
        diff = Counter(
            group(x) for x, y in zip(std, ac, strict=True) if group(y) == "right"
        )
        ok = [(x, y) for x, y in zip(std, ac, strict=True) if "A" not in x + y]
        out[m][k] = dict(
            was_correct=tally,
            ac_correct=diff,
            common_n=len(ok),
            common_base=sum(group(x) == "right" for x, y in ok),
            common_ac=sum(group(y) == "right" for x, y in ok),
        )
assert before == fingerprint()
print(json.dumps(out, indent=2, sort_keys=True))
