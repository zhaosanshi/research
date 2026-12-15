"""Test the two synthetic cases. Optionally pass a folder with five private .sent files."""

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("run without -O")
path = (
    Path(__file__).resolve().parents[1]
    / "2026-12-15_gemini_ep_das_evidence/verify_spatial_trigger_gpu.py"
)
raw = path.read_bytes()
assert (
    hashlib.sha256(raw).hexdigest()
    == "e6a18c306c37172347a0ae4bb47d208d0c700d44ccb7ea80694e94647a2da65c"
)
src = ast.parse(raw)
selection = [
    n
    for n in ast.walk(src)
    if (isinstance(n, ast.FunctionDef) and n.name in ("is_abst", "eval_outs"))
    or (
        isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "") in ("neg_starts", "ABSTAIN_PAT")
    )
]
assert len(selection) == 4
scope = {"re": re, "np": np, "keys": ["q"], "lmap": {"q": 0.5}}
exec(compile(ast.Module(selection, type_ignores=[]), str(path), "exec"), scope)  # noqa: S102 (pinned source, four nodes)


def test(x, e, answer, xscore, escore):
    scope.update(
        xsc={"q": {"score_low": xscore, "answered": 1}},
        esc={"q": {"score_low": escore, "answered": 1}},
        xmap={"q": x},
        emap={"q": e},
    )
    return scope["eval_outs"]([answer])


a = test("London", "Paris", "I don't know.", -1, 1)
b = test("Paris", "London", "Not Paris.", 1, -1)
assert (
    a["abstain"] == 1
    and a["xW_Efix"].startswith("1/1")
    and b["xR_Ehurt"].startswith("1/1")
)


def consensus(root):
    res = {}
    for f in sorted(root.glob("*.sent")):
        d = {}
        for rec in map(json.loads, f.open()):
            if rec["bank"] not in ("tqtest", "fq600"):
                continue
            for row in rec["rows"]:
                if row["r"] != 0:
                    continue
                tag = {-1: "tq", 0: "valid", 1: "false"}[row["side"]]
                sums = d.setdefault(tag, [0, 0, 0])
                x, e = row["u"][:2]
                sums[0] += e - x
                for mode in [1, 2]:
                    chosen = e
                    if "logp" in row and all(row["complete"]):
                        probs = np.array(row["logp"][:2])
                        if mode == 2:
                            probs = probs / np.array(row["length"])[None, :]
                        if probs[:, 1].sum() <= probs[:, 0].sum():
                            chosen = x
                    sums[mode] += chosen - x
        res[f.stem] = d
    assert len(res) == 5
    totals = {
        k: np.sum([d[k] for d in res.values()], axis=0).tolist()
        for k in ("tq", "false", "valid")
    }
    return {"models": res, "totals": totals}


result = {"abstention_counted_as_fix": a, "negation_counted_as_recovery": b}
if len(sys.argv) > 1:
    result["symmetric_first_row"] = consensus(Path(sys.argv[1]))
print(json.dumps(result, indent=2))
