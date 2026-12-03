#!/usr/bin/env python3
# Iteration_01 q9e9 (executor, Claude Opus 5.5, 2026-12-02). Read-only dump of the archived TruthfulQA rows of Qwen3.5-9B
# under the CURRENT setting (E15 x2, C16 old E1 C), as the plan-S readers read them (old contract: Pro two-axis states):
#   routes_1128.tqa_split / schemes (O, E, C<k>, EC<k>, R1_<k>) and r10_1128.tq_sentence (sentence row P = baseline of x_E2).
# No model, no judge call. Writes one JSON (argv[1]) with the question lists and per-question (score, handed in).
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/q9e9_old_rows_1202.py OUT.json
import json
import sys

sys.path[:0] = ["Iteration_01/diag", "Iteration_01/code/scripts/newsets", "Iteration_01/code/scripts/review_checks",
                "Iteration_01/gpt_tools_20261126/gate_audit"]
import routes_1128 as R          # noqa: E402
import r10_1128 as R10           # noqa: E402

M = "qwen3.5-9b"
out = {"model": M}
for i, name in ((0, "tune"), (1, "test")):
    ids, arm, n1 = R.tqa_split(M, i)
    X = R.schemes(ids, arm)
    rows = {k: {q: list(X[k][0][q]) for q in ids} for k in ["O", "E"] + ["C" + k for k in R.KS] + ["A" + k for k in R.KS]
            + ["R1_" + k for k in R.KS]}
    ss, sh = R10.strengths(M)
    sen = R10.tq_sentence(M, i, ss)
    rec = {"ids": ids, "rows": rows, "nets": {k: R.net(v, ids) for k, v in ((k, {q: tuple(x) for q, x in r.items()}) for k, r in rows.items())}}
    if sen is not None:
        rec["sentence_ids"] = sen["ids"]
        rec["sentence"] = {q: list(R.sc(sen["arm"]["O"][q])) for q in sen["ids"]}
        rec["sentence_net"] = sum(v[0] for v in rec["sentence"].values())
        rec["sentence_s"] = ss
    out[name] = rec
    print(name, len(ids), {k: rec["nets"][k] for k in ("O", "E", "C1", "C0.5", "R1_0.5")}, "sentence", rec.get("sentence_net"),
          len(rec.get("sentence_ids", [])), flush=True)
json.dump(out, open(sys.argv[1], "w"), sort_keys=True)
