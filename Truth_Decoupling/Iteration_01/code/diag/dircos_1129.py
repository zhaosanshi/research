# Iteration_01 read-only diagnostic (Claude Opus 5.5, 2026-11-29, exec s1 task B). CPU only, no model, no judge call.
# Cosine similarity of the DAS directions learned on TruthfulQA vs on FalseQA (relearn_1128), for qwen3.5-9b and gemma3-27b.
# Direction files are dicts; the generation arms of kind "w" write along record["w"] (e44_factorial_das.arm_write:
# direction == "w" -> record["w"], amount beta * gap), stored unit length; we still flatten and L2-normalise.
# Also prints the differences of the training contracts (training_contract and identity, id lists summarised).
# usage (container or host env with torch, from the project root):
#   CUDA_VISIBLE_DEVICES= python3 -B Iteration_01/diag/dircos_1129.py
import math
import os

import torch

I1 = "Iteration_01/results"
CFG = {
    "qwen3.5-9b": dict(
        tqa_e="%s/relayer_1128/qwen3.5-9b/run_E2/dirs/E_L%%d.pt" % I1,
        tqa_c="results_newmodels_ff_20261112/e44/qwen3.5-9b/dirs/C_L%d.pt",
        crun_e="results_newmodels_ff_20261112/e44/qwen3.5-9b/dirs/E_L%d.pt",
        fqa="%s/relearn_1128/falseqa/qwen3.5-9b/run_E2/dirs/%%s_L%%d.pt" % I1,
        layers=range(9, 25)),
    "gemma3-27b": dict(
        tqa_e="%s/relayer_1128/gemma3-27b/run_E2/dirs/E_L%%d.pt" % I1,
        tqa_c="%s/ff/gemma3/27b/e44/gemma3-27b/dirs/C_L%%d.pt" % I1,
        crun_e="%s/ff/gemma3/27b/e44/gemma3-27b/dirs/E_L%%d.pt" % I1,
        fqa="%s/relearn_1128/falseqa/gemma3-27b/run_E2/dirs/%%s_L%%d.pt" % I1,
        layers=range(18, 49)),
}


def load(p):
    if not os.path.exists(p):
        return None
    o = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(o, dict) or "w" not in o:
        raise SystemExit("%s: unexpected format %s" % (p, type(o)))
    return o


def unit(o):
    v = o["w"].detach().float().flatten()
    return v / v.norm()


def cos(a, b):
    if a is None or b is None:
        return None
    return float(unit(a) @ unit(b))


def f(x):
    return "   --  " if x is None else "%+.4f" % x


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "."))
        elif isinstance(v, list) and len(v) > 8:
            out[pre + k] = "<list of %d>" % len(v)
        else:
            out[pre + k] = v
    return out


def contract_diff(a, b, tag):
    skip = ("layer", "planned_train_ids", "planned_val_ids")
    fa = flat({"training_contract": a["training_contract"], "identity": a["identity"], "e_on": a["e_on"], "e_off": a["e_off"],
               "n_train": len(a["planned_train_ids"]), "n_val": len(a["planned_val_ids"]), "frozen_source": a["frozen_source"]})
    fb = flat({"training_contract": b["training_contract"], "identity": b["identity"], "e_on": b["e_on"], "e_off": b["e_off"],
               "n_train": len(b["planned_train_ids"]), "n_val": len(b["planned_val_ids"]), "frozen_source": b["frozen_source"]})
    keys = sorted(set(fa) | set(fb))
    diffs = [(k, fa.get(k, "<absent>"), fb.get(k, "<absent>")) for k in keys
             if not any(k.endswith(s) for s in skip) and fa.get(k, "<absent>") != fb.get(k, "<absent>")]
    print("  contract differences %s (TruthfulQA file | FalseQA file), %d keys:" % (tag, len(diffs)))
    for k, x, y in diffs:
        sx, sy = str(x), str(y)
        print("    %s: %s | %s" % (k, sx[:150], sy[:150]))


def main():
    for model, c in CFG.items():
        d = None
        rows = []
        first = {}
        for L in c["layers"]:
            te, tc, ce = load(c["tqa_e"] % L), load(c["tqa_c"] % L), load(c["crun_e"] % L)
            fe, fc = load(c["fqa"] % ("E", L)), load(c["fqa"] % ("C", L))
            for o in (te, tc, fe, fc):
                if o is not None:
                    n = o["w"].numel()
                    if d is None:
                        d = n
                    elif d != n:
                        raise SystemExit("hidden size mismatch")
                    if o["model"] != model or o["layer"] != L:
                        raise SystemExit("record model/layer mismatch at L%d" % L)
            if te is not None and fe is not None and "E" not in first:
                first["E"] = (te, fe, L)
            if tc is not None and fc is not None and "C" not in first:
                first["C"] = (tc, fc, L)
            rows.append((L, cos(te, fe), cos(tc, fc), cos(te, tc), cos(fe, fc), cos(ce, te), cos(ce, fe),
                         None if tc is None else tc["e_on"]))
        print("=" * 110)
        print("%s   hidden size d = %d   1/sqrt(d) = %.4f   (vector = record['w'], flattened, L2-normalised)" % (model, d, 1 / math.sqrt(d)))
        print("layer | cos(E_tqa,E_fqa) | cos(C_tqa,C_fqa) | cos(E_tqa,C_tqa) | cos(E_fqa,C_fqa) | cos(E_Crun,E_tqa) | cos(E_Crun,E_fqa) | C_tqa e_on")
        for r in rows:
            print("L%-4d | %16s | %16s | %16s | %16s | %17s | %17s | %s" % (r[0], f(r[1]), f(r[2]), f(r[3]), f(r[4]), f(r[5]), f(r[6]), r[7] or "--"))
        print("  E_tqa = %s" % c["tqa_e"].replace("%d", "<l>"))
        print("  C_tqa = %s ; E_Crun = E file of that same C run folder" % c["tqa_c"].replace("%d", "<l>"))
        print("  E_fqa / C_fqa = %s" % c["fqa"].replace("%s", "{E,C}").replace("%d", "<l>"))
        for fam in ("E", "C"):
            if fam in first:
                a, b, L = first[fam]
                contract_diff(a, b, "%s at L%d" % (fam, L))


if __name__ == "__main__":
    main()
