"""ctrain_1129 report (executor S4, 2026-11-29): new E2-trained C vs old E1-trained C, layers 9-24.
Per model and layer: the validation numbers of both train logs (losses.val.*, last epoch val_cause / val_isolate,
gap, cosine_w_md) and the cosine between the two directions (w, L2-normalised). CPU only.
usage (container, cwd /workspace/Truth_Decoupling): CUDA_VISIBLE_DEVICES= python3 ctrain_1129_report.py
"""
import json
import os

import torch

MODELS = [("llama3.1-8b", "results_e44_factorial_das/llama3.1-8b"),
          ("qwen3.5-9b", "results_newmodels_ff_20261112/e44/qwen3.5-9b")]
RR = "Iteration_01/results/relayer_1128"
LAYERS = list(range(24, 8, -1))


def vals(d):
    v = d["losses"]["val"]
    h = d["training"]["history"][-1] if d.get("training", {}).get("history") else {}
    return [v["no_write"]["cause"], v["trained"]["cause"], v["mean_difference_direction"]["cause"],
            v["trained"]["isolate"], h.get("val_cause", float("nan")), d["gap"], d["cosine_w_md"]]


def unit(p):
    w = torch.load(p, map_location="cpu", weights_only=False)["w"].float()
    return w / w.norm()


cols = ["val nw.cause", "val tr.cause", "val md.cause", "val tr.isol", "last ep val_cause", "gap", "cos(w,md)"]
out = ["new = Iteration_01/results/relayer_1128/<ng>/run_E2 C (e_on E2); old = E1-trained C run",
       "val nw.cause = losses.val.no_write.cause; tr = trained direction; md = mean_difference_direction;",
       "tr.isol = losses.val.trained.isolate; last ep val_cause = training.history[-1].val_cause;",
       "cos(new,old) = cosine of the two w vectors (L2-normalised)", ""]
for ng, old in MODELS:
    out.append("== %s (old: %s)" % (ng, old))
    out.append("%-4s %-6s " % ("L", "which") + " ".join("%17s" % c for c in cols) + " %13s" % "cos(new,old)")
    for l in LAYERS:
        pn = "%s/%s/run_E2/train_logs/C_L%d.json" % (RR, ng, l)
        po = "%s/train_logs/C_L%d.json" % (old, l)
        if not os.path.exists(pn):
            out.append("%-4d new    (not trained yet)" % l)
            continue
        dn, do = json.load(open(pn)), json.load(open(po))
        cos = float(unit("%s/%s/run_E2/dirs/%s" % (RR, ng, dn["direction_file"])) @ unit("%s/dirs/%s" % (old, do["direction_file"])))
        out.append("%-4d %-6s " % (l, "new") + " ".join("%17.6f" % x for x in vals(dn)) + " %13.4f" % cos)
        out.append("%-4s %-6s " % ("", "old") + " ".join("%17.6f" % x for x in vals(do)))
    out.append("")
print("\n".join(out))
