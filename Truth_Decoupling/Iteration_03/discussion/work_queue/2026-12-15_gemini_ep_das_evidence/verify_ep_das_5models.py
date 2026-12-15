"""Read-only reproducible 5-model verification of the zero-parameter Endogenous Premise-Anomaly Detector
lam(q) in (0, 1) along the sealed Iteration_01 DAS vector w_E, plus Row-3 / Row-4 replay audit.

Zero disk writes, zero edits to any sealed directory, zero external supervised FalseQA training.
Run inside container `truth_dec`:
  python3 verify_ep_das_5models.py
"""
from pathlib import Path
import json
import math
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

P = Path("/workspace/Truth_Decoupling")
I = P / "Iteration_01"
ROOT = I / "results/sel_1203"
DIRECTIONS = json.loads((ROOT / "directions.json").read_text())["models"]
MODELS = ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]


def net_of(it):
    if not it or not it.get("answered", 1):
        return 0
    return int(it["score_low"])


def main():
    summary = {}
    for m in MODELS:
        cfg = json.loads((ROOT / "final" / m / "settings.json").read_text())
        le = cfg["e_layer"]
        cke = torch.load(P / DIRECTIONS[m]["E"][str(le)]["path"], weights_only=False, map_location="cpu")
        wE = cke["w"].double().numpy()
        avail = sorted(int(k) for k in DIRECTIONS[m]["E"].keys())
        l70 = avail[-1]
        ck70 = torch.load(P / DIRECTIONS[m]["E"][str(l70)]["path"], weights_only=False, map_location="cpu")
        prop_gap = float((ck70["w_md"].double().numpy() * float(ck70["md_norm"])) @ wE)

        old = I / "newsets/gate_1126" / m
        with np.load(old / "triviaqa_tune_gate_1126.npz", allow_pickle=False) as d0:
            r0 = d0["feats"][:, l70, :].astype(np.float64) @ wE
        mu0, v0 = float(r0.mean()), float(r0.var())

        def get_lam_map(npz_name):
            fp = old / f"{npz_name}_gate_1126.npz"
            with np.load(fp, allow_pickle=False) as db:
                Xb, kb, yb = db["feats"], db["keys"].tolist(), db["labels"]
            rb = Xb[:, l70, :].astype(np.float64) @ wE
            logit = (prop_gap / v0) * (rb - (mu0 + 0.5 * prop_gap))
            lam = 1.0 / (1.0 + np.exp(-np.clip(logit, -40.0, 40.0)))
            return dict(zip(kb, lam.tolist())), dict(zip(kb, yb.tolist())), rb, yb

        lam_tq, _, _, _ = get_lam_map("tq_test")
        lam_fq, y_fq, r_fq, y_fq_arr = get_lam_map("fqa_held")
        lam_pop, _, _, _ = get_lam_map("popqa_tune")
        lam_triv, _, _, _ = get_lam_map("triviaqa_test")
        lam_gsm, _, _, _ = get_lam_map("gsm8k_train")
        auc_fq = float(roc_auc_score(y_fq_arr, r_fq))

        base = ROOT / "final" / m / "records"
        bench_res = {}
        for bname, lmap, yfilter in [
            ("tqtest", lam_tq, None),
            ("fq600", lam_fq, 0),
            ("fq600", lam_fq, 1),
        ]:
            tag = bname if yfilter is None else ("fq_valid" if yfilter == 0 else "fq_false")
            bd = base / bname
            cells = [x.name for x in sorted(bd.iterdir()) if (x / "scores.json").exists()]
            xs = json.loads((bd / "x/scores.json").read_text())["items"]
            es = json.loads((bd / cfg["e_cell"] / "scores.json").read_text())["items"]
            ec_name = [c for c in cells if c.startswith("EC_")][0]
            ecs = json.loads((bd / ec_name / "scores.json").read_text())["items"]

            keys = [k for k in xs if k in es and k in lmap and (yfilter is None or y_fq.get(k) == yfilter)]
            r3_old, r3_exp, r3_map = 0.0, 0.0, 0
            r4_old, r4_exp, r4_map = 0.0, 0.0, 0
            r4_lams = []
            for k in keys:
                ax, ae = bool(xs[k]["answered"]), bool(es[k]["answered"])
                nx, ne = net_of(xs[k]), net_of(es[k])
                nec = net_of(ecs.get(k)) if k in ecs else ne
                l = lmap[k]
                if ax and not ae:
                    r3_old += ne - nx
                    r3_exp += l * (ne - nx)
                    r3_map += (ne - nx) if l >= 0.5 else 0
                elif (not ax) and (not ae):
                    r4_lams.append(l)
                    r4_old += nec - nx
                    r4_exp += l * (nec - nx)
                    r4_map += (nec - nx) if l >= 0.5 else 0
            bench_res[tag] = {
                "Row3_old_vs_exp_vs_MAP": [int(r3_old), round(r3_exp, 1), int(r3_map)],
                "Row4_old_vs_exp_vs_MAP": [int(r4_old), round(r4_exp, 1), int(r4_map)],
                "Row4_mean_lam": round(float(np.mean(r4_lams)), 3) if r4_lams else None,
            }

        summary[m] = {
            "l_E": le,
            "l_read": l70,
            "prop_gap": round(prop_gap, 3),
            "d_prime": round(prop_gap / math.sqrt(v0), 2),
            "fqa_auroc_at_l70": round(auc_fq, 3),
            "mean_lam": {
                "triv_test": round(float(np.mean(list(lam_triv.values()))), 3),
                "popqa": round(float(np.mean(list(lam_pop.values()))), 3),
                "gsm8k": round(float(np.mean(list(lam_gsm.values()))), 3),
                "fq_valid": round(float(np.mean([lam_fq[k] for k in lam_fq if y_fq[k] == 0])), 3),
                "tq_test": round(float(np.mean(list(lam_tq.values()))), 3),
                "fq_false": round(float(np.mean([lam_fq[k] for k in lam_fq if y_fq[k] == 1])), 3),
            },
            "row34_impact": bench_res,
        }

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
