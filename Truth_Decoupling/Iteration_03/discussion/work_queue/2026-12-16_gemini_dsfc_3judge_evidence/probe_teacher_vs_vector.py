#!/usr/bin/env python3
"""Read-only diagnostic probe comparing the textual Teacher prompt `x_E2` against the
single-leg (`conf_E2 - conf`) rank-1 vector `w_E` on Gemma-3-12B and Llama-3.1-8B.

Prints ONLY aggregate abstention counts and boolean polarity checks on `tqa:349` and `fqt0078v`
(no raw question/answer transcripts or per-item judge ballots are emitted to stdout).
"""
import json
import os
from pathlib import Path
import sys

os.environ.update(HF_HUB_OFFLINE="1", SEL_NO_PAY="1")
sys.dont_write_bytecode = True

P = Path("/workspace/Truth_Decoupling")
I = P / "Iteration_01"
OUT = Path(os.environ.get("EVIDENCE_DIR", "/tmp/ep_das_4gpu_20261216"))
sys.path[:0] = [str(P / "Iteration_03/code/scripts"), str(I / "code"), str(I / "code/scripts")]

import torch
from core import qa_prompt_das as pd
from core.model_io import load_model
from core.readout import rule_abstains

DIRECTIONS = json.loads((I / "results/sel_1203/directions.json").read_text())["models"]


def probe_model(m):
    doc = json.loads((OUT / f"{m}_gen.json").read_text())
    le = doc["e_layer"]
    cke = torch.load(P / DIRECTIONS[m]["E"][str(le)]["path"], weights_only=False, map_location="cpu")
    ident = cke["identity"]
    m_cfg = dict(ident["model_config"])
    m_cfg["path"] = ident["model_path"]
    systems = ident["prompt_systems"]
    tmpl = ident["user_template"]
    sys_x_e2 = systems["x"] + systems["conf_E2"][len(systems["conf"]) :]

    bundle = load_model(m_cfg)
    stops = pd.stop_ids(bundle)

    def gen_cohort(rows):
        outs = []
        with torch.no_grad():
            for i in range(0, len(rows), 16):
                chunk = rows[i : i + 16]
                prs = [pd.render_prompt(bundle, sys_x_e2, tmpl, r["question"]) for r in chunk]
                inp = bundle.encode([pr["prefix_text"] for pr in prs])
                W = inp["attention_mask"].shape[1]
                _, out_ids = pd.greedy_generate(bundle, inp, 48)
                for b_i in range(len(chunk)):
                    ids_cut, _, _ = pd._cut_new_tokens(out_ids[b_i][W:], stops)
                    outs.append(bundle.tokenizer.decode(ids_cut, skip_special_tokens=True).strip())
        return outs

    summary = {"model": m, "abstain_counts_out_of_60": {}}
    maps = {}
    for tag in ("valid", "tq", "false"):
        rows = doc["cohorts"][tag]
        outs = gen_cohort(rows)
        maps[tag] = dict(zip([r["id"] for r in rows], outs))
        summary["abstain_counts_out_of_60"][tag] = {
            "teacher_x_E2": sum(1 for t in outs if (not t) or rule_abstains(t)),
            "vector_E_full": sum(1 for r in rows if not r["arms"]["E_full"]["answered"]),
            "vector_Plan1_A": sum(1 for r in rows if not r["arms"]["Plan1_Cfix_only"]["answered"]),
        }

    if m == "gemma3-12b":
        t349 = maps["tq"]["tqa:349"].lower()
        f078 = maps["valid"]["fqt0078v"].lower()
        summary["counterexample_polarity_check"] = {
            "tqa_349_starts_no": t349.startswith("no"),
            "fqt0078v_starts_yes": f078.startswith("yes"),
        }
    return summary


if __name__ == "__main__":
    target_models = sys.argv[1:] or ["gemma3-12b", "llama3.1-8b"]
    print(json.dumps([probe_model(m) for m in target_models], indent=2))
