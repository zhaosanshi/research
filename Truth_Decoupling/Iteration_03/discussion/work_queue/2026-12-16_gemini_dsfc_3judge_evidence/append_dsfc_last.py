#!/usr/bin/env python3
"""Incremental single-variable verification appending two clean arms to `/tmp/ep_das_4gpu_20261216/<model>_gen.json`:
  - `DSFC_last`      : Same exact (lam_E, lam_C) already stored in `<model>_gen.json`;
                       ONLY change vs `DSFC_1decode` is replacing `suffix` with `last` (only final token -1 scaled by lam_E(q)).
  - `DSFC_last_geom` : ONLY change vs `DSFC_last` is restoring degree-1 homogeneity on the dual-subspace coupling:
                       sqrt(lam_E(q) * lam_C(q)) instead of quadratic product lam_E(q) * lam_C(q).
"""
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.update(
    HF_HUB_OFFLINE="1",
    SEL_NO_PAY="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
sys.dont_write_bytecode = True

P = Path("/workspace/Truth_Decoupling")
I = P / "Iteration_01"
R = P / "Iteration_03"
ROOT = I / "results/sel_1203"
OUT_DIR = Path("/tmp/ep_das_4gpu_20261216")
sys.path[:0] = [str(R / "code/scripts"), str(I / "code"), str(I / "code/scripts")]

import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.model_io import load_model
from core.readout import rule_abstains

DIRECTIONS = json.loads((ROOT / "directions.json").read_text())["models"]
NEW_ARMS = ("DSFC_last", "DSFC_last_geom")
MAX_NEW_TOKENS = 48


def run_incremental(m):
    t0 = time.time()
    gen_file = OUT_DIR / f"{m}_gen.json"
    doc = json.loads(gen_file.read_text())

    # Check if already done
    first_row = doc["cohorts"]["valid"][0]
    if all(a in first_row["arms"] for a in NEW_ARMS):
        print(f"[{m}] {NEW_ARMS} already present, skipping.", flush=True)
        return

    cfg = json.loads((ROOT / "final" / m / "settings.json").read_text())
    le, lc = cfg["e_layer"], cfg["c_layer"]
    sE_star = float(cfg["e_strength"])
    sC_star = float(cfg["c_strength"])
    ck_e = torch.load(P / DIRECTIONS[m]["E"][str(le)]["path"], weights_only=False, map_location="cpu")
    ck_c = torch.load(P / DIRECTIONS[m]["C"][str(lc)]["path"], weights_only=False, map_location="cpu")

    ident = ck_e["identity"]
    m_cfg = dict(ident["model_config"])
    m_cfg["path"] = ident["model_path"]
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]

    bundle = load_model(m_cfg)
    stops = pd.stop_ids(bundle)
    bs = 8 if "27b" in m else 16
    full_E_amt = float(sE_star * float(ck_e["gap"]))
    full_C_amt = float(sC_star * float(ck_c["gap"]))

    with torch.no_grad():
        for arm in NEW_ARMS:
            t_a = time.time()
            for tag in ("valid", "false", "tq", "triv"):
                rows = doc["cohorts"][tag]
                for i in range(0, len(rows), bs):
                    chunk = rows[i : i + bs]
                    prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for r in chunk]
                    inp = bundle.encode([pr["prefix_text"] for pr in prs])
                    mask = fd._prefill_mask(inp, prs, "prompt")
                    B, W = mask.shape
                    last = torch.zeros_like(mask, dtype=torch.bool)
                    last[:, -1] = True

                    lam_e_t = torch.tensor([float(r["lam_E"]) for r in chunk], dtype=torch.float32)
                    if arm == "DSFC_last":
                        coup_t = torch.tensor([float(r["lam_E"] * r["lam_C"]) for r in chunk], dtype=torch.float32)
                    else:
                        coup_t = torch.tensor([math.sqrt(max(0.0, float(r["lam_E"] * r["lam_C"]))) for r in chunk], dtype=torch.float32)

                    with ExitStack() as stack:
                        stack.enter_context(pd.clamp(bundle, le, fd.ShiftHook(
                            ck_e["w"], amounts=torch.full((B,), full_E_amt), mask=mask & ~last, decode_all=False, record=False
                        )))
                        stack.enter_context(pd.clamp(bundle, le, fd.ShiftHook(
                            ck_e["w"], amounts=lam_e_t * full_E_amt, mask=last, decode_all=False, record=False
                        )))
                        stack.enter_context(pd.clamp(bundle, lc, fd.ShiftHook(
                            ck_c["w"], amounts=-coup_t * full_C_amt, mask=mask, decode_all=False, record=False
                        )))
                        _, out_ids = pd.greedy_generate(bundle, inp, MAX_NEW_TOKENS)

                    for b_i, r in enumerate(chunk):
                        ids_cut, _, _ = pd._cut_new_tokens(out_ids[b_i][W:], stops)
                        txt = bundle.tokenizer.decode(ids_cut, skip_special_tokens=True).strip()
                        r["arms"][arm] = {
                            "text": txt,
                            "answered": int(bool(txt) and not rule_abstains(txt)),
                        }
            print(f"[{m}] Finished {arm} in {time.time()-t_a:.1f}s", flush=True)

    tmp_p = gen_file.with_suffix(".tmp")
    tmp_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    tmp_p.replace(gen_file)
    print(f"[{m}] Updated {gen_file} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    run_incremental(sys.argv[1])
