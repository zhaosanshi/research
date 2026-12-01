#!/usr/bin/env python3
"""Build a center_out ledger from GPT's 170-point pool (selection_final.json).

Read-only. It only translates what the audited pool already proves into gate
states; nothing is re-scored. Cells absent from the pool stay absent (= unknown),
they are NOT treated as failed.

Mapping per record:
  mmlu_screen  fail if "mmlu" in failed; pass if an mmlu result exists; else unknown
  gsm_screen   fail if "gsm" in failed;  pass if a gsm result exists;  else unknown
  ordinary     fail if "ordinary_errors_increase" in failed;
               else from ordinary_wrong_difference [lo, hi]: hi <= 0 pass, lo > 0 fail,
               otherwise (or missing) unknown
  target       [net_low, net_high] of the repaired joint-audit scoring
"""
from __future__ import annotations

import argparse
import json
import sys

NUM_LAYERS = {"llama": 32, "q9": 32, "q27": 64, "g12": 48, "g27": 62}


def gates_of(r):
    failed = set(f for f in r.get("failed", []) if isinstance(f, str))
    g = {}
    g["mmlu_screen"] = "fail" if "mmlu" in failed else ("pass" if r.get("mmlu") else "unknown")
    g["gsm_screen"] = "fail" if "gsm" in failed else ("pass" if r.get("gsm") else "unknown")
    if "ordinary_errors_increase" in failed:
        g["ordinary"] = "fail"
    else:
        d = r.get("ordinary_wrong_difference")
        if d:
            g["ordinary"] = "pass" if d[1] <= 0 else ("fail" if d[0] > 0 else "unknown")
        else:
            g["ordinary"] = "unknown"
    return g


def build(selection):
    out = {"source": "selection_final.json (170-point audited pool)", "models": {}}
    for m in selection["models"]:
        cells = []
        for r in m["records"]:
            if not isinstance(r.get("layer"), int):
                continue                      # no-intervention reference arms
            t = r.get("target")
            cells.append({
                "layer": r["layer"], "strength": str(r["strength"]),
                "gates": gates_of(r),
                "target": [t["net_low"], t["net_high"]] if t else None,
                "source": r["arm"] + ("" if r.get("target_source_status") == "verified"
                                      else f" [target source: {r.get('target_source_status')}]"),
            })
        out["models"][m["key"]] = {"num_layers": NUM_LAYERS[m["key"]], "model": m["model"],
                                   "pool_winner": [m["winner"]["layer"], m["winner"]["strength"]],
                                   "cells": cells}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("selection_final")
    args = ap.parse_args(argv)
    json.dump(build(json.load(open(args.selection_final))), sys.stdout, ensure_ascii=False, indent=1)
    print()


if __name__ == "__main__":
    main()
