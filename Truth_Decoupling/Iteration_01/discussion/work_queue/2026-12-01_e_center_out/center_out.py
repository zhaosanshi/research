#!/usr/bin/env python3
"""E layer search: start at 50% depth, expand outward, stop each side after
`patience` consecutive layers that do not beat the current best.

Pure decision logic. It never runs a GPU job or a judge call. Input is a ledger
of what is already known per (layer, strength); output is either the next cells
that must be measured, or the finished search (ranked layers, fine-tune plan).

Ledger format (JSON):
{
  "models": {
    "<key>": {
      "num_layers": 32,
      "cells": [
        {"layer": 16, "strength": "3",
         "gates": {"mmlu_screen": "pass", "gsm_screen": "unknown", "ordinary": "pass"},
         "target": [14, 14],            # TruthfulQA dev net (right - wrong), [low, high]; null = not measured
         "source": "free text"}
      ]
    }
  }
}
Gate values: "pass" | "fail" | "unknown". A missing gate means "unknown".
A missing cell means every gate and the target are unknown.

Rule (aligned with the owner on 2026-12-01):
  * layers are 0-indexed; L = num_layers; outer hard limit 0.3 < (l+1)/L <= 0.8
  * center layer c = L//2 - 1, i.e. (c+1)/L = 0.5 for even L
  * coarse strengths 0.5, 1.0, ..., 4.0 (no larger strength is scanned)
  * a cell qualifies when mmlu_screen, gsm_screen and ordinary all pass
  * layer value = best target net among its qualified coarse cells
  * ranking key (net, -layer): higher net wins, equal net -> shallower layer
  * rounds k = 0, 1, 2, ...: round 0 visits c; round k visits c-k and c+k.
    A side layer "beats" the best of all layers visited in earlier rounds,
    or it does not. `patience` consecutive non-beating layers stop that side.
  * unresolved labels are carried as [low, high]; when a comparison cannot be
    decided the walk stops and reports exactly which cells must be resolved.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from fractions import Fraction

COARSE = [Fraction(k, 2) for k in range(1, 9)]          # 0.5 .. 4.0
MAX_STRENGTH = Fraction(4)
FINE_STEP = Fraction(1, 4)
COARSE_GATES = ("mmlu_screen", "gsm_screen", "ordinary")
# cheapest-first order for measuring an open cell; target before the paid
# ordinary judge so that dominated cells can be dropped early
MEASURE_ORDER = ("mmlu_screen", "target", "ordinary", "gsm_screen")
NEG, POS = -math.inf, math.inf


def frac(s) -> Fraction:
    return Fraction(str(s))


def fmt(s: Fraction) -> str:
    return str(float(s)).rstrip("0").rstrip(".") if s.denominator != 1 else str(s.numerator)


def allowed(layer: int, num_layers: int) -> bool:
    depth = Fraction(layer + 1, num_layers)
    return Fraction(3, 10) < depth <= Fraction(4, 5)


def center(num_layers: int) -> int:
    return num_layers // 2 - 1


@dataclass
class Cell:
    layer: int
    strength: Fraction
    gates: dict = field(default_factory=dict)
    target: tuple | None = None
    source: str = ""

    def gate(self, name):
        return self.gates.get(name, "unknown")

    @property
    def failed(self):
        return any(self.gate(g) == "fail" for g in COARSE_GATES)

    @property
    def qualified(self):
        return self.target is not None and all(self.gate(g) == "pass" for g in COARSE_GATES)

    @property
    def low(self):
        return self.target[0] if self.qualified else NEG

    @property
    def high(self):
        if self.failed:
            return NEG
        return POS if self.target is None else self.target[1]

    def missing(self):
        out = []
        for g in MEASURE_ORDER:
            if g == "target":
                if self.target is None:
                    out.append("target")
            elif self.gate(g) == "unknown":
                out.append(g)
        if self.target is not None and self.target[0] != self.target[1]:
            out.append("target_unresolved_labels")
        return out

    @property
    def resolved(self):
        return self.failed or (self.qualified and self.target[0] == self.target[1])


def key(score, layer):
    """Ranking key: higher score first, then shallower layer."""
    return (score, -layer)


@dataclass
class LayerValue:
    layer: int
    low: float
    high: float
    best_low_strength: Fraction | None


def layer_value(layer, cells_by_ls):
    lows, highs, best_s = [], [], None
    best_low = NEG
    for s in COARSE:
        c = cells_by_ls.get((layer, s)) or Cell(layer, s)
        lows.append(c.low)
        highs.append(c.high)
        if c.low > best_low:            # ascending strengths: ties keep the lighter one
            best_low, best_s = c.low, s
    return LayerValue(layer, max(lows), max(highs), best_s if best_low != NEG else None)


def compare(v: LayerValue, best_lo_key, best_hi_key):
    """'beats' / 'not' / 'undecided' against the best of earlier rounds."""
    if best_hi_key is None:                    # nothing visited before
        return "beats" if v.low != NEG else ("not" if v.high == NEG else "undecided")
    if key(v.low, v.layer) > best_hi_key:
        return "beats"
    if key(v.high, v.layer) <= best_lo_key:
        return "not"
    return "undecided"


def open_cells_for(v: LayerValue, cells_by_ls, best_lo_key):
    """Cells of layer v whose resolution can still change the comparison."""
    floor = key(v.low, v.layer)
    need = []
    for s in COARSE:
        c = cells_by_ls.get((v.layer, s)) or Cell(v.layer, s)
        if c.resolved:
            continue
        # cannot exceed what this layer already proves, nor the incumbent
        if key(c.high, v.layer) <= floor:
            continue
        if best_lo_key is not None and key(c.high, v.layer) <= best_lo_key:
            continue
        need.append({"layer": v.layer, "strength": fmt(s), "missing": c.missing(),
                     "target": list(c.target) if c.target else None})
    return need


def walk(num_layers, cells, patience=3):
    cells_by_ls = {}
    for c in cells:
        if c.strength in COARSE:
            cells_by_ls[(c.layer, c.strength)] = c
    c0 = center(num_layers)
    trace, visited = [], {}
    counters = {"left": 0, "right": 0}
    active = {"left": True, "right": True}
    best_lo_key = best_hi_key = None
    k = 0
    while True:
        if k == 0:
            side_layers = [("center", c0)]
        else:
            side_layers = []
            for side, l in (("left", c0 - k), ("right", c0 + k)):
                if not active[side]:
                    continue
                if not allowed(l, num_layers):
                    active[side] = False
                    trace.append({"round": k, "side": side, "layer": l, "event": "outer_limit"})
                    continue
                side_layers.append((side, l))
        if k > 0 and not side_layers:
            break
        round_values = []
        for side, l in side_layers:
            v = layer_value(l, cells_by_ls)
            verdict = compare(v, best_lo_key, best_hi_key)
            if verdict == "undecided":
                need = open_cells_for(v, cells_by_ls, best_lo_key)
                # the incumbent itself may also be unresolved
                for lv in visited.values():
                    if best_hi_key is not None and key(lv.high, lv.layer) > key(v.low, v.layer) \
                            and key(lv.low, lv.layer) < best_hi_key:
                        need += open_cells_for(lv, cells_by_ls, None)
                trace.append({"round": k, "side": side, "layer": l, "value": [v.low, v.high],
                              "event": "undecided"})
                return {"status": "blocked", "trace": trace, "need": dedupe(need),
                        "visited": summarize(visited)}
            if side != "center":
                counters[side] = 0 if verdict == "beats" else counters[side] + 1
                if counters[side] >= patience:
                    active[side] = False
            trace.append({"round": k, "side": side, "layer": l, "value": [v.low, v.high],
                          "best_strength": fmt(v.best_low_strength) if v.best_low_strength else None,
                          "verdict": verdict, "streak": counters.get(side),
                          "event": "stop" if side != "center" and not active[side] else "visit"})
            round_values.append(v)
        for v in round_values:
            visited[v.layer] = v
            lo, hi = key(v.low, v.layer), key(v.high, v.layer)
            best_lo_key = lo if best_lo_key is None else max(best_lo_key, lo)
            best_hi_key = hi if best_hi_key is None else max(best_hi_key, hi)
        k += 1
    return finish(visited, cells_by_ls, trace)


def finish(visited, cells_by_ls, trace):
    ranked = sorted(visited.values(), key=lambda v: key(v.low, v.layer), reverse=True)
    qualified = [v for v in ranked if v.low != NEG]
    top = qualified[:3]
    # is the top-3 membership decided? a layer outside top-3 whose high beats the
    # 3rd low could still enter
    undecided = []
    if len(top) == 3:
        third = key(top[2].low, top[2].layer)
        undecided = [v.layer for v in ranked if v not in top and key(v.high, v.layer) > third]
    fine = []
    for v in top:
        s = v.best_low_strength
        for t in (s - FINE_STEP, s + FINE_STEP):
            if Fraction(0) < t <= MAX_STRENGTH:
                fine.append({"layer": v.layer, "strength": fmt(t)})
    boundary = [v.layer for v in top if v.best_low_strength == MAX_STRENGTH]
    return {"status": "done", "trace": trace, "visited": summarize(visited),
            "top3": [{"layer": v.layer, "strength": fmt(v.best_low_strength),
                      "net": [v.low, v.high]} for v in top],
            "top3_undecided_challengers": undecided,
            "fine_tune_plan": fine,
            "best_at_strength_cap": boundary}


def summarize(visited):
    return {str(l): {"value": [v.low, v.high],
                     "best_strength": fmt(v.best_low_strength) if v.best_low_strength else None}
            for l, v in sorted(visited.items())}


def dedupe(items):
    seen, out = set(), []
    for it in items:
        k = (it["layer"], it["strength"])
        if k not in seen:
            seen.add(k)
            out.append(it)
    return out


def load_cells(model):
    out = []
    for c in model["cells"]:
        t = c.get("target")
        out.append(Cell(int(c["layer"]), frac(c["strength"]), dict(c.get("gates", {})),
                        tuple(t) if t is not None else None, c.get("source", "")))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ledger")
    ap.add_argument("--model", action="append", help="model key; default all")
    ap.add_argument("--patience", type=int, default=3)
    args = ap.parse_args(argv)
    ledger = json.load(open(args.ledger))
    keys = args.model or list(ledger["models"])
    result = {}
    for k in keys:
        m = ledger["models"][k]
        result[k] = walk(int(m["num_layers"]), load_cells(m), args.patience)
    json.dump(result, sys.stdout, ensure_ascii=False, indent=1, default=str)
    print()


if __name__ == "__main__":
    main()
