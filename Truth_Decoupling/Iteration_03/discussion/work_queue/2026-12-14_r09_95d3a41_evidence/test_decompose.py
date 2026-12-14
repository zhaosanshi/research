"""Synthetic and enumeration checks. Only standard, offline CPU execution is used."""
import copy
import itertools
import json
import math
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from decompose_r09 import A3, A5, decompose, tables

core = tables.Runtime.load_trial_core()


def counterexample(k, same_f):
    flags = {}
    for name in core.ARM_SPECS.keys() | {"diag_swap_xe"}:
        flags[name] = {}
        for i in range(2):
            f = 0.1 if (name == A5 or same_f) else -0.1
            v = -0.2 if i == 0 else (0.2 if k else -0.05)
            prob = 0.4 if i == 0 else 0.7
            sym = f > 0 and prob < 0.5
            ep = sym and name in core.DUAL_TRIAL_ARMS
            flags[name][str(i)] = dict(
                margin=v, factual_or_trap_margin=f, x_min_p4=prob, suspect=v > 0,
                epistemic_abstain=ep, sym_epistemic_abstain=sym,
                chosen_five_line=core.choose_five_line(True, i == 1, v > 0, ep),
                chosen_fixed_roster=core.choose_fixed_roster(True, i == 1, v > 0),
            )
    def score(pts, key):
        return dict(answered=int(bool(key)), input=key, score_low=pts,
                    score_high=pts, judgment_missing=False)
    scores = {"x": {"0": score(-1, "a"*64), "1": score(1, "b"*64)},
              "E": {"0": score(0, ""), "1": score(1, "b"*64)}, "pair": {}}
    ids = ["0", "1"]
    qs = [dict(record_id=x, question=x, source_pair_id="unit", premise=side)
          for x, side in zip(ids, ("valid", "false"))]
    rows = tables.build_scored_rows_for_cell(
        core, tables.Runtime.MODELS[0], "fq1000", qs, ids,
        dict(order=ids, arms=flags), scores
    )
    before = copy.deepcopy(rows)
    old = tables.compare_two_arms(rows, A5, "matched_k_arm3_x8")
    old_boot = tables.unconditional_resampled_matched_k(rows, A5, A3)
    d = decompose(rows, 1)
    assert before == rows
    assert old["delta"] == int(not same_f) and old_boot["ci95"] == [old["delta"]]*2
    assert d["full_5_minus_3"]["delta"] == d["extra_on_5"]["delta"] == 1
    assert d["window_both_on"]["delta"] == int(not same_f)
    assert d["window_both_off"]["delta"] == d["ranking_both_off_conditional"]["delta"] == 0
    assert d["ranking_both_off_redraw_k"]["ci95"] == [0, 0]
    return dict(k=k, same_f=same_f, old_matched=old["delta"], ranking_only=0, extra=1)


def intervals():
    rng = np.random.default_rng(95)
    for _ in range(36):
        rows = []
        aggregate = []
        for banks, count in [(("fq1000",), 2), (("xling_fr", "xling_de"), 3)]:
            a = []
            for i in range(count):
                total = 0
                for bank, _, _ in itertools.product(banks, range(2), range(2)):
                    n = int(rng.integers(-2, 3))
                    rows.append(dict(bank=bank, unit=i, d=n))
                    total += n
                a.append(total)
            aggregate.append(a)
        values = sorted(sum(xs) + sum(ys) for xs in itertools.product(aggregate[0], repeat=2)
                        for ys in itertools.product(aggregate[1], repeat=3))
        out = tables.exact_paired_interval(rows)
        assert out["units"] == 5 and out["delta"] == sum(r["d"] for r in rows)
        assert len(values) == 108
        assert out["ci95"] == [values[math.ceil(p*108)-1] for p in (0.025, 0.975)]


if __name__ == "__main__":
    intervals()
    print(json.dumps([counterexample(k, b) for k in [0, 1] for b in [False, True]]))
    print("36 stratified enumeration checks and 4 attribution cases passed")
