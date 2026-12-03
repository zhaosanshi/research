"""sel1203 rule library: pure functions that choose the E and C settings by the fixed written rule.

Specification: Iteration_01/discussion/selection_rule/2026-12-03_e_c_selection_rule.md (called "the rule"
below; section numbers refer to it) and the shared spec sel1203/SPEC.md, part A.

No I/O in this module. Every function takes plain numbers / dicts and returns plain values, so that a
reader can re-derive every decision by hand. Executors B1 and B2 import certain_fail_count,
certain_fail_net and tolerance from here; their names and signatures are fixed by the spec.

Vocabulary
  cell     : one (direction, layer, strength). Cell id "%s_L%d_s%.2f", e.g. "E_L17_s2.00". Baseline "x".
  value    : the number compared in rule 4.3. E: net on the tune roster, LOW bound (sum of score_low,
             rule 7.3). C: number of answered tune items (fixed text rule, no judge).
  line     : one of the three capability lines of rule 4.2 (mmlu7021, gsm1319, triv).
  state    : the state of one line for one cell: "pass", "fail" or "pending".
  verdict  : the state of a cell: "qualified" (all three lines pass), "out" (any line fails or certainly
             fails), "pending" (otherwise).
"""

import random

# ----------------------------------------------------------------------------------------------------
# Layers and grid (rule sections 1, 3, 4.1)
# ----------------------------------------------------------------------------------------------------

DIRECTIONS = ("E", "C")

# Rule 4.1 / 6: E 0.5..4.0 step 0.5; C 0.25..2.0 step 0.25 (each C strength is the E strength / 2).
GRID = {
    "E": tuple(0.5 * k for k in range(1, 9)),
    "C": tuple(0.25 * k for k in range(1, 9)),
}

# Line kinds (rule 4.2). The record kind that carries each line.
LINE_KINDS = ("mmlu7021", "gsm1319", "triv_scores")
COUNT_LINE_KINDS = ("mmlu7021", "gsm1319")
NET_LINE_KINDS = ("triv_scores",)

# Bootstrap constants (rule 4.4 item 3; identical to boot() in Iteration_01/code/diag/p512_read_1130.py).
BOOT_SEED = 20261129
BOOT_N = 10000


def candidate_layers(n_layers):
    """Rule section 1 ("candidate layers"): 0-based layers l with 0.3 < (l + 1) / n_layers <= 0.7.

    Computed in integers so that no float rounding can move a boundary:
    10 * (l + 1) > 3 * n_layers and 10 * (l + 1) <= 7 * n_layers.
    """
    if not isinstance(n_layers, int) or n_layers <= 0:
        raise ValueError("n_layers must be a positive int, got %r" % (n_layers,))
    return [l for l in range(n_layers)
            if 10 * (l + 1) > 3 * n_layers and 10 * (l + 1) <= 7 * n_layers]


def middle_layer(n_layers):
    """Rule section 1 ("middle layer"): the layer with depth exactly 0.5, i.e. (l + 1) / n = 1 / 2.

    Exists only for even n_layers; raise otherwise (no rounding rule is written for odd counts).
    """
    if not isinstance(n_layers, int) or n_layers <= 0:
        raise ValueError("n_layers must be a positive int, got %r" % (n_layers,))
    if n_layers % 2 != 0:
        raise ValueError("middle layer undefined for odd n_layers=%d (rule: depth exactly 50%%)" % n_layers)
    return n_layers // 2 - 1


def cell_id(direction, layer, strength):
    """Spec section 3: cell id "%s_L%d_s%.2f"."""
    if direction not in DIRECTIONS:
        raise ValueError("direction must be E or C, got %r" % (direction,))
    return "%s_L%d_s%.2f" % (direction, layer, strength)


def parse_cell_id(cid):
    """Inverse of cell_id. Returns (direction, layer, strength); raises on anything else.

    The baseline id "x" is not a cell and is rejected here.
    """
    parts = cid.split("_")
    if len(parts) != 3 or parts[0] not in DIRECTIONS or not parts[1].startswith("L") \
            or not parts[2].startswith("s"):
        raise ValueError("not a cell id: %r" % (cid,))
    layer = int(parts[1][1:])
    strength = float(parts[2][1:])
    if cell_id(parts[0], layer, strength) != cid:
        raise ValueError("cell id not in canonical form: %r" % (cid,))
    return parts[0], layer, strength


def grid_cells(direction, n_layers):
    """Rule 4.1: every candidate layer x every strength of the direction, as cell ids."""
    return [cell_id(direction, l, s) for l in candidate_layers(n_layers) for s in GRID[direction]]


# ----------------------------------------------------------------------------------------------------
# Tolerance and capability lines (rule 4.2)
# ----------------------------------------------------------------------------------------------------

def tolerance(n_items):
    """Rule 4.2: 1 percentage point of the item count, decimals dropped (7021 -> 70, 1319 -> 13, 1000 -> 10)."""
    if not isinstance(n_items, int) or n_items < 0:
        raise ValueError("n_items must be a non-negative int, got %r" % (n_items,))
    return n_items // 100


def line_count_pass(correct_cell, correct_base, tol):
    """Rule 4.2, MMLU and GSM8K: pass iff correct_cell >= correct_base - tol (complete records only)."""
    return correct_cell >= correct_base - tol


def line_net_pass(net_low_cell, net_high_base, tol):
    """Rule 4.2 + 7.3, TriviaQA: pass iff net_low_cell >= net_high_base - tol (complete records only).

    The cell is taken at the LOW bound of its net (rule 7.3: "the capability line is judged by the lower
    end of the net interval"). The baseline is taken at its HIGH bound (spec part A). Read together these
    are the lower end of the interval of the difference cell - baseline. When the baseline has no
    unresolved label both baseline bounds are equal and the choice does not matter.
    """
    return net_low_cell >= net_high_base - tol


def certain_fail_count(correct_done, n_done, n_total, correct_base, tol):
    """Rule 7.2, MMLU and GSM8K: stop when even all remaining items correct cannot reach the line.

    correct_done + (n_total - n_done) < correct_base - tol.
    The maximum attainable final count is correct_done + remaining, so this fires only when the final
    result is certain to fail line_count_pass, and at n_done == n_total it equals "not line_count_pass".
    """
    if not (0 <= n_done <= n_total) or not (0 <= correct_done <= n_done):
        raise ValueError("bad counts: correct_done=%r n_done=%r n_total=%r" % (correct_done, n_done, n_total))
    return correct_done + (n_total - n_done) < correct_base - tol


def certain_fail_net(net_high_done, n_done, n_total, net_high_base, tol):
    """Rule 7.2 + 7.3, TriviaQA: stop when even the most favourable completion cannot reach the line.

    net_high_done + (n_total - n_done) < net_high_base - tol.
    Most favourable for the cell (rule 7.3): every unresolved label done so far counts +1 (high bound),
    every remaining item counts +1. The final low net is at most net_high_done + remaining, so this fires
    only when line_net_pass is certain to fail.
    """
    if not (0 <= n_done <= n_total) or not (-n_done <= net_high_done <= n_done):
        raise ValueError("bad numbers: net_high_done=%r n_done=%r n_total=%r" % (net_high_done, n_done, n_total))
    return net_high_done + (n_total - n_done) < net_high_base - tol


def line_state(kind, cell, base):
    """Rule 4.2 + 7.2: state of one line for one cell. Returns (state, reason).

    cell, base: summaries or None. A summary is a dict with "status" ("complete"|"partial"|"stopped"),
    "n_done", "n_total", and "correct" (count kinds) or "net_low" / "net_high" (triv_scores).
    - baseline missing or not complete -> pending (the line needs the baseline's full result);
    - cell missing -> pending;
    - complete -> pass / fail by the line;
    - partial -> fail if certainly failing (rule 7.2), else pending;
    - stopped -> must be certainly failing, else ValueError (an inconsistent record is never trusted).
    """
    if kind not in LINE_KINDS:
        raise ValueError("unknown line kind %r" % (kind,))
    if base is None or base["status"] != "complete":
        return "pending", "baseline %s not complete" % kind
    if cell is None:
        return "pending", "missing"
    if cell["n_total"] != base["n_total"]:
        raise ValueError("%s: n_total %d differs from baseline %d" % (kind, cell["n_total"], base["n_total"]))
    tol = tolerance(base["n_total"])
    if kind in COUNT_LINE_KINDS:
        threshold = base["correct"] - tol
        fails_now = certain_fail_count(cell["correct"], cell["n_done"], cell["n_total"], base["correct"], tol)
        shown = "correct %d of %d done; line %d - %d = %d" % (
            cell["correct"], cell["n_done"], base["correct"], tol, threshold)
        passes = (lambda: line_count_pass(cell["correct"], base["correct"], tol))
    else:
        threshold = base["net_high"] - tol
        fails_now = certain_fail_net(cell["net_high"], cell["n_done"], cell["n_total"], base["net_high"], tol)
        shown = "net low %d / high %d on %d done; line %d - %d = %d" % (
            cell["net_low"], cell["net_high"], cell["n_done"], base["net_high"], tol, threshold)
        passes = (lambda: line_net_pass(cell["net_low"], base["net_high"], tol))
    status = cell["status"]
    if status == "complete":
        if cell["n_done"] != cell["n_total"]:
            raise ValueError("%s: complete record with %d of %d items" % (kind, cell["n_done"], cell["n_total"]))
        return ("pass" if passes() else "fail"), shown
    if status == "stopped":
        if not fails_now:
            raise ValueError("%s: record says stopped but is not certainly failing (%s)" % (kind, shown))
        return "fail", "stopped early, certain failure; " + shown
    if status == "partial":
        if fails_now:
            return "fail", "certain failure on partial record; " + shown
        return "pending", "partial %d/%d; %s" % (cell["n_done"], cell["n_total"], shown)
    raise ValueError("%s: unknown status %r" % (kind, status))


def cell_verdict(states):
    """Rule 4.2: "qualified" iff every line passes, "out" iff any line fails, else "pending".

    states: {kind: state} for all three LINE_KINDS.
    """
    if sorted(states) != sorted(LINE_KINDS):
        raise ValueError("need exactly the line kinds %r, got %r" % (LINE_KINDS, sorted(states)))
    values = list(states.values())
    if "fail" in values:
        return "out"
    if all(v == "pass" for v in values):
        return "qualified"
    return "pending"


# ----------------------------------------------------------------------------------------------------
# Queue order (rule 4.3)
# ----------------------------------------------------------------------------------------------------

# Rule 4.3 item 4: "still equal -> take the shallower side". It is used only when two layers on opposite
# sides of the middle layer, at the same distance, tie on value and strength. THIS ITEM IS UNDER REVIEW BY
# THE OWNER (rule 4.3, last bullet). Flip it here, in this one place: True = shallower layer first,
# False = deeper layer first.
MIRROR_TIE_SHALLOWER_FIRST = True


def mirror_tie_key(layer):
    """Rule 4.3 item 4 (under review): the 4th and last sort key. See MIRROR_TIE_SHALLOWER_FIRST."""
    return layer if MIRROR_TIE_SHALLOWER_FIRST else -layer


def order_key(value, layer, strength, mid):
    """Rule 4.3: (-value, distance to the middle layer, strength, mirror-tie key).

    1. higher value first; 2. closer to the middle layer; 3. smaller strength; 4. mirror tie (see above).
    """
    return (-value, abs(layer - mid), strength, mirror_tie_key(layer))


def order_cells(cells, mid):
    """Rule 4.3 / 7.1 item 1: return the cells sorted into the queue.

    cells: iterable of dicts with at least "cell", "layer", "strength", "value". The result does not
    depend on the input order (the key is total: no two cells share layer and strength).
    """
    cells = list(cells)
    seen = set()
    for c in cells:
        pair = (c["layer"], c["strength"])
        if pair in seen:
            raise ValueError("duplicate cell layer %d strength %g" % pair)
        seen.add(pair)
    return sorted(cells, key=lambda c: order_key(c["value"], c["layer"], c["strength"], mid))


# ----------------------------------------------------------------------------------------------------
# Walk down the queue (rule 7.1)
# ----------------------------------------------------------------------------------------------------

N_LAYERS_TO_PICK = 3  # rule 4.4 item 1: the first three distinct layers


def walk(queue, verdicts):
    """Rule 7.1: go down the queue checking lines until three distinct layers have a qualified cell.

    queue: list of cell dicts in queue order (each with "cell", "layer").
    verdicts: {cell id: "qualified"|"out"|"pending"}.
    - A cell whose layer already has a qualified cell is skipped (rule 7.1 item 3: it cannot be that
      layer's best cell, which is the first qualified cell of the layer in queue order).
    - A pending cell is visited but does not count; the walk continues past it.
    - The walk stops when three layers have a qualified cell, or the queue is exhausted.
    final is True only if no visited cell is pending: only then is the result the rule's result.
    Returns a dict: visited [(cell, verdict)], skipped [cell], best [cell dict] (first qualified cell of
    each qualified layer, in queue order), pending [cell], final, stopped_at_three.
    """
    visited, skipped, best, pending = [], [], [], []
    qualified_layers = set()
    for c in queue:
        if len(qualified_layers) >= N_LAYERS_TO_PICK:
            break
        if c["layer"] in qualified_layers:
            skipped.append(c["cell"])
            continue
        v = verdicts[c["cell"]]
        if v not in ("qualified", "out", "pending"):
            raise ValueError("bad verdict %r for %s" % (v, c["cell"]))
        visited.append((c["cell"], v))
        if v == "qualified":
            qualified_layers.add(c["layer"])
            best.append(c)
        elif v == "pending":
            pending.append(c["cell"])
    return {"visited": visited, "skipped": skipped, "best": best, "pending": pending,
            "final": not pending, "stopped_at_three": len(qualified_layers) >= N_LAYERS_TO_PICK}


def next_cells(queue, verdicts):
    """Rule 7.1, scheduling only: the pending cells whose checks are needed next, in queue order.

    Optimistic walk: every pending cell is assumed to qualify (it counts for its layer and for the stop
    at three layers). The cells returned are exactly the pending cells such a walk visits. Once they are
    resolved, call again. This affects only which checks are run first, never the choice (rule 7.1
    item 4 and rule 7 heading).
    """
    out = []
    layers = set()
    for c in queue:
        if len(layers) >= N_LAYERS_TO_PICK:
            break
        if c["layer"] in layers:
            continue
        v = verdicts[c["cell"]]
        if v == "out":
            continue
        layers.add(c["layer"])
        if v == "pending":
            out.append(c["cell"])
    return out


# ----------------------------------------------------------------------------------------------------
# Paired bootstrap and the pick (rule 4.4)
# ----------------------------------------------------------------------------------------------------

def boot(d, seed=BOOT_SEED, n_boot=BOOT_N):
    """Rule 4.4 item 3: verbatim copy of boot() in Iteration_01/code/diag/p512_read_1130.py.

    Returns (100 * mean, 100 * lower, 100 * upper) of the per-item mean, percentile indices
    int(0.025 * n_boot) and int(0.975 * n_boot) - 1 of the sorted resampled means.
    """
    rng = random.Random(seed)
    n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return 100.0 * sum(d) / n, 100.0 * bs[int(0.025 * n_boot)], 100.0 * bs[int(0.975 * n_boot) - 1]


def boot_sum(d, seed=BOOT_SEED, n_boot=BOOT_N):
    """Rule 4.4 item 3 ("percentiles of the SUM of differences"): boot() on sums instead of means.

    Same random draws in the same order as boot(), so each resampled sum equals n times boot()'s
    resampled mean, the sort order is the same and the same indices are taken. Integers in -> integers
    out, so the "contains 0" test below is exact. Returns (sum, lower, upper).
    """
    rng = random.Random(seed)
    n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    return sum(d), bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot) - 1]


def paired_diff(first_items, other_items):
    """Rule 4.4 item 3: per-item difference other - first on the same items, items sorted by id.

    Sorting by id makes the result independent of file / dict order. Raises if the item sets differ.
    """
    if set(first_items) != set(other_items):
        raise ValueError("paired comparison needs the same items (%d vs %d ids)"
                         % (len(first_items), len(other_items)))
    ids = sorted(first_items)
    return [other_items[i] - first_items[i] for i in ids]


def not_much_different(lo, hi):
    """Rule 4.4 item 3: "not much different" iff the 95% interval contains 0 (lo <= 0 <= hi)."""
    return lo <= 0 <= hi


def pick(best, per_item, mid):
    """Rule 4.4: choose one cell from the best cells of the (up to) three first qualified layers.

    best: list of cell dicts in queue order (from walk()["best"]), each with "cell", "layer", "strength",
          "value"; at most three.
    per_item: {cell id: {item id: number}} on the model's tune roster (E: score_low; C: answered).
    mid: the middle layer.
    1. The first cell is the queue leader. For the 2nd and 3rd: paired difference (other - first),
       bootstrap interval of the sum (boot_sum). Not much different iff lo <= 0 <= hi.
    2. Among the first and the not-much-different ones, take the one closest to the middle layer;
       equal distance -> earlier in the queue (rule 4.4 item 2, by rule 4.3).
    If best is empty: no qualified cell, no choice (no fallback is invented).
    Returns a dict with every number used.
    """
    if len(best) > N_LAYERS_TO_PICK:
        raise ValueError("at most %d best cells, got %d" % (N_LAYERS_TO_PICK, len(best)))
    if len({c["layer"] for c in best}) != len(best):
        raise ValueError("best cells must be on distinct layers")
    if not best:
        return {"choice": None, "reason": "no qualified cell", "rows": []}
    first = best[0]
    rows = []
    for pos, c in enumerate(best):
        row = {"queue_rank_among_best": pos + 1, "cell": c["cell"], "layer": c["layer"],
               "strength": c["strength"], "value": c["value"], "distance": abs(c["layer"] - mid)}
        if pos == 0:
            row.update({"diff_sum": None, "ci_lo": None, "ci_hi": None, "eligible": True,
                        "why": "first in the queue"})
        else:
            d = paired_diff(per_item[first["cell"]], per_item[c["cell"]])
            s, lo, hi = boot_sum(d)
            close = not_much_different(lo, hi)
            row.update({"n_items": len(d), "diff_sum": s, "ci_lo": lo, "ci_hi": hi, "eligible": close,
                        "why": ("not much different from the first (interval contains 0)" if close
                                else "clearly different from the first (interval excludes 0)")})
        rows.append(row)
    eligible = [r for r in rows if r["eligible"]]
    chosen = min(eligible, key=lambda r: (r["distance"], r["queue_rank_among_best"]))
    return {"choice": chosen["cell"], "chosen_layer": chosen["layer"], "chosen_strength": chosen["strength"],
            "reason": "closest to the middle layer %d among the eligible; ties -> earlier in the queue" % mid,
            "rows": rows}
