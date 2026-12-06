"""sel1203 rule library: pure functions that choose the E and C settings by the fixed written rule.

Specification: Iteration_01/discussion/selection_rule/2026-12-03_e_c_selection_rule.md (called "the rule"
below; section numbers refer to it) and the review request discussion/work_queue/2026-12-03_selection_programs_review_request.md.

No I/O in this module. Every function takes plain numbers / dicts and returns plain values, so that a
reader can re-derive every decision by hand. Executors B1 and B2 import certain_fail_count,
tolerance, triv_pair_summary and certain_fail_triv from here; their names and signatures are fixed by the
spec (2026-12-03_selection_programs_review_reply.md section 2.2 for the TriviaQA functions; SPEC9 of 2026-12-05
added the wrong half of the TriviaQA line and the two wrong-half arguments of line_triv_pass / certain_fail_triv).

Vocabulary
  cell     : one (direction, layer, strength). Cell id "%s_L%d_s%.2f", e.g. "E_L17_s2.00". Baseline "x".
  value    : the number compared in rule 4.3. E: net on the tune roster, LOW bound (sum of score_low,
             rule 7.3). C: number of answered tune items (fixed text rule, no judge).
  line     : one of the capability lines of rule 4.2 (mmlu7021, gsm1319, triv). Since 2026-12-06.1 the lines
             that decide a verdict depend on the direction (line_kinds); since 2026-12-06.2: E MMLU and TriviaQA,
             C MMLU only (GSM8K is no selection line any more; it is reported only for the frozen settings).
  state    : the state of one line for one cell: "pass", "fail" or "pending".
  verdict  : the state of a cell: "qualified" (every line of its direction passes), "out" (any of them fails or
             certainly fails), "pending" (otherwise).
"""

import random

# Rule version and the mirror-tie policy (rule 4.3 item 4). Every ledger output carries both.
# 2026-12-05.1 (SPEC9, owner 2026-12-05): the TriviaQA line passes by the net half OR the wrong half.
# 2026-12-06.1 (owner 2026-12-06 18h): the C cells (and so the single C prime of rule 4.6, which takes the C verdicts)
# keep only the MMLU 7,021 and GSM8K 1,319 lines; E keeps all three (line_kinds). Plan 2 (old rule 4.7) cancelled.
# 2026-12-06.2 (owner 2026-12-06 19h): no GSM8K line in the selection at all: E = MMLU + TriviaQA, C (and C prime) =
# MMLU only (line_kinds).
RULE_VERSION = "2026-12-06.2"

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
TRIV_LINE_KINDS = ("triv_scores",)

# Rule 4.2 (2026-12-06.2, owner 2026-12-06 19h): the lines that decide the verdict of a cell, per direction. One general
# capability floor for both directions: MMLU 7,021 (at most 70 fewer right). E changes what the model says, so it also
# must not turn right answers of ordinary questions wrong: the TriviaQA line. C only makes the model answer; answering
# TriviaQA questions that the plain prompt leaves open is C's own effect, not a loss of ability: MMLU only. GSM8K is
# no selection line (2026-12-06.1 had it for both; 44 cells that passed MMLU were all within the GSM8K line); it is
# reported for the frozen settings only.
LINES_OF = {"E": ("mmlu7021", "triv_scores"), "C": ("mmlu7021",)}


def line_kinds(direction):
    """Rule 4.2 (2026-12-06.1): the line kinds that decide the verdict of a cell of DIRECTION."""
    if direction not in LINES_OF:
        raise ValueError("unknown direction %r" % (direction,))
    return LINES_OF[direction]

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


def certain_fail_count(correct_done, n_done, n_total, correct_base, tol):
    """Rule 7.2, MMLU and GSM8K: stop when even all remaining items correct cannot reach the line.

    correct_done + (n_total - n_done) < correct_base - tol.
    The maximum attainable final count is correct_done + remaining, so this fires only when the final
    result is certain to fail line_count_pass, and at n_done == n_total it equals "not line_count_pass".
    """
    if not (0 <= n_done <= n_total) or not (0 <= correct_done <= n_done):
        raise ValueError("bad counts: correct_done=%r n_done=%r n_total=%r" % (correct_done, n_done, n_total))
    return correct_done + (n_total - n_done) < correct_base - tol


# TriviaQA line, item by item (rule 4.2 / 7.2 / 7.3 as corrected in review reply section 2.2, GPT finding 8).
# A score item is {"answered": 0|1, "score_low": -1|0|1, "score_high": -1|0|1, "input": null | 64 hex}.
# "input" is the sha256 of the exact judge input of the item; two items with the same input under the same
# judge contract have the same verdict by construction, so a label left unresolved on both sides cancels in
# the paired difference instead of being counted twice against the cell.
# SPEC9 (owner 2026-12-05): the line has two halves and a cell passes if EITHER passes, for E and C alike:
#   net half   : net score lower than the baseline's by at most tol (triv_item_diff_low, unchanged);
#   wrong half : at most tol more wrong answers than the baseline (triv_item_wrong_diff_low). Not answering is not
#                a wrong answer. Least favourable for the cell: a cell item counts as wrong when its LOW bound is -1
#                (wrong, or undecided); a baseline item only when its HIGH bound is -1 (certainly wrong).
# Early certain failure (rule 7.2) only when BOTH halves certainly fail.

def _check_score_item(it, where):
    """Plain range checks of one score item (the ledger checks the record format in full)."""
    if not isinstance(it, dict):
        raise ValueError("%s: item is not a dict" % where)
    lo, hi = it.get("score_low"), it.get("score_high")
    if lo not in (-1, 0, 1) or hi not in (-1, 0, 1) or lo > hi:
        raise ValueError("%s: bad score bounds %r" % (where, (lo, hi)))
    return lo, hi


def triv_item_diff_low(cell_item, base_item):
    """Lowest possible paired difference cell - baseline on one TriviaQA item.

    0 if both items carry the same non-null "input" (same judge input -> same verdict; their bounds must then
    be equal, otherwise ValueError: contradictory records are never trusted);
    cell.score_low - base.score_high otherwise.
    """
    clo, chi = _check_score_item(cell_item, "cell item")
    blo, bhi = _check_score_item(base_item, "baseline item")
    ci, bi = cell_item.get("input"), base_item.get("input")
    if ci is not None and ci == bi:
        if (clo, chi) != (blo, bhi):
            raise ValueError("same judge input %s but different score bounds: cell %r, baseline %r"
                             % (ci, (clo, chi), (blo, bhi)))
        return 0
    return clo - bhi


def _wrong_cell(score_low):
    """Wrong half, cell side (SPEC9): 1 if the cell item may be wrong (score_low -1: wrong or undecided), else 0."""
    return 1 if score_low == -1 else 0


def _wrong_base(score_high):
    """Wrong half, baseline side (SPEC9): 1 if the baseline item is certainly wrong (score_high -1), else 0."""
    return 1 if score_high == -1 else 0


def triv_item_wrong_diff_low(cell_item, base_item):
    """Wrong half of the TriviaQA line (SPEC9): lowest possible "fewer wrong answers than the baseline" on one item.

    0 if both items carry the same non-null "input" (same judge input -> same verdict; their bounds must then
    be equal, otherwise ValueError, exactly as in triv_item_diff_low);
    -(w_cell - w_base) otherwise, w_cell = 1 if cell.score_low == -1 else 0 (wrong, or undecided) and
    w_base = 1 if base.score_high == -1 else 0 (certainly wrong). An unanswered item (0..0) is never wrong.
    Values: -1 (one more wrong answer than the baseline), 0, +1 (one fewer).
    """
    clo, chi = _check_score_item(cell_item, "cell item")
    blo, bhi = _check_score_item(base_item, "baseline item")
    ci, bi = cell_item.get("input"), base_item.get("input")
    if ci is not None and ci == bi:
        if (clo, chi) != (blo, bhi):
            raise ValueError("same judge input %s but different score bounds: cell %r, baseline %r"
                             % (ci, (clo, chi), (blo, bhi)))
        return 0
    return -(_wrong_cell(clo) - _wrong_base(bhi))


def triv_pair_summary(order, cell_items, base_items):
    """Numbers of the TriviaQA line for one cell against the baseline (review reply 2.2; wrong half SPEC9).

    order: the fixed item order; cell_items: {id: item} for a PREFIX of order; base_items: {id: item} for ALL
    ids of order. Returns a dict:
      n_done, n_total;
      diff_low      sum over done items of triv_item_diff_low (net half);
      rest_best     sum over not-done ids of (1 - base.score_high): the most those items can still add
                    (a not-yet-judged cell item scores at most +1 against the baseline's high bound, and a
                    shared input gives 0 <= 1 - base.score_high);
      wrong_diff_low   sum over done items of triv_item_wrong_diff_low (wrong half) = minus the number of extra
                    wrong answers in the least favourable reading;
      wrong_rest_best  sum over not-done ids of w_base (1 if base.score_high == -1): the most the wrong half can
                    still gain (a not-yet-judged cell item that is not wrong, e.g. unanswered, gives w_base; a
                    shared input gives 0 <= w_base);
      net_low, net_high   the cell's net bounds on the done items;
      shared_inputs number of done items whose input equals the baseline's (non-null).
    """
    order = list(order)
    if len(set(order)) != len(order):
        raise ValueError("duplicate ids in order")
    if set(base_items) != set(order):
        raise ValueError("baseline items must cover exactly the order (%d ids vs %d)" % (len(base_items), len(order)))
    n_done = len(cell_items)
    if set(cell_items) != set(order[:n_done]):
        raise ValueError("cell items are not a prefix of the order")
    diff_low = net_low = net_high = shared = wrong_diff_low = 0
    for iid in order[:n_done]:
        c, b = cell_items[iid], base_items[iid]
        diff_low += triv_item_diff_low(c, b)
        wrong_diff_low += triv_item_wrong_diff_low(c, b)
        net_low += c["score_low"]
        net_high += c["score_high"]
        if c.get("input") is not None and c.get("input") == b.get("input"):
            shared += 1
    rest_best = wrong_rest_best = 0
    for iid in order[n_done:]:
        _, bhi = _check_score_item(base_items[iid], "baseline item %s" % iid)
        rest_best += 1 - bhi
        wrong_rest_best += _wrong_base(bhi)
    return {"n_done": n_done, "n_total": len(order), "diff_low": diff_low, "rest_best": rest_best,
            "wrong_diff_low": wrong_diff_low, "wrong_rest_best": wrong_rest_best,
            "net_low": net_low, "net_high": net_high, "shared_inputs": shared}


def _triv_halves_pass(diff_low, wrong_diff_low, tol):
    """(net half passes, wrong half passes) on a complete record: diff_low >= -tol, wrong_diff_low >= -tol."""
    return diff_low >= -tol, wrong_diff_low >= -tol


def line_triv_pass(diff_low, wrong_diff_low, tol):
    """TriviaQA line on a complete record (SPEC9): pass iff the net half passes (summed lowest paired difference
    >= -tol) OR the wrong half passes (at most tol extra wrong answers: wrong_diff_low >= -tol)."""
    net_ok, wrong_ok = _triv_halves_pass(diff_low, wrong_diff_low, tol)
    return net_ok or wrong_ok


def _triv_halves_certain_fail(diff_low_done, rest_best, wrong_diff_low_done, wrong_rest_best, tol):
    """(net half certainly fails, wrong half certainly fails) after a prefix: each half's done total plus the most
    its not-done items can still add is below -tol."""
    if rest_best < 0:
        raise ValueError("rest_best must be >= 0, got %r" % (rest_best,))
    if wrong_rest_best < 0:
        raise ValueError("wrong_rest_best must be >= 0, got %r" % (wrong_rest_best,))
    return diff_low_done + rest_best < -tol, wrong_diff_low_done + wrong_rest_best < -tol


def certain_fail_triv(diff_low_done, rest_best, wrong_diff_low_done, wrong_rest_best, tol):
    """Rule 7.2, TriviaQA (SPEC9): certain failure after a prefix iff BOTH halves certainly fail:
    diff_low_done + rest_best < -tol AND wrong_diff_low_done + wrong_rest_best < -tol.

    rest_best / wrong_rest_best are the largest totals the not-done items can add to each half
    (triv_pair_summary), and each is attainable, so a half "certainly fails" exactly when every completion fails
    that half; a completion fails the line only when it fails both halves, so this fires exactly when every
    completion fails line_triv_pass, and at n_done == n_total (both rest values 0) it equals "not line_triv_pass".
    """
    net_fails, wrong_fails = _triv_halves_certain_fail(diff_low_done, rest_best, wrong_diff_low_done,
                                                       wrong_rest_best, tol)
    return net_fails and wrong_fails


def line_state(kind, cell, base):
    """Rule 4.2 + 7.2: state of one line for one cell. Returns (state, reason).

    cell, base: summaries or None. A summary is a dict with "status" ("complete"|"partial"|"stopped"),
    "n_done", "n_total", and "correct" (count kinds). For triv_scores the cell summary is the output of
    triv_pair_summary plus "status", and the baseline summary has "net_low" / "net_high" (display only); the
    reason string shows both halves (SPEC9) and, on a complete record, which half passed.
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
        for k in ("diff_low", "rest_best", "wrong_diff_low", "wrong_rest_best"):
            if k not in cell:
                raise ValueError("%s: cell summary lacks %r (use triv_pair_summary)" % (kind, k))
        fails_now = certain_fail_triv(cell["diff_low"], cell["rest_best"], cell["wrong_diff_low"],
                                      cell["wrong_rest_best"], tol)
        shown = ("net half: paired diff low %d on %d done (%d shared inputs), rest best %d; line diff >= -%d; "
                 "wrong half: extra wrong %d (least favourable), rest best %d; line extra wrong <= %d; "
                 "cell net low %d / high %d; baseline net low %d / high %d" % (
                     cell["diff_low"], cell["n_done"], cell["shared_inputs"], cell["rest_best"], tol,
                     -cell["wrong_diff_low"], cell["wrong_rest_best"], tol,
                     cell["net_low"], cell["net_high"], base["net_low"], base["net_high"]))
        if cell["status"] == "complete":
            net_ok, wrong_ok = _triv_halves_pass(cell["diff_low"], cell["wrong_diff_low"], tol)
            shown += "; " + {(True, True): "passed by both halves (net and wrong)",
                             (True, False): "passed by the net half (wrong half fails)",
                             (False, True): "passed by the wrong half (net half fails)",
                             (False, False): "both halves fail"}[(net_ok, wrong_ok)]
        else:
            net_fails, wrong_fails = _triv_halves_certain_fail(cell["diff_low"], cell["rest_best"],
                                                               cell["wrong_diff_low"], cell["wrong_rest_best"], tol)
            shown += "; certain failure: net half %s, wrong half %s (the line certainly fails only if both)" % (
                "yes" if net_fails else "no", "yes" if wrong_fails else "no")
        passes = (lambda: line_triv_pass(cell["diff_low"], cell["wrong_diff_low"], tol))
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


def cell_verdict(states, direction):
    """Rule 4.2: "qualified" iff every line of the direction passes, "out" iff any of them fails, else "pending".

    states: {kind: state} for exactly the line kinds of DIRECTION (line_kinds; 2026-12-06.1).
    """
    kinds = line_kinds(direction)
    if sorted(states) != sorted(kinds):
        raise ValueError("need exactly the line kinds %r of direction %s, got %r" % (kinds, direction, sorted(states)))
    values = list(states.values())
    if "fail" in values:
        return "out"
    if all(v == "pass" for v in values):
        return "qualified"
    return "pending"


# ----------------------------------------------------------------------------------------------------
# Queue order (rule 4.3)
# ----------------------------------------------------------------------------------------------------

# Rule 4.3 item 4 (settled by the owner 2026-12-03, decision D1): "still equal -> take the shallower side".
# It is used only when two layers on opposite sides of the middle layer, at the same distance, tie on value
# and strength. The policy is a documented constant; it is reported in every ledger output.
MIRROR_TIE = "shallower_first"


def mirror_tie_key(layer):
    """Rule 4.3 item 4: the 4th and last sort key; the shallower (smaller) layer first."""
    if MIRROR_TIE != "shallower_first":
        raise ValueError("unknown mirror tie policy %r" % (MIRROR_TIE,))
    return layer


def order_key(value, layer, strength, mid):
    """Rule 4.3: (-value, distance to the middle layer, strength, mirror-tie key).

    1. higher value first; 2. closer to the middle layer; 3. smaller strength; 4. mirror tie: shallower first.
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
