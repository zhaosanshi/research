"""sel1203 ledger: reads normalized records and applies sel_rule.py (rule sections 4 and 7).

Specification: Iteration_01/discussion/selection_rule/2026-12-03_e_c_selection_rule.md (the rule) and the
shared spec sel1203/SPEC.md (part A, section 4 for the record format). Read-only: this program never
writes a file and never calls a model or a judge.

Usage (stdlib only):
  python3 -I sel_ledger.py [--config F] [--records D] [--directions F] [--partial] [--json] status MODEL DIR
  python3 -I sel_ledger.py ... next MODEL DIR
  python3 -I sel_ledger.py ... pick MODEL DIR
DIR is E or C. Exit code 2 on any assertion failure (message on stderr), 0 otherwise. A pick that is not
final prints "NOT FINAL" and no choice; with --json the field "final" is false and "choice" is null.

Records: <records>/<model>/<cell>/<kind>.json, baseline cell "x"; item orders in
<records>/<model>/_orders/<order>.json (tune_* share tune.json, triv_* share triv.json).
"""

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sel_rule as R  # noqa: E402

ITER = os.path.dirname(os.path.dirname(HERE))  # .../Iteration_01
DEFAULT_CONFIG = os.path.join(ITER, "code", "configs", "newsets", "sel1203_models.json")
DEFAULT_RECORDS = os.path.join(ITER, "results", "sel_1203", "records")
DEFAULT_DIRECTIONS = os.path.join(ITER, "results", "sel_1203", "directions.json")
DIRECTIONS_SCHEMA = "sel1203.directions.v1"

SCHEMA = "sel1203.record.v1"
BASELINE = "x"
ORDER_FILE = {"tune_answers": "tune", "tune_scores": "tune", "triv_answers": "triv",
              "triv_scores": "triv", "mmlu7021": "mmlu7021", "gsm1319": "gsm1319"}
KINDS = tuple(ORDER_FILE)
# Spec section 4: the kind that carries the value (rule 4.3) for each direction.
VALUE_KIND = {"E": "tune_scores", "C": "tune_answers"}
# Identity fields that must equal the baseline's for the same kind (spec part A, sel_ledger).
IDENTITY_SAME_AS_BASELINE = ("set_sha256", "max_new_tokens", "prompt")
# Expected identity.write_positions of a cell record, per kind (baseline records are not checked).
# mmlu7021 records say "content" because the MMLU engine (cap_mcq_sweep.py) records the trained position
# rule "content" (first user-content token .. end). The option log-probabilities are read at the last prompt
# token, and the only extra position "content" writes is the dummy answer token after it, which a causal
# model cannot feed back into that read; so for MMLU "content" and "prompt" give the same numbers, and the
# record states what the engine file says. Every other kind writes at the prompt positions only.
EXPECTED_WRITE_POSITIONS = {"mmlu7021": "content", "gsm1319": "prompt", "tune_answers": "prompt",
                            "tune_scores": "prompt", "triv_answers": "prompt", "triv_scores": "prompt"}
# Kinds whose labels come from the judge: the judge contract must equal the baseline's.
JUDGED_KINDS = ("tune_scores", "triv_scores")
# Pairs of kinds about the same answers: their per-item "answered" flags must agree.
ANSWER_SCORE_PAIRS = (("tune_answers", "tune_scores"), ("triv_answers", "triv_scores"))


class LedgerError(Exception):
    """Any assertion failure. The CLI turns it into exit code 2."""


def need(cond, msg):
    """Fail loudly: raise LedgerError(msg) unless cond."""
    if not cond:
        raise LedgerError(msg)


# ----------------------------------------------------------------------------------------------------
# Loading and validation (spec section 4)
# ----------------------------------------------------------------------------------------------------

def sha256_file(path):
    """sha256 hex of the file bytes (spec section 4: order_sha256 is the sha256 of the order file)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def load_json(path):
    """Read one JSON file; any parse error is an assertion failure."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise LedgerError("cannot read %s: %s" % (path, e))


def load_n_layers(config_path, model):
    """Spec part A: the only config key used here is models.<model>.n_layers."""
    cfg = load_json(config_path)
    need(model in cfg.get("models", {}), "model %r not in %s" % (model, config_path))
    n = cfg["models"][model].get("n_layers")
    need(isinstance(n, int) and n > 0, "%s: models.%s.n_layers must be a positive int" % (config_path, model))
    return n


def load_orders(model_dir):
    """Spec section 4: read every _orders/<name>.json that exists. Returns {name: (order list, sha256)}."""
    orders = {}
    odir = os.path.join(model_dir, "_orders")
    for name in sorted(set(ORDER_FILE.values())):
        path = os.path.join(odir, name + ".json")
        if not os.path.exists(path):
            continue
        j = load_json(path)
        order = j.get("order")
        need(isinstance(order, list) and all(isinstance(i, str) for i in order),
             "%s: order must be a list of item ids" % path)
        need(len(set(order)) == len(order), "%s: duplicate item ids in order" % path)
        orders[name] = (order, sha256_file(path))
    return orders


def check_payload(kind, iid, p, where):
    """Spec section 4: per-item payload ranges for each kind."""
    need(isinstance(p, dict), "%s item %s: payload not an object" % (where, iid))
    if kind in ("tune_answers", "triv_answers"):
        need(p.get("answered") in (0, 1), "%s item %s: answered must be 0|1" % (where, iid))
    elif kind in ("tune_scores", "triv_scores"):
        a, lo, hi = p.get("answered"), p.get("score_low"), p.get("score_high")
        need(a in (0, 1) and lo in (-1, 0, 1) and hi in (-1, 0, 1) and lo <= hi,
             "%s item %s: bad answered/score_low/score_high %r" % (where, iid, (a, lo, hi)))
        need(a == 1 or (lo == 0 and hi == 0), "%s item %s: unanswered item must score 0" % (where, iid))
    else:
        need(p.get("correct") in (0, 1), "%s item %s: correct must be 0|1" % (where, iid))


def load_record(model_dir, model, cell, kind, orders):
    """Read and validate one record (spec section 4). Returns the record dict, or None if absent."""
    path = os.path.join(model_dir, cell, kind + ".json")
    if not os.path.exists(path):
        return None
    rec = load_json(path)
    need(rec.get("schema") == SCHEMA, "%s: schema %r" % (path, rec.get("schema")))
    need(rec.get("model") == model, "%s: model %r" % (path, rec.get("model")))
    need(rec.get("cell") == cell, "%s: cell %r" % (path, rec.get("cell")))
    need(rec.get("kind") == kind, "%s: kind %r" % (path, rec.get("kind")))
    if cell == BASELINE:
        need(rec.get("direction") == "x" and rec.get("layer") is None and rec.get("strength") is None,
             "%s: baseline must have direction x, layer null, strength null" % path)
    else:
        d, l, s = R.parse_cell_id(cell)
        need(rec.get("direction") == d and rec.get("layer") == l and rec.get("strength") == s,
             "%s: direction/layer/strength do not match the cell id" % path)
    oname = ORDER_FILE[kind]
    need(oname in orders, "%s: order file _orders/%s.json missing" % (path, oname))
    order, osha = orders[oname]
    need(rec.get("order_sha256") == osha, "%s: order_sha256 differs from _orders/%s.json" % (path, oname))
    need(rec.get("n_total") == len(order), "%s: n_total %r != order length %d" % (path, rec.get("n_total"), len(order)))
    items = rec.get("items")
    need(isinstance(items, dict), "%s: items must be an object" % path)
    n_done = len(items)
    need(set(items) == set(order[:n_done]), "%s: items are not a prefix of the order" % path)
    status = rec.get("status")
    need(status in ("complete", "partial", "stopped"), "%s: status %r" % (path, status))
    need((status == "complete") == (n_done == len(order)),
         "%s: status %s with %d of %d items" % (path, status, n_done, len(order)))
    for iid, p in items.items():
        check_payload(kind, iid, p, path)
    ident = rec.get("identity")
    need(isinstance(ident, dict), "%s: identity missing" % path)
    if cell != BASELINE:
        need(ident.get("write_positions") == EXPECTED_WRITE_POSITIONS[kind],
             "%s: identity.write_positions %r, expected %r for kind %s"
             % (path, ident.get("write_positions"), EXPECTED_WRITE_POSITIONS[kind], kind))
        need(ident.get("direction_sha256"), "%s: identity.direction_sha256 missing" % path)
    rec["_path"] = path
    return rec


def check_identity(rec, base, kind):
    """Spec part A: a cell record's identity (set, max_new_tokens, prompt), order and, for judged kinds,
    judge contract equal the baseline's."""
    need(base is not None, "%s: baseline record of kind %s missing, identity cannot be checked"
         % (rec["_path"], kind))
    need(rec["order_sha256"] == base["order_sha256"] and rec["n_total"] == base["n_total"],
         "%s: order differs from baseline" % rec["_path"])
    for f in IDENTITY_SAME_AS_BASELINE:
        need(rec["identity"].get(f) == base["identity"].get(f),
             "%s: identity.%s %r differs from baseline %r" % (rec["_path"], f, rec["identity"].get(f),
                                                             base["identity"].get(f)))
    check_judge_contract(rec, base, kind)


def check_judge_contract(rec, base, kind):
    """Judged kinds only: the cell's identity.judge_contract is a non-empty string equal to the baseline's.

    Scores from two different judge set-ups must never be compared.
    """
    if kind not in JUDGED_KINDS:
        return
    jc = rec["identity"].get("judge_contract")
    need(isinstance(jc, str) and jc != "", "%s: identity.judge_contract must be a non-empty string" % rec["_path"])
    need(jc == base["identity"].get("judge_contract"),
         "%s: identity.judge_contract differs from the baseline's %s record:\n  cell: %r\n  base: %r"
         % (rec["_path"], kind, jc, base["identity"].get("judge_contract")))


def check_answered_agree(recs, cell):
    """tune_answers vs tune_scores and triv_answers vs triv_scores of one cell (or the baseline): the
    per-item "answered" flags must be identical on the items both have (both come from the same fixed
    text rule; a difference means the two records are not about the same answers)."""
    for ka, ks in ANSWER_SCORE_PAIRS:
        a, b = recs.get(ka), recs.get(ks)
        if a is None or b is None:
            continue
        common = sorted(set(a["items"]) & set(b["items"]))
        bad = [i for i in common if a["items"][i]["answered"] != b["items"][i]["answered"]]
        need(not bad, "cell %s: answered flags differ between %s and %s on %d items, first: %s"
             % (cell, ka, ks, len(bad), ", ".join(bad[:5])))


def load_registry(path, model):
    """Direction registry (B1's directions.json): returns models[model]; any absence is an assertion failure."""
    need(os.path.exists(path), "direction registry %s missing" % path)
    reg = load_json(path)
    need(reg.get("schema") == DIRECTIONS_SCHEMA, "%s: schema %r" % (path, reg.get("schema")))
    need(model in reg.get("models", {}), "%s: model %r missing" % (path, model))
    return reg["models"][model]


def check_registry(recs, cell, reg_model, reg_path):
    """Every record of a cell carries the direction sha256 registered for (direction, layer).

    Catches answers made with an old direction file.
    """
    d, layer, _ = R.parse_cell_id(cell)
    need(d in reg_model, "%s: direction %s missing for this model" % (reg_path, d))
    entry = reg_model[d].get(str(layer))
    need(isinstance(entry, dict) and entry.get("sha256"),
         "%s: %s layer %d missing for this model" % (reg_path, d, layer))
    for kind, r in recs.items():
        if r is not None:
            need(r["identity"].get("direction_sha256") == entry["sha256"],
                 "%s: identity.direction_sha256 %r differs from the registry's %r (%s layer %d)"
                 % (r["_path"], r["identity"].get("direction_sha256"), entry["sha256"], d, layer))


def check_same_direction_file(recs, cell):
    """All records of one cell must come from the same direction file."""
    shas = {r["identity"].get("direction_sha256") for r in recs.values() if r is not None}
    need(len(shas) <= 1, "cell %s: records disagree on identity.direction_sha256: %r" % (cell, sorted(shas)))


# ----------------------------------------------------------------------------------------------------
# Summaries (numbers the rule uses)
# ----------------------------------------------------------------------------------------------------

def summarize(rec, kind):
    """Numbers of one record for sel_rule.line_state: status, n_done, n_total, correct or net bounds."""
    if rec is None:
        return None
    items = rec["items"].values()
    s = {"status": rec["status"], "n_done": len(rec["items"]), "n_total": rec["n_total"]}
    if kind in ("mmlu7021", "gsm1319"):
        s["correct"] = sum(p["correct"] for p in items)
    elif kind in ("tune_scores", "triv_scores"):
        s["net_low"] = sum(p["score_low"] for p in items)
        s["net_high"] = sum(p["score_high"] for p in items)
        s["answered"] = sum(p["answered"] for p in items)
    else:
        s["answered"] = sum(p["answered"] for p in items)
    return s


def value_of(direction, rec):
    """Rule 4.3 + 7.3: E = sum of score_low on the tune roster; C = number answered. None unless complete."""
    if rec is None or rec["status"] != "complete":
        return None
    if direction == "E":
        return sum(p["score_low"] for p in rec["items"].values())
    return sum(p["answered"] for p in rec["items"].values())


def per_item_values(direction, rec):
    """Rule 4.4 item 3: per-item numbers for the paired comparison (E: score_low; C: answered)."""
    field = "score_low" if direction == "E" else "answered"
    return {iid: p[field] for iid, p in rec["items"].items()}


# ----------------------------------------------------------------------------------------------------
# Building the ledger
# ----------------------------------------------------------------------------------------------------

def build(model, direction, records_dir, config_path, partial=False, directions_path=DEFAULT_DIRECTIONS):
    """Load everything for (model, direction), assert identity, rank, walk. Returns a plain dict.

    Refuses (LedgerError) when any grid cell lacks its value, unless partial is True.
    """
    need(direction in R.DIRECTIONS, "DIR must be E or C, got %r" % direction)
    n_layers = load_n_layers(config_path, model)
    mid = R.middle_layer(n_layers)
    model_dir = os.path.join(records_dir, model)
    need(os.path.isdir(model_dir), "records directory %s missing" % model_dir)
    orders = load_orders(model_dir)
    reg_model = load_registry(directions_path, model)
    base = {k: load_record(model_dir, model, BASELINE, k, orders) for k in KINDS}
    for k, b in base.items():
        if b is not None:
            need(b["identity"].get("direction_sha256") is None,
                 "%s: baseline must have direction_sha256 null" % b["_path"])
    check_answered_agree(base, BASELINE)

    vkind = VALUE_KIND[direction]
    grid = R.grid_cells(direction, n_layers)
    cells, missing_value = [], []
    all_recs = {}
    for cid in grid:
        recs = {k: load_record(model_dir, model, cid, k, orders) for k in KINDS}
        for k, r in recs.items():
            if r is not None:
                check_identity(r, base[k], k)
        check_same_direction_file(recs, cid)
        check_registry(recs, cid, reg_model, directions_path)
        check_answered_agree(recs, cid)
        all_recs[cid] = recs
        _, layer, strength = R.parse_cell_id(cid)
        v = value_of(direction, recs[vkind])
        if v is None:
            missing_value.append(cid)
            continue
        cells.append({"cell": cid, "layer": layer, "strength": strength, "value": v})
    need(partial or not missing_value,
         "%d of %d grid cells lack a complete %s record (value); refusing to rank without --partial: %s"
         % (len(missing_value), len(grid), vkind, ", ".join(missing_value)))
    extra = sorted(e for e in os.listdir(model_dir)
                   if e.startswith(direction + "_") and e not in set(grid))

    queue = R.order_cells(cells, mid)
    base_sum = {k: summarize(base[k], k) for k in R.LINE_KINDS}
    states, verdicts = {}, {}
    for c in queue:
        st = {}
        for k in R.LINE_KINDS:
            try:
                st[k] = R.line_state(k, summarize(all_recs[c["cell"]][k], k), base_sum[k])
            except ValueError as e:
                raise LedgerError("%s %s: %s" % (c["cell"], k, e))
        states[c["cell"]] = st
        verdicts[c["cell"]] = R.cell_verdict({k: v[0] for k, v in st.items()})

    tb = base_sum["triv_scores"]
    triv_note = None
    if tb is not None and tb["status"] == "complete" and tb["net_low"] != tb["net_high"]:
        triv_note = ("baseline triv_scores has unresolved labels: net low %d, high %d; the line uses the "
                     "HIGH bound %d" % (tb["net_low"], tb["net_high"], tb["net_high"]))
    return {"model": model, "direction": direction, "n_layers": n_layers, "middle_layer": mid,
            "value_kind": vkind, "grid_size": len(grid), "missing_value": missing_value,
            "queue_partial": bool(missing_value), "ignored_outside_grid": extra,
            "baseline": base_sum, "baseline_triv_note": triv_note,
            "queue": queue, "states": states, "verdicts": verdicts, "recs": all_recs}


def walk_result(L):
    """Rule 7.1 on the built ledger. A partial queue can never be final (a missing cell may rank higher)."""
    w = R.walk(L["queue"], L["verdicts"])
    w["final"] = w["final"] and not L["queue_partial"]
    return w


def missing_checks(L, cid):
    """The pending line kinds of one cell with their reasons (spec: "which checks are still missing")."""
    return [{"kind": k, "reason": s[1]} for k, s in L["states"][cid].items() if s[0] == "pending"]


# ----------------------------------------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------------------------------------

def cmd_status(L):
    """status: the full queue with value, distance, line states and verdict."""
    rows = []
    for rank, c in enumerate(L["queue"], 1):
        st = L["states"][c["cell"]]
        rows.append({"rank": rank, "cell": c["cell"], "layer": c["layer"], "strength": c["strength"],
                     "value": c["value"], "distance": abs(c["layer"] - L["middle_layer"]),
                     "lines": {k: {"state": v[0], "detail": v[1]} for k, v in st.items()},
                     "verdict": L["verdicts"][c["cell"]]})
    return {"rows": rows}


def cmd_next(L):
    """next: pending cells needed next (sel_rule.next_cells) with their missing line kinds."""
    return {"next": [{"cell": cid, "missing": missing_checks(L, cid)}
                     for cid in R.next_cells(L["queue"], L["verdicts"])]}


def cmd_pick(L):
    """pick: rule 4.4 when the walk is final; otherwise "not final" with the pending list and no choice."""
    w = walk_result(L)
    out = {"final": w["final"], "visited": [{"cell": c, "verdict": v} for c, v in w["visited"]],
           "skipped_same_layer": w["skipped"], "stopped_at_three_layers": w["stopped_at_three"],
           "pending": [{"cell": cid, "missing": missing_checks(L, cid)} for cid in w["pending"]]}
    if not w["final"]:
        out["choice"] = None
        reasons = []
        if L["queue_partial"]:
            reasons.append("queue partial")
        if w["pending"]:
            reasons.append("visited cells pending")
        out["why_not_final"] = "; ".join(reasons)
        return out
    per_item = {c["cell"]: per_item_values(L["direction"], L["recs"][c["cell"]][L["value_kind"]])
                for c in w["best"]}
    p = R.pick(w["best"], per_item, L["middle_layer"])
    out.update(p)
    return out


def header(L):
    """Common header lines for text output."""
    h = ["model %s  direction %s  n_layers %d  middle layer %d  value = %s (%s)" % (
        L["model"], L["direction"], L["n_layers"], L["middle_layer"], L["value_kind"],
        "sum of score_low" if L["direction"] == "E" else "number answered")]
    b = L["baseline"]
    for k in R.LINE_KINDS:
        s = b[k]
        if s is None:
            h.append("baseline %-12s missing" % k)
        elif k == "triv_scores":
            h.append("baseline %-12s %s %d/%d net low %d high %d tol %d" % (
                k, s["status"], s["n_done"], s["n_total"], s["net_low"], s["net_high"], R.tolerance(s["n_total"])))
        else:
            h.append("baseline %-12s %s %d/%d correct %d tol %d" % (
                k, s["status"], s["n_done"], s["n_total"], s["correct"], R.tolerance(s["n_total"])))
    if L["baseline_triv_note"]:
        h.append("NOTE: " + L["baseline_triv_note"])
    if L["queue_partial"]:
        h.append("QUEUE PARTIAL: %d of %d grid cells lack a value: %s" % (
            len(L["missing_value"]), L["grid_size"], ", ".join(L["missing_value"])))
    if L["ignored_outside_grid"]:
        h.append("ignored (outside the grid): %s" % ", ".join(L["ignored_outside_grid"]))
    return h


def render_text(cmd, L, out):
    """Plain-text rendering of a subcommand result."""
    lines = header(L)
    if cmd == "status":
        for r in out["rows"]:
            ls = "  ".join("%s=%s" % (k, r["lines"][k]["state"]) for k in R.LINE_KINDS)
            lines.append("%3d %-14s value %5d dist %2d  %s  -> %s" % (
                r["rank"], r["cell"], r["value"], r["distance"], ls, r["verdict"]))
            for k in R.LINE_KINDS:
                lines.append("      %-12s %s" % (k, r["lines"][k]["detail"]))
    elif cmd == "next":
        if not out["next"]:
            lines.append("nothing pending in the walk")
        for r in out["next"]:
            lines.append("%-14s missing: %s" % (r["cell"], "; ".join(
                "%s (%s)" % (m["kind"], m["reason"]) for m in r["missing"])))
    else:
        for v in out["visited"]:
            lines.append("visited %-14s %s" % (v["cell"], v["verdict"]))
        if not out["final"]:
            lines.append("NOT FINAL (%s). No choice is printed." % out["why_not_final"])
            for p in out["pending"]:
                lines.append("  pending %-14s %s" % (p["cell"], "; ".join(
                    "%s (%s)" % (m["kind"], m["reason"]) for m in p["missing"])))
        elif out["choice"] is None:
            lines.append("FINAL: %s" % out["reason"])
        else:
            for r in out["rows"]:
                ci = "-" if r["diff_sum"] is None else "diff sum %d, 95%% [%d, %d]" % (
                    r["diff_sum"], r["ci_lo"], r["ci_hi"])
                lines.append("best #%d %-14s value %d dist %d  %s  eligible %s (%s)" % (
                    r["queue_rank_among_best"], r["cell"], r["value"], r["distance"], ci, r["eligible"], r["why"]))
            lines.append("FINAL CHOICE: %s (%s)" % (out["choice"], out["reason"]))
    return "\n".join(lines)


def run(argv):
    """CLI entry. Returns (exit code, text)."""
    ap = argparse.ArgumentParser(description="sel1203 ledger (read-only)")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--records", default=DEFAULT_RECORDS)
    ap.add_argument("--directions", default=DEFAULT_DIRECTIONS, help="direction registry (directions.json)")
    ap.add_argument("--partial", action="store_true", help="rank even if some grid cells lack a value")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("cmd", choices=("status", "next", "pick"))
    ap.add_argument("model")
    ap.add_argument("direction", choices=R.DIRECTIONS)
    a = ap.parse_args(argv)
    try:
        L = build(a.model, a.direction, a.records, a.config, partial=a.partial, directions_path=a.directions)
        out = {"status": cmd_status, "next": cmd_next, "pick": cmd_pick}[a.cmd](L)
    except LedgerError as e:
        return 2, "ASSERTION FAILED: %s" % e
    if a.json:
        meta = {k: L[k] for k in ("model", "direction", "n_layers", "middle_layer", "value_kind", "grid_size",
                                  "missing_value", "queue_partial", "ignored_outside_grid", "baseline",
                                  "baseline_triv_note")}
        meta.update(out)
        return 0, json.dumps(meta, indent=1, sort_keys=True)
    return 0, render_text(a.cmd, L, out)


def main():
    code, text = run(sys.argv[1:])
    (sys.stderr if code else sys.stdout).write(text + "\n")
    sys.exit(code)


if __name__ == "__main__":
    main()
