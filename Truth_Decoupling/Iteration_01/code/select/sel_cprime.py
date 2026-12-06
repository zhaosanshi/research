"""sel1203 single C prime (C'): the opponent of rule section 4.6, chosen by its own tune net among the eight C strengths.

Executor W1 (Claude Opus 5.5), 2026-12-05 Beijing. Specification: SPEC6 (main session) and the rule file
Iteration_01/discussion/selection_rule/2026-12-03_e_c_selection_rule.md sections 4.2, 4.6, 4.8 and 7.3.
Read-only: never writes a file, never calls a model or a judge. CPU only; stdlib + sel_rule + sel_ledger.

The rule as applied here (SPEC6 section 1.1), for one model:
  1. The method's C pick (sel_ledger pick, direction C) must be final and have a choice c_cell = C_L<LC>_s<SC>;
     otherwise refusal (exit 2).
  2. Candidates: the eight cells C_L<LC>_s<S>, S in sel_rule.GRID["C"].
  3. Value = sum of score_low over the candidate's complete tune_scores record (sel_ledger.value_of("E", rec); an
     answer the judges cannot decide counts with its low bound, rule 7.3). No complete record -> no value yet.
  4. Queue: value high first; equal value -> smaller strength first (one layer only; the "first three layers" and
     "not much different" steps of rule 4.4 do not apply, rule 4.6 item 3).
  5. Verdict of a candidate = the ledger's verdict of that cell for direction C (the C line: MMLU only since 2026-12-06.2, rule 4.2 / 7.2).
  6. Choice = the first qualified cell in queue order; final only if all eight have a value and every cell before
     it is "out".
  7. c_cell must be one of the eight and "qualified"; otherwise refusal (exit 2: the tree is inconsistent).

Usage:
  python3 -I -B sel_cprime.py [--config P] [--records P] [--directions P] [--json] status|next|pick MODEL
Defaults are sel_ledger's (paths derived from this file's location; no environment override, as sel_ledger).
Exit 0 = answered; 2 = refusal, one line on stderr. Every output names CPRIME_RULE_VERSION and sel_rule.RULE_VERSION.

c_pick_sha256 = sha256 of the C pick object, i.e. exactly what `sel_ledger.py --json pick MODEL C` prints (rebuilt here
from the one ledger build with the key list of sel_ledger.run), in the canonical form of sel_final_adopt.canon:
json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True), utf-8.

Judge contract (SPEC10 B2, executor T1, 2026-12-05): the ledger build applies sel_ledger's contract checks (with the
config key judge_contract_required every judged record must name it); the pick output carries "judge_contract" as the
ledger's pick does (the required string, otherwise the baseline's contract).
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sel_rule as R  # noqa: E402
import sel_ledger as LG  # noqa: E402

# 2026-12-06.1 (owner 2026-12-06 18h): the candidates qualify by the C lines of sel_rule.line_kinds("C") (MMLU, GSM8K)
# 2026-12-06.2 (owner 2026-12-06 19h): the C line is MMLU only
CPRIME_RULE_VERSION = "2026-12-06.2"
DIRECTION = "C"
# The keys sel_ledger.run puts in front of a --json output (copied from sel_ledger.run; a test checks that the C pick
# object rebuilt here equals the ledger's own --json pick output).
LEDGER_JSON_META_KEYS = ("model", "direction", "n_layers", "middle_layer", "value_kind", "grid_size", "missing_value",
                         "queue_partial", "ignored_outside_grid", "baseline", "baseline_triv_note")


# Where the judge exporter can export a tune generation (sel_judge_export.find_tune_export: the generation's run dir must
# lie under <Iteration_01>/results/sel_1203; it decides "inside" on Path.resolve() of the path, relative paths taken
# from the project root). Same test here, with this file's own Iteration_01 (as sel_ledger's defaults).
PROJECT_ROOT = Path(LG.ITER).parent
SEL1203_RESULTS = Path(LG.ITER) / "results" / "sel_1203"
GEN_MARK = "/eval_extra/gen/"


def tune_source_inside(rec):
    """True if the tune_answers record names an e44 generation file (a source path containing /eval_extra/gen/) under
    results/sel_1203 (resolved), False if it names none there, None without a record (SPEC6 follow-up)."""
    if rec is None:
        return None
    home = str(SEL1203_RESULTS.resolve()) + os.sep
    for src in rec.get("source") or []:
        path = str(src.get("path") or "")
        if GEN_MARK not in path:
            continue
        q = Path(path)
        q = q if q.is_absolute() else PROJECT_ROOT / q
        if str(q.resolve()).startswith(home):
            return True
    return False


class CprimeError(Exception):
    """A refusal. The CLI turns it into exit code 2."""


def need(cond, msg):
    if not cond:
        raise CprimeError(msg)


def canon(obj):
    """The canonical JSON text of sel_final_adopt.canon (same json.dumps arguments)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha_obj(obj):
    return hashlib.sha256(canon(obj).encode("utf-8")).hexdigest()


def ledger_pick_object(L, pick_out):
    """The object `sel_ledger.py --json pick MODEL C` prints, rebuilt from the built ledger and cmd_pick's result."""
    meta = {k: L[k] for k in LEDGER_JSON_META_KEYS}
    meta.update(pick_out)
    meta["rule_version"] = R.RULE_VERSION
    meta["mirror_tie"] = R.MIRROR_TIE
    return json.loads(json.dumps(meta, sort_keys=True))      # plain JSON values, as a reader of the ledger output sees them


def build(model, records_dir, config_path, directions_path):
    """Build the C ledger once, check the C pick, and evaluate the eight candidates. Returns a plain dict."""
    L = LG.build(model, DIRECTION, records_dir, config_path, partial=True, directions_path=directions_path)
    cpick = LG.cmd_pick(L)
    need(cpick.get("final") is True and isinstance(cpick.get("choice"), str) and cpick["choice"],
         "the C pick of %s is not final (%s)" % (model, cpick.get("why_not_final") or cpick.get("reason")))
    c_cell = cpick["choice"]
    d, layer, c_strength = R.parse_cell_id(c_cell)
    need(d == DIRECTION, "the C pick of %s is not a C cell: %s" % (model, c_cell))
    cands = [R.cell_id(DIRECTION, layer, s) for s in R.GRID[DIRECTION]]
    need(c_cell in cands, "the tree is inconsistent: c_cell %s is not one of the eight candidates %s"
         % (c_cell, ", ".join(cands)))
    rows = []
    for cid in cands:
        need(cid in L["recs"] and cid in L["verdicts"] and cid in L["states"],
             "the tree is inconsistent: candidate %s has no verdict in the final C ledger" % cid)
        recs = L["recs"][cid]
        _, _, strength = R.parse_cell_id(cid)
        rows.append({"cell": cid, "strength": strength, "value": LG.value_of("E", recs["tune_scores"]),
                     "answered": LG.value_of("C", recs["tune_answers"]),
                     "tune_source_inside": tune_source_inside(recs["tune_answers"]),
                     "lines": {k: {"state": L["states"][cid][k][0], "detail": L["states"][cid][k][1]}
                               for k in R.line_kinds("C")},
                     "verdict": L["verdicts"][cid], "is_c_cell": cid == c_cell})
    need(L["verdicts"][c_cell] == "qualified",
         "the tree is inconsistent: c_cell %s has verdict %s in the C ledger, but it is the method's final pick"
         % (c_cell, L["verdicts"][c_cell]))
    valued = sorted((r for r in rows if r["value"] is not None), key=lambda r: (-r["value"], r["strength"]))
    unvalued = sorted((r for r in rows if r["value"] is None), key=lambda r: r["strength"])
    for i, r in enumerate(valued, 1):
        r["rank"] = i
    for r in unvalued:
        r["rank"] = None
    return {"model": model, "c_cell": c_cell, "layer": layer, "c_strength": c_strength, "ledger": L,
            "c_pick_object": ledger_pick_object(L, cpick), "rows": valued + unvalued,
            "missing_value": [r["cell"] for r in unvalued]}


def walk(C):
    """Rule 4.6 item 3 down the one-layer queue: (first qualified row or None, rows before it, pending before it)."""
    before, pending = [], []
    for r in C["rows"]:
        if r["value"] is None:
            break
        if r["verdict"] == "qualified":
            return r, before, pending
        before.append(r)
        if r["verdict"] == "pending":
            pending.append(r["cell"])
    return None, before, pending


def cmd_status(C):
    return {"c_cell": C["c_cell"], "layer": C["layer"], "missing_value": list(C["missing_value"]),
            "rows": [{k: r[k] for k in ("rank", "cell", "strength", "value", "answered", "tune_source_inside", "lines",
                                        "verdict", "is_c_cell")}
                     for r in C["rows"]]}


def cmd_next(C):
    if C["missing_value"]:
        inside = {r["cell"]: r["tune_source_inside"] for r in C["rows"]}
        return {"tune": list(C["missing_value"]), "tune_regen": [c for c in C["missing_value"] if inside[c] is not True],
                "next": []}
    for r in C["rows"]:
        if r["verdict"] == "out":
            continue
        if r["verdict"] == "pending":
            return {"tune": [], "tune_regen": [],
                    "next": [{"cell": r["cell"], "missing": LG.missing_checks(C["ledger"], r["cell"])}]}
        break
    return {"tune": [], "tune_regen": [], "next": []}


def cmd_pick(C):
    first, before, pending = walk(C)
    reasons = []
    if C["missing_value"]:
        reasons.append("%d of 8 candidates lack a complete tune_scores record: %s"
                       % (len(C["missing_value"]), ", ".join(C["missing_value"])))
    if pending:
        reasons.append("pending before the first qualified cell: %s" % ", ".join(pending))
    if first is None and not C["missing_value"]:
        reasons.append("no qualified candidate")       # impossible while c_cell is qualified; kept loud
    final = not reasons and first is not None
    return {"final": final, "choice": first["cell"] if final else None, "c_cell": C["c_cell"],
            "same_as_c_cell": (first["cell"] == C["c_cell"]) if final else None, "layer": C["layer"],
            "value": first["value"] if final else None,
            "queue": [{"cell": r["cell"], "strength": r["strength"], "value": r["value"], "verdict": r["verdict"]}
                      for r in C["rows"]],
            "why_not_final": None if final else "; ".join(reasons),
            "judge_contract": C["ledger"]["judge_contract"],
            "c_pick_sha256": sha_obj(C["c_pick_object"]),
            "cprime_rule_version": CPRIME_RULE_VERSION, "rule_version": R.RULE_VERSION}


def render_text(cmd, C, out):
    lines = ["cprime_rule_version %s  rule_version %s" % (CPRIME_RULE_VERSION, R.RULE_VERSION),
             "model %s  c_cell %s  layer %d  value = sum of score_low of tune_scores (only-C answers); queue: value "
             "high first, equal -> smaller strength" % (C["model"], C["c_cell"], C["layer"])]
    if C["missing_value"]:
        lines.append("NO VALUE YET: %s" % ", ".join(C["missing_value"]))
    if cmd == "status":
        for r in out["rows"]:
            ls = "  ".join("%s=%s" % (k, r["lines"][k]["state"]) for k in R.line_kinds("C"))
            lines.append("%3s %-14s value %5s answered %4s  %s  -> %s%s" % (
                "-" if r["rank"] is None else r["rank"], r["cell"], "-" if r["value"] is None else r["value"],
                "-" if r["answered"] is None else r["answered"], ls, r["verdict"],
                "  (c_cell)" if r["is_c_cell"] else ""))
            if r["tune_source_inside"] is not True:
                lines.append("      tune_answers source inside results/sel_1203: %s" % r["tune_source_inside"])
            for k in R.line_kinds("C"):
                lines.append("      %-12s %s" % (k, r["lines"][k]["detail"]))
    elif cmd == "next":
        if out["tune"]:
            lines.append("tune_scores needed: %s" % " ".join(out["tune"]))
        if out["tune_regen"]:
            lines.append("tune answers to generate again inside results/sel_1203 first: %s" % " ".join(out["tune_regen"]))
        elif not out["next"]:
            lines.append("nothing pending")
        for r in out["next"]:
            lines.append("%-14s missing: %s" % (r["cell"], "; ".join(
                "%s (%s)" % (m["kind"], m["reason"]) for m in r["missing"])))
    else:
        for q in out["queue"]:
            lines.append("queue %-14s value %5s  %s" % (q["cell"], "-" if q["value"] is None else q["value"], q["verdict"]))
        lines.append("c_pick_sha256 %s" % out["c_pick_sha256"])
        lines.append("judge contract: %s" % json.dumps(out["judge_contract"]))
        if out["final"]:
            lines.append("FINAL CHOICE: %s (value %d; same as c_cell: %s)" % (
                out["choice"], out["value"], "yes" if out["same_as_c_cell"] else "no"))
        else:
            lines.append("NOT FINAL (%s). No choice is printed." % out["why_not_final"])
    return "\n".join(lines)


def run(argv):
    """CLI entry. Returns (exit code, text)."""
    ap = argparse.ArgumentParser(description="sel1203 single C prime (read-only)")
    ap.add_argument("--config", default=LG.DEFAULT_CONFIG)
    ap.add_argument("--records", default=LG.DEFAULT_RECORDS)
    ap.add_argument("--directions", default=LG.DEFAULT_DIRECTIONS, help="direction registry (directions.json)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("cmd", choices=("status", "next", "pick"))
    ap.add_argument("model")
    a = ap.parse_args(argv)
    try:
        C = build(a.model, a.records, a.config, a.directions)
        out = {"status": cmd_status, "next": cmd_next, "pick": cmd_pick}[a.cmd](C)
    except (CprimeError, LG.LedgerError, ValueError) as e:
        msg = " | ".join(str(e).splitlines())
        return 2, "REFUSED: %s (cprime_rule_version %s, rule_version %s)" % (msg, CPRIME_RULE_VERSION, R.RULE_VERSION)
    if a.json:
        doc = {"model": a.model, "cprime_rule_version": CPRIME_RULE_VERSION, "rule_version": R.RULE_VERSION}
        doc.update(out)
        return 0, json.dumps(doc, indent=1, sort_keys=True)
    return 0, render_text(a.cmd, C, out)


def main():
    code, text = run(sys.argv[1:])
    (sys.stderr if code else sys.stdout).write(text + "\n")
    sys.exit(code)


if __name__ == "__main__":
    main()
