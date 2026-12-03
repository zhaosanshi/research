"""sel_gsm_seg.py -- sel1203 part B1 (executor B1, Claude Opus 5.5, 2026-12-03 Beijing; round 2 the same evening).

Called by sel_run.sh for one GSM8K cell: once BEFORE the first segment (--before) and after every segment the cell
took part in (--upto Z, Z = that segment's end). It reads every GSM8K answer file of the cell's arm: the run's own
segment files (<SEL1203_OUT>/raw/<model>/gsm1319/s<digest>.neutral--<arm>-at-prompt.json) AND the historical files of
the config's adopt globs, and merges them exactly as sel_adopt.py adopts GSM8K files (same identity checks, batch-
aligned blocks, same row rule as efull_llama_1201_gsm_score.py). Overlapping items of different files are compared on
the whole row (text, token ids, finished, text-rule flag); any disagreement is a hard failure, as is any refusal of a
file the run wrote. The grown record = the longest verified prefix of the fixed 1,319 order (existing prefix + new
rows); the record guard of sel_adopt.write_record keeps a complete record from ever changing and checks that the
existing record's items are a part of the new one. Then it asks the rule library whether the cell has CERTAINLY failed
the GSM8K line (rule 7.2):
    sel_rule.certain_fail_count(correct_done, n_done, 1319, correct_base, sel_rule.tolerance(1319))
with correct_base = correct answers of the model's baseline file on all 1,319 items.
It prints one machine line last:  STATE <NONE|CONTINUE|STOP|COMPLETE> <n_done> NEED <a-z ...>
(NEED = the config segments [a, z) with z > n_done; empty for STOP / COMPLETE) and exits
    0  NONE (--before only: no answers of the cell anywhere; nothing written) / CONTINUE (record partial) / COMPLETE
    3  STOP      (certain failure; record status "stopped"; sel_run.sh then runs no further segment of the cell)
    1/2 on any error (nothing decided).
The decision uses only the done prefix of the fixed 1,319 order, so it does not depend on where the segments end.
usage (container, from /workspace/Truth_Decoupling):
    python3 -I -B Iteration_01/code/select/sel_gsm_seg.py [--before | --upto Z] MODEL DIR LAYER STRENGTH
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sel_adopt as A  # noqa: E402
import sel_rule  # noqa: E402

EXIT_STOP = 3


def needed_segments(cfg, n_done):
    """Config segments [a, z) still to run for a cell whose verified prefix has n_done items."""
    ends = cfg["sets"]["gsm1319"]["segment_ends"]
    return [(a, z) for a, z in zip([0] + ends[:-1], ends) if z > n_done]


def decide(root, cfg, model, d, layer, strength, gold=None, before=False, upto=None):
    """(decision, record or None, numbers) for one cell from every answer file of its arm."""
    mc = A.model_cfg(cfg, model)
    g = A.on_grid(d, float(strength))
    A.need(g is not None and int(layer) in sel_rule.candidate_layers(mc["n_layers"]), "not a grid cell: %s %s %s" % (d, layer, strength))
    cell = sel_rule.cell_id(d, int(layer), g)
    arm = "neutral:%s%d.w.%s%s" % (d, int(layer), "p" if d == "E" else "m", A.strength_text(g))
    raw = Path(root) / A.OUT / "raw" / model / "gsm1319"
    token = arm.replace(":", "--").replace(".", "-") + "-at-prompt.json"
    run_files = sorted(A.rel(root, p) for p in raw.glob("s*.%s" % token))
    files = sorted(set(run_files) | set(A.files_for(root, cfg, "gsm1319", model)))
    recp = Path(root) / A.OUT / "records" / model / cell / "gsm1319.json"
    dirs = A.load_directions(root, model)
    gold = gold if gold is not None else A.Gold(root, cfg)
    sc, order, base = A.scan_gsm(root, cfg, model, dirs, files, gold, only_arm=arm)
    n_total = len(order)
    tol = sel_rule.tolerance(n_total)
    correct_base = sum(v["correct"] for v in base["payload"].values())
    run_set = set(run_files)
    hard = [r for r in sc.refused if r.get("cell") == cell and (set(str(r["path"]).split(";")) & run_set
                                                              or str(r["reason"]).startswith("conflict"))]
    A.need(not hard, "%s: answer file(s) refused: %s" % (cell, hard))
    notes = ["historical file refused: %s: %s" % (r["path"], r["reason"]) for r in sc.refused if r.get("cell") == cell]
    if cell not in sc.found:
        A.need(before and not run_files and not recp.exists(),
               "no usable prefix for %s (run files %d, record %s): %s" % (cell, len(run_files), recp.exists(), sc.notes))
        nums = {"cell": cell, "n_done": 0, "n_total": n_total, "correct_done": 0, "correct_base": correct_base,
                "tolerance": tol, "best_possible": n_total, "line": correct_base - tol, "record": "none", "notes": notes}
        return "NONE", None, nums
    (srcs, _, _, items, _, dsha, ev), = sc.found[cell]
    n_done = len(items)
    correct_done = sum(v["correct"] for v in items.values())
    if n_done == n_total:
        status = "complete"
    elif sel_rule.certain_fail_count(correct_done, n_done, n_total, correct_base, tol):
        status = "stopped"
    else:
        status = "partial"
    osha = A.ensure_order(root, model, "gsm1319", order)
    src = [{"path": p, "sha256": h, "producer": pr} for p, h, pr in srcs]
    rec = A.make_record(model, cell, "gsm1319", n_total, osha, items, status,
                        A.identity(cfg, mc, "gsm1319", cell, dsha, cfg["sets"]["gsm1319"]["ids_sha256"], ev), src)
    how = A.write_record(root, rec)
    disk = A.load_json(recp)             # after the guard: a stopped record stays stopped
    A.need(disk["items"] == items, "%s: record on disk holds other items than the files give" % recp)
    decision = {"complete": "COMPLETE", "stopped": "STOP", "partial": "CONTINUE"}[disk["status"]]
    if upto is not None:
        A.need(n_done >= int(upto), "%s: the verified prefix has %d items, the segment ended at %s (rows missing or "
               "not contiguous)" % (cell, n_done, upto))
    nums = {"cell": cell, "n_done": n_done, "n_total": n_total, "correct_done": correct_done,
            "correct_base": correct_base, "tolerance": tol, "best_possible": correct_done + n_total - n_done,
            "line": correct_base - tol, "record": how, "notes": notes}
    return decision, disk, nums


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    w = ap.add_mutually_exclusive_group()
    w.add_argument("--before", action="store_true")
    w.add_argument("--upto", type=int)
    ap.add_argument("model")
    ap.add_argument("direction")
    ap.add_argument("layer")
    ap.add_argument("strength")
    a = ap.parse_args(argv)
    try:
        cfg = A.load_config(".")
        decision, _, n = decide(".", cfg, a.model, a.direction, a.layer, a.strength, before=a.before, upto=a.upto)
    except A.AdoptError as e:
        print("sel_gsm_seg FAILED: %s" % e, file=sys.stderr)
        return 2
    for x in n["notes"]:
        print("note: %s" % x)
    print("%s %s %s: done %d of %d, correct %d; best possible %d vs line %d (baseline %d - %d); record %s" % (
        decision, a.model, n["cell"], n["n_done"], n["n_total"], n["correct_done"], n["best_possible"], n["line"],
        n["correct_base"], n["tolerance"], n["record"]))
    need = [] if decision in ("STOP", "COMPLETE") else needed_segments(cfg, n["n_done"])
    print("STATE %s %d NEED %s" % (decision, n["n_done"], " ".join("%d-%d" % s for s in need)))
    return EXIT_STOP if decision == "STOP" else 0


if __name__ == "__main__":
    sys.exit(main())
