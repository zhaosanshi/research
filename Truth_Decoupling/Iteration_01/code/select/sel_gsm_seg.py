"""sel_gsm_seg.py -- sel1203 part B1 (executor B1, Claude Opus 5.5, 2026-12-03 Beijing).

Called by sel_run.sh after each GSM8K segment of one cell. Reads the segment files the run has written so far
(Iteration_01/results/sel_1203/raw/<model>/gsm1319/s<digest>.neutral--<arm>-at-prompt.json), checks them exactly as
sel_adopt.py adopts GSM8K files (same identity checks, same row rule as efull_llama_1201_gsm_score.py), and asks the
rule library whether the cell has CERTAINLY failed the GSM8K line (rule 7.2):
    sel_rule.certain_fail_count(correct_done, n_done, 1319, correct_base, sel_rule.tolerance(1319))
with correct_base = correct answers of the model's baseline file on all 1,319 items.
It writes the gsm1319 record (spec 4) and exits:
    0  CONTINUE  (record status partial)       0  COMPLETE (all 1,319 done; record complete)
    3  STOP      (certain failure; record status "stopped"; sel_run.sh then skips the cell's later segments)
    1/2 on any error (nothing decided).
The decision uses only the done prefix of the fixed 1,319 order, so it does not depend on where the segments end.
usage (container, from /workspace/Truth_Decoupling): python3 -I -B Iteration_01/code/select/sel_gsm_seg.py MODEL DIR LAYER STRENGTH
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sel_adopt as A  # noqa: E402
import sel_rule  # noqa: E402

EXIT_STOP = 3


def decide(root, cfg, model, d, layer, strength, gold=None):
    """(decision, record, numbers) for one cell from the run's own segment files."""
    mc = A.model_cfg(cfg, model)
    g = A.on_grid(d, float(strength))
    A.need(g is not None and int(layer) in sel_rule.candidate_layers(mc["n_layers"]), "not a grid cell: %s %s %s" % (d, layer, strength))
    cell = sel_rule.cell_id(d, int(layer), g)
    arm = "neutral:%s%d.w.%s%s" % (d, int(layer), "p" if d == "E" else "m", A.strength_text(g))
    raw = Path(root) / A.OUT / "raw" / model / "gsm1319"
    token = arm.replace(":", "--").replace(".", "-") + "-at-prompt.json"
    files = sorted(A.rel(root, p) for p in raw.glob("s*.%s" % token))
    A.need(files, "no segment files for %s in %s" % (arm, raw))
    dirs = A.load_directions(root, model)
    gold = gold if gold is not None else A.Gold(root, cfg)
    sc, order, base = A.scan_gsm(root, cfg, model, dirs, files, gold, only_arm=arm)
    A.need(not sc.refused, "segment file(s) refused: %s" % sc.refused)
    A.need(cell in sc.found, "no usable prefix for %s: %s" % (cell, sc.notes))
    (srcs, _, _, items, _, dsha), = sc.found[cell]
    n_done, n_total = len(items), len(order)
    correct_done = sum(v["correct"] for v in items.values())
    correct_base = sum(v["correct"] for v in base["payload"].values())
    tol = sel_rule.tolerance(n_total)
    if n_done == n_total:
        decision, status = "COMPLETE", "complete"
    elif sel_rule.certain_fail_count(correct_done, n_done, n_total, correct_base, tol):
        decision, status = "STOP", "stopped"
    else:
        decision, status = "CONTINUE", "partial"
    osha = A.ensure_order(root, model, "gsm1319", order)
    src = [{"path": p, "sha256": h, "producer": pr} for p, h, pr in srcs]
    rec = A.make_record(model, cell, "gsm1319", n_total, osha, items, status,
                        A.identity(cfg, mc, "gsm1319", cell, dsha, cfg["sets"]["gsm1319"]["ids_sha256"]), src)
    how = A.write_record(root, rec)
    nums = {"cell": cell, "n_done": n_done, "n_total": n_total, "correct_done": correct_done,
            "correct_base": correct_base, "tolerance": tol, "best_possible": correct_done + n_total - n_done,
            "line": correct_base - tol, "record": how}
    return decision, rec, nums


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    model, d, layer, strength = argv
    try:
        cfg = A.load_config(".")
        decision, _, n = decide(".", cfg, model, d, layer, strength)
    except A.AdoptError as e:
        print("sel_gsm_seg FAILED: %s" % e, file=sys.stderr)
        return 2
    print("%s %s %s: done %d of %d, correct %d; best possible %d vs line %d (baseline %d - %d); record %s" % (
        decision, model, n["cell"], n["n_done"], n["n_total"], n["correct_done"], n["best_possible"], n["line"],
        n["correct_base"], n["tolerance"], n["record"]))
    return EXIT_STOP if decision == "STOP" else 0


if __name__ == "__main__":
    sys.exit(main())
