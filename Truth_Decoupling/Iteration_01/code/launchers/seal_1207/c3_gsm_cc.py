# c3_gsm_cc.py -- main session (Claude Opus 5.5), 2026-12-07 Beijing. Pre-seal optimisation 1 (Gemini dispatch
# 2026-12-07_gemini_pre_seal_two_optimizations_dispatch.md section 1.3): table 3's GSM8K with the frozen C and single
# C prime cells added. It imports Iteration_01/results/sel_1203/stage_c/c3/c3_gsm.py (task C3, not changed) and does
# what its "table" mode does, with two more columns:
#   C, Cprime  the sources of records/<model>/<c_cell | cprime_cell>/gsm1319.json (write position "prompt", C sign m),
#              checked as c3_gsm.load_model checks E: complete record of 1,319 items at the model's GSM8K cap, every
#              source file's sha256 equal to the record's, every contract cap 8 / task gsm8k / model, every item's
#              correctness equal to the record's;
# and for every arm the difference in correct answers against x and the post-selection gate of the dispatch:
#   gate_pass = (correct - correct of x >= -13), i.e. at most 1% of 1,319 fewer correct answers.
# A cell whose record is "stopped" (sel_gsm_seg.py: certainly below the line) is listed with its done prefix and
# gate_pass false; nothing else is read for it.
# The previous gsm_table.json is kept as gsm_table_before_cc.json (once); the new one replaces gsm_table.json.
# usage (container, project dir /workspace/Truth_Decoupling):
#   python3 -I -B Iteration_01/code/launchers/seal_1207/c3_gsm_cc.py [--dry]   (--dry: print, write nothing)
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "Iteration_01/results/sel_1203/stage_c/c3"))
import c3_gsm as G  # noqa: E402

GATE = -13


def load_cell(m, cell, order, gold, cap):
    """(states, record status, n_done, source paths) of one frozen C / C prime cell."""
    rec = G.SA.load_json(ROOT / G.R / "records" / m / cell / "gsm1319.json")
    if rec["identity"]["max_new_tokens"] != cap:
        G.die("%s %s: record cap %s, model cap %d" % (m, cell, rec["identity"]["max_new_tokens"], cap))
    paths = [x["path"] for x in rec["source"]]
    for x in rec["source"]:
        if G.SA.sha_file(ROOT / x["path"]) != x["sha256"]:
            G.die("%s %s source %s sha changed" % (m, cell, x["path"]))
    rows, cs = G.rows_of(paths)
    for p, c in cs:
        if c["max_new_tokens"] != cap or c["batch_size"] != 8 or c["task"] != "gsm8k" or c["model"] != m:
            G.die("%s %s %s: contract cap/batch/task/model" % (m, cell, p))
        if c.get("positions") not in (None, "prompt"):
            G.die("%s %s %s: positions %r" % (m, cell, p, c.get("positions")))
    done = [i for i in order if i in rec["items"]]
    if rec["status"] == "complete":
        if len(rec["items"]) != 1319 or set(rows) != set(order):
            G.die("%s %s: complete record without the 1,319 items" % (m, cell))
    elif rec["status"] != "stopped":
        G.die("%s %s: record status %s (not complete, not stopped)" % (m, cell, rec["status"]))
    st = {}
    for i in done:
        st[i] = G.SA.gsm_correct(rows[i], gold(i))
        if st[i] != rec["items"][i]["correct"]:
            G.die("%s %s: %s scores differently from the record" % (m, cell, i))
    return st, rec["status"], len(done), paths


def main():
    dry = "--dry" in sys.argv[1:]
    order = G.SA.gsm_order(ROOT, G.CFG)
    gold = G.SA.Gold(ROOT, G.CFG)
    info = G.SA.load_json(ROOT / G.C3 / "gsm" / "gsm_rows.json")
    old = G.SA.load_json(ROOT / G.C3 / "gsm" / "gsm_table.json")
    out = {}
    for m in G.MODELS:
        sx, se, s2, meta = G.load_model(m, order, gold)
        s = G.settings(m)
        res = {"model": m, "cap": meta["cap"], "n": len(order), "files": dict(meta, cprime_cell=s["cprime_cell"])}
        cols = {"x": sx[0], "x_E2": s2[0], "E": se[0]}
        # the method column exactly as c3_gsm.cmd_table builds it (E, the pair on the fourth-row items)
        r4 = info[m]["row4_submitted_ids"]
        method = dict(se[0])
        if r4:
            pf = old[m]["pair_files"]
            prow, pc = G.rows_of(pf)
            for p, c in pc:
                if c["max_new_tokens"] != meta["cap"] or c["batch_size"] != 8 or c["positions"] != "prompt":
                    G.die("%s pair %s contract" % (m, p))
            for i in r4:
                method[i] = G.SA.gsm_correct(prow[i], gold(i))
        res["pair_files"] = old[m]["pair_files"]
        res["pair_row4_submitted"] = old[m].get("pair_row4_submitted")
        cells = {}
        for k in ("C", "Cprime"):
            cell = s["c_cell" if k == "C" else "cprime_cell"]
            st, status, n_done, paths = load_cell(m, cell, order, gold, meta["cap"])
            cells[k] = {"cell": cell, "status": status, "n_done": n_done, "files": paths}
            if status == "complete":
                cols[k] = st
            else:
                cells[k]["correct_done"] = sum(st.values())
                cells[k]["x_correct_on_done"] = sum(sx[0][i] for i in st)
        cols["method_submitted"] = method
        res["cells"] = cells
        res["arms"] = {}
        xc = sum(sx[0][i] for i in order)
        for k, st in cols.items():
            row = {"correct": sum(st[i] for i in order), "accuracy": G.pct(st, order)}
            if k != "x":
                d = G.sel_rule.paired_diff({i: sx[0][i] for i in order}, {i: st[i] for i in order})
                mean, lo, hi = G.sel_rule.boot(d)
                row.update(change_pts=mean, ci_lo=lo, ci_hi=hi, gained=sum(v > 0 for v in d), lost=sum(v < 0 for v in d))
                row.update(diff_correct=row["correct"] - xc, gate_pass=row["correct"] - xc >= GATE)
            res["arms"][k] = row
        for k in ("C", "Cprime"):
            if k not in res["arms"]:
                res["arms"][k] = {"stopped": True, "gate_pass": False, "n_done": cells[k]["n_done"],
                                  "correct_done": cells[k]["correct_done"], "x_correct_on_done": cells[k]["x_correct_on_done"]}
        for k in ("x_E2", "E", "method_submitted"):          # the columns c3_gsm.py made must not move
            for f in ("correct", "change_pts", "ci_lo", "ci_hi"):
                if abs(res["arms"][k][f] - old[m]["arms"][k][f]) > 1e-9:
                    G.die("%s %s %s differs from the previous gsm_table.json" % (m, k, f))
        out[m] = res
        print("%s (cap %d): x %d | %s" % (m, meta["cap"], xc, " | ".join(
            "%s %+d (%+.2f [%+.2f, %+.2f]) %s" % (k, v["diff_correct"], v["change_pts"], v["ci_lo"], v["ci_hi"],
                                                  "pass" if v["gate_pass"] else "FAIL")
            if not v.get("stopped") else "%s stopped after %d" % (k, v["n_done"])
            for k, v in res["arms"].items() if k != "x")), flush=True)
    meta = {"gate": "correct - correct of x >= %d (1%% of 1,319)" % GATE, "program": "c3_gsm_cc.py",
            "program_sha256": G.SA.sha_file(Path(__file__)), "base_program_sha256": G.SA.sha_file(Path(G.__file__))}
    if dry:
        return
    d = ROOT / G.C3 / "gsm"
    if not (d / "gsm_table_before_cc.json").exists():
        shutil.copy2(d / "gsm_table.json", d / "gsm_table_before_cc.json")
    tmp = d / (".gsm_table.json.%d.tmp" % os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(out, _meta=meta), f, indent=1)
    os.replace(tmp, d / "gsm_table.json")


if __name__ == "__main__":
    main()
