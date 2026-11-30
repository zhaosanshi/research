"""E-cap exploration reader (executor ECAP, Claude Opus 5.5, 2026-11-30). JSON only, CPU only, no judge, no API.
For every layer of the front half (q27 19..32, g12 14..24, g27 18..31): the E walk on the 1,000-item MMLU list with a
single E write (plain prompt x, e_on E2, direction of Iteration_01/results/relayer_1128/<ng>/run_E2), levels 0.5, 1, ...
Definitions copied from Iteration_01/code/diag/relayer_1128.py (LINE, fails, GRID, arm_e, mmlu_walk), not changed:
  a level fails iff 100 * (x - arm) > LINE * n (n = 1000: 10 lost passes, 11 fails); walk upward from 0.5, stop at the
  second consecutive failure; cap = largest passing level before the stop.
Files: Iteration_01/capability/explore_ecap_1130/<ng>/p0_entry.json (x + one arm measured earlier today, determinism)
  and p<pass>_c<chunk>.json (cap_mcq_sweep.py, arm x in every file; x picks must be identical in all files).
usage (host or container, from the project dir):
  python3 -B Iteration_01/diag/ecap_read_1130.py q27|g12|g27            table + cross-check with explore_s7_1130
  python3 -B Iteration_01/diag/ecap_read_1130.py KEY plan PASS          arms of that pass (from files of earlier passes)
  python3 -B Iteration_01/diag/ecap_read_1130.py KEY layers             layer list
  python3 -B Iteration_01/diag/ecap_read_1130.py KEY entry              entry checks on p0_entry.json
  python3 -B Iteration_01/diag/ecap_read_1130.py KEY chunk FILE ARM...  checks on one chunk file
  python3 -B Iteration_01/diag/ecap_read_1130.py selftest
Tables only; no question texts are printed.
"""
import json
import re
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent.parent      # .../Truth_Decoupling
IT = PROJ / "Iteration_01"

# ---------------------------------------------------------------- copied from relayer_1128.py
GRID = ["%g" % (0.5 * i) for i in range(1, 17)]          # 0.5, 1, ..., 8
LINE = 1.0


def fails(x, arm, n):
    """drop of more than LINE points, compared in whole items: 100 * (x - arm) > LINE * n"""
    return 100 * (x - arm) > LINE * n


def arm_e(l, s):
    return "x:E%d.w.p%s" % (l, s)


def mmlu_walk(meas, base, n, grid=GRID):
    """('need', best so far, next level) or ('done', strength or None, the level where the walk stopped or None
    at the grid end). Stops at the second consecutive failure; the strength is the largest passing level before it."""
    best, run = None, 0
    for s in grid:
        if s not in meas:
            return "need", best, s
        if fails(base, meas[s], n):
            run += 1
            if run == 2:
                return "done", best, s
        else:
            best, run = s, 0
    return "done", best, None
# ---------------------------------------------------------------- end of the copy


MODELS = {   # key: (model name, NL, layers, archived x correct, archived MMLU file, determinism arm)
    "q27": ("qwen3.8-27b", 64, list(range(19, 33)), 821, "Iteration_01/capability/sweep/qwen3.8-27b.json", "x:E28.w.p4"),
    "g12": ("gemma3-12b", 48, list(range(14, 25)), 712, "Iteration_01/capability/layermap/gemma3-12b.json", "x:E22.w.p4"),
    "g27": ("gemma3-27b", 62, list(range(18, 32)), 771, "Iteration_01/capability/layermap/gemma3-27b.json", "x:E27.w.p4"),
}
PASS1 = GRID[:5]          # 0.5 .. 2.5
STEP = 2                  # later passes: the next two levels
ARM_RE = re.compile(r"^x:E(\d+)\.w\.p([0-9.]+)$")
FILE_RE = re.compile(r"^p(\d+)_(entry|c\d+)\.json$")


def die(msg):
    print("ERROR: " + msg, flush=True)
    raise SystemExit(1)


def outdir(ng):
    return IT / "capability" / "explore_ecap_1130" / ng


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def ncorrect(rows):
    return sum(r["pick"] == r["gold"] for r in rows)


def picks(rows):
    return [(r["id"], r["pick"]) for r in rows]


def parse_arm(arm):
    m = ARM_RE.match(arm)
    if not m or m.group(2) not in GRID:
        return None
    return int(m.group(1)), m.group(2)


def check_writes(arm, v):
    la = parse_arm(arm)
    w = v["writes"]
    if (len(w) != 1 or w[0]["family"] != "E" or w[0]["layer"] != la[0] or w[0]["kind"] != "w"
            or abs(float(w[0]["beta"]) - float(la[1])) > 1e-9 or v["positions"] != "content"):
        die("%s: write description %s / positions %s do not match the arm name" % (arm, w, v["positions"]))


def read_all(key, below=None):
    """acc {(layer, level): correct}, x correct, n, list of files used. Files of pass >= below are left out."""
    ng, nl, layers, x0, mmref, det = MODELS[key]
    d = outdir(ng)
    files = []
    if d.is_dir():
        for p in sorted(d.iterdir()):
            m = FILE_RE.match(p.name)
            if not m:
                if p.suffix == ".json":
                    die("unexpected file %s" % p)
                continue
            if below is None or int(m.group(1)) < below:
                files.append(p)
    acc, rows_of, xref, meta = {}, {}, None, None
    for p in files:
        f = load(p)
        if f.get("skipped"):
            die("%s: skipped %s" % (p, f["skipped"]))
        m = (f["n"], f["identity_sha256"], f["ids_file_sha256"], f["items_file_sha256"], f["model"])
        if meta is None:
            meta = m
        elif m != meta:
            die("%s: n / identity / ids / items / model differ from the first file" % p)
        if f["n"] != 1000 or f["model"] != ng:
            die("%s: n %s model %s" % (p, f["n"], f["model"]))
        xr = f["arms"]["x"]["rows"]
        if xref is None:
            xref = xr
        elif picks(xr) != picks(xref):
            die("%s: x picks differ from %s" % (p, files[0]))
        ids = [r["id"] for r in xref]
        for arm, v in f["arms"].items():
            if arm == "x":
                continue
            la = parse_arm(arm)
            if la is None:
                die("%s: arm %s is not an E arm on the grid" % (p, arm))
            check_writes(arm, v)
            if [r["id"] for r in v["rows"]] != ids:
                die("%s %s: ids differ from x" % (p, arm))
            if la in rows_of:
                if picks(rows_of[la]) != picks(v["rows"]):
                    die("%s %s: measured twice with different picks" % (p, arm))
                continue
            rows_of[la] = v["rows"]
            acc[la] = ncorrect(v["rows"])
    cx = ncorrect(xref) if xref is not None else None
    return acc, cx, (meta[0] if meta else None), files, rows_of


def plan(key, pas):
    ng, nl, layers, x0, mmref, det = MODELS[key]
    if pas == 1:
        return [arm_e(l, s) for l in layers for s in PASS1]
    acc, cx, n, files, _ = read_all(key, below=pas)
    if cx is None:
        die("plan %d: no files of earlier passes" % pas)
    for l in layers:
        for s in PASS1:
            if (l, s) not in acc:
                die("plan %d: pass 1 level %s of layer %d missing" % (pas, s, l))
    out = []
    for l in layers:
        st, best, nxt = mmlu_walk({s: acc[(l, s)] for s in GRID if (l, s) in acc}, cx, n)
        if st == "need":
            i = GRID.index(nxt)
            out += [arm_e(l, s) for s in GRID[i:i + STEP] if (l, s) not in acc]
    return out


def entry(key):
    ng, nl, layers, x0, mmref, det = MODELS[key]
    p = outdir(ng) / "p0_entry.json"
    a, b = load(p), load(PROJ / mmref)
    s7 = load(IT / "capability" / "explore_s7_1130" / ng / "mmlu_a.json")
    if list(a["arms"]) != ["x", det]:
        die("%s: arms %s, expected x and %s" % (p, list(a["arms"]), det))
    check_writes(det, a["arms"][det])
    ra, rb = a["arms"]["x"]["rows"], b["arms"]["x"]["rows"]
    n = ncorrect(ra)
    same = sum(x["id"] == y["id"] and x["pick"] == y["pick"] for x, y in zip(ra, rb))
    da, ds = a["arms"][det]["rows"], s7["arms"][det]["rows"]
    dsame = sum(x["id"] == y["id"] and x["pick"] == y["pick"] for x, y in zip(da, ds))
    xs7 = sum(x["id"] == y["id"] and x["pick"] == y["pick"] for x, y in zip(ra, s7["arms"]["x"]["rows"]))
    ok = (a["n"] == 1000 and len(ra) == 1000 and len(rb) == 1000 and n == x0 and same == 1000
          and a["identity_sha256"] == b["identity_sha256"] and a["ids_file_sha256"] == b["ids_file_sha256"]
          and not a.get("skipped") and len(da) == 1000 and len(ds) == 1000 and dsame == 1000 and xs7 == 1000
          and a["identity_sha256"] == s7["identity_sha256"] and a["ids_file_sha256"] == s7["ids_file_sha256"])
    print("ENTRY %s: x %d correct (archived %d); %d of 1000 x picks equal to %s; identity equal %s; skipped %s"
          % (key, n, x0, same, mmref, a["identity_sha256"] == b["identity_sha256"], a.get("skipped")))
    print("ENTRY %s: determinism %s: %d correct here, %d stored (explore_s7_1130 mmlu_a.json); %d of 1000 picks equal; "
          "x picks equal to that file %d of 1000" % (key, det, ncorrect(da), ncorrect(ds), dsame, xs7))
    print("ENTRY %s: %s" % (key, "PASSED" if ok else "FAILED"))
    raise SystemExit(0 if ok else 1)


def chunk(key, path, arms):
    ng = MODELS[key][0]
    f = load(path)
    e = load(outdir(ng) / "p0_entry.json")
    if list(f["arms"]) != ["x"] + list(arms):
        die("%s: arms %s differ from the plan %s" % (path, list(f["arms"]), ["x"] + list(arms)))
    for arm in arms:
        if parse_arm(arm) is None:
            die("%s: arm %s not on the grid" % (path, arm))
        check_writes(arm, f["arms"][arm])
    same = sum(x["id"] == y["id"] and x["pick"] == y["pick"] for x, y in zip(f["arms"]["x"]["rows"], e["arms"]["x"]["rows"]))
    ok = (f["n"] == 1000 and len(f["arms"]["x"]["rows"]) == 1000 and same == 1000 and not f.get("skipped")
          and f["identity_sha256"] == e["identity_sha256"] and f["ids_file_sha256"] == e["ids_file_sha256"])
    print("CHUNK %s %s: %d arms + x; x picks equal to p0_entry %d of 1000; skipped %s; %s"
          % (key, Path(path).name, len(arms), same, f.get("skipped"), "PASSED" if ok else "FAILED"))
    raise SystemExit(0 if ok else 1)


def row_of(meas, cx, n):
    """state, cap, stop, first failing level, non-monotone notes (a level passing after an earlier failure)"""
    st, best, stop = mmlu_walk(meas, cx, n)
    first, notes, failed = None, [], []
    for s in GRID:
        if s not in meas:
            continue
        if fails(cx, meas[s], n):
            failed.append(s)
            if first is None:
                first = s
        elif failed:
            notes.append("pass at %s after fail at %s" % (s, failed[-1]))
    return st, best, stop, first, notes


def table(key):
    ng, nl, layers, x0, mmref, det = MODELS[key]
    acc, cx, n, files, rows_of = read_all(key)
    if cx is None:
        die("no files in %s" % outdir(ng))
    lv = [s for s in GRID if any((l, s) in acc for l in layers)]
    out = ["# ECAP readout %s: %s, NL %d, plain prompt x, single E (e_on E2, relayer_1128 run_E2 directions)" % (key, ng, nl),
           "x correct %d (archived %d), n %d, line = %d items (fail iff x - arm > %d); files %d"
           % (cx, x0, n, int(LINE * n / 100), int(LINE * n / 100), len(files)),
           "cells: arm correct - x correct; '.' = not measured",
           "",
           "| layer | depth % | " + " | ".join(lv) + " | cap | stop | first fail | flags |",
           "|---" * (len(lv) + 6) + "|"]
    for l in layers:
        meas = {s: acc[(l, s)] for s in GRID if (l, s) in acc}
        st, best, stop, first, notes = row_of(meas, cx, n)
        flags = []
        if st == "need":
            flags.append("WALK NOT STOPPED (next %s)" % stop)
        elif stop is None:
            flags.append("grid end")
        flags += ["NONMONO " + t for t in notes]
        cells = ["%+d" % (acc[(l, s)] - cx) if (l, s) in acc else "." for s in lv]
        out.append("| %d | %.1f | %s | %s | %s | %s | %s |" % (
            l, 100.0 * (l + 1) / nl, " | ".join(cells), best if best else "none",
            (stop if stop else "-") if st == "done" else "open", first if first else "-", "; ".join(flags) if flags else ""))
    # cross-check with explore_s7_1130 (strength 4 / 8)
    out += ["", "## cross-check with Iteration_01/capability/explore_s7_1130/%s (mmlu_a.json + mmlu_b.json)" % ng]
    s7 = {}
    s7x = None
    for nm in ("mmlu_a.json", "mmlu_b.json"):
        p = IT / "capability" / "explore_s7_1130" / ng / nm
        if not p.exists():
            out.append("missing %s" % p)
            continue
        f = load(p)
        if s7x is None:
            s7x = ncorrect(f["arms"]["x"]["rows"])
        for arm, v in f["arms"].items():
            la = parse_arm(arm) if arm != "x" else None
            if la is not None:
                s7[la] = v["rows"]
    out.append("x correct: here %d, explore_s7_1130 %s" % (cx, s7x))
    both = sorted(k for k in s7 if k in rows_of)
    nd = 0
    for k in both:
        c1, c2 = ncorrect(rows_of[k]), ncorrect(s7[k])
        same = sum(a["pick"] == b["pick"] for a, b in zip(rows_of[k], s7[k]))
        nd += c1 != c2 or same != 1000
        out.append("%s: correct here %d, s7 %d, picks equal %d of 1000 -> %s"
                   % (arm_e(*k), c1, c2, same, "identical" if c1 == c2 and same == 1000 else "DIFFERENT"))
    out.append("overlapping cells %d, different %d" % (len(both), nd))
    print("\n".join(out))


def selftest():
    def eq(name, got, want):
        print("%-70s %s" % (name, "ok" if got == want else "FAILED: got %r want %r" % (got, want)))
        if got != want:
            raise SystemExit(1)
    eq("grid", (len(GRID), GRID[:3], GRID[-1]), (16, ["0.5", "1", "1.5"], "8"))
    eq("arm names", (arm_e(19, GRID[0]), arm_e(19, GRID[1]), arm_e(19, GRID[2]), arm_e(28, GRID[7])),
       ("x:E19.w.p0.5", "x:E19.w.p1", "x:E19.w.p1.5", "x:E28.w.p4"))
    eq("line: 10 lost passes, 11 fails", (fails(640, 630, 1000), fails(640, 629, 1000)), (False, True))
    l16 = dict(zip(GRID, [640, 642, 644, 641, 636, 635, 627, 618]))
    l15 = dict(zip(GRID, [643, 643, 640, 629, 620]))
    l12 = dict(zip(GRID, [640, 649, 624, 610]))
    eq("llama L16 -> cap 3, stop 4", mmlu_walk(l16, 640, 1000), ("done", "3", "4"))
    eq("llama L15 -> cap 1.5, stop 2.5", mmlu_walk(l15, 640, 1000), ("done", "1.5", "2.5"))
    eq("llama L12 -> cap 1, stop 2", mmlu_walk(l12, 640, 1000), ("done", "1", "2"))
    eq("llama L16 row: first fail 3.5, no flags", row_of(l16, 640, 1000)[3:], ("3.5", []))
    P, F = 635, 620
    eq("single fail then pass: cap 1, stop 2 (relayer self-test)",
       mmlu_walk({"0.5": F, "1": P, "1.5": F, "2": F}, 640, 1000), ("done", "1", "2"))
    eq("single fail then pass: flagged non-monotone",
       row_of({"0.5": F, "1": P, "1.5": F, "2": F}, 640, 1000)[3:], ("0.5", ["pass at 1 after fail at 0.5"]))
    eq("pass pass fail pass fail fail -> 2 stop 3", mmlu_walk(dict(zip(GRID, [P, P, F, P, F, F, P, P])), 640, 1000),
       ("done", "2", "3"))
    eq("all fail -> none", mmlu_walk({"0.5": F, "1": F}, 640, 1000), ("done", None, "1"))
    eq("open walk after 5 levels ending in one fail", mmlu_walk(dict(zip(GRID, [P, P, P, P, F])), 640, 1000),
       ("need", "2", "3"))
    eq("every level inside -> 8 at the grid end", mmlu_walk({s: P for s in GRID}, 640, 1000), ("done", "8", None))
    print("selftest passed")


def main():
    a = sys.argv[1:]
    if a == ["selftest"]:
        return selftest()
    if not a or a[0] not in MODELS:
        die("usage: ecap_read_1130.py q27|g12|g27 [plan PASS | layers | entry | chunk FILE ARM...] | selftest")
    key = a[0]
    if len(a) == 1:
        return table(key)
    if a[1] == "plan" and len(a) == 3:
        print("\n".join(plan(key, int(a[2]))))
    elif a[1] == "layers" and len(a) == 2:
        print(" ".join(str(l) for l in MODELS[key][2]))
    elif a[1] == "entry" and len(a) == 2:
        entry(key)
    elif a[1] == "chunk" and len(a) >= 4:
        chunk(key, a[2], a[3:])
    else:
        die("bad arguments %s" % a)


if __name__ == "__main__":
    main()
