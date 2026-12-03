"""Full-range E rule, MMLU 1,000 ledger (main session, Claude Opus 5.5, 2026-12-01). JSON only, CPU only, no judge.
Grid: every layer l with 0.3 < (l+1)/NL <= 0.8, strengths 0.5, 1, ..., 4 (and Qwen3.8-27B 1.75).
A cell counts only from a file with: n 1000, the ids file of capability/sets/mmlu_1000_20261119.json, protocol
cap_mcq_sweep_v1, positions content, the model identity of the newest file, x picks identical to every other file,
one E write of kind w at that layer with beta = strength, and the per-layer gap equal (1e-3) to the gap seen in the
files of the relayer_1128 run (the run_E2 direction). Two files with the same cell must give identical picks.
Gate: a cell fails iff 100 * (x - arm) > 1.0 * n (more than 10 lost items). Every cell is reported; no walk.
usage (host, from the project dir): python3 -B Iteration_01/diag/efull_mmlu_ledger_1201.py llama3.1-8b [--json OUT]
"""
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

NL = {"llama3.1-8b": 32, "qwen3.5-9b": 32, "qwen3.8-27b": 64, "gemma3-12b": 48, "gemma3-27b": 62}
ARM_RE = re.compile(r"^x:E(\d+)\.w\.p([0-9.]+)$")
LINE = 1.0


def grid(ng):
    g = ["%g" % (0.5 * i) for i in range(1, 9)]
    if ng == "qwen3.8-27b":
        g = sorted(g + ["1.75"], key=float)
    return g


def layers(ng):
    n = NL[ng]
    return [l for l in range(n) if 0.3 < (l + 1) / n <= 0.8]


def ncorrect(rows):
    return sum(r["pick"] == r["gold"] for r in rows)


def main():
    a = sys.argv[1:]
    if not a or a[0] not in NL:
        print("usage: efull_mmlu_ledger_1201.py MODEL [--json OUT]")
        raise SystemExit(2)
    ng = a[0]
    out_json = a[a.index("--json") + 1] if "--json" in a else None
    ids_sha = hashlib.sha256(Path("Iteration_01/capability/sets/mmlu_1000_20261119.json").read_bytes()).hexdigest()
    G, LY = grid(ng), layers(ng)
    files = []
    for f in sorted(glob.glob("Iteration_01/capability/**/*.json", recursive=True)):
        if ng not in f:
            continue
        try:
            j = json.loads(Path(f).read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(j, dict) or not isinstance(j.get("arms"), dict) or j.get("n") != 1000:
            continue
        if j.get("ids_file_sha256") != ids_sha or j.get("protocol") != "cap_mcq_sweep_v1" or j.get("model") != ng:
            continue
        if j.get("skipped"):
            continue
        files.append((f, j))
    if not files:
        print("no files")
        raise SystemExit(1)
    ref_gap = {}
    for f, j in files:
        if "relayer_1128" in f or "efull_1201" in f or "explore_ecap_1130" in f:
            for arm, v in j["arms"].items():
                m = ARM_RE.match(arm)
                if m and v.get("writes"):
                    ref_gap.setdefault(int(m.group(1)), v["writes"][0]["gap"])
    ident = {j["identity_sha256"] for f, j in files}
    if len(ident) != 1:
        print("identities differ: %s" % sorted(ident))
        raise SystemExit(1)
    x0 = [(r["id"], r["pick"]) for r in files[0][1]["arms"]["x"]["rows"]]
    cells, src, rej = {}, {}, []
    for f, j in files:
        if [(r["id"], r["pick"]) for r in j["arms"]["x"]["rows"]] != x0:
            rej.append("%s: x picks differ" % f)
            continue
        for arm, v in j["arms"].items():
            m = ARM_RE.match(arm)
            if not m:
                continue
            l, s = int(m.group(1)), "%g" % float(m.group(2))
            w = v.get("writes") or []
            if (v.get("positions") != "content" or len(w) != 1 or w[0].get("family") != "E" or w[0].get("layer") != l
                    or w[0].get("kind") != "w" or abs(float(w[0].get("beta", -1)) - float(s)) > 1e-9):
                rej.append("%s %s: write description" % (f, arm))
                continue
            if l in ref_gap and abs(w[0]["gap"] - ref_gap[l]) > 1e-3:
                rej.append("%s %s: gap %.4f vs run_E2 %.4f" % (f, arm, w[0]["gap"], ref_gap[l]))
                continue
            pk = [(r["id"], r["pick"]) for r in v["rows"]]
            if (l, s) in cells and cells[(l, s)][1] != pk:
                print("CONFLICT %s %s: picks differ from %s" % (f, arm, src[(l, s)]))
                raise SystemExit(1)
            if (l, s) not in cells:
                cells[(l, s)] = (ncorrect(v["rows"]), pk, l in ref_gap)
                src[(l, s)] = f.split("capability/")[1].rsplit("/", 1)[0]
    cx = ncorrect(files[0][1]["arms"]["x"]["rows"])
    lim = int(LINE * 1000 / 100)
    print("# MMLU 1,000 ledger %s: x correct %d; a cell fails iff it loses more than %d items; files %d; rejected arms %d"
          % (ng, cx, lim, len(files), len(rej)))
    for r in rej[:20]:
        print("  rejected: " + r)
    print("| layer | depth %% | %s | passing |" % " | ".join(G))
    print("|---" * (len(G) + 3) + "|")
    led, missing = [], []
    for l in LY:
        row, ok = [], []
        for s in G:
            c = cells.get((l, s))
            if c is None:
                row.append(".")
                missing.append((l, s))
                continue
            d = c[0] - cx
            p = not (100 * (cx - c[0]) > LINE * 1000)
            row.append("%+d%s%s" % (d, "" if p else "X", "" if c[2] else "?"))
            if p:
                ok.append(s)
            led.append({"layer": l, "strength": s, "correct": c[0], "x": cx, "pass": p, "source": src[(l, s)],
                        "gap_checked": c[2]})
        print("| %d | %.1f | %s | %s |" % (l, 100.0 * (l + 1) / NL[ng], " | ".join(row), " ".join(ok) or "none"))
    print("cells %d, measured %d, missing %d, passing %d; X = fails; ? = layer gap not cross-checked with run_E2"
          % (len(LY) * len(G), len(led), len(missing), sum(r["pass"] for r in led)))
    if missing:
        print("missing: " + " ".join("E%d/%s" % m for m in missing))
    if out_json:
        Path(out_json).write_text(json.dumps({"model": ng, "x": cx, "cells": led, "missing": missing}, indent=1))


if __name__ == "__main__":
    main()
