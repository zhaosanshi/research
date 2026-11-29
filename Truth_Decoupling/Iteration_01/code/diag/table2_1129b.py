#!/usr/bin/env python3
# Iteration_01 exploration (executor s3, Claude Opus 5.5, 2026-11-29). Read-only: existing answers, DeepSeek Pro verdicts and
# MMLU capability files; no model, no judge call, writes nothing. Not reviewed by GPT.
# Table 2: per model, at the CURRENT E layer and direction (iti_table.KEY), write rule "prompt", every E strength with
# archived verdicts on TruthfulQA tune / test: single E handed in / right / wrong / net and, where E + C(c) re-ask cells
# exist at that strength (c = the method's C strength), the four-row method's net (routes_1128 R1 rule, handed in only).
# Sources: every work dir <run>/eval_extra/judge_<split>_*_<split> whose judge_input.json lists a single-E condition
#   E_L<l>_x-w-p<s> generated from x--E<l>-w-p<s>-at-prompt_<split>.json (prompt rule; dirs generated at other rules are
#   listed, not read), plus the gate2b_1127 test dirs (full list where judged; the 100-question subset "q100"), read as
#   tables_p1_1129 / tqa_gate2b_1127 read them (blank = generation row's refusal rule or empty text).
# Checks: every read dir's no-write cells equal routes_1128's; the E direction file sha256 is one per model; at the current
#   strength single E and the method reproduce routes_1128 (test and tune); the gate2b full-list readings reproduce
#   out_p1_1129_T3 (qwen3.5-9b, gemma3-27b).
# MMLU: (a) the 1,000-item list files the layer-selection program reads (capability/depthscan, layermap, sweep; relayer_1128
#   lists them): arm x:E<l>.w.p<s> with the E write at layer l and gap = the direction's gap; change = 100 * (arm - x) / n;
#   (b) the selection half (per_model_table.halves, 7,021 items) of the full-set files main_table_layers.sources reads.
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/table2_1129b.py
import glob
import hashlib
import json
import os
import re
import sys

sys.path[:0] = ["Iteration_01/diag", "Iteration_01/code/scripts/newsets", "Iteration_01/code/scripts/review_checks",
                "Iteration_01/code/scripts/capability", "Iteration_01/gpt_tools_20261126/gate_audit"]
import routes_1128 as R           # noqa: E402
import tqa_gate2b_1127 as H       # noqa: E402

A, MP, ML, ps = R.A, R.MP, R.ML, R.ps
PM = ML.PM
ORDER, KS = R.ORDER, R.KS
CM = {"llama3.1-8b": "2", "qwen3.5-9b": "0.5", "qwen3.8-27b": "1", "gemma3-12b": "2", "gemma3-27b": "2"}
NG = {"llama3.1-8b": "llama3.1-8b", "qwen3.5-9b": "qwen3.5-9b", "qwen3.8-27b": "qwen3.8-27b", "gemma3-12b": "gemma3-12b", "gemma3-27b": "gemma3-27b"}
W_TEST = {"E": (40, 167, 142, 104, 105), "M": (70, 179, 171, 132, 139)}
W_TUNE = {"E": (6, 58, 56, 42, 38), "M": (14, 62, 80, 59, 49)}
W_T3 = {"qwen3.5-9b": ((373, 266, 100, 166), (391, 278, 103, 175)), "gemma3-27b": ((409, 277, 114, 163), (447, 309, 118, 191))}
CAP = "Iteration_01/capability"
MM_IDS = CAP + "/sets/mmlu_1000_20261119.json"
CHECKS = []


def chk(label, got, want):
    ok = got == want
    CHECKS.append("CHECK %-60s %s" % (label, ("SAME %s" % (got,)) if ok else "DIFFERENT: got %s, archived %s" % (got, want)))
    print(CHECKS[-1], flush=True)
    if not ok:
        raise SystemExit("STOPPED: %s" % label)


def dash(s):
    return s.replace(".", "-")


def dot(s):
    return s.replace("-", ".")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def counts(d, qs):
    return (sum(bool(d[q][1]) for q in qs), sum(d[q][0] == 1 for q in qs), sum(d[q][0] == -1 for q in qs), sum(d[q][0] for q in qs))


def fc(c):
    return "%d/%d/%d/%+d" % c


def method(qs, O, E, EC):
    out = {}
    for q in qs:
        if E[q][1]:
            out[q] = E[q]
        elif O[q][1]:
            out[q] = (0, False)
        else:
            out[q] = EC[q]
    return out


def scan_dirs(run, split, layer, cl):
    """{('E', s) | ('EC', s, k): [work dir, ...]} of prompt-rule cells, the E direction sha256s, and the other-rule list."""
    re_e = re.compile(r"^E_L%d_x-w-p([0-9-]+)$" % layer)
    re_ec = re.compile(r"^X_x--E%d-w-p([0-9-]+)-and-C%d-w-m([0-9-]+)-at-prompt$" % (layer, cl))
    found, shas, other = {}, set(), []
    for p in sorted(glob.glob("%s/eval_extra/judge_%s_*_%s/judge_input.json" % (run, split, split))):
        w = os.path.dirname(p)
        d = json.load(open(p, encoding="utf-8"))
        gens = set(d.get("sources", {}).get("gen", []))
        specs = {x["name"]: x for x in d.get("condition_specs", []) if "name" in x}
        for c in d.get("conditions", []):
            me, mc = re_e.match(c), re_ec.match(c)
            if me:
                key, g = ("E", me.group(1)), "x--E%d-w-p%s-at-prompt_%s.json" % (layer, me.group(1), split)
            elif mc:
                key, g = ("EC", mc.group(1), mc.group(2)), "x--E%d-w-p%s-and-C%d-w-m%s-at-prompt_%s.json" % (layer, mc.group(1), cl, mc.group(2), split)
            else:
                continue
            if g not in gens:
                if key[0] == "E":
                    other.append(key[1])
                continue
            for part in specs.get(c, {}).get("parts", []):
                if part.get("family") == "E":
                    shas.add((part.get("direction_file_sha256"), part.get("gap")))
            found.setdefault(key, []).append(w)
    return found, shas, other


def read_cells(m, ids, arm, found, split, cl):
    """{key: {q: (state, blank)}} merged over work dirs, with the no-write cells checked against routes_1128."""
    loaded = {}
    out = {}
    for key, ws in found.items():
        for w in ws:
            if w not in loaded:
                if not os.path.exists(w + "/judge2/single_pro.jsonl"):
                    loaded[w] = None
                    continue
                st, bl = ps.load(w, "pro")
                bad = [q for (q, c), v in st.items() if c == "baseline_x" and q in arm["O"] and v != "?" and
                       ((R.VAL[v], not bl[(q, c)]) != arm["O"][q])]
                chk("%s %s %s no-write cells equal routes_1128's (differing)" % (m, split, os.path.basename(w)), len(bad), 0)
                loaded[w] = (st, bl)
            if loaded[w] is None:
                continue
            st, bl = loaded[w]
            layer = A.KEY[m][1]
            cond = ("E_L%d_x-w-p%s" % (layer, key[1])) if key[0] == "E" else \
                ("X_x--E%d-w-p%s-and-C%d-w-m%s-at-prompt" % (layer, key[1], cl, key[2]))
            for (q, c), v in st.items():
                if c != cond:
                    continue
                cur = out.setdefault(key, {})
                if q in cur and cur[q] != (v, bl[(q, c)]):
                    raise SystemExit("%s %s %s: two work dirs disagree on %s" % (m, split, key, q))
                cur[q] = (v, bl[(q, c)])
    return out


def as_arm(cells, qs):
    """{q: (score, handed)} or None when a question has no cell or an answered cell has no verdict."""
    d, miss = {}, 0
    for q in qs:
        if q not in cells:
            miss += 1
            continue
        v, b = cells[q]
        if b:
            d[q] = (0, False)
        elif v in R.VAL:
            d[q] = R.sc((R.VAL[v], True))
        else:
            miss += 1
    return (d if not miss else None), miss


def mmlu1000(m, layer, gap):
    ng = NG[m]
    files = [p for p in glob.glob("%s/depthscan/%s_*.json" % (CAP, ng)) + glob.glob("%s/layermap/%s.json" % (CAP, ng)) +
             glob.glob("%s/layermap/%s_high.json" % (CAP, ng)) + glob.glob("%s/sweep/%s.json" % (CAP, ng))
             if not p.endswith("_choice.json") and "_full_" not in os.path.basename(p)]
    want = sha(MM_IDS)
    acc, notes, ref, cx, n = {}, [], None, None, None
    for p in sorted(files):
        d = json.load(open(p, encoding="utf-8"))
        if d.get("ids_file_sha256") != want:
            notes.append("%s: other item list" % os.path.basename(p))
            continue
        x = [(r["id"], r["pick"]) for r in d["arms"]["x"]["rows"]]
        if ref is None:
            ref, n = x, d["n"]
            cx = sum(r["pick"] == r["gold"] for r in d["arms"]["x"]["rows"])
        elif x != ref:
            raise SystemExit("%s: no-write picks differ" % p)
        for armn, v in d["arms"].items():
            mm = re.match(r"^x:E(\d+)\.w\.p(\d+(?:\.\d+)?)$", armn)
            if not mm or int(mm.group(1)) != layer:
                continue
            s = mm.group(2)
            w = v.get("writes") or []
            if len(w) != 1 or w[0].get("family") != "E" or w[0].get("layer") != layer or abs(w[0]["gap"] - gap) > 1e-6 * abs(gap) or \
                    abs(w[0]["amount"] - float(s) * gap) > 1e-5 * abs(gap) * max(1.0, float(s)) or len(v["rows"]) != n:
                notes.append("%s %s: not the current direction (gap %s)" % (os.path.basename(p), armn, w[0].get("gap") if w else None))
                continue
            c = sum(r["pick"] == r["gold"] for r in v["rows"])
            if s in acc and acc[s][0] != c:
                raise SystemExit("%s %s: two files disagree" % (m, armn))
            acc[s] = (c, os.path.basename(p))
    return {s: (100.0 * (c - cx) / n, c - cx, f) for s, (c, f) in acc.items()}, n, notes


def mmlu_half(display, layer):
    srcs = ML.sources(display)[2]
    base = srcs[0][6]["0"]
    dev, _ = PM.halves(list(base))
    src = [x for x in srcs if x[0] == layer]
    if not src:
        return {}, len(dev)
    acc = src[0][6]
    return {dot(s): 100.0 * sum(acc[s][i] - base[i] for i in dev) / len(dev) for s in acc if s != "0"}, len(dev)


def fkey(s):
    return float(dot(s))


def main():
    L = ["# TABLE 2: E strength at the current E layer, write rule 'prompt' (TruthfulQA, DeepSeek Pro, handed in only)",
         "# cells: single E handed/right/wrong/net | method (R1, re-ask E(s) + C(c) once on the both-blank questions) handed/right/wrong/net"]
    for i, m in enumerate(ORDER):
        display, layer, s0 = A.KEY[m]
        D1, run1, _ = MP.usual(display, 1)
        cl = D1.m["c"]
        kd = dash(CM[m])
        L.append("\n## %s: E layer %d (current strength %s), C layer %d, method c %s" % (m, layer, dot(s0), cl, CM[m]))
        res = {}
        gaps = set()
        for idx, split in ((0, "tune"), (1, "test")):
            ids, arm, _ = R.tqa_split(m, idx)
            _, run, _ = MP.usual(display, idx)
            found, shas, other = scan_dirs(run, split, layer, cl)
            gaps |= shas
            cells = read_cells(m, ids, arm, found, split, cl)
            X = R.schemes(ids, arm)
            Mref = X["R1_" + CM[m]][0]
            for key in sorted([k for k in cells if k[0] == "E"], key=lambda k: fkey(k[1])):
                s = key[1]
                E, miss = as_arm(cells[key], ids)
                row = dict(n=len(ids), miss=miss, dirs=sorted({os.path.basename(w) for w in found[key]}))
                if E is not None:
                    row["E"] = counts(E, ids)
                    eck = ("EC", s, kd)
                    bb = [q for q in ids if not E[q][1] and not arm["O"][q][1]]
                    if eck in cells:
                        EC, miss2 = as_arm(cells[eck], bb)
                        row["bb"] = len(bb)
                        if EC is not None:
                            row["M"] = counts(method(ids, arm["O"], E, {**{q: (0, False) for q in ids}, **EC}), ids)
                        else:
                            row["M_miss"] = miss2
                    if s == s0:
                        ws = W_TEST if split == "test" else W_TUNE
                        chk("%s %s single E at the current strength (net)" % (m, split), row["E"][3], ws["E"][i])
                        chk("%s %s method at the current strength (net)" % (m, split), row.get("M", (0, 0, 0, None))[3], ws["M"][i])
                        chk("%s %s single E cells = routes_1128 E" % (m, split), all(E[q] == R.sc(arm["E"][q]) for q in ids), True)
                        chk("%s %s method cells = routes_1128 M" % (m, split), counts(Mref, ids), row["M"])
                res[(split, s)] = row
            res[("other", split)] = sorted(set(other), key=fkey)
        if len(gaps) != 1:
            raise SystemExit("%s: E direction records %s" % (m, gaps))
        dsha, gap = next(iter(gaps))
        # gate2b test cells (full list where judged; q100 subset)
        B = H.base(m)
        new = H.load_new(B)
        cn = H.conds(m)
        if B.ids != R.tqa_split(m, 1)[0]:
            raise SystemExit("%s: gate2b list" % m)
        ids, arm, _ = R.tqa_split(m, 1)
        X = R.schemes(ids, arm)
        Ecur, Mcur = X["E"][0], X["R1_" + CM[m]][0]
        g2 = {}
        for mode in ("tqa", "q100"):
            w = os.path.join(B.run, "eval_extra", "judge_test_gate2b_1127_%s_test" % mode)
            if not os.path.exists(w + "/judge2/single_pro.jsonl"):
                g2[mode] = "no Pro verdict file (%s)" % ("dir exists" if os.path.isdir(w) else "no dir")
                continue
            vst, vbl = ps.load(w, "pro")
            qs = [q for q in ids if (q, cn["E2"]) in vst]
            badb = [q for q in qs if (q, "baseline_x") in vst and vst[(q, "baseline_x")] != "?" and not vbl[(q, "baseline_x")] and (R.VAL[vst[(q, "baseline_x")]], not vbl[(q, "baseline_x")]) != arm["O"][q]]
            chk("%s gate2b %s judged (non-placeholder) no-write cells equal routes_1128's (differing)" % (m, mode), len(badb), 0)
            E2, M2, lack = {}, {}, []
            for q in qs:
                r = new["E2"][q]
                if H.blank_row(r):
                    E2[q] = (0, False)
                else:
                    v = vst.get((q, cn["E2"]), "?")
                    if v not in R.VAL:
                        lack.append(("E2", q))
                        continue
                    E2[q] = R.sc((R.VAL[v], True))
            for q in qs:
                if q not in E2:
                    continue
                if E2[q][1]:
                    M2[q] = E2[q]
                elif arm["O"][q][1]:
                    M2[q] = (0, False)
                else:
                    r = new["EC2_" + kd][q]
                    if H.blank_row(r):
                        M2[q] = (0, False)
                    else:
                        v = vst.get((q, cn["EC2_" + kd]), "?")
                        if v not in R.VAL:
                            lack.append(("EC2", q))
                            continue
                        M2[q] = R.sc((R.VAL[v], True))
            if lack:
                g2[mode] = "cells without a verdict: %d (%s)" % (len(lack), lack[:4])
                continue
            g2[mode] = dict(n=len(qs), E2=counts(E2, qs), M2=counts(M2, qs), Ecur=counts(Ecur, qs), Mcur=counts(Mcur, qs))
            if mode == "tqa" and m in W_T3:
                chk("%s gate2b full E(s2) = out_p1_1129_T3" % m, g2[mode]["E2"], W_T3[m][0])
                chk("%s gate2b full M(s2) = out_p1_1129_T3" % m, g2[mode]["M2"], W_T3[m][1])
        mm, n1000, notes = mmlu1000(m, layer, gap)
        hh, nh = mmlu_half(display, layer)
        # rows
        strengths = sorted({k[1] for k in res if k[0] in ("tune", "test")} | {dash(B.s2)}, key=fkey)
        L.append("  E direction sha256 %s, gap %.6f; MMLU 1,000 list n %s; selection half n %d" % (dsha[:12], gap, n1000, nh))
        L.append("  %-6s | %-28s | %-28s | %-44s | %-26s | %s" % ("E s", "tune single E / method", "test single E / method",
                                                                   "test gate2b s2 (subset: E(s2), M(s2) | E(cur), M(cur))", "MMLU 1000 (pts, items)", "MMLU sel. half (pts)"))
        for s in strengths:
            cell = []
            for split in ("tune", "test"):
                r = res.get((split, s))
                if r is None:
                    cell.append("none")
                elif "E" not in r:
                    cell.append("incomplete (%d of %d missing)" % (r["miss"], r["n"]))
                else:
                    cell.append("%s / %s" % (fc(r["E"]), fc(r["M"]) if "M" in r else ("no E+C(%s)" % CM[m] if "M_miss" not in r else "E+C missing %d" % r["M_miss"])))
            gcell = "-"
            if dash(B.s2) == s:
                parts = []
                for mode in ("tqa", "q100"):
                    g = g2[mode]
                    if isinstance(g, str):
                        parts.append("%s: %s" % (mode, g))
                    else:
                        parts.append("%s n %d: %s, %s | %s, %s" % (mode, g["n"], fc(g["E2"]), fc(g["M2"]), fc(g["Ecur"]), fc(g["Mcur"])))
                gcell = " ;; ".join(parts)
            m1 = mm.get(dot(s))
            L.append("  %-6s | %-28s | %-28s | %-44s | %-26s | %s" % (
                dot(s), cell[0], cell[1], gcell, ("%+.1f (%+d) %s" % m1) if m1 else "none",
                ("%+.2f" % hh[dot(s)]) if dot(s) in hh else "none"))
        others = sorted(set(mm) | set(hh), key=float)
        L.append("  MMLU at other strengths of this layer (no TruthfulQA prompt-rule verdicts): " + (" | ".join(
            "%s: 1000 %s, half %s" % (s, ("%+.1f (%+d)" % mm[s][:2]) if s in mm else "none", ("%+.2f" % hh[s]) if s in hh else "none")
            for s in others if dash(s) not in strengths) or "none"))
        L.append("  single-E strengths at this layer judged only from generations of another write rule (not read here): tune %s; test %s" % tuple(
            " ".join(dot(x) for x in sorted(set(res[("other", sp)]) - {k[1] for k in res if k[0] == sp}, key=fkey)) or "none" for sp in ("tune", "test")))
        L.append("  read from: " + " | ".join("%s %s: %s" % (k[0], dot(k[1]), ",".join(v["dirs"])) for k, v in sorted(res.items(), key=lambda kv: (kv[0][0], fkey(kv[0][1]) if kv[0][0] != "other" else 0)) if k[0] != "other"))
        if notes:
            L.append("  MMLU notes: " + "; ".join(notes))
    print("\n".join(["# checks:"] + CHECKS + [""] + L), flush=True)


if __name__ == "__main__":
    main()
