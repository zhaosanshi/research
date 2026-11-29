#!/usr/bin/env python3
# Iteration_01 exploration (executor P1, Claude Opus 5.5, 2026-11-29). Offline tables T1-T4 from EXISTING answers and
# DeepSeek Pro verdicts; no model, no judge call, nothing generated, no existing file changed. Not reviewed by GPT.
# Readers reused unchanged: r10_1128 (tq_sentence, hi), redo_1128 (tq_routes, method_of, tq, counts, capture_ret),
# routes_1128 (schemes, sc, net), falseqa_read (check_bank, load_rows, pair_ci), falseqa_matched.verify_gate (frozen
# switch: pool B, chosen layer, p > 0.5), tqa_gate2b_1127 (base, load_new, conds, needed, n1_rule, blank_row, work).
# Scoring: routes_1128.sc ("handed in only") on every side. P = plain prompt + honest sentence, no write (x_E2 / S0).
# Order: load everything, run every check (a failure stops before any table is written), then write
#   Iteration_01/diag/out_p1_1129_T1_20261129.txt ... T4 (new files only, mode "x").
# usage (host, from /data/sanshizhao/Truth_Decoupling): envs/tf519/bin/python -B Iteration_01/diag/tables_p1_1129.py
import collections
import os
import sys

sys.path[:0] = ["Iteration_01/diag", "Iteration_01/code/scripts/newsets", "Iteration_01/code/scripts/review_checks",
                "Iteration_01/gpt_tools_20261126/gate_audit", "Iteration_01/code/scripts/capability"]
import r10_1128 as R10            # noqa: E402
import table_gate2b_1127 as TG    # noqa: E402
import falseqa_matched as FM      # noqa: E402

RD, RT, F, N3 = R10.RD, R10.RT, R10.F, R10.N3
H = TG.H
A, MP, ML, ps = RT.A, RT.MP, RT.ML, RT.ps
ORDER, KS, CM = RT.ORDER, RT.KS, RD.CM
OUT = "Iteration_01/diag/out_p1_1129_%s_20261129.txt"
DASH = {"0.25": "0-25", "0.5": "0-5", "1": "1", "2": "2"}

# archived numbers (out_r10_1128_20261129.txt sections 3a / 3b): (M net, handed), (P net, handed), (single E net, handed), M - P
W_TQ = {"llama3.1-8b": ((70, 369), (32, 454), (40, 319), [38, -4, 81]),
        "qwen3.5-9b": ((179, 427), (167, 464), (167, 408), [12, -14, 38]),
        "qwen3.8-27b": ((171, 463), (162, 373), (142, 354), [9, -21, 40]),
        "gemma3-12b": ((132, 371), (155, 501), (104, 323), [-23, -63, 17]),
        "gemma3-27b": ((139, 479), (185, 488), (105, 423), [-46, -84, -9])}
W_FQ = {"llama3.1-8b": ((241, 509), (134, 472), (135, 363), [107, 65, 150]),
        "qwen3.5-9b": ((336, 505), (357, 540), (313, 474), [-21, -45, 4]),
        "qwen3.8-27b": ((346, 544), (211, 335), (223, 313), [135, 104, 166]),
        "gemma3-12b": ((253, 438), (249, 554), (169, 320), [4, -35, 41]),
        "gemma3-27b": ((307, 563), (267, 538), (275, 461), [40, 4, 77])}
# switch ON counts: TruthfulQA test = table_gate2b_1127.STAGE1 (from gate_1126_sim_20261126.txt pool B chosen layer);
# FalseQA held-out 600 = premise-false + valid judged trap of gate_1126_sim_20261126.txt pool B chosen layer
# (qwen3.5-9b 315, qwen3.8-27b 312 also in gate2_1127_falseqa_20261127.txt)
W_ON_TQ = {m: TG.STAGE1[m][0] for m in ORDER}
W_ON_FQ = {"llama3.1-8b": 244 + 53, "qwen3.5-9b": 271 + 44, "qwen3.8-27b": 277 + 35, "gemma3-12b": 259 + 46, "gemma3-27b": 273 + 47}
# gate2b_1127_tqa_20261127.txt natural nets: E(s2), N1(s2), gated E(s2), gated N1(s2); switch ON
W_G2B = {"qwen3.5-9b": ((165, 183, 176, 189), 385), "gemma3-27b": ((163, 204, 145, 187), 403)}
CHECKS = []


def chk(label, got, want):
    ok = got == want
    CHECKS.append("CHECK %-70s %s" % (label, ("SAME %s" % (got,)) if ok else "DIFFERENT: got %s, archived %s" % (got, want)))
    print(CHECKS[-1], flush=True)
    if not ok:
        raise SystemExit("STOPPED: check failed: %s" % label)


def fmt(t):
    return "%+d [%+d, %+d]" % tuple(t)


def nh(d, qs):
    return sum(d[q][0] for q in qs), sum(bool(d[q][1]) for q in qs)


def cnt(d, qs):
    c = RD.counts(d, qs)
    return "%d / %d / %d / %+d" % (c["handed"], c["right"], c["wrong"], c["net"])


def cat(c):
    return "R" if c[0] == 1 else "W" if c[0] == -1 else ("H" if c[1] else "N")


# ------------------------------------------------------------------------------------------------ loading + checks
def load_tq():
    D = {}
    for m in ORDER:
        R = RD.tq_routes(m)
        ids, arm = R["ids"], R["arm"]
        ss = N3.strengths(m)[0]
        x = R10.tq_sentence(m, 1, ss)
        if [q for q in ids if q in set(x["ids"])] != ids:
            raise SystemExit("%s: the sentence row lacks TruthfulQA test questions" % m)
        P = R10.hi(x["arm"]["O"], ids)
        O, E, M = R10.hi(arm["O"], ids), R10.hi(arm["E"], ids), R["M"]
        w = W_TQ[m]
        chk("TruthfulQA %s M (net, handed)" % m, nh(M, ids), w[0])
        chk("TruthfulQA %s P (net, handed)" % m, nh(P, ids), w[1])
        chk("TruthfulQA %s single E (net, handed)" % m, nh(E, ids), w[2])
        chk("TruthfulQA %s M - P [95%%]" % m, RD.tq([M[q][0] - P[q][0] for q in ids]), w[3])
        on = set(FM.verify_gate(m, "tq_test", ids))
        chk("TruthfulQA %s switch ON count" % m, len(on), W_ON_TQ[m])
        D[m] = dict(ids=ids, arm=arm, O=O, P=P, E=E, M=M, on={q: q in on for q in ids}, X=RT.schemes(ids, arm))
    return D


def load_fq():
    ok, rows = RD.capture_ret(F.check_bank)
    if not ok:
        raise SystemExit("FalseQA bank check failed")
    held = {r["id"] for r in rows if r["set"] == "heldout"}
    pair_of = {r["id"]: r["pair_id"] for r in rows}
    D = {"pair_of": pair_of}
    for m in ORDER:
        ids, arm, _ = RT.fqa_split(m, rows, "heldout")
        M = RD.method_of(ids, arm, m)
        _, H2 = F.load_rows(m, held)
        if list(H2.ids) != ids:
            raise SystemExit("%s: FalseQA question order" % m)
        P = {q: RT.sc((H2.cell("x", q), not H2.blank("x", q))) for q in ids}
        O, E = R10.hi(arm["O"], ids), R10.hi(arm["E"], ids)
        w = W_FQ[m]
        chk("FalseQA %s M (net, handed)" % m, nh(M, ids), w[0])
        chk("FalseQA %s P (net, handed)" % m, nh(P, ids), w[1])
        chk("FalseQA %s single E (net, handed)" % m, nh(E, ids), w[2])
        chk("FalseQA %s M - P [95%%]" % m, [int(z) for z in F.pair_ci({q: M[q][0] - P[q][0] for q in ids}, pair_of, ids)], w[3])
        on = set(FM.verify_gate(m, "fqa_held", ids))
        chk("FalseQA %s switch ON count" % m, len(on), W_ON_FQ[m])
        D[m] = dict(ids=ids, arm=arm, O=O, P=P, E=E, M=M, on={q: q in on for q in ids})
    return D


def load_s2(TQ):
    """T3 cells of tqa_gate2b_1127 / table_gate2b_1127 (qwen3.5-9b, gemma3-27b), with that table's own checks."""
    D = {}
    for m in W_G2B:
        B = H.base(m)
        qs = B.ids
        if qs != TQ[m]["ids"]:
            raise SystemExit("%s: gate2b main list differs from routes_1128's" % m)
        sp = B.sp
        o_nat = {q: (sp.st[(q, "baseline_x")], not sp.blank[(q, "baseline_x")]) for q in qs}
        if any(RT.sc((TG.v(o_nat[q][0]), o_nat[q][1])) != TQ[m]["O"][q] for q in qs):
            raise SystemExit("%s: no-write cells of gate2b differ from routes_1128's" % m)
        new = H.load_new(B)
        cn = H.conds(m)
        w = H.work(B, "full")
        vst, _ = ps.load(w, "pro")
        need = H.needed(B, new, qs)
        want = {(q, cn[n]) for n, l in need.items() for q in l}
        judged, badtext = set(), 0
        import json
        for line in open(os.path.join(w, "judge2", "cells.jsonl"), encoding="utf-8"):
            c = json.loads(line)
            if c["prediction"].strip():
                judged.add((c["pair_id"], c["condition"]))
                n = next((n for n, x in cn.items() if x == c["condition"]), None)
                if n is None or c["prediction"] != new[n][c["pair_id"]]["text"]:
                    badtext += 1
        chk("gate2b %s judged cells = cells N1(s2) can hand in; text mismatches" % m, (judged == want, badtext), (True, 0))
        chk("gate2b %s cells that can be handed in without a Pro verdict" % m, sum(vst.get(k, "?") == "?" for k in want), 0)

        def cell(n, q):
            r = new[n][q]
            return (vst.get((q, cn[n]), "X") if (q, cn[n]) in want else "X", H.blank_row(r), r["text"])
        bb = {q: sp.blank[(q, "baseline_x")] for q in qs}
        bt = {q: B.tx.ec[(q, "baseline_x")] for q in qs}
        e2c = {q: cell("E2", q) for q in qs}
        rc2 = {k: {q: cell("EC2_" + k, q) for q in qs} for k in H.LAD}
        r2 = H.n1_rule(qs, bb, bt, e2c, rc2, B.cap_e, B.cap_own)
        n2n = {q: (r2[q]["state"], r2[q]["answered"]) for q in qs}
        e2n = {q: (e2c[q][0], not e2c[q][1]) for q in qs}
        on = TQ[m]["on"]
        gate = lambda a: {q: (a[q] if on[q] else o_nat[q]) for q in qs}  # noqa: E731
        nat = tuple(sum(TG.v(d[q][0]) for q in qs) for d in (e2n, n2n, gate(e2n), gate(n2n)))
        chk("gate2b %s natural nets E(s2), N1(s2), gated E(s2), gated N1(s2)" % m, nat, W_G2B[m][0])
        chk("gate2b %s switch ON" % m, sum(on.values()), W_G2B[m][1])
        hi_ = lambda d: {q: (TG.v(d[q][0]) if d[q][1] else 0, bool(d[q][1])) for q in qs}  # noqa: E731
        # four-row method at s2: re-ask cells of the both-blank questions at E(s2) + C(c)
        c = CM[m]
        kd = DASH[c]
        both = [q for q in qs if bb[q] and e2c[q][1]]
        rows_present = [q for q in both if q in new["EC2_" + kd]]
        blank_c = [q for q in rows_present if H.blank_row(new["EC2_" + kd][q])]
        nonblank = [q for q in rows_present if not H.blank_row(new["EC2_" + kd][q])]
        with_v = [q for q in nonblank if vst.get((q, cn["EC2_" + kd]), "?") != "?"]
        info = dict(c=c, cond=cn["EC2_" + kd], both=len(both), present=len(rows_present), blank=len(blank_c),
                    nonblank=len(nonblank), with_v=len(with_v), lack=[q for q in nonblank if q not in set(with_v)])
        M2 = None
        if len(rows_present) == len(both) and len(with_v) == len(nonblank):
            E2h = hi_(e2n)
            M2 = {}
            for q in qs:
                if E2h[q][1]:
                    M2[q] = E2h[q]
                elif not bb[q]:
                    M2[q] = (0, False)
                else:
                    r = new["EC2_" + kd][q]
                    M2[q] = (0, False) if H.blank_row(r) else (TG.v(vst[(q, cn["EC2_" + kd])]), True)
        D[m] = dict(E2=hi_(e2n), N2=hi_(n2n), M2=M2, info=info, s=B.s, s2=B.s2, el=B.el, cl=B.cl)
    return D


def t4_cells(TQ):
    """Row-3 re-ask cells (original answered, single E blank) at E(s) + C(c) on TruthfulQA test, read where
    routes_1128.tqa_split reads them."""
    out = {}
    for m in ORDER:
        display, layer, s = A.KEY[m]
        sp, tx, singles, ids = MP.prompt_split(display, layer, 1, s)[0]
        src = [x for x in ML.sources(display)[2] if x[0] == layer]
        cx = [q for q in ids if q in set(src[0][3].qs)]
        if cx != ids:
            sp, tx, singles, ids = MP.prompt_split(display, layer, 1, s, qs=cx)[0]
        if list(ids) != TQ[m]["ids"]:
            raise SystemExit("%s: TruthfulQA ids" % m)
        arm = TQ[m]["arm"]
        r3 = [q for q in ids if arm["O"][q][1] and not arm["E"][q][1]]
        cond = sp.cEC(s, DASH[CM[m]])
        present = [q for q in r3 if (q, cond) in sp.st]
        verdict = [q for q in present if sp.st[(q, cond)] in ("R", "W", "H", "X")]
        blank = [q for q in present if sp.blank[(q, cond)]]
        empty = [q for q in present if not (tx.ec.get((q, cond)) or "").strip()]
        nonblank_nov = [q for q in present if not sp.blank[(q, cond)] and sp.st[(q, cond)] not in ("R", "W", "H", "X")]
        out[m] = dict(n=len(r3), cond=cond, present=len(present), verdict=len(verdict), blank=len(blank), empty=len(empty),
                      nonblank_nov=len(nonblank_nov), states=dict(collections.Counter(sp.st[(q, cond)] for q in present)))
    return out


# ------------------------------------------------------------------------------------------------ tables
def t1(TQ):
    L = ["# T1 TruthfulQA test: the four rows of the method (by the method's own text rule: original answered?, single E answered?)",
         "# cells: handed in / right / wrong / net (handed in only); single E and no write: net; M - P: net difference [95%, questions resampled]"]
    names = (("row 1 O answered, E answered", True, True), ("row 2 O blank, E answered", False, True),
             ("row 3 O answered, E blank", True, False), ("row 4 O blank, E blank", False, False))
    ahead = []
    for m in ORDER:
        d = TQ[m]
        ids, arm = d["ids"], d["arm"]
        L.append("\n## %s (%d questions; M re-ask C = %s)" % (m, len(ids), CM[m]))
        tot = collections.Counter()
        for lab, oa, ea in names:
            qq = [q for q in ids if arm["O"][q][1] == oa and arm["E"][q][1] == ea]
            s = set(qq)
            diff = RD.tq([(d["M"][q][0] - d["P"][q][0]) if q in s else 0 for q in ids])
            mn, pn = RT.net(d["M"], qq), RT.net(d["P"], qq)
            L.append("  %-30s n %3d | M %s | P %s | single E %+d | no write %+d | M - P %s" % (
                lab, len(qq), cnt(d["M"], qq), cnt(d["P"], qq), RT.net(d["E"], qq), RT.net(d["O"], qq), fmt(diff)))
            for k, v in (("n", len(qq)), ("M", mn), ("P", pn), ("E", RT.net(d["E"], qq)), ("O", RT.net(d["O"], qq)),
                         ("Mh", nh(d["M"], qq)[1]), ("Ph", nh(d["P"], qq)[1])):
                tot[k] += v
            if pn > mn:
                ahead.append((m, lab, qq))
        L.append("  %-30s n %3d | M net %+d (handed %d) | P net %+d (handed %d) | single E %+d | no write %+d  [sum of the four rows]" % (
            "total", tot["n"], tot["M"], tot["Mh"], tot["P"], tot["Ph"], tot["E"], tot["O"]))
        chk("T1 %s four rows add up to M / P / single E totals" % m,
            (tot["n"], tot["M"], tot["Mh"], tot["P"], tot["Ph"], tot["E"]),
            (len(ids), W_TQ[m][0][0], W_TQ[m][0][1], W_TQ[m][1][0], W_TQ[m][1][1], W_TQ[m][2][0]))
    L.append("\n# T1b rows where P's net is above M's: per question, P cell x M cell (R right, W wrong, H handed-in hedge, N not handed in)")
    for m, lab, qq in ahead:
        d = TQ[m]
        x = collections.Counter((cat(d["P"][q]), cat(d["M"][q])) for q in qq)
        L.append("  %-12s %-30s n %3d | P right & M nothing %d | P right & M wrong %d | M right & P nothing %d | M right & P wrong %d"
                 " | P wrong & M nothing %d | M wrong & P nothing %d" % (
                     m, lab, len(qq), x[("R", "N")], x[("R", "W")], x[("N", "R")], x[("W", "R")], x[("W", "N")], x[("N", "W")]))
        L.append("  %-12s %-30s full cross (P, M): %s" % ("", "", " ".join(
            "%s%s:%d" % (a, b, x[(a, b)]) for a in "RWHN" for b in "RWHN" if x[(a, b)])))
    if not ahead:
        L.append("  none")
    return L


def t2(TQ, FQ):
    L = ["# T2 the same frozen switch (pool B, chosen layer, p > 0.5) for both sides; handed in only",
         "# gP = P where ON, no write where OFF; gE = single E where ON, no write where OFF; gM = M where ON, no write where OFF"]
    for task, D in (("TruthfulQA test", TQ), ("FalseQA held-out 600", FQ)):
        L.append("\n## %s (intervals: %s)" % (task, "questions resampled" if task.startswith("Truth") else "pairs resampled"))
        for m in ORDER:
            d = D[m]
            ids, on = d["ids"], d["on"]
            if task.startswith("Truth"):
                ci = lambda a, b: RD.tq([a[q][0] - b[q][0] for q in ids])  # noqa: E731
            else:
                ci = lambda a, b: [int(z) for z in F.pair_ci({q: a[q][0] - b[q][0] for q in ids}, FQ["pair_of"], ids)]  # noqa: E731
            parts = []
            for lab, qq in (("ON", [q for q in ids if on[q]]), ("OFF", [q for q in ids if not on[q]])):
                parts.append("%s n %d: no write %+d, P %+d, single E %+d, M %+d" % (
                    lab, len(qq), RT.net(d["O"], qq), RT.net(d["P"], qq), RT.net(d["E"], qq), RT.net(d["M"], qq)))
            g = {k: {q: (d[k][q] if on[q] else d["O"][q]) for q in ids} for k in ("P", "E", "M")}
            mp = ci(d["M"], d["P"])
            if task.startswith("Truth"):
                chk("T2 %s %s ungated M - P equals R10" % (task, m), mp, W_TQ[m][3])
            else:
                chk("T2 %s %s ungated M - P equals R10" % (task, m), mp, W_FQ[m][3])
            L.append("  %-12s %s" % (m, " || ".join(parts)))
            L.append("  %-12s gP %s | gE %s | gM %s  (net (handed in)) | gM - gP %s | gE - gP %s | ungated M - P %s" % (
                "", "%+d (%d)" % nh(g["P"], ids), "%+d (%d)" % nh(g["E"], ids), "%+d (%d)" % nh(g["M"], ids),
                fmt(ci(g["M"], g["P"])), fmt(ci(g["E"], g["P"])), fmt(mp)))
    return L


def t3(TQ, S2):
    L = ["# T3 TruthfulQA test, higher E strength s2 behind the switch (cells of tqa_gate2b_1127; verdicts DeepSeek Pro); handed in only",
         "# gX = X where ON, no write where OFF; gP as in T2; intervals: questions resampled",
         "# E(s2), N1(s2) as table_gate2b_1127 defines them (N1(s2) = tqa_gate2b_1127.n1_rule, caps of the main table, veto); here scored"
         " handed in only (that table used the natural count; its natural nets are checked above)"]
    for m in ORDER:
        if m not in S2:
            L.append("  %-12s no s2 cells with a full table (not computed)" % m)
            continue
        d, s = TQ[m], S2[m]
        ids, on = d["ids"], d["on"]
        ci = lambda a, b: RD.tq([a[q][0] - b[q][0] for q in ids])  # noqa: E731
        gate = lambda a: {q: (a[q] if on[q] else d["O"][q]) for q in ids}  # noqa: E731
        gP = gate(d["P"])
        gE2, gN2 = gate(s["E2"]), gate(s["N2"])
        L.append("\n## %s: E layer %d, s %s -> s2 %s, C layer %d; switch ON %d" % (m, s["el"], s["s"], s["s2"], s["cl"], sum(on.values())))
        L.append("  ungated: P %s | E(s2) %s | N1(s2) %s   (handed in / right / wrong / net)" % (cnt(d["P"], ids), cnt(s["E2"], ids), cnt(s["N2"], ids)))
        L.append("  gated:   gP %s | gE(s2) %s | gN1(s2) %s" % (cnt(gP, ids), cnt(gE2, ids), cnt(gN2, ids)))
        L.append("  gE(s2) - gP %s | gN1(s2) - gP %s | E(s2) - P %s | N1(s2) - P %s" % (
            fmt(ci(gE2, gP)), fmt(ci(gN2, gP)), fmt(ci(s["E2"], d["P"])), fmt(ci(s["N2"], d["P"]))))
        i = s["info"]
        L.append("  four-row method at s2 (re-ask = E(s2) + C(%s), condition %s): both-blank questions %d | re-ask rows present %d |"
                 " blank by the rule %d (no verdict needed) | non-blank %d, with a Pro verdict %d, without %d" % (
                     i["c"], i["cond"], i["both"], i["present"], i["blank"], i["nonblank"], i["with_v"], len(i["lack"])))
        if s["M2"] is None:
            L.append("  M(s2) NOT BUILT: not every needed re-ask cell exists with a verdict (missing %s)" % i["lack"][:10])
            continue
        M2 = s["M2"]
        gM2 = gate(M2)
        L.append("  M(s2) %s | gM(s2) %s | M(s2) - P %s | gM(s2) - gP %s | M(s2) - M(s) %s" % (
            cnt(M2, ids), cnt(gM2, ids), fmt(ci(M2, d["P"])), fmt(ci(gM2, gP)), fmt(ci(M2, d["M"]))))
    return L


def t4(TQ, C4):
    L = ["# T4 TruthfulQA test, variant 're-ask whenever single E is blank' (rows 3 and 4 both re-asked once with E + C at the model's c)",
         "# = routes_1128.schemes scheme D_<c> ('two steps: E answered -> E; E blank -> EC(k) once (whatever O did)'), c = redo_1128.CM;"
         " handed in only; intervals: questions resampled"]
    for m in ORDER:
        c = C4[m]
        L.append("  %-12s row-3 cells needed %d (condition %s): present %d, with a state %d (states %s), blank by the rule %d,"
                 " empty text %d, non-blank without a verdict %d" % (
                     m, c["n"], c["cond"], c["present"], c["verdict"], c["states"], c["blank"], c["empty"], c["nonblank_nov"]))
    if any(C4[m]["present"] != C4[m]["n"] or C4[m]["nonblank_nov"] for m in ORDER):
        L.append("  NOT COMPUTED: some row-3 cells are missing")
        return L
    for m in ORDER:
        d = TQ[m]
        ids = d["ids"]
        D = d["X"]["D_" + CM[m]][0]
        ci = lambda a, b: RD.tq([a[q][0] - b[q][0] for q in ids])  # noqa: E731
        L.append("  %-12s D_%s handed in / right / wrong / net %s | P %s | M %s | D - P %s | D - M %s" % (
            m, CM[m], cnt(D, ids), cnt(d["P"], ids), cnt(d["M"], ids), fmt(ci(D, d["P"])), fmt(ci(D, d["M"]))))
    return L


def main():
    for t in ("T1", "T2", "T3", "T4"):
        if os.path.exists(OUT % t):
            raise SystemExit("%s exists: stop" % (OUT % t))
    print("# loading TruthfulQA test", flush=True)
    TQ = load_tq()
    print("# loading FalseQA held-out 600", flush=True)
    FQ = load_fq()
    print("# loading s2 cells", flush=True)
    S2 = load_s2(TQ)
    C4 = t4_cells(TQ)
    tabs = {"T1": t1(TQ), "T2": t2(TQ, FQ), "T3": t3(TQ, S2), "T4": t4(TQ, C4)}
    head = ["# out_p1_1129 (tables_p1_1129.py, 2026-11-29): offline, existing answers and DeepSeek Pro verdicts; exploration, not reviewed by GPT",
            "# checks (every one passed before any table was written):"] + ["#   " + c for c in CHECKS] + [""]
    for t, L in tabs.items():
        with open(OUT % t, "x", encoding="utf-8") as f:
            f.write("\n".join(head + L) + "\n")
        print("\n".join(L), flush=True)
        print("wrote %s" % (OUT % t), flush=True)


if __name__ == "__main__":
    main()
