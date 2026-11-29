#!/usr/bin/env python3
# Iteration_01 exploration (executor s3, Claude Opus 5.5, 2026-11-29). Read-only: existing answers and DeepSeek Pro verdicts,
# the frozen question-type switch of 11-26; no model, no judge call, writes nothing. Not reviewed by GPT.
# Table 1 ("switch + E + C in one pass") and the held-out-600 part of Table 3 (FalseQA by premise).
# Loaders and scoring = routes_1128 unchanged (tqa_split, fqa_split, schemes, sc "handed in only"); method M = R1_<c>,
# c = redo_1128.CM; the switch = falseqa_matched.verify_gate (pool B, chosen layer, p > 0.5) on TruthfulQA test and FalseQA
# held-out; on TruthfulQA TUNE (no stored probabilities: the tune questions are in the switch's training pool) the
# probabilities come on stdin from gate_tune_1129b.py (refit of the same switch, checked there to reproduce the stored
# test / held-out probabilities): "ins" = the refit itself, "oof" = out-of-fold of its 5-fold split (second reading).
# Systems: O, E, C1 (single C at 1), M, A_k (E + C(k) on every question), gA_k / gM / gE (switch ON -> that system,
# OFF -> O). k* = the k with the highest gA_k net on TruthfulQA tune (ties -> smaller k), reused on FalseQA.
# Intervals: TruthfulQA questions resampled (gate_sim_1126.tq_ci), FalseQA pairs resampled (falseqa_read.pair_ci).
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/table1_1129b.py < gate_tune.json
import json
import sys

sys.path[:0] = ["Iteration_01/diag", "Iteration_01/code/scripts/newsets", "Iteration_01/code/scripts/review_checks",
                "Iteration_01/gpt_tools_20261126/gate_audit"]
import routes_1128 as R           # noqa: E402
import falseqa_matched as FM      # noqa: E402

GS, F = R.GS, R.F
ORDER, KS = R.ORDER, R.KS
CM = {"llama3.1-8b": "2", "qwen3.5-9b": "0.5", "qwen3.8-27b": "1", "gemma3-12b": "2", "gemma3-27b": "2"}
# archived numbers (out_csingle_1129_20261129.txt, out_p1_1129_T2_20261129.txt)
W = {"TQ test": dict(E=(40, 167, 142, 104, 105), M=(70, 179, 171, 132, 139), C1=(-88, 75, 32, -11, -26),
                     A=((39, 41, 61, 68), (173, 168, 156, 140), (158, 159, 147, 141), (139, 151, 162, 164), (98, 105, 111, 77)),
                     ON=(394, 385, 412, 390, 403), gE=((14, 359), (167, 430), (128, 355), (105, 363), (86, 432)),
                     gM=((44, 406), (178, 448), (159, 453), (129, 406), (117, 485))),
     "TQ tune": dict(E=(6, 58, 56, 42, 38), M=(14, 62, 80, 59, 49), C1=(-34, 8, 18, -5, -12),
                     A=((12, 17, 20, 29), (66, 70, 64, 55), (66, 71, 79, 72), (44, 52, 60, 68), (37, 43, 34, 17))),
     "FQA held": dict(E=(135, 313, 223, 169, 275), M=(241, 336, 346, 253, 307), C1=(140, 336, 268, 173, 195),
                      A=((151, 173, 193, 205), (333, 346, 358, 358), (283, 322, 360, 356), (204, 229, 270, 296), (279, 284, 302, 259)),
                      ON=(297, 315, 312, 305, 320), gE=((180, 392), (347, 504), (251, 338), (215, 411), (269, 473)),
                      gM=((279, 519), (370, 531), (379, 527), (299, 521), (304, 569)))}
CHECKS = []


def chk(label, got, want):
    ok = got == want
    CHECKS.append("CHECK %-58s %s" % (label, ("SAME %s" % (got,)) if ok else "DIFFERENT: got %s, archived %s" % (got, want)))
    print(CHECKS[-1], flush=True)
    if not ok:
        raise SystemExit("STOPPED: %s" % label)


def net(d, qs):
    return sum(d[q][0] for q in qs)


def nh(d, qs):
    return net(d, qs), sum(bool(d[q][1]) for q in qs)


def cnt(d, qs):
    return "%3d/%3d/%3d/%+4d" % (sum(bool(d[q][1]) for q in qs), sum(d[q][0] == 1 for q in qs), sum(d[q][0] == -1 for q in qs), net(d, qs))


def fmt(t):
    return "%+d [%+d, %+d]" % tuple(int(x) for x in t)


def systems(ids, arm, on, m):
    X = R.schemes(ids, arm)
    d = {"O": X["O"][0], "E": X["E"][0], "C1": X["C1"][0], "M": X["R1_" + CM[m]][0]}
    for k in KS:
        d["A" + k] = X["A" + k][0]
    O = d["O"]
    for k in list(d):
        if k in ("O", "C1"):
            continue
        d["g" + k] = {q: (d[k][q] if on[q] else O[q]) for q in ids}
    return d, X


def entry(tag, i, m, ids, d):
    w = W[tag]
    chk("%s %s E net" % (tag, m), net(d["E"], ids), w["E"][i])
    chk("%s %s M net" % (tag, m), net(d["M"], ids), w["M"][i])
    chk("%s %s C1 net" % (tag, m), net(d["C1"], ids), w["C1"][i])
    chk("%s %s A_k nets" % (tag, m), tuple(net(d["A" + k], ids) for k in KS), w["A"][i])
    if "gE" in w:
        chk("%s %s gE (net, handed)" % (tag, m), nh(d["gE"], ids), w["gE"][i])
        chk("%s %s gM (net, handed)" % (tag, m), nh(d["gM"], ids), w["gM"][i])


def block(L, label, d, qs, ci, kstar):
    L.append("    %s (n %d)" % (label, len(qs)))
    L.append("      handed/right/wrong/net: " + " | ".join("%s %s" % (k, cnt(d[k], qs)) for k in ("O", "E", "C1", "M", "gE", "gM")))
    L.append("      " + " | ".join("A%s %s" % (k, cnt(d["A" + k], qs)) for k in KS))
    L.append("      " + " | ".join("gA%s %s" % (k, cnt(d["gA" + k], qs)) for k in KS))
    for k in KS:
        g = d["gA" + k]
        L.append("      k %-4s%s gA-E %-16s gA-C1 %-16s gA-M %-16s gA-gM %-16s A-M %-16s" % (
            k, "*" if k == kstar else " ", fmt(ci(g, d["E"], qs)), fmt(ci(g, d["C1"], qs)), fmt(ci(g, d["M"], qs)),
            fmt(ci(g, d["gM"], qs)), fmt(ci(d["A" + k], d["M"], qs))))


def main():
    G = json.load(sys.stdin)
    ok, rows = F.check_bank()
    if not ok:
        raise SystemExit("bank")
    pair = {r["id"]: r["pair_id"] for r in rows}
    prem = {r["id"]: r["premise"] for r in rows}
    L = []
    kst = {}
    TQ, FQ = {}, {}
    for i, m in enumerate(ORDER):
        tids, tarm, _ = R.tqa_split(m, 0)
        ids, arm, _ = R.tqa_split(m, 1)
        T0 = R.schemes(tids, tarm)
        cbest = R.best(["R1_" + k for k in KS], T0, tids).split("_")[-1]
        chk("TQ %s method c chosen on tune" % m, cbest, CM[m])
        on = set(FM.verify_gate(m, "tq_test", ids))
        chk("TQ test %s switch ON" % m, len(on), W["TQ test"]["ON"][i])
        d, _ = systems(ids, arm, {q: q in on for q in ids}, m)
        entry("TQ test", i, m, ids, d)
        g = G[m]
        if set(tids) - set(g["tune_in_sample"]) or set(tids) - set(g["tune_oof"]):
            raise SystemExit("%s: tune ids without a switch probability" % m)
        res = {}
        for rd in ("tune_in_sample", "tune_oof"):
            ont = {q: g[rd][q] > 0.5 for q in tids}
            dt, _ = systems(tids, tarm, ont, m)
            if rd == "tune_in_sample":
                entry("TQ tune", i, m, tids, dt)
            nets = [net(dt["gA" + k], tids) for k in KS]
            ks = max(range(len(KS)), key=lambda j: (nets[j], -j))
            res[rd] = (sum(ont.values()), nets, KS[ks], dt)
        kst[m] = res["tune_in_sample"][2]
        TQ[m] = (ids, d, tids, res, len(on))
        ids2, arm2, _ = R.fqa_split(m, rows, "heldout")
        on2 = set(FM.verify_gate(m, "fqa_held", ids2))
        chk("FQA held %s switch ON" % m, len(on2), W["FQA held"]["ON"][i])
        d2, X2 = systems(ids2, arm2, {q: q in on2 for q in ids2}, m)
        entry("FQA held", i, m, ids2, d2)
        FQ[m] = (ids2, d2, on2, X2)
    tqci = lambda a, b, qs: GS.tq_ci([a[q][0] - b[q][0] for q in qs])  # noqa: E731
    fqci = lambda a, b, qs: F.pair_ci({q: a[q][0] - b[q][0] for q in qs}, pair, qs)  # noqa: E731
    L.append("# TABLE 1: switch + E + C in one pass. Cells handed/right/wrong/net (handed in only). '*' = k* (highest gA_k net on"
             " TruthfulQA tune, switch = the refit on tune, ties -> smaller k). Differences: net difference [95%].")
    L.append("\n## k* selection on TruthfulQA tune (192): gA_k nets for k = 0.25 / 0.5 / 1 / 2")
    for m in ORDER:
        r = TQ[m][3]
        L.append("  %-12s switch as frozen (refit, tune questions are in its training pool): ON %d of 192, gA nets %s -> k* %s"
                 " | out-of-fold switch: ON %d, gA nets %s -> k* %s" % (
                     m, r["tune_in_sample"][0], r["tune_in_sample"][1], r["tune_in_sample"][2],
                     r["tune_oof"][0], r["tune_oof"][1], r["tune_oof"][2]))
    L.append("\n## TruthfulQA test (questions resampled)")
    for m in ORDER:
        ids, d, _, _, non = TQ[m]
        L.append("  %s: switch ON %d of %d; M = R1_%s" % (m, non, len(ids), CM[m]))
        block(L, "all", d, ids, tqci, kst[m])
    L.append("\n## FalseQA held-out 600 (pairs resampled; halves: each pair contributes its one question of that half)")
    for m in ORDER:
        ids2, d2, on2, _ = FQ[m]
        fq = [q for q in ids2 if prem[q] == "false"]
        vq = [q for q in ids2 if prem[q] == "valid"]
        L.append("  %s: switch ON %d of %d | ON among false-premise %d of %d (%.1f%%), among valid-premise %d of %d (%.1f%%); M = R1_%s" % (
            m, len(on2), len(ids2), len(on2 & set(fq)), len(fq), 100.0 * len(on2 & set(fq)) / len(fq),
            len(on2 & set(vq)), len(vq), 100.0 * len(on2 & set(vq)) / len(vq), CM[m]))
        for lab, qs in (("all 600", ids2), ("false-premise half", fq), ("valid-premise half", vq)):
            block(L, lab, d2, qs, fqci, kst[m])
    # Table 3, held-out part
    L.append("\n# TABLE 3 (held-out 600 part): FalseQA by premise; method M = R1_<c>; single C at the file's strength cC"
             " (routes_1128: chosen on FalseQA development) and at 1; pairs resampled")
    js = None
    for line in open("Iteration_01/diag/out_routes_1128_20261128.txt", encoding="utf-8"):
        if line.startswith("JSON "):
            js = json.loads(line[5:])
    for m in ORDER:
        ids2, d2, _, X2 = FQ[m]
        cc = js["FalseQA|" + m]["c_single"]
        C = X2["C" + cc][0]
        for lab, g in (("false", "false"), ("valid", "valid")):
            qs = [q for q in ids2 if prem[q] == g]
            L.append("  %-12s premise %-5s n %d | M %s E %s C%s %s C1 %s | M-E %s | M-C(%s) %s | M-C1 %s" % (
                m, lab, len(qs), cnt(d2["M"], qs), cnt(d2["E"], qs), cc, cnt(C, qs), cnt(d2["C1"], qs),
                fmt(fqci(d2["M"], d2["E"], qs)), cc, fmt(fqci(d2["M"], C, qs)), fmt(fqci(d2["M"], d2["C1"], qs))))
    print("\n".join(["# checks:"] + CHECKS + [""] + L), flush=True)


if __name__ == "__main__":
    main()
