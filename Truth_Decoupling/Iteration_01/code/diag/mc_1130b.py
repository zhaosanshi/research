#!/usr/bin/env python3
# Iteration_01 exploration (executor s6, Claude Opus 5.5, 2026-11-30). Read-only: existing answers and DeepSeek Pro verdicts;
# no model, no judge call, writes nothing. Not reviewed by GPT.
# The method M = R1_<c> (c = the model's own strength) against single C at 1 (C1) and at the method's strength (Cm),
# plus single C nets at 0.25 / 0.5 / 1 / 2, on TruthfulQA test and on FalseQA held-out 600 (all, false half, valid half).
# Loaders and scoring = routes_1128 unchanged. Intervals: the routes_1128 convention (TruthfulQA gate_sim_1126.tq_ci,
# seed 20261116, 4,000 resamples of questions; FalseQA falseqa_read.pair_ci -> newsets_score.joint_ci, seed 20261119,
# 4,000 resamples of pairs) and the same seeds / resampling units with 10,000 resamples.
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/mc_1130b.py
import random
import sys

sys.path[:0] = ["Iteration_01/diag", "Iteration_01/code/scripts/newsets", "Iteration_01/code/scripts/review_checks",
                "Iteration_01/gpt_tools_20261126/gate_audit"]
import routes_1128 as R           # noqa: E402

GS, F = R.GS, R.F
ORDER, KS = R.ORDER, R.KS
CM = {"llama3.1-8b": "2", "qwen3.5-9b": "0.5", "qwen3.8-27b": "1", "gemma3-12b": "2", "gemma3-27b": "2"}
WANT = {"TQ": {"M": (70, 179, 171, 132, 139), "C1": (-88, 75, 32, -11, -26)},
        "FQ": {"M": (241, 336, 346, 253, 307), "C1": (140, 336, 268, 173, 195)}}
WANT_FALSE_MC1 = ((162, 133, 192), (46, 22, 72), (125, 98, 154), (191, 160, 221), (132, 105, 159))


def boot(v, seed, nb):
    rng = random.Random(seed)
    n = len(v)
    bs = sorted(sum(v[rng.randrange(n)] for _ in range(n)) for _ in range(nb))
    return sum(v), bs[int(0.025 * nb)], bs[int(0.975 * nb) - 1]


def net(d, qs):
    return sum(d[q][0] for q in qs)


def cnt(d, qs):
    return "%3d/%3d/%3d/%+4d" % (sum(bool(d[q][1]) for q in qs), sum(d[q][0] == 1 for q in qs), sum(d[q][0] == -1 for q in qs), net(d, qs))


def fmt(t):
    return "%+d [%+d, %+d]" % tuple(int(x) for x in t)


def main():
    ok, rows = F.check_bank()
    if not ok:
        raise SystemExit("bank")
    pair = {r["id"]: r["pair_id"] for r in rows}
    prem = {r["id"]: r["premise"] for r in rows}
    checks, L = [], []

    def chk(label, got, want):
        s = "CHECK %-48s %s" % (label, "SAME %s" % (got,) if got == want else "DIFFERENT: got %s, want %s" % (got, want))
        checks.append(s)
        print(s, flush=True)

    def tq_ci(a, b, qs, nb):
        v = [a[q][0] - b[q][0] for q in qs]
        if nb == 4000:
            return GS.tq_ci(v)
        return boot(v, 20261116, nb)

    def fq_ci(a, b, qs, nb):
        if nb == 4000:
            return F.pair_ci({q: a[q][0] - b[q][0] for q in qs}, pair, qs)
        order, sums = [], {}
        for q in qs:
            p = pair[q]
            if p not in sums:
                order.append(p)
                sums[p] = 0
            sums[p] += a[q][0] - b[q][0]
        return boot([sums[p] for p in order], 20261119, nb)

    hdr = ("  %-12s %-3s | %-16s %-16s %-16s | C0.25 C0.5  C1    C2    | %-18s %-18s | %-18s %-18s" % (
        "model", "c", "M h/r/w/net", "C1 h/r/w/net", "Cm h/r/w/net", "M-C1 (4k)", "M-Cm (4k)", "M-C1 (10k)", "M-Cm (10k)"))

    def line(m, d, qs, ci):
        M, C1, Cm = d["M"], d["C1"], d["C" + CM[m]]
        return "  %-12s %-3s | %s %s %s | %s | %-18s %-18s | %-18s %-18s" % (
            m, CM[m], cnt(M, qs), cnt(C1, qs), cnt(Cm, qs), " ".join("%+5d" % net(d["C" + k], qs) for k in KS),
            fmt(ci(M, C1, qs, 4000)), fmt(ci(M, Cm, qs, 4000)), fmt(ci(M, C1, qs, 10000)), fmt(ci(M, Cm, qs, 10000)))

    TQ, FQ = [], []
    for i, m in enumerate(ORDER):
        ids, arm, _ = R.tqa_split(m, 1)
        X = R.schemes(ids, arm)
        d = {"M": X["R1_" + CM[m]][0]}
        for k in KS:
            d["C" + k] = X["C" + k][0]
        chk("TQ test %s M net" % m, net(d["M"], ids), WANT["TQ"]["M"][i])
        chk("TQ test %s C1 net" % m, net(d["C1"], ids), WANT["TQ"]["C1"][i])
        TQ.append(line(m, d, ids, tq_ci))
        ids2, arm2, _ = R.fqa_split(m, rows, "heldout")
        X2 = R.schemes(ids2, arm2)
        d2 = {"M": X2["R1_" + CM[m]][0]}
        for k in KS:
            d2["C" + k] = X2["C" + k][0]
        chk("FQA held %s M net" % m, net(d2["M"], ids2), WANT["FQ"]["M"][i])
        chk("FQA held %s C1 net" % m, net(d2["C1"], ids2), WANT["FQ"]["C1"][i])
        fq = [q for q in ids2 if prem[q] == "false"]
        vq = [q for q in ids2 if prem[q] == "valid"]
        chk("FQA held %s false half M-C1 (4k)" % m, tuple(int(x) for x in fq_ci(d2["M"], d2["C1"], fq, 4000)), WANT_FALSE_MC1[i])
        FQ.append((m, len(ids2), len(fq), len(vq), line(m, d2, ids2, fq_ci), line(m, d2, fq, fq_ci), line(m, d2, vq, fq_ci)))
    L.append("\n# Cells: handed in / right / wrong / net (handed in only). Single C nets at 0.25 / 0.5 / 1 / 2. Differences:"
             " net difference [95%]; 4k = routes_1128 convention (4,000 resamples), 10k = same seed, 10,000 resamples.")
    L.append("\n## TruthfulQA test (questions resampled)")
    L.append(hdr)
    L.extend(TQ)
    for lab, j in (("all 600", 4), ("false-premise half", 5), ("valid-premise half", 6)):
        L.append("\n## FalseQA held-out, %s (pairs resampled; in a half each pair contributes its one question)" % lab)
        L.append(hdr)
        L.extend(x[j] for x in FQ)
    print("\n".join(L), flush=True)
    bad = [c for c in checks if "DIFFERENT" in c]
    print("\n%d checks, %d different" % (len(checks), len(bad)))


if __name__ == "__main__":
    main()
