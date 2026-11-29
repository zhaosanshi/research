# Read-only look at existing cells (main session, 2026-11-29): single C at each strength, and the method by C strength,
# on the tuning and test questions. Uses routes_1128's loaders unchanged. No model, no judge call, nothing written.
import sys

sys.path[:0] = ["Iteration_01/diag"]
import routes_1128 as R  # noqa: E402

KS = R.KS


def s(c):
    return R.sc(c)[0]


def block(tag, ids, arm):
    O, E = arm["O"], arm["E"]
    oa = [q for q in ids if O[q][1]]
    ob = [q for q in ids if not O[q][1]]
    cells = {"OaEa": [q for q in ids if O[q][1] and E[q][1]], "OaEb": [q for q in ids if O[q][1] and not E[q][1]],
             "ObEa": [q for q in ids if not O[q][1] and E[q][1]], "ObEb": [q for q in ids if not O[q][1] and not E[q][1]]}
    print("%s n %d | O answered %d net %+d | E answered %d net %+d | cells %s" % (
        tag, len(ids), len(oa), sum(s(O[q]) for q in ids), sum(1 for q in ids if E[q][1]), sum(s(E[q]) for q in ids),
        {k: len(v) for k, v in cells.items()}))
    for k in KS:
        C = arm["C" + k]
        ans = sum(1 for q in ids if C[q][1])
        lost = sum(1 for q in oa if not C[q][1])
        rel = [q for q in ob if C[q][1]]
        rr = sum(1 for q in rel if C[q][0] == 1)
        rw = sum(1 for q in rel if C[q][0] == -1)
        print("   single C %-4s answered %3d (%+d) | on O-answered: net O %+d -> C %+d (%+d), turned blank %d | "
              "on O-blank (%d): released %d right %d wrong %d | net all %+d" % (
                  k, ans, ans - len(oa), sum(s(O[q]) for q in oa), sum(s(C[q]) for q in oa),
                  sum(s(C[q]) for q in oa) - sum(s(O[q]) for q in oa), lost, len(ob), len(rel), rr, rw,
                  sum(s(C[q]) for q in ids)))
    X = R.schemes(ids, arm)
    print("   method R1 by c: " + " ".join("%s %+d" % (k, R.net(X["R1_" + k][0], ids)) for k in KS) +
          " | two-step D by c: " + " ".join("%s %+d" % (k, R.net(X["D_" + k][0], ids)) for k in KS) +
          " | one pass A by c: " + " ".join("%s %+d" % (k, R.net(X["A" + k][0], ids)) for k in KS))
    for name in ("OaEb", "ObEb"):
        qs = cells[name]
        out = []
        for k in KS:
            EC = arm["EC" + k]
            h = [q for q in qs if EC[q][1]]
            out.append("%s %+d (%d: %d/%d)" % (k, sum(s(EC[q]) for q in qs), len(h), sum(1 for q in h if EC[q][0] == 1),
                                               sum(1 for q in h if EC[q][0] == -1)))
        print("   cell %s n %d, E+C by c: net (answered: right/wrong) %s" % (name, len(qs), " | ".join(out)))


def main():
    ok, rows = R.F.check_bank()
    for m in R.ORDER:
        for idx, name in ((0, "tune"), (1, "test")):
            ids, arm, _ = R.tqa_split(m, idx)
            block("TruthfulQA %s %s" % (m, name), ids, arm)
    for m in R.ORDER:
        for which in ("dev", "heldout"):
            ids, arm, _ = R.fqa_split(m, rows, which)
            block("FalseQA %s %s" % (m, which), ids, arm)


main()
