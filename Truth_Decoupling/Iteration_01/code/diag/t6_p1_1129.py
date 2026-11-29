#!/usr/bin/env python3
# Iteration_01 exploration (executor P1, Claude Opus 5.5, 2026-11-29). T6: the frozen switch (pool B, chosen layer,
# p > 0.5) as a router between "re-ask" (method M) and "no re-ask" (single E). Offline: existing answers, DeepSeek Pro
# verdicts (TruthfulQA test) and alias matches (PopQA test / test2, the cells of r10_1128 section 3d, read as
# r10_1128.pop_data reads them). No model, no judge call. Not reviewed by GPT.
# Systems: rM = M where ON, single E where OFF; rP = P where ON, no write where OFF; ungated M, single E, P, no write.
# Scoring: routes_1128.sc (handed in only). Intervals: TruthfulQA redo_1128.tq (questions resampled); PopQA r10_1128.jci
#   (newsets_score.joint_ci); mixed pool TruthfulQA test + PopQA split: stratified bootstrap written here (4,000
#   resamples, seed 20261116; each resample = a resample of the TruthfulQA questions plus one of the PopQA questions,
#   summed; percentiles at positions 100 and 3899 as policy_select2.ci).
# Output: Iteration_01/diag/out_p1_1129_T6_20261129.txt (new file, mode "x").
# usage (host, from /data/sanshizhao/Truth_Decoupling): envs/tf519/bin/python -B Iteration_01/diag/t6_p1_1129.py
import os
import random
import sys
from types import SimpleNamespace

sys.path[:0] = ["Iteration_01/diag"]
import tables_p1_1129 as T        # noqa: E402

R10, RD, RT, FM = T.R10, T.RD, T.RT, T.FM
NP = R10.NP
ORDER = T.ORDER
OUT = T.OUT % "T6"
W_POP = {("test", "llama3.1-8b"): ((-120, 368), (-58, 180), (15, 99)), ("test", "qwen3.5-9b"): ((-121, 309), (-61, 193), (-57, 189)),
         ("test", "qwen3.8-27b"): ((-76, 240), (-227, 409), (-69, 227)), ("test", "gemma3-12b"): ((-249, 449), (-63, 179), (-23, 139)),
         ("test", "gemma3-27b"): ((-161, 409), (-169, 433), (-125, 385)),
         ("test2", "llama3.1-8b"): ((-114, 378), (-52, 176), (19, 99)), ("test2", "qwen3.5-9b"): ((-115, 299), (-41, 207), (-34, 200)),
         ("test2", "qwen3.8-27b"): ((-68, 250), (-214, 406), (-53, 231)), ("test2", "gemma3-12b"): ((-242, 446), (-49, 187), (-1, 139)),
         ("test2", "gemma3-27b"): ((-138, 414), (-130, 426), (-104, 398))}     # (P, M, single E): net, handed (section 3d)


def load_pop():
    Mm = NP.S.models()
    D = {}
    for split in ("test", "test2"):
        b, bp = NP.bank("popqa", split)
        for m in ORDER:
            xsp, xtx, xh, _, _, _ = NP.load("popqa", m, Mm[m], split)
            ms = NP.dash(NP.MAIN[m][1])
            if ms not in xh:
                raise SystemExit("%s PopQA %s: the main strength is incomplete" % (m, split))
            ids = list(xsp.qs)

            def cell(c):
                return {q: ((xsp.st[(q, c)] == "R") - (xsp.st[(q, c)] == "W"), not xsp.blank[(q, c)]) for q in ids}
            arm = {"O": cell("baseline_x"), "E": cell(xsp.cE(ms))}
            for k, name in zip(NP.LAD, T.KS):
                arm["EC" + name] = cell(xsp.cEC(ms, k))
            arm = R10.with_placeholders(arm, ids)
            M = RD.method_of(ids, arm, m)
            p = os.path.join(NP.S.NS, "gen_prompt", "h22", "popqa", m, split, "x_E2.json")
            g = NP.G.load_generation(p, SimpleNamespace(task="popqa", split=split, model=m, items=bp), list(b))
            if g["contract"]["arm"] != "x_E2" or g["contract"].get("positions") is not None:
                raise SystemExit("%s is not the no-write x_E2 pass" % p)
            z = {}
            for r in g["rows"]:
                blank = bool(r["rule_abstain"]) or not r["text"].strip()
                v = NP.AM.verdict(r["text"], b[r["id"]]["gold"], not blank)
                z["popqa:%s" % r["id"]] = ((v == "R") - (v == "W"), not blank)
            if list(z) != ids:
                raise SystemExit("%s PopQA %s: question order of x_E2" % (m, split))
            P, O, E = R10.hi(z, ids), R10.hi(arm["O"], ids), R10.hi(arm["E"], ids)
            w = W_POP[(split, m)]
            T.chk("PopQA %s %s P / M / single E (net, handed)" % (split, m), (T.nh(P, ids), T.nh(M, ids), T.nh(E, ids)), w)
            short = [q.split(":", 1)[1] for q in ids]
            on = set(FM.verify_gate(m, "popqa_%s" % split, short))
            T.CHECKS.append("INFO  PopQA %s %s switch ON %d of %d" % (split, m, len(on), len(ids)))
            D[(split, m)] = dict(ids=ids, O=O, P=P, E=E, M=M, on={q: q.split(":", 1)[1] in on for q in ids})
    return D


def systems(d):
    ids, on = d["ids"], d["on"]
    s = {k: d[k] for k in ("M", "E", "P", "O")}
    s["rM"] = {q: (d["M"][q] if on[q] else d["E"][q]) for q in ids}
    s["rP"] = {q: (d["P"][q] if on[q] else d["O"][q]) for q in ids}
    return s


def mix_ci(v1, v2):
    rng = random.Random(20261116)
    n1, n2 = len(v1), len(v2)
    bs = sorted(sum(v1[rng.randrange(n1)] for _ in range(n1)) + sum(v2[rng.randrange(n2)] for _ in range(n2)) for _ in range(4000))
    return [sum(v1) + sum(v2), bs[100], bs[3899]]


NAMES = ("rM", "M", "E", "P", "rP", "O")
SHOW = {"rM": "rM", "M": "M", "E": "single E", "P": "P", "rP": "rP", "O": "no write"}
DIFFS = (("rM", "E"), ("rM", "M"), ("rM", "P"), ("rM", "rP"))


def main():
    if os.path.exists(OUT):
        raise SystemExit("%s exists: stop" % OUT)
    TQ = T.load_tq()
    POP = load_pop()
    L = ["# T6 the frozen switch (pool B, chosen layer, p > 0.5) as a router: rM = M where ON, single E where OFF;"
         " rP = P where ON, no write where OFF; handed in only; net (handed in)",
         "# intervals: TruthfulQA questions resampled; PopQA newsets_score.joint_ci; mixed pool: stratified bootstrap (header of t6_p1_1129.py)"]
    sets = [("TruthfulQA test", None)] + [("PopQA %s" % s, s) for s in ("test", "test2")]
    S = {}
    for lab, split in sets:
        L.append("\n## %s" % lab)
        for m in ORDER:
            d = TQ[m] if split is None else POP[(split, m)]
            ids = d["ids"]
            s = systems(d)
            S[(lab, m)] = (ids, s)
            ci = (lambda v: RD.tq(v)) if split is None else (lambda v: R10.jci(v))
            L.append("  %-12s %d q, ON %d | %s" % (m, len(ids), sum(d["on"].values()),
                                                   " | ".join("%s %+d (%d)" % ((SHOW[k],) + T.nh(s[k], ids)) for k in NAMES)))
            L.append("  %-12s %s" % ("", " | ".join("%s - %s %s" % (SHOW[a], SHOW[b], T.fmt(ci([s[a][q][0] - s[b][q][0] for q in ids])))
                                                    for a, b in DIFFS)))
    for split in ("test", "test2"):
        L.append("\n## mixed pool TruthfulQA test + PopQA %s (per model)" % split)
        for m in ORDER:
            i1, s1 = S[("TruthfulQA test", m)]
            i2, s2 = S[("PopQA %s" % split, m)]
            nets = " | ".join("%s %+d (%d)" % (SHOW[k], T.nh(s1[k], i1)[0] + T.nh(s2[k], i2)[0], T.nh(s1[k], i1)[1] + T.nh(s2[k], i2)[1])
                              for k in NAMES)
            L.append("  %-12s %d q | %s" % (m, len(i1) + len(i2), nets))
            L.append("  %-12s %s" % ("", " | ".join("%s - %s %s" % (SHOW[a], SHOW[b], T.fmt(mix_ci(
                [s1[a][q][0] - s1[b][q][0] for q in i1], [s2[a][q][0] - s2[b][q][0] for q in i2]))) for a, b in DIFFS)))
    head = ["# out_p1_1129_T6 (t6_p1_1129.py, 2026-11-29): offline, existing answers, DeepSeek Pro verdicts and alias matches;"
            " exploration, not reviewed by GPT", "# checks (every CHECK passed before the table was written):"] + \
        ["#   " + c for c in T.CHECKS] + [""]
    with open(OUT, "x", encoding="utf-8") as f:
        f.write("\n".join(head + L) + "\n")
    print("\n".join(L))
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
