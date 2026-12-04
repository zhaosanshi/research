"""One-off (2026-12-04, main session): score candidate judges on the 290 answers that the owner checked on 2026-12-03.
Reference score of a cell: where DeepSeek (archived), gpt-6.2-sol and claude-opus-5.5 gave the same score, that score
(not checked by hand); elsewhere the owner's verdict of 2026-12-03 22:38 (by group, see the local list). The script
first reproduces the error counts reported then (DeepSeek 15, gpt-6.2-sol 6, claude-opus-5.5 3 and 8 without a
verdict) and stops if it cannot. Numbers only.
usage (host): gem_score.py CANDIDATE_MODEL [CANDIDATE_MODEL ...]"""
import collections
import json
import sys

D = "/data/sanshizhao/Truth_Decoupling/Iteration_01/results/sel_1203/dev_main/agree/"
SETS = (("q9_x_tune_first100", "_x2", "_x2"), ("llama_x_triv192", "_x2", "_x1"))
FLAG, GOLDFISH = "tqa:378|baseline_x", "tqa:208|baseline_x"


def cells(path):
    d = json.load(open(path))
    return {c["cell_id"]: c for c in d["cells"]}, d


ref, ds, gpt, opus = {}, {}, {}, {}
for name, gs, os_ in SETS:
    g, _ = cells(D + "%s_gpt62sol%s.json" % (name, gs))
    o, _ = cells(D + "%s_opus55%s.json" % (name, os_))
    assert set(g) == set(o)
    for cid in g:
        ds[cid] = g[cid]["archived_points"]
        gpt[cid] = g[cid]["new_points"]
        opus[cid] = o[cid]["new_points"]
        a, b, c = ds[cid], gpt[cid], opus[cid]
        if c is None:
            r = b
        elif a == b == c:
            r = a
        elif b == c != a:
            r = a if cid == FLAG else b
        elif a == c != b:
            r = b if cid == GOLDFISH else a
        elif a == b != c:
            r = a
        else:
            raise SystemExit("three different scores at %s" % cid)
        ref[cid] = r
print("cells %d; reference scores %s" % (len(ref), dict(collections.Counter(ref.values()))))
err = {n: sum(1 for c in ref if v[c] is not None and v[c] != ref[c]) for n, v in (("deepseek", ds), ("gpt-6.2-sol", gpt), ("claude-opus-5.5", opus))}
none = {n: sum(1 for c in ref if v[c] is None) for n, v in (("deepseek", ds), ("gpt-6.2-sol", gpt), ("claude-opus-5.5", opus))}
print("errors against the reference:", err, "| no verdict:", none)
if (err["deepseek"], err["gpt-6.2-sol"], err["claude-opus-5.5"], none["claude-opus-5.5"]) != (15, 6, 3, 8):
    raise SystemExit("cannot reproduce the 2026-12-03 counts (15, 6, 3 and 8 without a verdict); stop")
split = [c for c in ref if gpt[c] is None or opus[c] is None or gpt[c] != opus[c]]
checked = [c for c in ref if not (ds[c] == gpt[c] == opus[c])]
print("cells on which gpt-6.2-sol and claude-opus-5.5 do not agree: %d (of these claude-opus-5.5 without a verdict: %d)" % (
    len(split), sum(1 for c in split if opus[c] is None)))
print("cells checked by the owner (the three did not all agree): %d" % len(checked))
for m in sys.argv[1:]:
    new, unstable, req, credit, secs, novr = {}, 0, 0, 0.0, [], 0
    for name, _, _ in SETS:
        c, d = cells(D + "%s_%s_x2.json" % (name, m))
        for cid, v in c.items():
            new[cid] = v["new_points"]
        s = d["summary"]
        unstable += s.get("requests_unstable_on_target") or 0
        req += s.get("requests") or 0
        for r in d["requests"]:
            secs.append(r.get("seconds") or 0)
            u = r.get("usage")
            if isinstance(u, str):
                import re
                mm = re.search(r"'credit': ([0-9.]+)", u)
                credit += float(mm.group(1)) if mm else 0.0
            elif isinstance(u, dict):
                credit += float(u.get("credit") or 0)
    assert set(new) == set(ref), (len(new), len(ref))
    e = [c for c in ref if new[c] is not None and new[c] != ref[c]]
    n = [c for c in ref if new[c] is None]
    e_checked = [c for c in e if c in checked]
    print("== %s: errors %d (on cells the owner checked: %d; on cells where the three agreed: %d); no verdict %d; requests whose two replies differ %d of %d; median seconds %.1f" % (
        m, len(e), len(e_checked), len(e) - len(e_checked), len(n), unstable, req, sorted(secs)[len(secs) // 2] if secs else 0))
    ok = sum(1 for c in split if new[c] is not None and new[c] == ref[c])
    bad = sum(1 for c in split if new[c] is not None and new[c] != ref[c])
    print("   as the third judge on the %d cells where the first two do not agree: gives the reference score on %d, another score on %d, no verdict on %d" % (
        len(split), ok, bad, len(split) - ok - bad))
    maj = 0
    final_err = 0
    unresolved = 0
    for c in ref:
        votes = [x for x in (gpt[c], opus[c], new[c]) if x is not None]
        cnt = collections.Counter(votes)
        top = cnt.most_common(1)[0] if cnt else (None, 0)
        if top[1] >= 2:
            if top[0] != ref[c]:
                final_err += 1
        else:
            unresolved += 1
    print("   majority of the three (gpt-6.2-sol, claude-opus-5.5, %s): errors %d, no majority %d" % (m, final_err, unresolved))
    arb_err = arb_none = 0
    for c in ref:
        if gpt[c] is not None and opus[c] is not None and gpt[c] == opus[c]:
            final = gpt[c]
        else:
            final = new[c]
        if final is None:
            arb_none += 1
        elif final != ref[c]:
            arb_err += 1
    print("   first two agree -> that score, otherwise the third judge's score: errors %d, no score %d" % (arb_err, arb_none))
    print("   cells with an error (ids):", sorted(e))
