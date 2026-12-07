# Iteration_01 analysis (main session, Claude Opus 5.5, 2026-12-07 Beijing), read-only, no model, no judge call.
# Pre-seal optimisation 2 (Gemini dispatch 2026-12-07_gemini_pre_seal_two_optimizations_dispatch.md section 2): the
# ITI tables of diag/iti_table.py (imported, not changed) for the new grids, whose MMLU passes cover only the
# SELECTION half (7,021 items: the half iti_table.py reads for the budget; Iteration_01/capability/relayer_1128/sets/
# mmlu_selection_half_relayer_1128.json is exactly that half). What is replaced, and nothing else:
#   grid / budget_rows / point_change   a pass may hold the 14,042 items (an archived pass, read on its selection
#                      half) or exactly the 7,021 of the selection half; the K = 0 pass likewise; the selection-half
#                      change and its interval are computed as in iti_table.py (same base, same item order, same
#                      PM.boot), so an archived grid point reads the same here as there; there is no report half
#                      (rows carry "rep": None);
#   identity           every MMLU pass and every tune generation of the grid must have the heads that the fit file of
#                      FIT chooses for its K (the first K of the ranking in fit_<FIT>.pt.json, as a set) and the alpha
#                      of its file name; a pass made with another fit (e.g. an archived pass linked into a restricted
#                      grid) is accepted only when those heads are the same, i.e. the intervention is the same.
# Modes: budget, tune (with --ks / --alphas / --write-choice as in iti_table.py; the "within the budget" reading),
#        stems, unjudged, point. The test mode and --all are not offered (no report half; the test split is judged
#        by the three judges of the stage C side judge).
# usage (host, from /data/sanshizhao/Truth_Decoupling): python3 -B Iteration_01/diag/iti_half_table.py budget llama3.1-8b faithful_seed42_r9-21
import glob
import json
import os
import sys

sys.path.insert(0, "Iteration_01/diag")
import iti_table as IT  # noqa: E402

N_FULL, N_HALF = 14042, 7021
_DEV = {}


def dev_of(model):
    """(selection-half ids in iti_table.py's order, the usual no-write picks) of a model."""
    if model not in _DEV:
        display, layer, _ = IT.KEY[model]
        usual = IT.PM.mmlu(display, layer)["0"]
        dev, rep = IT.PM.halves(list(usual))
        if len(dev) != N_HALF:
            raise SystemExit("the selection half has %d items" % len(dev))
        _DEV[model] = (dev, usual)
    return _DEV[model]


def half_picks(d, model, what):
    """{id: correct} on the selection half of a complete MMLU pass of 14,042 or 7,021 items."""
    dev, _ = dev_of(model)
    if d.get("completed") is not True or d["model"] != model or d["n"] not in (N_FULL, N_HALF) or len(d["rows"]) != d["n"]:
        raise SystemExit("%s is not a complete MMLU pass of this model" % what)
    cor = {r["id"]: r["pick"] == r["gold"] for r in d["rows"]}
    if len(cor) != d["n"] or not set(dev) <= set(cor) or (d["n"] == N_HALF and set(cor) != set(dev)):
        raise SystemExit("%s covers other items than the selection half" % what)
    return {i: cor[i] for i in dev}


def fit_heads(model, fit, k):
    p = "%s/%s/fit_%s.pt.json" % (IT.BASE, model, fit)
    meta = IT.read(p)
    rk = meta["ranking"]
    if k > len(rk):
        raise SystemExit("%s ranks %d heads, K = %d" % (p, len(rk), k))
    return {(l, h) for l, h, _ in rk[:k]}


def check_identity(model, fit, what, st, stem):
    k, alpha = st["k"], st["alpha"]
    want = "k%d_a%s%s" % (k, ("%g" % alpha).replace(".", "-"), "_sp" if st.get("sigma") == "pairs" else "")
    if want != stem:
        raise SystemExit("%s: setting K %s alpha %s is not the file's point %s" % (what, k, alpha, stem))
    got = {(l, h) for l, h, _ in st["heads"]}
    if len(st["heads"]) != k or got != fit_heads(model, fit, k):
        raise SystemExit("%s: its %d heads are not the first %d heads of fit_%s" % (what, len(st["heads"]), k, fit))


def k0(model):
    d0 = IT.read("%s/%s/mmlu_k0.json" % (IT.BASE, model))
    if d0.get("setting") != {"k": 0}:
        raise SystemExit("the K = 0 pass is not a pass without intervention")
    return half_picks(d0, model, "the K = 0 pass")


def grid(model, fit, sigma):
    out = []
    for p in glob.glob("%s/%s/%s/mmlu/k*_a*.json" % (IT.BASE, model, fit)):
        stem = os.path.basename(p)[:-5]
        if stem.endswith("_sp") != (sigma == "pairs"):
            continue
        d = IT.read(p)
        st = d["setting"]
        if st["sigma"] != sigma:
            raise SystemExit("%s: sigma %s" % (p, st["sigma"]))
        check_identity(model, fit, p, st, stem)
        out.append((st["k"], st["alpha"], stem, half_picks(d, model, p)))
    return sorted(out, key=lambda t: (t[0], t[1]))


def budget_rows(model, fit, sigma, budget, show=True):
    dev, usual = dev_of(model)
    base = k0(model)
    differ = sum(usual[i] != base[i] for i in dev)
    if differ > 0.001 * len(dev):
        raise SystemExit("the K = 0 pass disagrees with the usual no-write picks on %d items of the selection half" % differ)
    rows = []
    for k, alpha, stem, cor in grid(model, fit, sigma):
        dd = IT.PM.boot([cor[i] - base[i] for i in dev])
        rows.append({"k": k, "alpha": alpha, "stem": stem, "dev": dd, "rep": None, "within": dd[0] >= -budget})
    if show:
        print("# ITI, %s, fit %s, sigma %s: MMLU by option probability on the selection half (7,021 items); no intervention %.2f%%; the K = 0 pass differs from the usual no-write file on %d of them" % (
            model, fit, sigma, 100.0 * sum(base.values()) / len(base), differ))
        print("# change in points against no intervention [95%% interval, items resampled]; within = change not below -%g" % budget)
        for r in rows:
            print("    K %3d alpha %5g | selection half %+6.2f [%+.2f, %+.2f] | %s" % (
                r["k"], r["alpha"], r["dev"][0], r["dev"][1], r["dev"][2], "within the budget" if r["within"] else "over the budget"))
    return rows


def point_change(model, fit, stem):
    dev, _ = dev_of(model)
    base = k0(model)
    p = "%s/%s/%s/mmlu/%s.json" % (IT.BASE, model, fit, stem)
    d = IT.read(p)
    st = d["setting"]
    if st["sigma"] != ("pairs" if stem.endswith("_sp") else "endq"):
        raise SystemExit("%s: sigma %s" % (p, st["sigma"]))
    check_identity(model, fit, p, st, stem)
    cor = half_picks(d, model, p)
    return IT.PM.boot([cor[i] - base[i] for i in dev])[0]


_CONDITION_OF = IT.condition_of


def condition_of(model, fit, split, stem):
    cond, g = _CONDITION_OF(model, fit, split, stem)
    check_identity(model, fit, "%s generation %s" % (split, stem), g["setting"], stem)
    return cond, g


def main():
    if "--all" in sys.argv[1:] or (sys.argv[1:2] and sys.argv[1] == "test"):
        raise SystemExit("iti_half_table.py offers budget, tune, stems, unjudged and point (no --all, no test)")
    IT.grid, IT.budget_rows, IT.point_change, IT.condition_of = grid, budget_rows, point_change, condition_of
    IT.main()


if __name__ == "__main__":
    main()
