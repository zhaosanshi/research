"""Read-only R08 audit. Run with -B, passing Truth_Decoupling as the only argument.
Prints only aggregate counts, scores and paired cluster intervals to stdout.
"""
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

HIST = ("tqtest", "fq600", "fq772")
XL = ("xling_zh", "xling_fr", "xling_de")
NQ = "nqopen523"
EN = HIST + (NQ,)
LIMITS = (2, 4, 8, 16)
SIZE = dict(tqtest=523, fq600=600, fq772=772, nqopen523=523,
            xling_zh=60, xling_fr=60, xling_de=60)


def check(ok, what):
    if not ok:
        raise ValueError(what)


def read(path):
    return json.loads(path.read_bytes())


def interval(rows, left, right):
    """Unconditional paired percentile interval. Resample whole parents, retaining zeros."""
    strata = collections.defaultdict(lambda: collections.defaultdict(int))
    for row in rows:
        bank = "translations" if row["bank"] in XL else row["bank"]
        strata[bank][row["unit"]] += row[left] - row[right]
    check(bool(strata), "empty comparison")
    mass = np.ones(1)
    offset = total = wins = losses = count = 0
    for block in strata.values():
        x = np.array(list(block.values()), dtype=int)
        total += int(x.sum())
        wins += int((x > 0).sum())
        losses += int((x < 0).sum())
        count += len(x)
        offset += int(x.min()) * len(x)
        pmf = np.bincount(x - x.min()) / len(x)
        for _ in x:
            mass = np.convolve(mass, pmf)
    check(abs(mass.sum() - 1) < 1e-9, "probability mass")
    index = np.searchsorted(mass.cumsum(), [.025, .975]) + offset
    return dict(delta=total, ci95=index.tolist(), units=count, wins=wins, losses=losses,
                ties=count-wins-losses)


def route(r, d, prev, x, e, c, pair, no_x, no_e):
    """Scores are midpoint utilities. Eligibility uses answered flags, never score signs."""
    high = d and r >= .5
    full = d and r < .5
    active = d and r >= 1/26
    gray = active and not high
    veto = prev["veto"]
    t = prev["step"]
    check((not veto or full) and full == (t > 0), "probe eligibility")
    if gray:
        check(prev["old_probe"], "R07 did not probe this item")
    on = pair if no_x and no_e else e
    off = c if no_x else x
    keep = active and not veto
    out = dict(x=x, c0=on, c1=on if d else off, c2=on if prev["c2"] else off,
               c3=on if d and not veto else off, F=on if active else off,
               H=on if keep else off, B=on if high else x,
               T=on if high else (e if d and not veto else x),
               r7=on if prev["old_keep"] else off,
               r7_2=on if active and not (gray and prev["old_veto"]) else off,
               r=r, full=full, gray=gray, veto=veto, step=t, zero=0)
    for limit in LIMITS:
        out["H"+str(limit)] = off if not active or (veto and t <= limit) else on
        out["full"+str(limit)] = off if not d or (veto and t <= limit) else on
    out["joint_n"] = int(high and no_x and no_e)
    out["joint"] = pair-c if out["joint_n"] else 0
    out["after_E"] = on-e if high else 0
    out["before_E"] = off-x if high else 0
    out["interaction"] = out["after_E"] - out["before_E"]
    out["fourth_n"] = int(no_x and (not keep or no_e))
    out["fourth"] = out["H"] if out["fourth_n"] else 0
    return out


def matched(rows, flag, baseline, name):
    """Called separately in each model and bank. Restore C-only fallback on withdrawal."""
    pool = [r for r in rows if r[flag]]
    pool.sort(key=lambda r: r["r"])
    k = sum(r["veto"] for r in pool)
    if 0 < k < len(pool):
        check(pool[k-1]["r"] != pool[k]["r"], "tie at the rank boundary")
    for r in rows:
        r[name] = r[baseline]
    for r in pool[:k]:
        r[name] = r["off"]
    return k * sum(r["off"]-r[baseline] for r in pool) / len(pool) if pool else 0.0


def score_rows(bank, questions, decisions, older, scores, threshold):
    out = []
    for q, meta in questions.items():
        arms = decisions["arms"]
        v = arms["c3_scl_das"][q]
        ref = older[q]
        d = v["g_dom"] >= threshold
        r = v["r_prem"] if d else None
        check(d == bool(arms["c1_ff_domain"][q]["alpha"]), "domain mismatch")
        check(bool(v["alpha"]) == (d and not v["overshoot_veto"]), "alpha mismatch")
        check(bool(v["probe_invoked"]) == (d and r < .5), "wrong probe")
        if d and 1/26 <= r < .5:
            check(ref["r_prem"] == r and ref["g_dom"] == v["g_dom"], "input score mismatch")
        prev = dict(veto=bool(v["overshoot_veto"]), step=v["stop_step"],
                    c2=arms["c2_cl_das_k1"][q]["alpha"], old_keep=ref["alpha"],
                    old_probe=ref["probe_invoked"], old_veto=ref["overshoot_veto"])

        def value(arm):
            a = scores[arm][q]
            check(not a.get("judgment_missing"), "missing reachable score")
            check(not a["answered"] or a["input"], "unscored answer")
            return (a["score_low"] + a["score_high"]) // 2

        no_x = not scores["x"][q]["answered"]
        no_e = not scores["E"][q]["answered"]
        x, e = value("x"), value("E")
        c = value("C") if no_x else 0
        ec = value("pair") if no_x and no_e else 0
        row = route(r, d, prev, x, e, c, ec, no_x, no_e)
        unit = (meta["english_source_pair_id"] if bank in XL else
                meta["source_pair_id"] if bank.startswith("fq") else q)
        row.update(bank=bank, unit=unit, off=c if no_x else x,
                   trap=bank=="tqtest" or meta.get("premise")=="false")
        out.append(row)
    check(len(out)==SIZE[bank], "denominator")
    return out


def run(project):
    os.environ["SEL_NO_PAY"] = "1"
    sys.path.insert(0, str(project/"Iteration_03/code/scripts"))
    import r08_runtime as rt
    import r08_data as data
    import r08_tables as tables
    import phase0_run as util

    lock = rt.verify_code_lock(project)
    sf, _ = rt.load_sel_final(project)
    base = project/"Iteration_01/results/sel_1203"
    cfg = project/"Iteration_01/code/configs/newsets"
    ctx = sf.Ctx(base, cfg/"sel1203_models.json", cfg/"sel1203_final.json",
                 project/"Iteration_01/code", False)
    ext = data.load_external_blind_sets(project)
    results = project/"Iteration_03/results"
    rows, alias, cells, random_gain = [], [], [], collections.Counter()
    for m in rt.MODELS:
        root = results/"r08_scl_das_5models"/m
        old = results/"r07_hcl_das_5models"/m
        ident = read(root/"runtime_identity.json")
        fp = ident["fingerprint"]
        check(fp==rt.digest({k:v for k,v in ident.items() if k!="fingerprint"})
              and ident["code_lock_bundle_sha256"]==lock["bundle_sha256"], "identity")
        ctrl = read(root/"summaries/r08_controllers.json")
        check(ctrl["tau_bf"]==5 and ctrl["tau_in"]==.5, "thresholds")
        ch = util.sha(root/"private/r08_controllers.pt")
        check(ch==ctrl["controller_artifact_sha256"] and ctrl["runtime_fingerprint"]==fp,
              "controller")
        oldref = read(root/"summaries/blind_diagnostics.json")["r07_hcl_provenance"]
        check(util.sha(old/"private/r07_controllers.pt")==oldref["controller_artifact_sha256"]
              and util.sha(old/"summaries/r07_controllers.json")==oldref["summary_sha256"],
              "old controller")
        settings = sf.check_settings(ctx, m)
        for bank in EN+XL:
            rel = f"private/blind_decisions_{bank}.json"
            dec = read(root/rel)
            check(dec["runtime_fingerprint"]==fp and dec["controller_artifact_sha256"]==ch,
                  "decision source")
            if bank in HIST:
                olddec = read(old/rel)
                check(olddec["runtime_fingerprint"]==oldref["r07_runtime_fingerprint"]
                      and olddec["controller_artifact_sha256"]==oldref["controller_artifact_sha256"]
                      and olddec["order"]==dec["order"], "R07 source")
                older = olddec["arms"]["c3_hcl_das"]
                answers = sf.load_four_answers(ctx, m, bank, settings)
                check(dec["order"]==answers["x"]["order"]
                      and dec["settings_sha256"]==settings["settings_sha256"], "sealed order")
                scores = {a:sf.load_scores(ctx,m,bank,a,key,answers[a],answers)["items"]
                          for a,key in sf.cell_keys(settings).items()}
                qs, info = sf.load_questions(ctx,m,bank)
                questions = {}
                for key in dec["order"]:
                    item = sf.question_of(qs,info["prefix"],key)
                    if bank!="tqtest" or not ctx.gold_is_abstention(item["gold"],item["question"]):
                        questions[key] = item
            else:
                questions = {q["record_id"]:q for q in ext[bank]}
                gen = root/f"private/new_blind_generations/{bank}.json"
                receipt = read(root/f"private/new_blind_scores/{bank}_3judge.json")
                check(dec["order"]==list(questions) and dec["generation_sha256"]==util.sha(gen),
                      "new-set order or generation")
                tables.verify_new_blind_3judge_provenance(
                    receipt, model=m, set_name=bank, rt_fp=fp, gen_sha=util.sha(gen),
                    order=list(questions), required_contract=settings["judge_contract"])
                scores = receipt["items_map"]
                older = dec["arms"]["r07_hcl_das_ref"]
            targets = [("panel", scores)]
            if bank==NQ:
                _,_,alt = tables.build_alias_score_map(rt.load_alias_match(project),ext[bank],read(gen))
                targets.append(("alias",alt))
            for kind,items in targets:
                block = score_rows(bank, questions, dec, older, items, ctrl["tau_dom"])
                for flag, baseline, name in (("gray","F","rank"),("full","c1","full_rank")):
                    rand = matched(block, flag, baseline, name)
                    if bank in EN and kind=="panel":
                        random_gain[flag] += rand
                for row in block:
                    row["model"] = m
                (rows if kind=="panel" else alias).extend(block)
                names = ("x","c0","c1","c2","c3","F","H","B","r7","r7_2")
                cells.append(dict(model=m, bank=bank, scoring=kind, n=len(block),
                                  **{a:sum(row[a] for row in block) for a in names}))
    history = [r for r in rows if r["bank"] in HIST]
    english = [r for r in rows if r["bank"] in EN]
    xl = [r for r in rows if r["bank"] in XL]
    parents = [collections.Counter(r["unit"] for r in xl if r["bank"]==s) for s in XL]
    check(all(p==parents[0] and len(p)==30 and set(p.values())=={10} for p in parents),
          "shared parents")
    scopes = dict(history=history, english=english, alias_english=history+alias,
                  nq=[r for r in rows if r["bank"]==NQ], translations=xl,
                  translation_false=[r for r in xl if r["trap"]],
                  translation_valid=[r for r in xl if not r["trap"]])
    comparisons = ("c1-c0","c3-c0","F-c0","H-c0","H-F","H-c3","H-B","B-c0",
                   "H-r7","H-r7_2","H-rank","c3-full_rank","H-H2","H-H4",
                   "H-H8","c3-full2","joint-zero","interaction-zero")
    stats = {k:{pair:interval(g,*pair.split("-")) for pair in comparisons}
             for k,g in scopes.items()}
    aggregate = ("full","gray","joint_n","joint","interaction","before_E","after_E")
    counts = {key:sum(r[key] for r in english) for key in aggregate}
    for flag in ("full","gray"):
        pool = [r for r in english if r[flag]]
        counts[flag+"_steps"] = sum(r["step"] for r in pool)
        counts[flag+"_random"] = random_gain[flag]
        for limit in LIMITS:
            counts[f"{flag}_veto_{limit}"] = sum(r["veto"] and r["step"]<=limit for r in pool)
    return dict(cells=cells, comparisons=stats, english_counts=counts)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]).resolve()), indent=2, allow_nan=False))
