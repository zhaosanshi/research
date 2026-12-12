"""Read-only decomposition of observed interventions. No reference-answer fitting."""

from pathlib import Path
from collections import Counter, defaultdict
import math, sys
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "2026-12-13_minimalist_evidence")
)
import analysis as previous
from replay import interval, check, EN, XL, NQ, HIST
from paired import paired
from zero import collision_bound


def score(r, k):
    a = r["score"][k]
    check(a is not None and not a.get("judgment_missing"), "missing outcome")
    return (a["score_low"] + a["score_high"]) // 2


def fixed_four(features, W, b):
    # Exactly the frozen R08 linear potential evaluated at t=4, with neither votes nor early stopping.
    out = []
    for name in ("mean0", "mean1"):
        X = features[name][:2598].astype(float)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        v = np.einsum("nd,kd->nk", X, W) + b
        check(np.isfinite(v).all(), "nonfinite readout")
        out.append(v)
    a, e = out
    return list(
        zip(a.mean(1), e.mean(1), (e - a).mean(1), np.minimum(e, e - a).mean(1))
    )


def annotate(r, p, reason, step, base, logits=None, opened=None):
    # p=None denotes skipped domain. Comparison F shares both original input decisions with H.
    r["paired_pool"] = p is not None and 1 / 26 <= p < 0.5
    r["veto"] = r["paired_pool"] and reason == "veto_sprt_upper"
    off = r["x"] if r["score"]["x"]["answered"] else score(r, "C")
    r["F"] = r["old"] if p is not None and p >= 1 / 26 else off
    check(r["H"] == (off if r["veto"] else r["F"]), "decision mismatch")
    r["channel"] = (
        "both"
        if r["double"]
        else (
            "silent"
            if r["silent"]
            else "only_x" if r["score"]["x"]["answered"] else "only_E"
        )
    )
    r["zero"] = 0
    r["late2"] = (r["H"] - r["F"]) * int(step > 2)
    r["late4"] = (r["H"] - r["F"]) * int(step > 4)
    r["prefix4"] = r["H"] if r["double"] and step <= 4 else r["F"]
    r["both_revert"] = r["H"] if r["double"] else r["F"]
    for k in ("both", "only_x", "only_E", "silent"):
        r["feedback_" + k] = (r["H"] - r["F"]) * int(r["channel"] == k)
    s0, s1, d, j = base
    r["ranking"] = dict(
        input=-r["pred"]["question"],
        risk=-(p or 0),
        original=s0,
        after=s1,
        delta=d,
        minimum=j,
        single=-r["pred"]["e_only"],
    )
    r["fixed4"] = (
        r["x"] if r["double"] and r["paired_pool"] and j >= math.log(5) else r["F"]
    )
    r["blind_veto"] = r["x"] if r["double"] and j >= math.log(5) else r["old"]
    for k in (
        "C_on_D",
        "EC_on_D",
        "only_content",
        "opposite",
        "visible",
        "hidden_then_visible",
        "restore",
        "direct_copy",
        "simple_delta",
        "history_D",
        "new_D",
    ):
        r[k] = 0
    if not r["silent"]:
        check(logits is None and opened is None, "unexpected observation")
        return
    same, still, opened_s = opened
    check(len(opened_s) == 4 and all(map(math.isfinite, opened_s)), "unobserved prefix")
    c, e = score(r, "C"), score(r, "pair")
    check(e == r["old"], "expected joint record")
    r["same"] = bool(same)
    r["still"] = bool(still)
    r["C_on_D"] = c
    r["EC_on_D"] = e
    r["only_content"] = (e - c) * int(
        bool(r["score"]["C"]["answered"] and r["score"]["pair"]["answered"])
    )
    r["opposite"] = (e - c) * int(e * c == -1)
    r["visible"] = (e - c) * int(not still)
    r["hidden_then_visible"] = (e - c) * int(same and not still)
    r["direct_copy"] = c if opened_s[3] >= math.log(5) else e
    r["simple_delta"] = e if opened_s[2] > 0 else c
    r["history_D"] = r["H"]
    r["new_D"] = r["joint_e"]
    r["restore"] = e - r["joint_e"]
    r["gain_label"] = int(e > c) - int(e < c)
    r["first_matches"] = bool(logits["E_agree"] and logits["EC_agree"])
    check(logits["nonempty"] and logits["has_pair"], "empty")
    r["E_matches"] = bool(logits["E_agree"])
    r["EC_matches"] = bool(logits["EC_agree"])
    r["sig"] = dict(
        input=r["pred"]["question"],
        single=r["pred"]["e_only"],
        first_mass=logits["E_first_mass"],
        raw=-logits["E_full_h"],
        residual=-logits["E_h"],
        max_remaining=logits["E_conf"],
        c_state=opened_s[0],
        ec_state=opened_s[1],
        difference=opened_s[2],
        minimum=opened_s[3],
        probe_entropy=-logits["EC_full_h"],
        coincidence=logits["coincidence"],
    )
    check(all(map(math.isfinite, r["sig"].values())), "nonfinite signal")


def rank_all(rows):
    for r in rows:
        for k in r["ranking"]:
            r["rank_" + k] = r["F"]
        for k in ("residual", "raw", "probe_entropy", "coincidence", "max_remaining"):
            r["retry_" + k] = 0
    bycell = defaultdict(list)
    for r in rows:
        bycell[r["model"], r["bank"]].append(r)
    for g in bycell.values():
        z = [r for r in g if r["double"] and r["paired_pool"]]
        n = sum(r["veto"] for r in z)
        for name in g[0]["ranking"]:
            v = sorted(z, key=lambda r: -r["ranking"][name])
            if 0 < n < len(v):
                check(v[n - 1]["ranking"][name] != v[n]["ranking"][name], "tie")
            for r in v[:n]:
                r["rank_" + name] = r["x"]
        z = [r for r in g if r["silent"]]
        n = sum(r["arm"]["joint_e"] == "pair" for r in z)
        for name in (
            "residual",
            "raw",
            "probe_entropy",
            "coincidence",
            "max_remaining",
        ):
            v = sorted(z, key=lambda r: -r["sig"][name])
            for r in v[:n]:
                r["retry_" + name] = r["old"]


def concordance(g, signal, field):
    # No trial is selected in deployment this way. This is an order statistic for diagnosis.
    bins = defaultdict(list)
    for r in g:
        bins[r["model"], r["bank"], r["trap"]].append(r)
    pairs = 0
    twice = 0
    for sub in bins.values():
        pos = np.array([r["sig"][signal] for r in sub if r[field] > 0])
        neg = np.array([r["sig"][signal] for r in sub if r[field] < 0])
        pairs += len(pos) * len(neg)
        twice += int((pos[:, None] == neg).sum() + 2 * (pos[:, None] > neg).sum())
    return None if not pairs else round(twice / (2 * pairs), 6)


def report(g, detail=True):
    d = [r for r in g if r["silent"]]
    count = dict(
        items=len(g),
        feedback_pool=sum(r["paired_pool"] and r["double"] for r in g),
        wrong_to_right_revert=sum(
            r["double"] and r["H"] == 1 and r["F"] == -1 for r in g
        ),
        right_to_wrong_revert=sum(
            r["double"] and r["H"] == -1 and r["F"] == 1 for r in g
        ),
        feedback_k=sum(r["veto"] and r["double"] for r in g),
        double_silent=len(d),
        missed=sum(r["arm"]["joint_e"] == "x" for r in d),
        missed_right=sum(r["arm"]["joint_e"] == "x" and r["old"] == 1 for r in d),
        missed_wrong=sum(r["arm"]["joint_e"] == "x" and r["old"] == -1 for r in d),
        both_answer_after_C=sum(
            bool(r["score"]["C"]["answered"] and r["score"]["pair"]["answered"])
            for r in d
        ),
        wrong_to_right=sum(r["C_on_D"] == -1 and r["old"] == 1 for r in d),
        right_to_wrong=sum(r["C_on_D"] == 1 and r["old"] == -1 for r in d),
        equal_first4=sum(r["same"] for r in d),
        unequal_after_C=sum(not r["still"] for r in d),
        visible_flips=sum(r["old"] * r["C_on_D"] == -1 and not r["still"] for r in d),
        hidden_then_visible=sum(r["same"] and not r["still"] for r in d),
        first_E_match=sum(r["E_matches"] for r in d),
        first_EC_match=sum(r["EC_matches"] for r in d),
        both_first_match=sum(r["first_matches"] for r in d),
    )
    contrasts = [
        ("H", "F"),
        ("H", "old"),
        ("H", "B"),
        ("H", "x"),
        ("joint_e", "B"),
        ("joint_e", "joint_question"),
        ("joint_e", "old"),
        ("joint_e", "x"),
        ("joint_e", "H"),
        ("EC_on_D", "C_on_D"),
        ("EC_on_D", "zero"),
        ("direct_copy", "EC_on_D"),
        ("simple_delta", "EC_on_D"),
        ("retry_residual", "new_D"),
        ("rank_delta", "rank_input"),
        ("rank_delta", "rank_after"),
        ("rank_delta", "both_revert"),
        ("fixed4", "F"),
        ("fixed4", "H"),
        ("both_revert", "H"),
        ("prefix4", "F"),
        ("prefix4", "H"),
        ("blind_veto", "old"),
    ]
    contrasts.extend(
        (k, "zero")
        for k in (
            "late2",
            "late4",
            "only_content",
            "opposite",
            "visible",
            "hidden_then_visible",
            "restore",
            "feedback_both",
            "feedback_only_x",
            "feedback_only_E",
            "feedback_silent",
        )
    )
    if detail:
        contrasts.extend(("rank_" + k, "F") for k in g[0]["ranking"])
        contrasts.extend(
            ("retry_" + k, "new_D")
            for k in ("raw", "probe_entropy", "coincidence", "max_remaining")
        )
        contrasts.extend(
            [
                ("history_D", "EC_on_D"),
                ("new_D", "EC_on_D"),
                ("rank_delta", "rank_risk"),
            ]
        )
    items = {a + "-" + b: interval(g, a, b) for a, b in contrasts}
    methods = {
        k: sum(r[k] for r in g)
        for k in (
            "x",
            "E",
            "old",
            "F",
            "H",
            "B",
            "joint_question",
            "joint_e",
            "both_revert",
            "C_on_D",
            "EC_on_D",
            "direct_copy",
            "simple_delta",
            "new_D",
            "retry_residual",
        )
    }
    assert (
        sum(
            items["feedback_" + k + "-zero"]["delta"]
            for k in ("both", "silent", "only_x", "only_E")
        )
        == items["H-F"]["delta"]
    )
    labels = ["EC_on_D", "gain_label"]
    scores = (
        {
            key: {name: concordance(d, name, key) for name in d[0]["sig"]}
            for key in labels
        }
        if d and detail
        else {}
    )
    if d and detail:
        scores["subset_agree"] = {
            key: {
                name: concordance([r for r in d if r["first_matches"]], name, key)
                for name in d[0]["sig"]
            }
            for key in labels
        }
    return dict(count=count, net=methods, contrasts=items, concordance=scores)


def summarize(rows):
    check(len(rows) == 12990, "wrong total")
    rank_all(rows)
    sections = {
        "English": EN,
        "FalseQA": HIST[1:],
        "NQ": (NQ,),
        "TQ": HIST[:1],
        "XL": XL,
    }
    pools = {n: [r for r in rows if r["bank"] in sets] for n, sets in sections.items()}
    for lab in ("English", "XL"):
        pools[lab + "_trap"] = [r for r in pools[lab] if r["trap"]]
        pools[lab + "_normal"] = [r for r in pools[lab] if not r["trap"]]
        for bank in sections[lab]:
            check(
                Counter(r["model"] for r in rows if r["bank"] == bank)
                == Counter({m: previous.SIZE[bank] for m in previous.MODELS}),
                "missing cell",
            )
        check(
            interval(pools[lab], "H", "F")["units"]
            == (1732 if lab == "English" else 30),
            "units",
        )
    out = dict(
        scopes={k: report(g) for k, g in pools.items()},
        paired=paired(rows, interval),
        paired_no_q27=paired(rows, interval, omitted=("qwen3.8-27b",)),
        translations_paired=paired(rows, interval, translated=True),
        models={
            m: {
                n: report([r for r in g if r["model"] == m], False)
                for n, g in pools.items()
                if n in ("English", "FalseQA", "XL", "NQ")
            }
            for m in previous.MODELS
        },
        collision={
            n: collision_bound(rows, interval, [r.get("same", False) for r in rows], s)
            for n, s in [("English", EN), ("XL", XL)]
        },
    )
    return out
