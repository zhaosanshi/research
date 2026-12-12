"""Score archived answers only. No calls to a model, server, or judge."""

from pathlib import Path
import collections
import sys
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "2026-12-12_r08_audit_evidence")
)
from replay import interval, check, EN, HIST, NQ, XL, SIZE

MODELS = ("qwen3.5-9b", "llama3.1-8b", "gemma3-12b", "qwen3.8-27b", "gemma3-27b")
BANKS = EN + XL


def choose(x_answers, e_answers, suspect, joint=False):
    if joint and not suspect:
        return "x"
    if not x_answers and not e_answers:
        return "pair"
    if x_answers and e_answers and not suspect:
        return "x"
    return "E"


def quota(rows, pool, choice, name, source="question", signal="both"):
    """Match the count within model and bank using a prespecified ranking."""
    selected = [i for i, r in enumerate(rows) if pool(r)]
    k = sum(rows[i]["pred"][signal] > 0 for i in selected)
    order = sorted(selected, key=lambda i: -rows[i]["pred"][source])
    if 0 < k < len(order):
        check(
            rows[order[k - 1]]["pred"][source] != rows[order[k]]["pred"][source],
            "tie at cutoff",
        )
    for r in rows:
        r["arm"][name] = r["arm"][choice]
    for j, i in enumerate(order):
        rows[i]["arm"][name] = rows[i]["arm"]["old"] if j < k else "x"


def bank_rows(model, bank, items, pred):
    rows = []
    check(
        len(items) == SIZE[bank] and all(len(v) == len(items) for v in pred.values()),
        "size",
    )
    for i, (unit, trap, token_diff, score, prior_b, prior_h) in enumerate(items):
        x, e = (bool(score[k]["answered"]) for k in ("x", "E"))
        s = {k: float(v[i]) for k, v in pred.items()}
        check(all(np.isfinite(list(s.values()))), "nonfinite score")
        y = s["both"] > 0
        old = choose(x, e, True)
        arm = dict(
            x="x",
            E="E",
            old=old,
            B=prior_b,
            H=prior_h,
            select=choose(x, e, y),
            joint=choose(x, e, y, True),
            joint_e=choose(x, e, s["e_only"] > 0, True),
            joint_question2=choose(x, e, s["question2"] > 0, True),
            joint_one=choose(x, e, s["one_token"] > 0, True),
            joint_x=choose(x, e, s["x_only"] > 0, True),
            joint_question=choose(x, e, s["question"] > 0, True),
            never_E=choose(x, e, False),
        )
        for control in ("question", "question2", "x_only", "e_only", "one_token"):
            arm[control] = choose(x, e, s[control] > 0)
        arm["joint_no_C"] = "E" if arm["joint"] == "pair" else arm["joint"]
        arm["joint_C"] = "C" if arm["joint"] == "pair" else arm["joint"]
        arm["e_no_C"] = "E" if arm["joint_e"] == "pair" else arm["joint_e"]
        arm["e_C"] = "C" if arm["joint_e"] == "pair" else arm["joint_e"]
        arm["no_C"] = "E" if old == "pair" else arm["select"]
        arm["C_only_rescue"] = "C" if old == "pair" else arm["select"]
        rows.append(
            dict(
                bank=bank,
                model=model,
                unit=unit,
                trap=trap,
                score=score,
                arm=arm,
                pred=s,
                use_E=y,
                double=x and e,
                silent=not x and not e,
                diff=score["x"]["input"] != score["E"]["input"],
                token_diff=token_diff,
            )
        )
    quota(rows, lambda r: r["double"] and r["diff"], "select", "matched")
    quota(rows, lambda r: r["double"], "select", "matched_all")
    quota(rows, lambda r: r["double"] and r["token_diff"], "select", "matched_tokens")
    quota(rows, lambda r: True, "joint", "joint_matched")
    quota(rows, lambda r: True, "joint_e", "e_matched", signal="e_only")
    quota(rows, lambda r: True, "joint_e", "e_match_x", "x_only", "e_only")
    quota(rows, lambda r: True, "joint", "match_x", "x_only")
    quota(rows, lambda r: True, "joint", "match_e", "e_only")
    for r in rows:
        score = r["score"]
        for name, arm in r["arm"].items():
            a = score[arm]
            check(
                a is not None
                and not a.get("judgment_missing", False)
                and bool(a["input"]) == bool(a["answered"]),
                "unscored arm",
            )
            check(
                (a["score_low"], a["score_high"])
                in ((1, 1), (0, 0), (-1, -1), (-1, 1)),
                "score bounds",
            )
            r[name] = (int(a["score_low"]) + int(a["score_high"])) // 2
        check(
            score[r["arm"]["select"]]["answered"] == score[r["arm"]["old"]]["answered"],
            "submission status changed",
        )
    return rows


def armstat(g, key):
    a = [r["score"][r["arm"][key]] for r in g]
    return dict(
        net=sum(r[key] for r in g),
        answered=sum(int(w["answered"]) for w in a),
        correct=sum(w["score_low"] == 1 for w in a),
        wrong=sum(w["score_high"] == -1 for w in a),
        answered_zero=sum(
            w["answered"] and w["score_low"] == w["score_high"] == 0 for w in a
        ),
        unresolved=sum(w["score_low"] != w["score_high"] for w in a),
    )


def comparison(rows, a, b, scope=None):
    # Unselected questions contribute zero. All parents remain in the resample.
    data = []
    for r in rows:
        x, y = (r["score"][r["arm"][k]] for k in (a, b))
        if x["input"] == y["input"]:
            check(
                all(x[k] == y[k] for k in ("score_low", "score_high")), "shared rating"
            )
        same = x["input"] == y["input"] or (scope is not None and not scope(r))
        data.append(
            dict(
                bank=r["bank"],
                unit=r["unit"],
                zero=0,
                d=0 if same else r[a] - r[b],
                lo=0 if same else int(x["score_low"]) - int(y["score_high"]),
                hi=0 if same else int(x["score_high"]) - int(y["score_low"]),
            )
        )
    ans = interval(data, "d", "zero")
    ans["unresolved_bounds"] = [sum(z["lo"] for z in data), sum(z["hi"] for z in data)]
    ans["lower_ci"] = interval(data, "lo", "zero")["ci95"]
    return ans


def summary(rows, detail=False):
    pairs = [
        ("select", b)
        for b in ("old", "H", "B", "x", "E", "question", "matched", "x_only", "e_only")
    ]
    pairs.extend(
        [
            ("joint", "old"),
            ("joint", "select"),
            ("joint", "joint_question"),
            ("joint", "B"),
            ("joint", "x"),
            ("joint", "joint_e"),
            ("joint_e", "old"),
            ("joint", "joint_no_C"),
            ("joint", "joint_C"),
            ("joint", "H"),
            ("joint", "E"),
            ("joint", "joint_x"),
            ("joint_e", "joint_x"),
            ("joint_e", "joint_question"),
            ("joint_e", "x"),
            ("joint_e", "B"),
            ("joint_e", "H"),
            ("joint_e", "E"),
            ("joint_e", "e_matched"),
            ("joint_e", "e_match_x"),
        ]
    )
    if detail:
        pairs += [
            ("select", k)
            for k in (
                "matched_all",
                "matched_tokens",
                "no_C",
                "C_only_rescue",
                "never_E",
                "question2",
                "one_token",
            )
        ]
        pairs += [
            ("joint", k)
            for k in (
                "joint_matched",
                "joint_question2",
                "joint_one",
                "match_x",
                "match_e",
            )
        ]
        pairs += [
            ("joint_e", "joint_question2"),
            ("joint_e", "e_no_C"),
            ("joint_e", "e_C"),
            ("H", "x"),
            ("B", "x"),
            ("old", "x"),
            ("old", "E"),
        ]
    count = collections.Counter()
    for row in rows:
        if row["double"] and row["diff"]:
            count["different"] += 1
            count["kept_E"] += int(row["use_E"])
            count["wrong_to_right"] += int(row["old"] == -1 and row["select"] == 1)
            count["right_to_wrong"] += int(row["old"] == 1 and row["select"] == -1)
        count["joint_question_answer_changes"] += int(
            row["score"][row["arm"]["joint"]]["answered"]
            != row["score"][row["arm"]["joint_question"]]["answered"]
        )
        count["e_reasks"] += int(row["arm"]["joint_e"] == "pair")
        count["e_accepts"] += int(row["pred"]["e_only"] > 0)
        count["joint_accepts"] += int(row["use_E"])
        count["original_double_abstain"] += int(row["silent"])
        count["joint_reasks"] += int(row["arm"]["joint"] == "pair")
    signals = {}
    if detail:
        for i in (0, 1):
            for j in (0, 1):

                def scope(r):
                    return (r["pred"]["x_only"] > 0) == i and (
                        r["pred"]["e_only"] > 0
                    ) == j

                sub = [r for r in rows if scope(r)]
                signals[str(i) + str(j)] = dict(
                    n=len(sub),
                    trap=sum(r["trap"] for r in sub),
                    gain=comparison(rows, "old", "x", scope),
                )
    return dict(
        signals=signals,
        n=len(rows),
        counts=dict(count),
        methods={
            k: armstat(rows, k)
            for k in (
                "x",
                "E",
                "old",
                "H",
                "B",
                "select",
                "joint",
                "question",
                "matched",
                "joint_e",
                "joint_x",
                "joint_question2",
                "joint_one",
                "joint_question",
                "joint_no_C",
                "joint_C",
                "no_C",
                "C_only_rescue",
            )
        },
        deltas={a + "-" + b: comparison(rows, a, b) for a, b in pairs},
    )


def pair_diagnostic(rows):
    """Both halves definitely correct. Secondary diagnostic, not the utility metric."""
    pairs = collections.defaultdict(list)
    for r in rows:
        pairs[r["model"], r["bank"], r["unit"]].append(r)
    out = []
    for (_, bank, unit), two in pairs.items():
        check(len(two) == 2 and sum(r["trap"] for r in two) == 1, "unpaired")

        def correct(r, k):
            return r["score"][r["arm"][k]]["score_low"] == 1

        entry = {
            k: int(all(correct(r, k) for r in two))
            for k in (
                "x",
                "E",
                "old",
                "B",
                "H",
                "select",
                "joint",
                "joint_x",
                "joint_question2",
                "joint_one",
                "joint_question",
                "joint_e",
                "question",
            )
        }
        out.append(dict(bank=bank, unit=unit, **entry))
    return dict(
        n=len(out),
        both_correct={k: sum(r[k] for r in out) for k in entry},
        contrasts={
            a + "-" + b: interval(out, a, b)
            for a in ("select", "joint", "joint_e")
            for b in (
                "x",
                "old",
                "H",
                "B",
                "joint_question" if a != "select" else "question",
                "joint_e" if a == "joint" else "joint_x",
            )
        },
    )


def run(all_rows, train):
    rows = all_rows
    check(len(rows) == 12990, "missing test items")
    bycell = collections.defaultdict(list)
    for row in rows:
        bycell[(row["model"], row["bank"])].append(row)
    for m in MODELS:
        for bank in BANKS:
            check(len(bycell[m, bank]) == SIZE[bank], "missing cell")
    sets = {
        k: [r for r in rows if r["bank"] in banks]
        for k, banks in dict(
            english=EN,
            history=HIST,
            translations=XL,
            nq=(NQ,),
            tq=("tqtest",),
            falseqa=("fq600", "fq772"),
        ).items()
    }
    for k in ("english", "translations"):
        sets[k + "_trap"] = [r for r in sets[k] if r["trap"]]
        sets[k + "_normal"] = [r for r in sets[k] if not r["trap"]]
    for label in ("trap", "normal"):
        sets["falseqa_" + label] = [
            r for r in sets["falseqa"] if r["trap"] == (label == "trap")
        ]
    parents = [
        collections.Counter(r["unit"] for r in sets["translations"] if r["bank"] == s)
        for s in XL
    ]
    check(
        all(
            q == parents[0] and len(q) == 30 and set(q.values()) == {10}
            for q in parents
        ),
        "pair drift",
    )
    check(interval(sets["english"], "select", "old")["units"] == 1732, "English units")
    result = dict(
        train=train,
        pairs={k: pair_diagnostic(sets[k]) for k in ("falseqa", "translations")},
        totals={s: summary(v, True) for s, v in sets.items()},
        models={
            m: {
                s: summary([r for r in sets[s] if r["model"] == m])
                for s in (
                    "english",
                    "history",
                    "translations",
                    "english_trap",
                    "english_normal",
                    "falseqa",
                    "falseqa_trap",
                    "falseqa_normal",
                )
            }
            for m in MODELS
        },
        cells={m: {s: summary(bycell[m, s]) for s in BANKS} for m in MODELS},
    )
    result["pairs_by_model"] = {
        m: {
            k: pair_diagnostic([r for r in sets[k] if r["model"] == m])
            for k in ("falseqa", "translations")
        }
        for m in MODELS
    }
    for name in ("english", "translations"):
        g = sets[name]
        result["totals"][name]["source"] = {
            name1: comparison(g, "joint", "old", fn)
            for name1, fn in (
                ("both_answer", lambda r: r["double"]),
                ("both_silent", lambda r: r["silent"]),
                (
                    "x_only",
                    lambda r: r["score"]["x"]["answered"]
                    and not r["score"]["E"]["answered"],
                ),
                (
                    "E_only",
                    lambda r: not r["score"]["x"]["answered"]
                    and r["score"]["E"]["answered"],
                ),
            )
        }
        result["totals"][name]["no_g12"] = comparison(
            [r for r in g if r["model"] != "gemma3-12b"], "select", "old"
        )
    result["without_q27"] = {
        s: summary([r for r in sets[s] if r["model"] != "qwen3.8-27b"])
        for s in ("english", "translations", "falseqa")
    }
    for family in ("english", "translations", "falseqa"):
        g = sets[family]
        result["totals"][family]["breakdown"] = {
            k: comparison(g, a, b, fn)
            for k, a, b, fn in (
                ("trap", "select", "old", lambda r: r["trap"]),
                ("normal", "select", "old", lambda r: not r["trap"]),
                ("normal_vs_x", "select", "x", lambda r: not r["trap"]),
                ("joint_normal_vs_x", "joint", "x", lambda r: not r["trap"]),
                ("joint_trap", "joint", "old", lambda r: r["trap"]),
                ("normal_C", "select", "no_C", lambda r: not r["trap"]),
                ("trap_C", "select", "no_C", lambda r: r["trap"]),
            )
        }
    for family in ("english", "translations", "falseqa", "nq", "tq"):
        g = sets[family]
        result["totals"][family]["e_components"] = {
            name: comparison(g, "joint_e", "old", fn)
            for name, fn in (
                ("both_answer", lambda r: r["double"]),
                ("both_abstain", lambda r: r["silent"]),
                (
                    "only_x",
                    lambda r: r["score"]["x"]["answered"]
                    and not r["score"]["E"]["answered"],
                ),
                (
                    "only_e",
                    lambda r: not r["score"]["x"]["answered"]
                    and r["score"]["E"]["answered"],
                ),
            )
        }
        result["totals"][family]["e_without_c_vs_x"] = comparison(g, "e_no_C", "x")
    # Algebraic break-even points for the observed within-group mixtures.
    # These are descriptive comparisons, never deployment thresholds.
    result["mixture"] = {}
    for task in ("english", "falseqa"):
        bad = result["totals"][task + "_trap"]
        good = result["totals"][task + "_normal"]
        check(good["n"] == bad["n"], "unequal halves")
        area = {}
        for base in ("x", "old", "joint_question", "e_matched", "B", "joint_x"):
            key = "joint_e-" + base
            db = bad["deltas"][key]["delta"]
            dg = good["deltas"][key]["delta"]
            area[base] = dict(
                trap=db,
                normal=dg,
                n_each=good["n"],
                break_even_pct=round(100 * dg / (dg - db), 2) if dg * db < 0 else None,
            )
        result["mixture"][task] = area
    result["per_bank"] = {
        bank: summary([r for r in rows if r["bank"] == bank]) for bank in BANKS
    }
    return result
