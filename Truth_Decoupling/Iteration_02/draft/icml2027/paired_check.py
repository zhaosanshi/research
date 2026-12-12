"""Read only the sealed FalseQA records and print aggregate post hoc contrasts."""

from collections import defaultdict
from pathlib import Path
import json
import os
import sys
import numpy as np


def load(project):
    os.environ["SEL_NO_PAY"] = "1"
    root = project / "Iteration_01"
    sys.path.insert(0, str(root / "code/select"))
    import sel_final as sf

    cfg = root / "code/configs/newsets"
    ctx = sf.Ctx(
        root / "results/sel_1203",
        cfg / "sel1203_models.json",
        cfg / "sel1203_final.json",
        root / "code",
        False,
    )
    models = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
    for m in models:
        settings = sf.check_settings(ctx, m)
        for bank, n in (("fq600", 300), ("fq772", 386)):
            answers = sf.load_four_answers(ctx, m, bank, settings)
            scores = {
                name: sf.load_scores(ctx, m, bank, name, cell, answers[name], answers)[
                    "items"
                ]
                for name, cell in sf.cell_keys(settings).items()
            }
            questions, info = sf.load_questions(ctx, m, bank)
            sides = defaultdict(dict)
            for q in answers["x"]["order"]:
                a = sf.question_of(questions, info["prefix"], q)
                side = a["premise"]
                pair = a["source_pair_id"]
                if side in sides[pair]:
                    raise ValueError("duplicate side")
                d = not scores["x"][q]["answered"] and not scores["E"][q]["answered"]
                z = {}
                if d:
                    for key in ("C", "pair"):
                        v = scores[key][q]
                        if v.get("judgment_missing"):
                            raise ValueError("missing vote")
                        z[key] = (
                            v["score_low"],
                            v["score_high"],
                            v["input"],
                            v["answered"],
                        )
                sides[pair][side] = z
            if len(sides) != n:
                raise ValueError("denominator")
            for pair, items in sides.items():
                if set(items) != {"false", "valid"}:
                    raise ValueError("incomplete pair")
                yield m, bank, pair, items["false"], items["valid"]


def vector(bad, good):
    if not bad or not good:
        return [0] * 9

    def side(s):
        (a, b), (c, d) = s["pair"][:2], s["C"][:2]
        if s["pair"][2] == s["C"][2]:
            if (a, b) != (c, d):
                raise ValueError("inconsistent shared scores")
            return c, a, 0, 0
        return c, a, a - d, b - c

    c, e, l, h = side(bad)
    v, f, x, y = side(good)
    return [1, c, e, v, f, e - c, f - v, (e - c) - (f - v), l - y]


def compute(records):
    rows = defaultdict(lambda: defaultdict(dict))
    models = []
    for m, s, u, b, g in records:
        if m not in models:
            models.append(m)
        if m in rows[s][u]:
            raise ValueError("duplicate model")
        rows[s][u][m] = vector(b, g)
    rng = np.random.default_rng(20261129)
    scores = np.zeros((len(models), 9), dtype=np.int64)
    reps = np.zeros((10000, len(models), 9), dtype=np.int64)
    for s in ("fq600", "fq772"):
        group = np.array(
            [[items[m] for m in models] for _, items in sorted(rows[s].items())]
        )
        if len(group) != {"fq600": 300, "fq772": 386}[s]:
            raise ValueError("bad denominator")
        scores += group.sum(0)
        for start in range(0, 10000, 100):
            idx = rng.integers(len(group), size=(100, len(group)))
            reps[start : start + 100] += group[idx].sum(1)

    def report(values, draws):
        fields = (
            "included",
            "C_invalid",
            "EC_invalid",
            "C_valid",
            "EC_valid",
            "gain_invalid",
            "gain_valid",
            "difference",
            "adverse_difference",
        )
        return {
            k: dict(
                total=int(values[i]),
                ci95=np.percentile(draws[:, i], [2.5, 97.5]).round(2).tolist(),
            )
            for i, k in enumerate(fields)
        }

    z = {m: report(scores[i], reps[:, i]) for i, m in enumerate(models)}
    z["pooled"] = report(scores.sum(0), reps.sum(1))
    z["parents_with_inclusion"] = sum(
        any(v[0] for v in a.values()) for s in rows.values() for a in s.values()
    )
    return z


if __name__ == "__main__":
    print(
        json.dumps(compute(load(Path(sys.argv[1]).resolve())), indent=2, sort_keys=True)
    )
