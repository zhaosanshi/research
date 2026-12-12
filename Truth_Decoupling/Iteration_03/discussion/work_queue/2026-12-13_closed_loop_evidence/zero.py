"""Audit answer-prefix collisions for a decision depending only on E-layer response differences."""

from collections import Counter
import numpy as np


def collision_bound(rows, interval, prefix_matched, languages):
    """prefix_matched is a bool vector aligned to rows, supplied separately from scores."""
    if len(rows) != len(prefix_matched):
        raise ValueError("row mismatch")
    groups = {}
    observations = []
    for row, same in zip(rows, prefix_matched):
        if row["bank"] not in languages:
            continue
        obs = dict(
            unit=row["unit"],
            bank=row["bank"],
            z=0,
            actual=0,
            upper=0,
            upper3=0,
            all2=0,
            all3=0,
        )
        if row["silent"]:
            count = groups.setdefault(row["model"], Counter())
            count["n"] += 1

            def value(arm):
                a = row["score"][arm]
                if not a or a.get("judgment_missing", False):
                    raise ValueError("missing")
                return (a["score_low"] + a["score_high"]) // 2

            ec, c = value("pair"), value("C")
            obs.update(
                actual=ec,
                upper=ec if same else max(0, ec),
                upper3=ec if same else max(0, ec, c),
                all2=max(0, ec),
                all3=max(0, ec, c),
            )
            if same:
                count["same"] += 1
                count["same_EC"] += ec
                count["same_C"] += c
                count["same_EC_err"] += int(ec < 0)
        observations.append(obs)
    for count in groups.values():
        # If a new corpus has another maximizer, recompute the per-model optimal constant.
        if count["same_EC"] < max(0, count["same_C"]):
            raise ValueError("EC not maximal here")
    answer = dict(models={m: dict(v) for m, v in groups.items()})
    answer["n"] = sum(v["n"] for v in groups.values())
    answer["same"] = sum(v["same"] for v in groups.values())
    answer["differences"] = {
        k: interval(observations, k, "actual")
        for k in ("upper", "upper3", "all2", "all3")
    }
    return answer


def masks_from_arrays(rows, arrays):
    """Arrays keyed by model, each in the exact frozen order. Include only n scored items."""
    out = []
    idx = Counter()
    for row in rows:
        m = row["model"]
        a = arrays[m]
        i = idx[m]
        idx[m] += 1
        out.append(np.array_equal(a["mean1"][i], a["mean0"][i]))
    return out
