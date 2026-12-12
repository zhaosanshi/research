"""Read-only joint-silence audit. Input is analysis.bank_rows output from the prior archive."""

from collections import defaultdict


def paired(rows, interval, omitted=(), translated=False):
    """All reported CIs retain the complete parent sets, including zero changes."""
    pools = defaultdict(dict)
    for row in rows:
        b = row["bank"]
        if b not in (
            ("xling_zh", "xling_fr", "xling_de") if translated else ("fq600", "fq772")
        ):
            continue
        if row["model"] in omitted:
            continue
        key = row["model"], b, row["unit"]
        side = bool(row["trap"])
        if side in pools[key]:
            raise ValueError("duplicate half")
        pools[key][side] = row
    out = []
    twin_counts = defaultdict(int)
    parents = set()
    for (model, bank, unit), by in pools.items():
        if set(by) != {False, True}:
            raise ValueError("missing half")
        obs = dict(
            bank=bank,
            unit=unit,
            z=0,
            EC_false=0,
            EC_true=0,
            C_false=0,
            C_true=0,
            minus=0,
            plus=0,
            old=0,
            readE=0,
            readX=0,
            readQ=0,
            only=0,
            known=0,
        )
        if all(q["silent"] for q in by.values()):
            parents.add((bank if not translated else "xl", unit))
            twin_counts[model] += 1
            for trap, q in by.items():
                s = "false" if trap else "true"
                ec, c = q["score"]["pair"], q["score"]["C"]

                def value(a):
                    if not a or a.get("judgment_missing", False):
                        raise ValueError("missing")
                    return (a["score_low"] + a["score_high"]) // 2

                u, v = value(ec), value(c)
                if q["old"] != u:
                    raise ValueError("silent branch")
                obs["EC_" + s] = u
                obs["C_" + s] = v
                obs["old"] += u
                for k, source in (
                    ("readE", "e_only"),
                    ("readX", "x_only"),
                    ("readQ", "question"),
                ):
                    obs[k] += u if q["pred"][source] > 0 else v
                obs["only"] += u if q["pred"]["e_only"] > 0 else 0
                obs["known"] += u if trap else v
                if ec["input"] != c["input"]:
                    l, h = (
                        ec["score_low"] - c["score_high"],
                        ec["score_high"] - c["score_low"],
                    )
                    obs["minus"] += l if trap else -h
                    obs["plus"] += h if trap else -l
                elif u != v:
                    raise ValueError("shared answer mismatch")
        obs["effect_false"] = obs["EC_false"] - obs["C_false"]
        obs["effect_true"] = obs["EC_true"] - obs["C_true"]
        obs["interaction"] = obs["effect_false"] - obs["effect_true"]
        if not obs["minus"] <= obs["interaction"] <= obs["plus"]:
            raise ValueError("score bounds")
        out.append(obs)
    result = dict(
        n=sum(twin_counts.values()), parents=len(parents), models=dict(twin_counts)
    )
    result["totals"] = {
        k: sum(t[k] for t in out) for k in out[0] if k not in ("unit", "bank", "z")
    }
    result["contrasts"] = {
        k: interval(out, k, "z")
        for k in (
            "interaction",
            "minus",
            "plus",
            "EC_false",
            "EC_true",
            "C_false",
            "C_true",
            "effect_false",
            "effect_true",
        )
    }
    result["contrasts"].update(
        {
            k + "-old": interval(out, k, "old")
            for k in ("readE", "readX", "readQ", "known", "only")
        }
    )
    result["contrasts"]["EC_false-EC_true"] = interval(out, "EC_false", "EC_true")
    result["contrasts"]["C_false-C_true"] = interval(out, "C_false", "C_true")
    return result
