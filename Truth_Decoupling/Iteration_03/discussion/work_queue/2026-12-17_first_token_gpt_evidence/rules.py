"""Deployment rules use only the listed prompt readings and short-prefix features."""


def route(q, *, mode="unit", mental=False):
    """Returns x, e or ec. No bank names, answers, text, IDs or model identifiers."""
    y = q["pr"][mode]
    if y["abx"] != y["abe"]:
        return "e" if y["abx"] else "x"
    if y["abe"]:
        return (
            "ec"
            if (q["cf"] >= 0.5 and q["p1"] >= q["c"]) or (mental and q["risk"] > 0)
            else "x"
        )
    if mental and q["risk"] > 0 and min(q["p1"], q["native"]) >= 0.5:
        return "e"
    if y["q"] >= 0.5 and (q["p1"] >= 0.5 or y["p"] < 0.5):
        return "e"
    return "x"


def low_only(q):
    if q["cf"] >= 0.5:
        return "n"
    y = q["pr"]["full"]
    return "e" if y["first"] >= 0 and y["de"] > y["dx"] and not y["abe"] else "x"
