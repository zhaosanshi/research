"""In hindsight only. Study three recorded actions with identical per-item C.
No per-bank policy, fit, new response, or model selection is emitted."""

import numpy as np

A, B, C = "Plan1_Cfix_only", "Plan1_Full", "Ctrl_NoE_SameC"
tags = ("triv", "tq", "valid", "false")

if not __debug__:
    raise RuntimeError("run with assertions")


def explore(rows, harmonize=False):
    ordered = sorted(rows, key=lambda r: r["lp"])
    point = np.array([r["lp"] for r in ordered])
    n = len(ordered)
    assert n == 240 and np.isfinite(point).all()
    cuts = np.r_[0, np.flatnonzero(np.diff(point) > 0) + 1, n]
    i, j = np.triu_indices(len(cuts))
    bank = np.array([list(tags).index(r["tag"]) for r in ordered])
    assert list(np.bincount(bank)) == [60] * 4

    def u(r, a):
        if harmonize and r["t"][a] == r["t"]["x"]:
            return r["v"]["x"]
        return r["v"][a]

    def cumulative(a):
        v = np.array([u(r, a) for r in ordered], int)[:, None] * (
            bank[:, None] == np.arange(4)
        )
        return np.vstack((np.zeros(4, int), v.cumsum(0)))[cuts]

    zero, lower, upper, orig = [cumulative(a) for a in (C, B, A, "x")]
    allchoices = zero[i] + lower[j] - lower[i] + upper[-1] - upper[j]
    assert np.array_equal(allchoices[0], upper[-1]) and np.array_equal(
        allchoices[-1], zero[-1]
    )
    assert np.array_equal(allchoices[len(cuts) - 1], lower[-1])

    # Independent recheck by applying cut points to the sorted questions.
    def direct(idx):
        l, h = cuts[i[idx]], cuts[j[idx]]
        return [
            sum(
                u(r, C if k < l else B if k < h else A)
                for k, r in enumerate(ordered)
                if r["tag"] == t
            )
            for t in tags
        ]

    result = {}
    for label, js in [
        ("unrestricted", []),
        ("protect_tq_false", [1, 3]),
        ("protect_other_three", [0, 1, 3]),
    ]:
        allowed = np.all(allchoices[:, js] >= upper[-1, js], axis=1)
        choices = np.where(allowed, allchoices[:, 2], -100)
        index = choices.argmax()
        assert allowed[0] and np.array_equal(direct(index), allchoices[index])
        result[label] = int(choices.max())
    result["possible_cut_pairs"] = len(i)
    result["original"] = int(orig[-1, 2])
    result["A"] = int(upper[-1, 2])
    result["perfect_AB"] = sum(
        max(u(r, A), u(r, B)) for r in rows if r["tag"] == "valid"
    )
    result["perfect_three"] = sum(
        max(u(r, A), u(r, B), u(r, C)) for r in rows if r["tag"] == "valid"
    )
    assert (
        result["A"]
        <= result["protect_other_three"]
        <= result["protect_tq_false"]
        <= result["unrestricted"]
        <= result["perfect_three"]
    )
    return result
