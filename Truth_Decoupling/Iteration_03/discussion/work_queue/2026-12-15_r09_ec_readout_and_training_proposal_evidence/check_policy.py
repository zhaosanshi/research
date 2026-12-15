"""Score a fixed decision rule from archived results, without fitting another direction."""

import json
import check_readout as a
import numpy as np


def develop(name):
    """Threshold only on gains available for E vs x. No EC imputation for dual abstentions."""
    cfg = a.rd(a.root / "final" / name / "settings.json")
    per_bank = []
    sha_seen = set()
    for tag, part in [("tq_tune", "tune"), ("triviaqa_tune", "triv")]:
        X, _, _, ids, hs = a.getdata(tag)
        assert len(ids) == len(set(ids)) == 192
        margin = a.read(X)["avg"]
        del X

        def scores(cell):
            j = a.rd(a.root / "records" / name / cell / (part + "_scores.json"))
            assert j["identity"]["judge_contract"] == cfg["judge_contract"]
            assert j["identity"]["prompt"] == "ordinary"
            assert (
                j["model"] == name and j["status"] == "complete" and j["cell"] == cell
            )
            return j["items"]

        x = scores("x")
        e = scores(cfg["e_cell"])
        assert set(x) == set(e)
        missed = set(ids) - set(x)
        assert missed == (
            {"tqa:425"} if (part == "tune" and name == "qwen3.5-9b") else set()
        )
        ix = [i for i, k in enumerate(ids) if k in x]
        sha_seen.update(hs[ix])
        vals = np.array([e[ids[i]]["score_low"] - x[ids[i]]["score_low"] for i in ix])
        assert all(
            vals[j] == 0
            for j, i in enumerate(ix)
            if not e[ids[i]]["answered"] and not x[ids[i]]["answered"]
        )
        per_bank.append((margin[ix], vals))
    # All decisions are s>cut. Use the highest cut (fewest changes) among exact ties.
    ss = np.concatenate([s for s, g in per_bank])
    assert np.isfinite(ss).all()
    values = np.unique(ss)
    cuts = np.r_[-np.inf, values[:-1] + np.diff(values) / 2, np.inf]
    gains = np.array([[int(np.sum(d[s > t])) for s, d in per_bank] for t in cuts])
    objective = gains @ np.array([len(per_bank[1][0]), len(per_bank[0][0])])
    pick = int(np.flatnonzero(objective == objective.max())[-1])
    return (
        cuts[pick],
        sha_seen,
        dict(
            tune_n=[len(u) for u, _ in per_bank],
            gain_E_vs_x=gains[pick].tolist(),
            kept=[int(sum(s > cuts[pick])) for s, _ in per_bank],
            cut=float(cuts[pick])
            if np.isfinite(cuts[pick])
            else ("always" if pick == 0 else "never"),
        ),
    )


def evaluate(name, b, theta, no_overlap):
    import hashlib, re

    ids, (x, e, c, cp, ec), q = a.panel(name, b)
    X, groups, _, keys, h = a.getdata("fqa_held" if b == "fq600" else "tq_test")
    ix = {k: i for i, k in enumerate(keys)}
    assert len(ix) == len(keys)
    chosen = [ix[i] for i in ids]
    assert not (set(h[chosen]) & no_overlap)
    for i in ids:
        norm = re.sub(r"[^a-z0-9]+", " ", q(i)["question"].lower()).strip()
        assert hashlib.sha1(norm.encode()).hexdigest() == h[ix[i]]
    feats = a.read(X)["avg"][chosen]
    del X
    u = lambda x: int(x["score_low"])
    rows = []
    flags = []
    units = []
    rowids = []
    for i, score in zip(ids, feats):
        j = bool(score > theta)
        xa = bool(x[i]["answered"])
        ea = bool(e[i]["answered"])
        r = 2 * int(not xa) + int(not ea)
        assert (r == 3) == (i in ec)
        o = ec.get(i, e[i])
        full = o if j else x[i]
        same_e = e[i] if j else x[i]
        same_c = c[i] if j else x[i]
        same_cp = cp[i] if j else x[i]
        row4_c = (c[i] if r == 3 else e[i]) if j else x[i]
        rows.append(
            [
                int(j),
                int(j and r == 3),
                u(x[i]),
                u(e[i]),
                u(c[i]),
                u(cp[i]),
                u(o),
                u(full),
                u(same_e),
                u(same_c),
                u(same_cp),
                u(row4_c),
            ]
        )
        flags.append(int(b == "tqtest" or q(i)["premise"] == "false"))
        units.append(i if b == "tqtest" else q(i)["source_pair_id"])
        rowids.append(r)
    matrix = np.array(rows)
    fields = [
        "active",
        "active4",
        "x",
        "E",
        "C",
        "Cp",
        "old",
        "policy",
        "same_E",
        "same_C",
        "same_Cp",
        "same_row4_C",
    ]

    def summarize(mask):
        return dict(zip(fields, map(int, matrix[mask].sum(0))))

    out = dict(totals=summarize(np.ones(len(rows), dtype=bool)), ci95={})
    for flag, tag in [(1, "misleading"), (0, "valid")]:
        output = out[tag] = []
        for r in range(4):
            output.append(
                summarize((np.array(flags) == flag) & (np.array(rowids) == r))
            )
    _, ix, freq = np.unique(units, return_inverse=True, return_counts=True)
    assert all(freq == (1 if b == "tqtest" else 2))
    delta = matrix[:, 7, None] - matrix[:, 2:]
    a1 = np.zeros((len(freq), delta.shape[1]), dtype=np.int64)
    np.add.at(a1, ix, delta)
    rng = np.random.default_rng(20261215)
    sims = np.concatenate(
        [
            a1[rng.integers(0, len(freq), size=(250, len(freq)))].sum(1)
            for rep in range(40)
        ],
        axis=0,
    )
    for j, k in enumerate(fields[2:]):
        if k != "policy":
            out["ci95"][k] = [
                int(a1[:, j].sum()),
                *np.percentile(sims[:, j], [2.5, 97.5]).tolist(),
            ]
    return out


def model(name):
    a.setup(name)
    t, roster, report = develop(name)
    return dict(
        dev=report, **{b: evaluate(name, b, t, roster) for b in ("tqtest", "fq600")}
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {name: model(name) for name in a.models}, sort_keys=True, allow_nan=False
        )
    )
