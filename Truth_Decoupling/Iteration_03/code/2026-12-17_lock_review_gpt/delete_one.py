"""Readout-only paired deletion and calibration instability diagnostics."""

from dev_io import Dev, parser, rd, save


def run():
    a = parser().parse_args()
    d = Dev(a)
    g = d.g
    np = g.np
    ref = rd(a.out / (a.model + "_sens.json"))

    def get(p):
        return g.pcr.rollout_k8(
            d.b, d.train, d.ps[p], d.tmpl, d.L, 4, None, 0.0, None, 0.0, d.bs, False
        )["u1"]

    x = get("caut_E2")
    y = get("conf_E2")
    allix = np.arange(80)

    def fit(ix, base=None):
        w = (
            g.r2.unit_np((x[ix] - y[ix]).mean(0, keepdims=True)).reshape(-1)
            if base is None
            else base
        )
        v = np.r_[x[ix] @ w, y[ix] @ w]
        return w, float(g.r2.fit_1d_2means_midpoint(v)[0])

    w, t = fit(allix)
    assert abs(ref["first"]["full"]["tau"] - t) < 1e-10
    splits = [np.delete(allix, i) for i in range(80)]
    for seed in range(5):
        splits.extend(
            [
                np.sort(z)
                for z in np.split(np.random.default_rng(seed).permutation(80), 2)
            ]
        )
    pairs = [(fit(ix), fit(ix, w)) for ix in splits]
    groups = {}
    for tag, rows in d.rows.items():
        qs = [r["question"] for r in rows]
        n = len(qs)
        tap = g.sp.rollout_split(
            d.b,
            qs,
            d.ps["x"],
            d.tmpl,
            d.L,
            1,
            d.e,
            [d.ef] * n,
            [d.ef] * n,
            None,
            None,
            d.bs,
            False,
            2,
        )

        def flag(w0, t0, tap=tap):
            return (tap["u1"] @ w0 >= t0) | tap["stop1"]

        full = flag(w, t)
        if not a.smoke:
            assert full.tolist() == ref["sets"][tag]["abe"]
        table = []
        for i, ((u, threshold), (_, fixed_t)) in enumerate(pairs):
            current = flag(u, threshold)
            if i >= 80 and not a.smoke:
                j = (i - 80) // 2
                assert (
                    current.tolist()
                    == ref["sets"][tag]["first_flags"][
                        "s" + str(j) + ("a" if i % 2 == 0 else "b")
                    ]
                )
            table.append(
                [
                    int(np.count_nonzero(current != full)),
                    int(np.count_nonzero(flag(w, fixed_t) != full)),
                    int(np.count_nonzero(flag(u, t) != full)),
                ]
            )
        groups[tag] = table
        print(
            a.model,
            tag,
            "max LOO, max half",
            np.max(table[:80], axis=0),
            np.max(table[80:], axis=0),
        )
    if not a.smoke:
        save(
            a.out / (a.model + "_loo.json"),
            {
                "groups": groups,
                "full": t,
                "fit": [[float(w @ u), tau, t0] for (u, tau), (_, t0) in pairs],
            },
        )


if __name__ == "__main__":
    run()
