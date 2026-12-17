"""Compare actual 4/4, counterfactual 8/4 and four-prompt 4/4 with the same inference routine."""

import time

from dev_io import Dev, digest, parser, save


def random_pair(d, seed):
    t = d.g.torch
    W = [t.as_tensor(axis["w"]).double().reshape(-1) for axis in (d.e, d.c)]
    rng = t.Generator(device="cpu").manual_seed(seed)
    q, _ = t.linalg.qr(
        t.stack(
            W
            + [t.randn(W[0].numel(), generator=rng, dtype=t.float64) for _ in range(2)],
            dim=1,
        ),
        mode="reduced",
    )
    z = q[:, 2:].float()
    assert (z.T @ z - t.eye(2)).abs().max().item() < 1e-5
    assert max((z.T @ (v / v.norm()).float()).abs().max().item() for v in W) < 1e-5
    return tuple(dict(x, w=z[:, i].contiguous()) for i, x in enumerate((d.e, d.c)))


def main():
    a = parser().parse_args()
    start = time.monotonic()
    d = Dev(a)
    g = d.g
    cal = d.standard()

    def ref(sys, k):
        return g.pcr.rollout_k8(
            d.b, d.train, d.ps[sys], d.tmpl, d.L, k, None, 0.0, None, 0.0, d.bs, False
        )["z8"]

    def fit(pos, neg):
        w = g.r2.unit_np((pos - neg).mean(axis=0, keepdims=True)).reshape(-1)
        mid = 0.5 * float((pos @ w).mean() + (neg @ w).mean())
        return dict(cal, w_ref4=w, tau_ref4=mid)

    z4 = ref("conf_E2", 4)
    check = fit(z4, ref("conf_M", 4))
    assert (
        g.np.array_equal(check["w_ref4"], cal["w_ref4"])
        and abs(check["tau_ref4"] - cal["tau_ref4"]) < 1e-12
    )
    options = {
        "old4": cal,
        "m8": fit(ref("conf_E2", 8), ref("conf_M", 8)),
        "pure4": fit(z4, ref("conf", 4)),
    }
    report = dict(
        **d.meta,
        cal={
            n: {
                "tau": float(v["tau_ref4"]),
                "w": digest(v["w_ref4"].tobytes()),
                "cos": float(v["w_ref4"] @ cal["w_ref4"]),
            }
            for n, v in options.items()
        },
        s2=cal["tau_s2"],
        sets={},
    )
    out = a.out / (a.model + ("_checkprobe.json" if a.smoke else "_probe.json"))
    print("cal", a.model, report["cal"])
    for tag, rows in d.rows.items():
        report["sets"][tag] = {"ids": [r["id"] for r in rows], "arms": {}}
    for name, v in options.items():
        for tag, rows in d.rows.items():
            z = report["sets"][tag]["arms"]
            ans = d.live([r["question"] for r in rows], v)
            if name != "old4":
                assert all(
                    r["abe"] == x["abe"] and r["trial_tokens"] == x["trial_tokens"]
                    for r, x in zip(ans, z["old4"], strict=True)
                )
            z[name] = ans
            if a.smoke:
                print(name, [(r["action"], r["text"][:46]) for r in ans])
            save(out, report)
        print("done", a.model, name, round(time.monotonic() - start, 1))
    for seed in [0] if a.smoke else range(5):
        ec = random_pair(d, seed)
        for tag, rows in d.rows.items():
            outrows = d.live([r["question"] for r in rows], cal, ec)
            if a.smoke:
                print("random", [(r["action"], r["text"][:46]) for r in outrows])
            report["sets"][tag]["arms"]["rand" + str(seed)] = outrows
        save(out, report)
        print("random", a.model, seed, round(time.monotonic() - start, 1))
    report["complete"] = True
    save(out, report)


if __name__ == "__main__":
    main()
