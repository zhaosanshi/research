"""Persist calibrated readouts privately, matching the independent diagnostic digests."""

from dev_io import Dev, digest, parser, rd, save, sha


def main():
    a = parser().parse_args()
    d = Dev(a)
    cal = d.standard()
    s = rd(a.out / (a.model + "_sens.json"))
    xs = {
        name: d.g.np.asarray(cal[name])
        for name in ["w_s2", "w_ref4", "tau_s2", "tau_ref4", "resp_L", "le"]
    }
    assert digest(xs["w_s2"].tobytes()) == s["first"]["full"]["hash"]
    assert digest(xs["w_ref4"].tobytes()) == s["cal"]["m_k4_l0"]["hash"]
    assert abs(float(xs["tau_s2"]) - s["first"]["full"]["tau"]) < 1e-10
    assert abs(float(xs["tau_ref4"]) - s["cal"]["m_k4_l0"]["tau"]) < 1e-10
    p = a.out / (a.model + ("_smoke.npz" if a.smoke else "_readout.npz"))
    if not p.exists():
        with p.open("xb") as f:
            d.g.np.savez(f, **xs)
    with d.g.np.load(p, allow_pickle=False) as back:
        assert set(back) == set(xs) and all(
            d.g.np.array_equal(xs[k], back[k]) for k in xs
        )
        if a.smoke:
            fresh = d.live(
                [r["question"] for r in d.rows["tq"]],
                dict(cal, **{k: back[k] for k in xs if k.startswith("w_")}),
            )
            assert fresh == d.live([r["question"] for r in d.rows["tq"]], cal)
            print("reload", [(z["action"], z["text"][:33]) for z in fresh])
        else:
            save(
                a.out / (a.model + "_readout.json"),
                {
                    "sha": sha(p),
                    "arrays": {k: digest(v.tobytes()) for k, v in xs.items()},
                    "layer": d.L,
                },
            )
    print(a.model, sha(p))


if __name__ == "__main__":
    main()
