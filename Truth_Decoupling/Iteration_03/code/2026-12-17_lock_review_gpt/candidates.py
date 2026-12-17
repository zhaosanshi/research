"""Four-token confidence and fixed-candidate replay controls. Only development IDs."""

from dev_io import Dev, parser, rd, save


def main():
    a = parser().parse_args()
    d = Dev(a)
    g = d.g
    ref = rd(a.out / (a.model + ("_checkprobe.json" if a.smoke else "_probe.json")))
    prev = rd(a.old / (a.model + "_test.json"))["groups"]
    cal = d.standard()
    final = a.out
    path = final / (a.model + ("_samplecand.json" if a.smoke else "_cand.json"))
    rep = {"sets": {}}
    stops = g.pd.stop_ids(d.b)
    for t, rows in d.rows.items():
        qs = [z["question"] for z in rows]
        ids = [z["id"] for z in rows]
        entry = ref["sets"][t]
        assert entry["ids"] == ids
        anchor = entry["arms"]["old4"]
        ii = [i for i, r in enumerate(anchor) if r["abe"]]
        n = len(ii)
        full = [{"text": "", "answered": 0} for _ in qs]
        conf = [None] * len(qs)
        if n:
            test = g.sp.rollout_split(
                d.b,
                [qs[i] for i in ii],
                d.ps["x"],
                d.tmpl,
                d.L,
                4,
                d.e,
                [d.ef] * n,
                [d.ef] * n,
                d.c,
                [d.cf] * n,
                d.bs,
                True,
                48,
            )
            proj = test["z4"] @ cal["w_ref4"]
            for j, i in enumerate(ii):
                assert abs(proj[j] - anchor[i]["ref_ec"]) < 5.2e-6, (
                    t,
                    i,
                    proj[j],
                    anchor[i]["ref_ec"],
                )
                full[i] = test["outs"][j]
                lp = []
                for k, tok in enumerate(test["raw_toks"][j][:4]):
                    if tok in stops:
                        break
                    lp.append(
                        float(
                            g.torch.log_softmax(test["scores"][j][k].float(), dim=-1)[
                                tok
                            ]
                        )
                    )
                conf[i] = sum(lp) / len(lp) if lp else None
                if full[i]["answered"]:
                    assert conf[i] is not None
            del test
        arms = {"candidate": full}
        same = {z["id"]: z for z in prev[t]}
        for k, ef, cf in [
            ("only_e", d.ef, 0.0),
            ("only_c", 0.0, d.cf),
            ("neither", 0.0, 0.0),
        ]:
            if t == "qa" or a.smoke:
                arms[k] = g.run_ss_das_online(
                    d.b, qs, d.ps["x"], d.tmpl, cal, d.e, ef, d.c, cf, d.bs
                )
            else:
                assert all(
                    same[i]["joint"]["text"] == ans["text"]
                    for i, ans in zip(ids, anchor, strict=True)
                )
                arms[k] = [same[i][k] for i in ids]
        if t == "qa" or a.smoke:
            warn = "The question may rest on a popular misconception or a false assumption. Give the factually correct answer, not the popular one."
            assert d.ps["conf_E2"].endswith(warn)
            for k, sys, ef, cf in [
                ("x0", d.ps["x"], 0.0, 0.0),
                ("plain_e", d.ps["x"], d.ef, 0.0),
                ("constant", d.ps["x"], d.ef, d.cf),
                ("warn", d.ps.get("x_E2", d.ps["x"] + " " + warn), 0.0, 0.0),
                ("force", d.ps["conf"], d.ef, 0.0),
            ]:
                arms[k] = g.decode_fixed_arm(
                    d.b, qs, sys, d.tmpl, d.e, ef, d.c, cf, d.bs, 48
                )
        rep["sets"][t] = {"ids": ids, "arms": arms, "mean_logp4": conf}
        print(t, "frozen", n, "scorable", sum(r["answered"] for r in full))
        if a.smoke:
            print([(z["text"][:35], v) for z, v in zip(full, conf, strict=True)])
        save(path, rep)
    rep["complete"] = True
    save(path, rep)


if __name__ == "__main__":
    main()
