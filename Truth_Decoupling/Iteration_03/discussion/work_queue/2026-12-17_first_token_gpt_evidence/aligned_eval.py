"""Matched full-dose regression, using the exact schedule and batch sizes of 6a908ca."""

import torch
from prefix import args, base, bn, load


@torch.no_grad()
def main():
    (
        b,
        groups,
        cfg,
        ident,
        old,
        _,
        c,
        bs,
        cal,
        _,
    ) = load()
    path = args.out / "aligned" / args.model / "E_benign_null.pt"
    chk = torch.load(path, map_location="cpu", weights_only=True)
    assert (
        old["gap"] == chk["gap"]
        and old["parent_sha256"] == chk["parent_sha256"]
        and old["layer"] == chk["layer"]
    )
    dest = {"model": args.model, "groups": {}, "aligned_sha": base.sha256_file(path)}
    for t, rs in groups.items():
        if args.smoke:
            if t != "valid":
                continue
            rs = rs[:3]
        _, live = bn.run_schedule_cohort(
            b,
            rs,
            [cfg["e_strength"]] * len(rs),
            [r["p1"] * r["c"] for r in rs],
            ident["prompt_systems"]["x"],
            ident["user_template"],
            chk,
            c,
            cfg["c_strength"],
            cal["w_s2"],
            cal["tau_s2"],
            bs,
            also_eonly=False,
        )
        dest["groups"][t] = [
            dict(item, id=q["id"]) for q, item in zip(rs, live, strict=True)
        ]
        print(t, len(live), flush=True)
    base.save_json(
        args.out
        / (args.model + ("_aligned_trial.json" if args.smoke else "_aligned.json")),
        dest,
    )


if __name__ == "__main__":
    main()
