"""One selected full decoding per policy, fed by previously measured short probes.
No feature access to scores, case identifiers, question sources or answer text.
"""

import torch
from trace_pcr import args, choose, decode, engine, read


def policy(early, cp, threshold, screen):
    d = early.copy()
    d["ecpass"] = cp > max(threshold, d["ref_x"])
    d["prior"] = d["paper_prior"] if screen else True
    return choose(d)


@torch.no_grad()
def main():
    m = args.model
    b, base, cfg, ident, e, _, c, _, _ = engine.r2.load_model_and_artifacts(
        m, args.source, args.prev
    )
    bs = 8 if "27b" in m else 16
    hold = read(args.out / (m + "_actions.json"))
    other = read(args.out / (m + "_verify.json"))
    assert (
        hold["complete"] and other["complete"] and hold["model"] == other["model"] == m
    )
    threshold = float(engine.np.load(args.pcr / (m + "_pcr_poles.npz"))["tau_cf"])
    ef = float(e["gap"]) * cfg["e_strength"]
    cc = -float(c["gap"]) * cfg["c_strength"]
    amps = {
        "x": (0.0, 0.0),
        "ef": (ef, 0.0),
        "e1": (float(e["gap"]), 0.0),
        "ec": (ef, cc),
        "c": (0.0, cc),
    }
    result = {"complete": not args.smoke, "groups": {}, "model": m}
    for tag, v in hold["groups"].items():
        if args.smoke:
            if tag != "tq":
                continue
            v = v[:3]
        n = len(v)
        qs = base["cohorts"][tag][:n]
        responses = other["groups"][tag][:n]
        assert all(
            r["id"] == z["id"] == q["id"]
            for r, z, q in zip(v, responses, qs, strict=True)
        )
        decisions = {}
        for label, flag in [("paired", True), ("remove_prior", False)]:
            decisions[label] = [
                policy(r["trace"], z["meta"]["ec_ref"], threshold, flag)
                for r, z in zip(v, responses, strict=True)
            ]
        assert decisions["paired"] == [z["actions"]["prior80"] for z in responses]
        decisions["mc80"] = ["c" if key == "ec" else "x" for key in decisions["paired"]]
        out = [{"id": r["id"], "arms": {}} for r in v]
        previous = None
        for k, selected in decisions.items():
            if previous is not None and selected == decisions[previous]:
                for r in out:
                    r["arms"][k] = r["arms"][previous]
            else:
                vals = decode(
                    b, [q["question"] for q in qs], ident, e, c, selected, amps, bs
                )
                for r, a in zip(out, vals, strict=True):
                    a.pop("prefix")
                    r["arms"][k] = a
            previous = k
        print(
            m,
            tag,
            n,
            "different",
            sum(
                l != f
                for l, f in zip(
                    decisions["paired"], decisions["remove_prior"], strict=True
                )
            ),
            flush=True,
        )
        result["groups"][tag] = out
    engine.r2.save_json(
        args.out / (m + ("_trial_prior.json" if args.smoke else "_prior.json")), result
    )


if __name__ == "__main__":
    main()
