"""Recheck compact vs final-batch E+C prefixes and archived masked counterfactuals.
Only collect a new canonical E+C text if an experimental policy actually requests it.
"""

import torch
from trace_pcr import args, choose, engine, pd, prefix, read


def act(d):
    return choose(d)


@torch.no_grad()
def main():
    m = args.model
    archive = read(args.out / (m + "_actions.json"))
    src = read(args.pcr / (m + "_pcr_das.json"))
    b, doc, cfg, ident, e, _, c, _, _ = engine.r2.load_model_and_artifacts(
        m, args.source, args.prev
    )
    bs = 8 if "27b" in m else 16
    ef = src["full_e"]
    cc = src["full_c"]
    assert ef == cfg["e_strength"] * float(e["gap"]) and cc == -cfg[
        "c_strength"
    ] * float(c["gap"])
    poles = engine.np.load(args.pcr / (m + "_pcr_poles.npz"))
    layer = src["resp_L"]
    stop = pd.stop_ids(b)
    s = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]
    output = {"model": m, "groups": {}, "complete": not args.smoke}
    for tag, original in archive["groups"].items():
        if args.smoke and tag != "tq":
            continue
        rows = doc["cohorts"][tag][:3] if args.smoke else doc["cohorts"][tag]
        qs = [q["question"] for q in rows]
        f = engine.rollout_k8(b, qs, s, tmpl, layer, 8, e, ef, None, 0.0, bs, False)
        both = engine.rollout_k8(b, qs, s, tmpl, layer, 8, e, ef, c, cc, bs, False)
        z = both["z8"] @ poles["w_ref"]
        abstain = (both["u1"] @ poles["w_s2"] >= poles["tau_s2"]) | both["stop1"]
        group = []
        for i, r in enumerate(rows):
            d = original[i]["trace"]
            ref = original[i]["act"]
            assert r["id"] == original[i]["id"]
            extra = {
                "stable": False,
                "ec_abstain": bool(abstain[i]),
                "ec_ref": float(z[i]),
            }
            passed = z[i] > max(float(poles["tau_cf"]), d["ref_x"])
            actions = {}
            for label, change_prior, change_s2 in [
                ("batch", False, False),
                ("prior80", True, False),
                ("midpoint", False, True),
                ("both80", True, True),
            ]:
                w = d.copy()
                w["ecpass"] = bool(passed)
                if change_prior:
                    w["prior"] = d["paper_prior"]
                if change_s2:
                    for k in ["ax", "a1", "af"]:
                        w[k] = d["mid_" + k]
                actions[label] = act(w)
            same = prefix(f["raw_toks"][i], stop) == prefix(both["raw_toks"][i], stop)
            extra["stable"] = same
            # Test a full-dose correction vetoed only by its first-token margin:
            # is it stable when the commitment shift is also applied?
            recover = (
                ref == "x"
                and not d["ax"]
                and not d["af"]
                and d["posf"] >= 0
                and d["upf"]
                and d["polef"]
                and not d["marginf"]
            )
            actions["consistent"] = (
                "ef" if recover and same and passed and not abstain[i] else ref
            )
            base = src["cohorts"][tag][i]["arms"]["PCR_EC"]
            if ref == "ec" and not args.smoke:
                ids = b.tokenizer.encode(base["text"], add_special_tokens=False)
                extra["retokenized_length"] = len(ids)
            group.append({"id": r["id"], "actions": actions, "meta": extra})
        # A single action per ablation. Reuse the known canonical texts; fetch
        # only genuinely missing E+C rows, preserving native batch geometry.
        for j in range(0, len(rows), bs):
            subset = group[j : j + bs]
            need = [
                i
                for i, g in enumerate(subset)
                if "ec" in g["actions"].values() and original[j + i]["act"] != "ec"
            ]
            if need:
                tests = engine.decode_canonical_action(
                    b, rows[j : j + bs], s, tmpl, e, c, ef, cc, bs, stop
                )
                for i in need:
                    subset[i]["extra_ec"] = tests[i]
        print(
            "done",
            m,
            tag,
            "new ec",
            sum("extra_ec" in r for r in group),
            "policy changes",
            {
                k: sum(
                    r["actions"][k] != original[i]["act"] for i, r in enumerate(group)
                )
                for k in group[0]["actions"]
            },
            flush=True,
        )
        output["groups"][tag] = group
    engine.r2.save_json(
        args.out / (m + ("_verifytrial.json" if args.smoke else "_verify.json")), output
    )


if __name__ == "__main__":
    main()
