"""Measure confidence only for the frozen one-axis ablations. No new judgments."""

import argparse
import json
import os
import sys
from pathlib import Path

from confidence_curve import capture_scores


def main():
    ap = argparse.ArgumentParser()
    for k in ("source", "prev", "gemini", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.environ["SEL_NO_PAY"] = "1"
    sys.path.insert(0, str(a.gemini.resolve()))
    import run_ss_das as g

    m = a.model
    before = json.loads((a.out / (m + "_test.json")).read_bytes())
    pilot = json.loads((a.gemini / (m + "_ss_das.json")).read_bytes())["qaqa_pilot100"]
    b, doc, cfg, ident, e, _, c, train, _ = g.r2.load_model_and_artifacts(
        m, a.source, a.prev
    )
    bs = 8 if "27b" in m else 16
    cal = g.calibrate_pure80_ss(b, ident, e, train, bs)
    ps = ident["prompt_systems"]
    tmpl = ident["user_template"]
    ef = float(cfg["e_strength"]) * float(e["gap"])
    cc = -float(cfg["c_strength"]) * float(c["gap"])
    out = {}
    for t in ["tq"] if a.smoke else ["tq", "false", "qa"]:
        rows = g.load_qaqa_pilot() if t == "qa" else doc["cohorts"][t]
        if a.smoke:
            rows = rows[:3]
        qs = [r["question"] for r in rows]
        refs = before["groups"][t]
        dest = out[t] = []
        for r in rows:
            dest.append({"id": r["id"]})
        for key in ["only_c", "only_e", "e"]:
            with capture_scores(g, b) as ll:
                if key == "e":
                    preds = g.decode_fixed_arm(
                        b, qs, ps["x"], tmpl, e, ef, c, 0.0, bs, 48
                    )
                else:
                    preds = g.run_ss_das_online(
                        b,
                        qs,
                        ps["x"],
                        tmpl,
                        cal,
                        e,
                        ef if key == "only_e" else 0.0,
                        c,
                        cc if key == "only_c" else 0.0,
                        bs,
                    )
            it = iter(ll)
            for j, (z, pred) in enumerate(zip(dest, preds, strict=True)):
                score = next(it) if pred.get("action") != "abstain" else None
                assert not pred["answered"] or score is not None
                if not a.smoke:
                    if key == "e":
                        ref = (
                            pilot[j]["arms"]["Full_SingleE"]
                            if t == "qa"
                            else rows[j]["arms"]["E_full"]
                        )
                    else:
                        assert refs[j]["id"] == z["id"]
                        ref = refs[j][key]
                    assert (
                        pred["text"] == ref["text"]
                        and pred["answered"] == ref["answered"]
                    ), (m, t, j, key)
                z[key] = score
            assert next(it, None) is None
            if a.smoke:
                print(t, key, [(p["text"][:31], d[key]) for p, d in zip(preds, dest)])
            else:
                print("matched", t, key, len(rows))
    if not a.smoke:
        g.r2.save_json(a.out / (m + "_conf_ablation.json"), out)


if __name__ == "__main__":
    main()
