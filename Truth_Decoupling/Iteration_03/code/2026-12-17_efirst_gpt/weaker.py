"""One extra short probe at a natural C gap on the selected additions. No final decode."""

import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for k in ("source", "prev", "split", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    m = a.model
    sys.path.insert(0, str(a.split.resolve()))
    import probe_split80_pure as sp

    bs = 8 if "27b" in m else 16
    live = json.loads((a.out / (m + "_live.json")).read_bytes())
    b, doc, cfg, ident, old, _, c, train, _ = sp.r2.load_model_and_artifacts(
        m, a.source, a.prev
    )
    assert len(train) == 80 and cfg["c_strength"] > 1
    cal = sp.calibrate_pure80_all(b, m, ident, old, c, train, bs)
    assert abs(live["tau"] - cal["tau_ref4"]) < 1e-6
    e = float(cfg["e_strength"]) * float(old["gap"])
    cc = -float(c["gap"])
    assert abs(live["c"] - cc * cfg["c_strength"]) < 1e-6
    out = {}
    for tag in live["cohorts"]:
        rows = doc["cohorts"][tag]
        lrows = live["cohorts"][tag]
        decisions = []
        for j in range(0, len(rows), bs):
            part = lrows[j : j + bs]
            if not any(z["choice"] == "extra" for z in part):
                continue
            qs = [r["question"] for r in rows[j : j + bs]]
            n = len(qs)
            r = sp.rollout_split(
                b,
                qs,
                ident["prompt_systems"]["x"],
                ident["user_template"],
                cal["resp_L"],
                4,
                old,
                [e] * n,
                [e] * n,
                c,
                [cc] * n,
                bs,
                False,
                5,
            )
            vals = r["z4"] @ cal["w_ref4"]
            for i, z in enumerate(part):
                if z["choice"] != "extra":
                    continue
                assert z["id"] == rows[i + j]["id"]
                cut = max(z["ref_x"], cal["tau_ref4"])
                assert z["ref_ec"] > cut
                decisions.append([z["id"], bool(vals[i] > cut), float(vals[i]), cut])
                if a.smoke:
                    print("test", decisions[-1], r["outs"][i]["text"])
            if a.smoke:
                break
        out[tag] = decisions
        if a.smoke and decisions:
            break
        print(m, tag, sum(z[1] for z in decisions), len(decisions))
    if not a.smoke:
        (a.out / (m + "_weak.json")).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
