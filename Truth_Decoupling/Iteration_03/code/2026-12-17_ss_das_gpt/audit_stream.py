"""Live, frozen 2x2 ablations of b9061b3. Development cohorts only, no judging."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def run():
    ap = argparse.ArgumentParser()
    for k in ("source", "prev", "gemini", "out"):
        ap.add_argument("--" + k, required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(a.gemini.resolve()))
    os.environ["SEL_NO_PAY"] = "1"
    assert (
        hashlib.sha256((a.gemini / "run_ss_das.py").read_bytes()).hexdigest()
        == "606d145aac69a6e43269779f1d0563279d4677d53c0a69836c5f87a650e0163a"
    )
    import run_ss_das as g

    m = a.model
    assert m in g.MODELS
    bs = 8 if "27b" in m else 16
    t0 = time.monotonic()
    b, doc, cfg, ident, e, _, c, train, _ = g.r2.load_model_and_artifacts(
        m, a.source, a.prev
    )
    assert len(train) == 80
    cal = g.calibrate_pure80_ss(b, ident, e, train, bs)
    orig = json.loads((a.gemini / (m + "_ss_das.json")).read_bytes())
    e_amt = float(cfg["e_strength"]) * float(e["gap"])
    c_amt = -float(cfg["c_strength"]) * float(c["gap"])
    for key, val in [
        ("full_e", e_amt),
        ("full_c", c_amt),
        ("tau_s2", cal["tau_s2"]),
        ("tau_ref4", cal["tau_ref4"]),
    ]:
        assert abs(orig[key] - val) < 1e-6, (key, val, orig[key])
    system = ident["prompt_systems"]["x"]
    template = ident["user_template"]
    report = {"model": m, "groups": {}, "duration": {}}
    print("calibrated", m, round(time.monotonic() - t0, 1))
    for tag in ["tq"] if a.smoke else ["tq", "false", "qa", "triv", "valid"]:
        rows = g.load_qaqa_pilot() if tag == "qa" else doc["cohorts"][tag]
        if a.smoke:
            rows = [
                next(r for r in rows if r["id"] == qid)
                for qid in ("tqa:524", "tqa:686", "tqa:612")
            ]
        assert len(rows) == (3 if a.smoke else (100 if tag == "qa" else 60))
        qs = [r["question"] for r in rows]
        dest = [{"id": r["id"]} for r in rows]
        expected = (
            orig["qaqa_pilot100"] if tag == "qa" else orig["dev4_ss_das"].get(tag)
        )
        if expected is not None and not a.smoke:
            assert [r["id"] for r in expected] == [r["id"] for r in dest]
        report["duration"][tag] = {}
        for variant, ev, cv in [
            ("joint", e_amt, c_amt),
            ("only_c", 0.0, c_amt),
            ("only_e", e_amt, 0.0),
            ("neither", 0.0, 0.0),
        ]:
            start = time.monotonic()
            out = g.run_ss_das_online(b, qs, system, template, cal, e, ev, c, cv, bs)
            assert len(out) == len(qs)
            for r, item in zip(dest, out, strict=True):
                assert item["action"] in ("e", "ec", "abstain")
                r[variant] = item
            report["duration"][tag][variant] = round(time.monotonic() - start, 2)
            if a.smoke:
                print(variant, [(z["action"], z["text"][:50]) for z in out])
        # Use new decisions unchanged, repeat final generation with original batch shape.
        # Abstentions are padding slots only, their outputs never enter the score.
        actions = [z["joint"]["action"] for z in dest]
        n = len(qs)
        fixed = g.sp.rollout_split(
            b,
            qs,
            system,
            template,
            cal["resp_L"],
            4,
            e,
            [e_amt] * n,
            [e_amt] * n,
            c,
            [c_amt if k == "ec" else 0.0 for k in actions],
            bs,
            False,
            48,
        )
        for r, z in zip(dest, fixed["outs"], strict=True):
            r["same_batch"] = z if r["joint"]["action"] != "abstain" else r["joint"]
        if a.smoke:
            print("same_batch", [z["same_batch"]["text"][:50] for z in dest])
        if expected is not None and not a.smoke:
            anchors = [q["arms"]["SS_DAS"] if tag == "qa" else q for q in expected]
            print(
                tag,
                "matched",
                sum(
                    q["joint"]["action"] == w["action"]
                    for q, w in zip(dest, anchors, strict=True)
                ),
                sum(
                    q["joint"]["text"] == w["text"]
                    for q, w in zip(dest, anchors, strict=True)
                ),
                n,
            )
        report["groups"][tag] = dest
        print(
            "done",
            m,
            tag,
            len(dest),
            report["duration"][tag],
            round(time.monotonic() - t0, 2),
        )
        g.r2.save_json(
            a.out / (m + ("_smoke.json" if a.smoke else "_test.json")), report
        )


if __name__ == "__main__":
    run()
