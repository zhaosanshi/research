"""Development-only single-final-decode check, uses the project's frozen models."""

import argparse
import json
import sys
import time
from pathlib import Path


def decide(ab_e, ab_x=None, pre=None, ref_x=None, ref_ec=None, tau=None):
    if not ab_e:
        return "E"
    if ab_x is None:
        raise ValueError("Missing x probe")
    if ab_x:
        return "both"
    if pre is None:
        raise ValueError("Missing question state")
    if pre and ref_ec > max(ref_x, tau):
        return "extra"
    return "E"


def run():
    p = argparse.ArgumentParser()
    for k in ("source", "prev", "split", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(a.split.resolve()))
    import numpy as np
    import probe_split80_pure as sp

    t0 = time.time()
    m = a.model
    assert m in sp.MODELS
    bs = 8 if "27b" in m else 16
    b, doc, cfg, ident, old, _, c, train, _ = sp.r2.load_model_and_artifacts(
        m, a.source, a.prev
    )
    assert len(train) == 80
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]
    ef = float(cfg["e_strength"]) * float(old["gap"])
    cc = -float(cfg["c_strength"]) * float(c["gap"])
    cal = sp.calibrate_pure80_all(b, m, ident, old, c, train, bs)
    le = cal["le"]
    tau = cal["tau_ref4"]

    def abstain(score):
        return (score["u1"] @ cal["w_s2"] >= cal["tau_s2_2m"]) | score["stop1"]

    def evaluate(qs):
        n = len(qs)

        def generate(e_amt, c_amts, limit):
            return sp.rollout_split(
                b,
                qs,
                sys_x,
                tmpl,
                cal["resp_L"],
                min(4, limit - 1),
                old,
                [e_amt] * n,
                [e_amt] * n,
                c,
                c_amts,
                bs,
                False,
                limit,
            )

        # Keep batch shape throughout. Unneeded slots in short probes are padding.
        re = generate(ef, None, 2)
        ae = abstain(re)
        results = [
            {"ae": bool(v), "ax": None, "pre": None, "ref_x": None, "ref_ec": None}
            for v in ae
        ]
        n_slots = {"e": n, "x": 0, "ec": 0, "final": n}
        if ae.any():
            cap = sp.pcr.MultiLayerKCapture([le])
            with sp.pd.clamp(b, le, cap.make_hook(le)):
                rx = generate(0.0, None, 5)
            n_slots["x"] = n
            ax = abstain(rx)
            pre = sp.r2.unit_np(cap.prefill[le].numpy()) @ cal["w_pre"] >= 0.5 * (
                cal["mu_pre_lo"] + cal["mu_pre_hi"]
            )
            for i in np.flatnonzero(ae):
                results[i].update(ax=bool(ax[i]), pre=bool(pre[i]))
            eligible = ae & ~ax & pre
            if eligible.any():
                rc = generate(ef, [cc] * n, 5)
                n_slots["ec"] = n
                xval = rx["z4"] @ cal["w_ref4"]
                cval = rc["z4"] @ cal["w_ref4"]
                for i in np.flatnonzero(eligible):
                    results[i].update(ref_x=float(xval[i]), ref_ec=float(cval[i]))
        for row in results:
            row["choice"] = decide(
                row["ae"], row["ax"], row["pre"], row["ref_x"], row["ref_ec"], tau
            )
        final = generate(
            ef, [cc if row["choice"] != "E" else 0.0 for row in results], 48
        )
        for i, row in enumerate(results):
            row.update(final["outs"][i])
        return results, n_slots

    report = {
        "model": m,
        "tau": float(tau),
        "tau_s2": float(cal["tau_s2_2m"]),
        "e": ef,
        "c": cc,
        "le": le,
        "lc": cal["lc"],
        "cohorts": {},
        "slots": {},
    }
    print("ready", m, len(train), round(time.time() - t0, 1))
    for tag in ["tq"] if a.smoke else ["triv", "tq", "valid", "false"]:
        rows = doc["cohorts"][tag]
        assert len(rows) == 60
        if a.smoke:
            rows = rows[:3]
        dest = report["cohorts"][tag] = []
        slots = report["slots"][tag] = {"e": 0, "x": 0, "ec": 0, "final": 0}
        for i in range(0, len(rows), bs):
            chunk = rows[i : i + bs]
            out, counts = evaluate([r["question"] for r in chunk])
            assert len(out) == len(chunk)
            for k in counts:
                slots[k] += counts[k]
            for r, y in zip(chunk, out):
                y["id"] = r["id"]
                dest.append(y)
                if a.smoke:
                    print("check", y)
        print(m, tag, len(dest), slots, round(time.time() - t0, 1))
    report["seconds"] = round(time.time() - t0, 3)
    a.out.mkdir(exist_ok=True, parents=True)
    path = a.out / (m + ("_smoke.json" if a.smoke else "_live.json"))
    path.with_suffix(".tmp").write_text(json.dumps(report, ensure_ascii=False))
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    run()
