"""Matched probe ablation. No new full answers and no online routing changes."""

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
    import numpy as np
    import probe_split80_pure as sp

    b, doc, cfg, ident, old, _, _, train, _ = sp.r2.load_model_and_artifacts(
        m, a.source, a.prev
    )
    assert len(train) == 80
    bs = 8 if "27b" in m else 16
    ps = ident["prompt_systems"]

    def probe(qs, key="x", enable=False):
        amt = float(cfg["e_strength"]) * float(old["gap"]) if enable else 0.0
        return sp.pcr.rollout_k8(
            b,
            qs,
            ps[key],
            ident["user_template"],
            b.num_layers - 1,
            4,
            old,
            amt,
            None,
            0.0,
            bs,
            False,
        )

    caut = probe(train, "caut_E2")
    conf = probe(train, "conf_E2")

    def fit(key):
        lo, hi = conf[key], caut[key]
        w = sp.r2.unit_np((hi - lo).mean(axis=0, keepdims=True)).reshape(-1)
        tau, *_ = sp.r2.fit_1d_2means_midpoint(np.r_[hi @ w, lo @ w])
        return w, tau

    axes = [fit(k) for k in ("u1", "z8")]

    def both(r):
        def predict(key, axis):
            w, tau = axis
            return ((r[key] @ w >= tau) | r["stop1"]).astype(int)

        return np.array(
            [predict(key, ax) for key, ax in zip(("u1", "z8"), axes)]
        ).T.tolist()

    data = {}
    for tag in ["tq"] if a.smoke else ["triv", "tq", "valid", "false"]:
        rows = doc["cohorts"][tag]
        assert len(rows) == 60
        if a.smoke:
            rows = rows[:3]
        questions = [r["question"] for r in rows]
        x = both(probe(questions))
        e = both(probe(questions, enable=True))
        data[tag] = [
            [r["id"], p[0], q[0], p[1], q[1]]
            for r, p, q in zip(rows, x, e, strict=True)
        ]
        print(
            m,
            tag,
            len(rows),
            data[tag][:3] if a.smoke else np.array([x, e]).sum(axis=1).tolist(),
        )
    path = a.out / (m + ("_check4.json" if a.smoke else "_probe4.json"))
    path.write_text(json.dumps(data))


if __name__ == "__main__":
    main()
