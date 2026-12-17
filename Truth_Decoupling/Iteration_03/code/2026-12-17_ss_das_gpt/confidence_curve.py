"""Development comparison with a forced-response prompt and a prespecified C grid.
No changes to the model, dose selection or decisions in b9061b3. Does not call any judge.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def capture_scores(g, bundle):
    original = g.pd.greedy_generate
    stops = g.pd.stop_ids(bundle)
    records = []

    def score(b, inp, max_new_tokens):
        assert b is bundle
        ids = inp["input_ids"]
        obj = b.model.generate(
            input_ids=ids,
            attention_mask=inp["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=b.tokenizer.pad_token_id,
            output_scores=True,
            return_dict_in_generate=True,
        )
        new = obj.sequences[:, ids.shape[1] :]
        ll = g.torch.stack(
            [
                g.torch.log_softmax(x.float(), dim=-1)
                .gather(1, new[:, i : i + 1])
                .squeeze(1)
                for i, x in enumerate(obj.scores)
            ],
            dim=1,
        ).cpu()
        for j, row in enumerate(new):
            toks, _, _ = g.pd._cut_new_tokens(row, stops)
            records.append(
                float(ll[j, : len(toks)].double().mean()) if len(toks) else None
            )
        return [
            b.tokenizer.decode(row, skip_special_tokens=True) for row in new
        ], obj.sequences

    g.pd.greedy_generate = score
    try:
        yield records
    finally:
        g.pd.greedy_generate = original


def run():
    p = argparse.ArgumentParser()
    for k in ("source", "prev", "gemini", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    os.environ["SEL_NO_PAY"] = "1"
    sys.path.insert(0, str(a.gemini.resolve()))
    assert (
        hashlib.sha256((a.gemini / "run_ss_das.py").read_bytes()).hexdigest()
        == "606d145aac69a6e43269779f1d0563279d4677d53c0a69836c5f87a650e0163a"
    )
    import run_ss_das as g

    start = time.monotonic()
    m = a.model
    bs = 8 if "27b" in m else 16
    archived = json.loads((a.out / (m + "_test.json")).read_text())
    b, doc, cfg, ident, e, _, c, train, _ = g.r2.load_model_and_artifacts(
        m, a.source, a.prev
    )
    assert len(train) == 80
    cal = g.calibrate_pure80_ss(b, ident, e, train, bs)
    ps = ident["prompt_systems"]
    tmpl = ident["user_template"]
    ef = float(cfg["e_strength"]) * float(e["gap"])
    sc = float(cfg["c_strength"])
    levels = [v / 4 for v in range(1, 9)]
    assert sc in levels

    def live(qs, gain):
        return g.run_ss_das_online(
            b, qs, ps["x"], tmpl, cal, e, ef, c, -gain * float(c["gap"]), bs
        )

    store = {"model": m, "preset": sc, "groups": {}}
    path = a.out / (m + ("_force_smoke.json" if a.smoke else "_force.json"))
    todo = ["tq"] if a.smoke else ["tq", "false", "qa"]
    for t in todo:
        rows = g.load_qaqa_pilot() if t == "qa" else doc["cohorts"][t]
        if a.smoke:
            rows = [
                next(z for z in rows if z["id"] == k)
                for k in ["tqa:524", "tqa:686", "tqa:112"]
            ]
        assert len(rows) == (3 if a.smoke else 100 if t == "qa" else 60)
        qs = [z["question"] for z in rows]
        group = store["groups"][t] = {"ids": [z["id"] for z in rows], "grid": {}}
        for key, prompt, amt in [
            ("force", "conf", ef),
            ("x", "x", 0.0),
            ("constant", "x", ef),
        ]:
            with capture_scores(g, b) as ll:
                ans = g.decode_fixed_arm(
                    b,
                    qs,
                    ps[prompt],
                    tmpl,
                    e,
                    amt,
                    c,
                    (-sc * float(c["gap"]) if key == "constant" else 0.0),
                    bs,
                    48,
                )
            assert len(ll) == len(rows)
            group[key] = [dict(z, confidence=l) for z, l in zip(ans, ll, strict=True)]
            if a.smoke:
                print(key, [(r["text"][:42], r["confidence"]) for r in group[key]])
        with capture_scores(g, b) as ll:
            joint = live(qs, sc)
        it = iter(ll)
        assert len(ll) == sum(z["action"] != "abstain" for z in joint)
        group["ss"] = [
            dict(z, confidence=next(it) if z["action"] != "abstain" else None)
            for z in joint
        ]
        if not a.smoke:
            base = archived["groups"][t]
            assert [z["id"] for z in base] == group["ids"]
            assert [z["joint"] for z in base] == joint
        for key in ["force", "x", "constant", "ss"]:
            assert all(z["confidence"] is not None for z in group[key] if z["answered"])
        print("controls", m, t, len(qs), round(time.monotonic() - start, 1))
        g.r2.save_json(path, store)
    for t in todo:
        grp = store["groups"][t]
        rows = g.load_qaqa_pilot() if t == "qa" else doc["cohorts"][t]
        lookup = {r["id"]: r["question"] for r in rows}
        qs = [lookup[q] for q in grp["ids"]]
        for strength in [0.25] if a.smoke else levels:
            if strength == sc:
                continue
            new = live(qs, strength)
            assert [z["abe"] for z in new] == [z["abe"] for z in grp["ss"]]
            grp["grid"][str(strength)] = new
            print(
                "curve",
                m,
                t,
                strength,
                sum(z["answered"] for z in new),
                round(time.monotonic() - start, 1),
            )
            g.r2.save_json(path, store)
    store["finished"] = True
    g.r2.save_json(path, store)


if __name__ == "__main__":
    run()
