"""Fixed action diagnostic. Change only whether the last decode removes abstention slots."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for name in ("gemini", "out", "source", "prev"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(a.gemini.resolve()))
    import run_ss_das as g

    assert (
        hashlib.sha256((a.gemini / "run_ss_das.py").read_bytes()).hexdigest()
        == "606d145aac69a6e43269779f1d0563279d4677d53c0a69836c5f87a650e0163a"
    )
    m = a.model
    src = (a.gemini / "run_ss_das.py").read_text()
    line = 'decode_idx = [i for i in range(n_q) if actions[i] != "abstain"]'
    assert src.count(line) == 1
    # Outputs of the extra padding rows are ignored by the unmodified final collection loop.
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=a.out) as staging:
        Path(staging, "padded_b9061b3.py").write_text(
            src.replace(line, "decode_idx = list(range(n_q))")
        )
        sys.path.insert(0, staging)
        import padded_b9061b3

        sys.path.pop(0)
        replay = padded_b9061b3.run_ss_das_online
    b, doc, cfg, ident, e, _, c, train, _ = g.r2.load_model_and_artifacts(
        m, a.source, a.prev
    )
    bs = 8 if "27b" in m else 16
    cal = g.calibrate_pure80_ss(b, ident, e, train, bs)
    ef = float(cfg["e_strength"]) * float(e["gap"])
    cc = -float(cfg["c_strength"]) * float(c["gap"])
    src_data = json.loads((a.out / (m + "_test.json")).read_text())["groups"]
    dest = {}
    selected = {
        "llama3.1-8b": ["qa"],
        "qwen3.5-9b": ["tq", "false", "qa"],
        "qwen3.8-27b": ["tq"],
    }
    for t in ["tq"] if a.smoke else selected[m]:
        rows = g.load_qaqa_pilot() if t == "qa" else doc["cohorts"][t]
        if a.smoke:
            rows = rows[:3]
        qs = [r["question"] for r in rows]
        args = (
            b,
            qs,
            ident["prompt_systems"]["x"],
            ident["user_template"],
            cal,
            e,
            ef,
            c,
            cc,
            bs,
        )
        mod = replay(*args)
        if a.smoke:
            raw = g.run_ss_das_online(*args)
            print(
                [
                    (v["action"], v["text"][:48], z["text"][:48])
                    for v, z in zip(raw, mod, strict=True)
                ]
            )
            assert [z["action"] for z in mod] == [v["action"] for v in raw]
            return
        findings = []
        for i, (r, z, prev) in enumerate(zip(rows, mod, src_data[t], strict=True)):
            assert r["id"] == prev["id"]
            orig = prev["joint"]
            assert all(
                z[key] == orig[key]
                for key in ("action", "abe", "ref_ec", "trial_tokens")
            )
            if z["text"] != orig["text"]:
                findings.append(r["id"])
            assert z["text"] == prev["same_batch"]["text"], (m, t, r["id"])
        dest[t] = {"n": len(rows), "changes": findings}
        print(m, t, dest[t])
    g.r2.save_json(a.out / (m + "_pad.json"), dest)


if __name__ == "__main__":
    main()
