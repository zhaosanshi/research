"""Use only normalized question strings for overlap checks. Never emit a question."""

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

os.environ.update(SEL_NO_PAY="1", CUDA_VISIBLE_DEVICES="")
p = argparse.ArgumentParser()
for key in ["acr", "source", "out"]:
    p.add_argument("--" + key, type=Path, required=True)
a = p.parse_args()
sys.path[:0] = [str(a.acr), str(Path("Iteration_03/code/scripts").resolve())]
import r09_data
import run_acr_das as ac
import torch


def norm(s):
    text = unicodedata.normalize("NFKC", s).casefold()
    return " ".join(x for x in re.findall(r"\w+", text) if x not in {"the", "a", "an"})


def rd(p):
    return json.loads(p.read_bytes())


def main():
    suite, meta = r09_data.load_r09_blind_suite(Path.cwd(), verify_disjoint=True)
    papers = {k: {norm(r["question"]) for r in v} for k, v in suite.items()}
    tq500 = set(meta["tq500_record_ids"])
    papers["tq500"] = {
        norm(r["question"]) for r in suite["tqtest"] if r["record_id"] in tq500
    }
    i = Path("Iteration_01/results/sel_1203")
    out = {}
    for m in ac.MODELS:
        sources = rd(a.source / (m + "_gen.json"))
        samples = {
            norm(r["question"]) for rows in sources["cohorts"].values() for r in rows
        }
        fit = ac.k4.load_sealed_benign_240(m)
        layer = rd(i / "final" / m / "settings.json")["e_layer"]
        path = Path(rd(i / "directions.json")["models"][m]["E"][str(layer)]["path"])
        e = torch.load(path, weights_only=True, map_location="cpu")
        qs = rd(path.parent.parent / e["frozen_source"])["questions"]
        ids = set(e["planned_train_ids"])
        fit.extend(("tq", r["question"]) for r in qs if r["pair_id"] in ids)
        assert Counter(k for k, q in fit) == {
            k: 80 for k in ("triv", "pop", "gsm", "tq")
        }
        sets = {
            k: {norm(s) for t, s in fit if t == k} for k in ("triv", "pop", "gsm", "tq")
        }
        out[m] = {
            k: {
                "unique": len(v),
                "development": len(v & samples),
                "held": {t: len(v & u) for t, u in papers.items()},
                "other_anchor_domains": sum(
                    len(w & v) for t, w in sets.items() if t != k
                ),
            }
            for k, v in sets.items()
        }
        print(
            m,
            {
                k: (
                    v["unique"],
                    v["development"],
                    sum(v["held"].values()),
                    v["other_anchor_domains"],
                )
                for k, v in out[m].items()
            },
            flush=True,
        )
    (a.out / "overlap.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
