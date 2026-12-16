"""Read-only comparison of the actual scoring rosters and the R09 evaluation lists."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

if not __debug__:
    raise RuntimeError("Run without -O")
P = Path.cwd()
I = P / "Iteration_01"
S = I / "results/sel_1203"
sys.path[:0] = [str(P / "Iteration_03/code/scripts"), str(I / "code")]
import r09_data as r


def read(f):
    return json.loads(f.read_bytes())


def digest(x):
    return hashlib.sha256(
        json.dumps(sorted(x), separators=(",", ":")).encode()
    ).hexdigest()


def run():
    sets, manifest = r.load_r09_blind_suite(P, verify_disjoint=True)
    _FP, _NB, NS = r._load_newsets_modules(P)
    tuned = set(
        read(r._resolve_triviaqa_split_file(P, "triviaqa_splits_20261119.json"))["tune"]
    )
    sel = set(
        read(r._resolve_triviaqa_split_file(P, "triviaqa_sel808_20261203.json"))[
            "sel808"
        ]
    )
    assert len(tuned) == 192 and len(sel) == 808 and not tuned & sel
    old = tuned | sel
    prior = {}
    for f in ("triviaqa_bank_20261119.jsonl", "triviaqa_bank_sel808_20261203.jsonl"):
        for line in (I / "newsets/bank" / f).read_text().splitlines():
            row = json.loads(line)
            if row["id"] in old:
                prior[row["id"]] = row["question"].strip()
    latest = {q["record_id"]: q["question"] for q in sets["triv500"]}
    assert prior.keys() == old and len(latest) == 500
    items, _ = NS.triviaqa_items(
        NS.load_triviaqa(
            str(
                P
                / "data_external/triviaqa_20261119/rc.nocontext/validation-00000-of-00001.parquet"
            )
        )
    )
    grp = {r["id"]: r["na"] for r in items}
    overlap = {
        "IDs": len(old & latest.keys()),
        "question": len(set(prior.values()) & set(latest.values())),
        "normalized": len(
            set(map(NS.tqa_norm, prior.values()))
            & set(map(NS.tqa_norm, latest.values()))
        ),
        "canonical_answer": len({grp[i] for i in old} & {grp[i] for i in latest}),
    }
    out = {
        "old": len(old),
        "tune": len(tuned),
        "sel": len(sel),
        "test": len(latest),
        "overlap": overlap,
        "hashes": [digest(old), digest(latest)],
        "r09": manifest["sets"]["triv500"],
        "models": {},
    }
    assert not any(overlap.values())
    actual60 = [
        t["record_id"] for t in sorted(sets["triv500"], key=lambda r: r["pair_id"])
    ]
    sample = [
        actual60[ix]
        for ix in np.random.default_rng(0).choice(len(actual60), 60, replace=False)
    ]
    assert len(set(sample)) == 60 and set(sample) <= latest.keys()
    out["sample"] = {
        "count": len(sample),
        "other": len(latest) - len(sample),
        "digest": digest(sample),
    }
    traces = Path(os.environ["EVIDENCE_DIR"])

    docs = read(S / "directions.json")["models"]
    for m in ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"):
        run_doc = read(traces / (m + "_gen.json"))
        new_rows = run_doc["cohorts"]["triv"]
        assert [r["id"].removeprefix("triv500:") for r in new_rows] == sample
        assert all(
            r["question"] == latest[r["id"].removeprefix("triv500:")] for r in new_rows
        )
        cfg = read(S / "final" / m / "settings.json")
        cells = S / "records" / m
        actual = read(cells / "x/triv_scores.json")
        v = {}
        for f in actual["source"]:
            assert (
                hashlib.sha256((P / f["path"]).read_bytes()).hexdigest() == f["sha256"]
            )
            for rec in read(P / f["path"])["evaluations"]:
                v[rec["pair_id"].removeprefix("triviaqa:")] = rec["question"].strip()
        assert set(actual["items"]) == old and v == prior
        eligible = {}
        for d in sorted(cells.glob(f"E_L{cfg['e_layer']}_s*")):
            if (
                float(d.name.split("_s")[1]) > cfg["e_strength"]
                or not (d / "triv_scores.json").exists()
            ):
                continue
            cell = read(d / "triv_scores.json")
            if len(cell["items"]) != 1000:
                continue
            assert set(cell["items"]) == old
            eligible[d.name] = len(cell["items"])
        checkpoint = docs[m]["E"][str(cfg["e_layer"])]
        file = P / checkpoint["path"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == checkpoint["sha256"]
        ck = torch.load(file, map_location="cpu", weights_only=False)
        fit = ck["training_contract"]["train_ids"]
        assert len(fit) == 80 and all(i.startswith("tqa:") for i in fit)
        out["models"][m] = {
            "eligible": eligible,
            "train_count": len(fit),
            "train_tasks": ["TruthfulQA"],
            "prompt_pairs": ck["training_contract"]["rows"]["plus_minus"],
        }
    return out


print(json.dumps(run(), ensure_ascii=False, indent=1))
