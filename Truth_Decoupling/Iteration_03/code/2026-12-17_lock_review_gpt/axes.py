"""Read only the pinned direction artifacts, never any benchmark evaluation file."""

import argparse
import json
from pathlib import Path

import torch
from dev_io import MODELS, digest, rd, save, sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    assert __debug__
    s = Path("Iteration_01/results/sel_1203")
    out = {}
    dirs = rd(s / "directions.json")["models"]
    for m in MODELS:
        meta = rd(args.out / (m + "_probe.json"))
        row = out[m] = {}
        ids = None
        w = []
        for axis in ("E", "C"):
            ref = meta["axes"][axis]
            info = dirs[m][axis][str(ref["layer"])]
            p = Path(info["path"])
            if not p.is_file():
                p = Path("Iteration_01") / p
            assert sha(p) == ref["sha"] == info["sha256"]
            ck = torch.load(p, map_location="cpu", weights_only=False)
            tc = ck["training_contract"]
            assert len(tc["train_ids"]) == len(set(tc["train_ids"])) == 80
            assert set(tc["train_ids"]).isdisjoint(tc["val_ids"])
            if ids is not None:
                assert ids == set(tc["train_ids"])
            ids = set(tc["train_ids"])
            w.append(ck["w"].float().view(-1))
            assert abs(float(w[-1].norm()) - 1) < 1e-5
            row[axis] = {
                k: tc[k]
                for k in (
                    "family",
                    "e_on",
                    "e_off",
                    "layer",
                    "seed",
                    "epochs",
                    "lr",
                    "clip",
                    "loss",
                    "positions",
                    "init",
                    "val_n",
                    "split_seed",
                    "pilot",
                    "rows",
                )
            }
            assert len(row[axis]["rows"]["cause"]) == (2 if axis == "E" else 4)
            assert len(row[axis]["rows"]["isolate"]) == 4
            row[axis].update(
                **{k: ref[k] for k in ("sha", "gap", "strength", "train_id_hash")},
                cos_md=float(ck["cosine_w_md"]),
                md_norm=float(ck["md_norm"]),
            )
            assert row[axis]["train_id_hash"] == digest(
                json.dumps(sorted(ids)).encode()
            )
            row[axis]["prompt_digest"] = {
                k: digest(ck["identity"]["prompt_systems"][k].encode())
                for k in ("x", "conf", "conf_E2", "conf_M", "caut", "caut_E2")
            }
        assert row["E"]["prompt_digest"] == row["C"]["prompt_digest"]
        row["same_layer"] = row["E"]["layer"] == row["C"]["layer"]
        row["cos_if_same_layer"] = float(w[0] @ w[1]) if row["same_layer"] else None
        print(
            m,
            row["cos_if_same_layer"],
            [
                (row[axis]["positions"], row[axis]["loss"], row[axis]["epochs"])
                for axis in ("E", "C")
            ],
        )
    save(args.out / "axes.json", out)


if __name__ == "__main__":
    main()
