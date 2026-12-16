"""Reproduce the original optimizer and log the sign immediately BEFORE canonicalization.
Keeps checkpoints separate. Does not alter the losses or update the language model.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--bn", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()
sys.path.insert(0, str(args.bn))
import torch
import train_benign_null_e as train


def main():
    assert (
        hashlib.sha256(Path(train.__file__).read_bytes()).hexdigest()
        == "9ec3f716ffb65d07d8070de745991a0c0a22507f6c9b69a344a318ec32e4a253"
    )
    dest = args.out / "reproduction"
    target = dest / args.model / "E_benign_null.pt"
    assert not target.exists()
    expected = torch.load(
        args.bn / args.model / target.name, map_location="cpu", weights_only=True
    )
    raw = []
    original = train.fd.difference_stats

    def watch(hp, hm, w):
        d = original(hp, hm, w)
        raw.append((float(d["mean"]), w.detach().cpu().clone()))
        return d

    train.fd.difference_stats = watch
    sys.argv = [str(train.__file__), "--model", args.model, "--out", str(dest)]
    train.main()
    actual = torch.load(target, map_location="cpu", weights_only=True)
    g, w = raw[-1]
    assert torch.equal(w if g >= 0 else -w, actual["w"])
    v = {
        "raw_gap": g,
        "flipped": g < 0,
        "same_as_published": bool(torch.equal(expected["w"], actual["w"])),
        "max_abs_delta": float((actual["w"] - expected["w"]).abs().max()),
        "cosine": float(expected["w"] @ actual["w"]),
        "epochs": len(actual["metrics"]["history"]),
    }
    print("SIGN", v)
    (args.out / (args.model + "_sign.json")).write_text(json.dumps(v, allow_nan=False))


if __name__ == "__main__":
    main()
