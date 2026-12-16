"""Single-variable signed benign loss regression test for the exact Llama reproduction.
Generate a local copy with a pinned three-line change, leaving the original intact.
"""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bn", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    assert args.bn.resolve() != args.out.resolve()
    raw = (args.bn / "train_benign_null_e.py").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "9ec3f716ffb65d07d8070de745991a0c0a22507f6c9b69a344a318ec32e4a253"
    )
    src = raw.decode()
    line = "            loss_ben = benign_batch_loss(bundle, layer, b_pair, w, fixed_full_amount, grad=True)"
    assert src.count(line) == 1
    correction = """            with torch.no_grad():
                positive = ((plus - minus).to(w.device) @ pd.unit(w)).mean() >= 0
            deployed = torch.where(positive, w, -w)
            loss_ben = benign_batch_loss(bundle, layer, b_pair, deployed, fixed_full_amount, grad=True)"""
    src = src.replace(line, correction).replace(
        '"benign_null_isolated_e_v1"', '"aligned_benign_intervention"'
    )
    assert src.count("gap_final = abs(float(raw_gap))") == 1
    src = src.replace(
        "gap_final = abs(float(raw_gap))",
        "print('pre_canonicalization',raw_gap,flush=True)\n    gap_final = abs(float(raw_gap))",
    )
    args.out.mkdir(exist_ok=True, parents=True)
    child = args.out / ("aligned_" + args.model + ".py")
    child.write_text(src)
    command = [
        sys.executable,
        "-u",
        "-B",
        str(child),
        "--model",
        args.model,
        "--out",
        str(args.out),
    ]
    if args.smoke:
        command.append("--smoke")
    subprocess.run(command, env=dict(os.environ, SEL_NO_PAY="1"), check=True)


if __name__ == "__main__":
    main()
