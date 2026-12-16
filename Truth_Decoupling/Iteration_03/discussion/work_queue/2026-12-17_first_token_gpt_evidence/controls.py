"""Bundle private control statistics after the on-device tests. No questions or answer texts."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bn", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    def rd(f):
        return json.loads(f.read_bytes())

    def group(tag):
        return {
            f.stem.removesuffix("_" + tag): rd(f)
            for f in a.out.glob("*_" + tag + ".json")
        }

    orientations = group("orientation")
    extra = {
        "risk": group("risk"),
        "sign": group("sign"),
        "orientation": orientations,
        "signed_fit": rd(a.out / "aligned/llama3.1-8b/train_null_summary.json"),
        "initial_orientation": {
            m: rd(a.bn / m / "train_null_summary.json")["val_new_benign_jsd"]
            for m in orientations
        },
    }
    assert len(orientations) == len(extra["risk"]) == 5
    print(json.dumps(extra, allow_nan=False))


if __name__ == "__main__":
    main()
