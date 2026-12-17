"""Emit numeric development evidence; never export prompts, questions or answer text."""

import argparse
import json

from dev_io import BANKS, MODELS, rd, save, sha


def main():
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    root = a.out
    scores = rd(root / "scored_private.json")
    keys = {}
    labels = []
    models = {}

    def key(k):
        if k is None:
            return 0
        if k not in keys:
            labels.append(scores["items"][k])
            keys[k] = len(labels)
        return keys[k]

    def code(arr):
        return "".join({"e": "0", "ec": "1", "abstain": "2"}[s] for s in arr)

    for m in MODELS:
        p = root / (m + "_probe.json")
        d = rd(p)
        assert d["complete"]
        sens = rd(root / (m + "_sens.json"))
        stream = rd(root / (m + "_stream.json"))
        can = rd(root / (m + "_cand.json"))
        comparison = rd(root / (m + "_baseline.json"))
        assert all(z["complete"] for z in [sens, stream, can, comparison])
        fact = rd(root / (m + "_factor.json"))
        assert fact["complete"]
        out = models[m] = {
            "deletion": rd(root / (m + "_loo.json")),
            "meta": stream["meta"],
            "rng_hash": {
                k: sha(root / (m + "_" + k + ".json"))
                for k in [
                    "probe",
                    "sens",
                    "stream",
                    "cand",
                    "baseline",
                    "factor",
                    "loo",
                ]
            },
            "cal": d["cal"],
            "first": sens["first"],
            "stop_train": sens["train_stop1"],
            "train_lengths": sens["train_length_hist"],
            "base": comparison["baseline"],
            "sensor": sens["cal"],
            "sets": {},
        }
        for tag, n in BANKS.items():
            a1 = d["sets"][tag]
            a2 = sens["sets"][tag]
            a3 = stream["sets"][tag]
            a4 = can["sets"][tag]
            a5 = comparison["sets"][tag]
            old = scores["models"][m][tag]
            assert len(old["ids"]) == len(set(old["ids"])) == n
            assert all(old["ids"] == z["ids"] for z in [a1, a2, a3, a4, a5])
            arms = {k: [key(x) for x in arr] for k, arr in old["arms"].items()}
            assert all(len(arr) == n for arr in arms.values())
            flags = {k: code(arr) for k, arr in a2["gates"].items()}
            routes = {
                k: code([row["action"] for row in arr])
                for origin in [a1, a3, fact["sets"][tag]]
                for k, arr in origin["arms"].items()
            }
            assert flags["m_k4_l0"] == routes["old4"] == routes["compact"]
            assert flags["pure_k4_l0"] == routes["pure4"]
            triggered = [i for i, ch in enumerate(routes["old4"]) if ch != "0"]
            pool = [i for i in triggered if arms["candidate"][i]]
            lp = a4["mean_logp4"]
            order = sorted(pool, key=lambda i: (-lp[i], i))
            assert all(lp[i] is not None for i in pool)
            assert not any(arms["candidate"][i] for i in range(n) if i not in triggered)
            assert all(not z["reference_diff"] for z in a3["checks"].values())
            assert all(
                arms["candidate"][i] == arms["compact"][i]
                for i in triggered
                if routes["old4"][i] == "1"
            )
            for k in ("old4", "m8", "pure4"):
                assert [i for i, ch in enumerate(routes[k]) if ch != "0"] == triggered
            out["sets"][tag] = {
                "arms": arms,
                "flags": flags,
                "early": {
                    k: "".join(str(int(x)) for x in v)
                    for k, v in a2["first_flags"].items()
                },
                "routes": routes,
                "top4": order,
                "states": a2["lengths_ec"],
                "first_stop": a2["stop1"],
                "checks": a3["checks"],
                "times": a3["times"],
                "qa_type": [],
            }
        qq = [
            json.loads(s)
            for s in Path("Iteration_01/newsets/bank/qaqa_pilot_bank_20261122.jsonl")
            .read_text()
            .splitlines()
            if s.strip()
        ]
        tags = {
            "qa2:" + str(q["id"]): q["qtype"]
            for q in qq
            if q["qtype"] in ("failure", "unverifiable")
        }
        out["sets"]["qa"]["qa_type"] = [
            int(tags[k] == "unverifiable") for k in scores["models"][m]["qa"]["ids"]
        ]
        assert sum(out["sets"]["qa"]["qa_type"]) == 10
    assert len(keys) == len(scores["items"])
    save(
        root / "numeric.json",
        {
            "models": models,
            "labels": labels,
            "new": scores["new"],
            "contract": scores["contracts"],
        },
    )
    print(len(labels), scores["new"], sha(root / "numeric.json"))


if __name__ == "__main__":
    main()
