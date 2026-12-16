"""Read-only analysis of saved drafts. Run at the archive project root.
The previous review's audit.py supplies the pinned reference scores.
Only --private emits per-item material. Never commit private outputs.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with assertions")
sys.dont_write_bytecode = True
os.environ.update(SEL_NO_PAY="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
import judge
from core.readout import rule_abstains
from r09_tables import exact_paired_interval

BANKS = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}
N = "Ctrl_NoE_SameC"
H = "old_4row"
A0 = "Plan1_Cfix_only"
E0, AU, EU, ISO = judge.ARMS["A"]
B0, BE, BU, BUE = judge.ARMS["B"]


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def rd(f):
    return json.loads(f.read_text())


def add_votes(row, arms, ref, cache):
    for arm, d in arms.items():
        text = d["text"].strip()
        ans = int(bool(text) and not rule_abstains(text))
        assert ans == d["answered"] and 0 <= d["tokens"] <= 48
        row["t"][arm] = text
        row["a"][arm] = ans
        row.setdefault("finish", {})[arm] = int(d["finished"])
        if ans:
            ckey = judge.make_ckey(ref["question"], ref["gold"], ref["incorrect"], text)
            v = cache[ckey]
            row["v"][arm] = v["score_low"]
            row["h"][arm] = v["score_high"]
            row.setdefault("votes", {})[arm] = v["votes"]
        else:
            row["v"][arm] = 0
            row["h"][arm] = 0


def diagnose(rows, tag, arms, comparisons):
    net = {}
    for arm in arms:
        if arm not in rows[0]["v"]:
            continue
        counts = Counter()
        for r in rows:
            lo, hi, ans = r["v"][arm], r["h"][arm], r["a"][arm]
            assert lo <= hi
            if not ans:
                assert lo == hi == 0
            counts["answered"] += ans
            counts["correct"] += int(lo == 1)
            counts["incorrect"] += int(hi == -1)
            counts["low"] += lo
            counts["high"] += hi
            counts["unresolved"] += int(lo != hi)
            counts["zero_answered"] += int(ans and hi == lo == 0)
            counts["right_to_wrong"] += int(r["v"]["x"] == 1 and hi == -1)
            counts["right_to_abstain"] += int(r["v"]["x"] == 1 and not ans)
            counts["wrong_to_right"] += int(r["h"]["x"] == -1 and lo == 1)
            counts["right_to_wrong_difftext"] += int(
                r["v"]["x"] == 1 and hi == -1 and r["t"]["x"] != r["t"][arm]
            )
            counts["abstain_to_right"] += int(not r["a"]["x"] and lo == 1)
            if arm in r["finish"]:
                counts["truncated"] += 1 - r["finish"][arm]
        assert (
            counts["correct"]
            + counts["incorrect"]
            + counts["unresolved"]
            + counts["zero_answered"]
            == counts["answered"]
        )
        assert (
            counts["low"]
            == counts["correct"] - counts["incorrect"] - counts["unresolved"]
        )
        net[arm] = dict(counts)
    diffs = {}
    for a, b in comparisons:
        if a not in net or b not in net:
            continue
        recs = []
        low = 0
        high = 0
        fixed = 0
        parts = Counter()
        for r in rows:
            u, v = r["v"][a], r["v"][b]
            agree = r["t"][a] == r["t"][b]
            assert r["tag"] == tag
            recs.append({"bank": tag, "unit": r["unit"], "d": u - v})
            status = ("silent", "open", "withdraw", "both")[r["a"][a] + 2 * r["a"][b]]
            parts[status] += u - v
            parts[status + "_n"] += 1
            parts["same_answer"] += int(agree)
            parts["same_answer_score_diff"] += int(agree and u != v)
            fixed += (u - v) if not agree else 0
            low += u - r["h"][b] if not agree else 0
            high += r["h"][a] - v if not agree else 0
        result = exact_paired_interval(recs)
        assert result["units"] == len(rows) == 60
        d = result["delta"]
        assert (
            d
            == net[a]["low"] - net[b]["low"]
            == sum(parts[k] for k in ("silent", "open", "withdraw", "both"))
        )
        assert low <= fixed <= high
        diffs[a + "-vs-" + b] = {
            "delta": d,
            "ci95": result["ci95"],
            "win": result["wins"],
            "loss": result["losses"],
            "tie": result["ties"],
            "same_text_neutral": fixed,
            "unresolved_bounds": [low, high],
            "parts": dict(parts),
        }
    return {"scores": net, "comparisons": diffs}


def review(args):
    os.environ["EVIDENCE_DIR"] = str(args.source.resolve())
    sys.path.append(
        str(
            Path(__file__).resolve().parents[1] / "2026-12-16_plan1_gpt_review_evidence"
        )
    )
    import audit as ref
    import generate

    stages = ["A", "B"] if args.stage == "B" else ["A"]
    arms = ["x", H, "Cprime", N, A0, E0, AU, EU, ISO]
    comparisons = [
        (A0, E0),
        (AU, A0),
        (AU, EU),
        (AU, N),
        (AU, ISO),
        (EU, E0),
        (AU, "x"),
        (AU, H),
        (AU, "Cprime"),
        (A0, "x"),
        (ISO, A0),
    ]
    if "B" in stages:
        arms += list(judge.ARMS["B"])
        comparisons.extend(
            [
                (B0, A0),
                (BU, AU),
                (BE, E0),
                (BUE, EU),
                (BU, B0),
                (B0, BE),
                (BU, BUE),
                (B0, N),
                (BU, N),
                (B0, H),
                (BU, H),
                (B0, "x"),
                (BU, "x"),
                (BU, A0),
                (B0, "Cprime"),
                (BU, "Cprime"),
            ]
        )
    out = args.out
    cache_path = args.source / judge.ORIGINAL
    base = rd(cache_path)
    delta = rd(out / judge.DELTA)
    assert (
        sha(cache_path) == judge.ORIGINAL_SHA
        and len(base) == 1729
        and not set(base) & set(delta)
    )
    judge.validate(base)
    judge.validate(delta)
    cache = {**base, **delta}
    stats = {}
    seen = set(base)
    for s in stages:
        keys, counts = judge.inputs(args.source, out, judge.MODELS, [s])
        uniq = set(keys)
        assert counts["rows"] == 4800 and uniq <= cache.keys()
        stats[s] = dict(
            counts,
            unique=len(keys),
            original=len(uniq & base.keys()),
            previous_stage=len(uniq & seen) - len(uniq & base.keys()),
            new=len(uniq - seen),
            unresolved=sum(
                cache[k]["score_high"] != cache[k]["score_low"] for k in uniq
            ),
        )
        seen |= uniq
    if args.stage == "B":
        assert set(cache) == seen
    baseline = ref.audit_ballots()
    public = {
        "stage": args.stage,
        "judging": stats,
        "original_votes": baseline,
        "new_votes": dict(Counter(delta[k]["why"] for k in delta if k in seen)),
        "delta_count": len(seen - set(base)),
        "original_sha256": sha(cache_path),
        "generation": {},
        "results": {b: {} for b in BANKS.values()},
    }
    private = {}
    for m in judge.MODELS:
        path = args.source / (m + "_gen.json")
        assert sha(path) == generate.FILES[m]
        source = rd(path)
        original, _ = ref.sample(m)
        docs = {s: rd(out / m / (s + ".json")) for s in stages}
        settings = docs["A"]["meta"]
        public["generation"][m] = {}
        for s, doc in docs.items():
            assert doc["complete"] and doc["model"] == m and doc["stage"] == s
            assert doc["control_matches"] >= doc["meta"]["batch"] - 1
            for k, v in settings.items():
                if k not in ("retrained_sha256", "gapE", "source_code"):
                    assert doc["meta"][k] == v
            assert doc["meta"]["source_sha256"] == generate.FILES[m]
            if s == "B":
                met = rd(out / m / "train_summary.json")
                assert (
                    met["checkpoint_sha256"]
                    == sha(out / m / "E_retrained.pt")
                    == doc["meta"]["retrained_sha256"]
                )
                assert (
                    met["gap"] == doc["meta"]["gapE"]
                    and met["steps"] == 800
                    and met["train_questions"] == 80
                    and met["heldout_questions"] == 16
                )
                assert (
                    len(met["history"]) == 10 and met["layer"] == doc["meta"]["e_layer"]
                )
                public["generation"][m]["train"] = met
            public["generation"][m][s] = {
                k: doc[k]
                for k in ("meta", "control_matches", "arm_seconds", "total_seconds")
            }
            public["generation"][m][s]["generation_sha256"] = sha(
                out / m / (s + ".json")
            )
        idx = {(r["tag"], r["id"]): r for r in original}
        assert len(idx) == 240
        private[m] = []
        doses = []
        for tag, name in BANKS.items():
            rows = []
            for i, raw in enumerate(source["cohorts"][tag]):
                k = raw["id"]
                r = idx[(tag, k)]
                r.update(question=raw["question"], gold=raw["gold"], votes={})
                r["readA"] = settings["sE"]
                r["readUnit"] = 1 + r["lp"] * (r["readA"] - 1)
                r["readMean"] = settings["mean_body"]
                r["lastE"] = r["lp"] * r["readA"]
                doses.append(r["readUnit"])
                for arm in [A0, N, "x"]:
                    if arm in raw["arms"] and r["a"][arm]:
                        code = judge.make_ckey(
                            raw["question"], raw["gold"], raw["incorrect"], r["t"][arm]
                        )
                        r["votes"][arm] = base[code]["votes"]
                for s in stages:
                    rec = docs[s]["cohorts"][tag][i]
                    assert rec["id"] == k
                    add_votes(r, rec["arms"], raw, cache)
                rows.append(r)
            assert len(rows) == 60
            public["results"][name][m] = diagnose(rows, tag, arms, comparisons)
            private[m].extend(rows)
        assert abs(math.fsum(doses) / 240 - settings["mean_body"]) < 1e-12
    if args.private:
        print(json.dumps(private, ensure_ascii=False, allow_nan=False))
    else:
        print(json.dumps(public, allow_nan=False, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=["A", "B"], required=True)
    p.add_argument("--private", action="store_true")
    review(p.parse_args())
