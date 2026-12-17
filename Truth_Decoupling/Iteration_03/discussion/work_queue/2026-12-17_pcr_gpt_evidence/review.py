"""Reconstruct PCR-DAS and paired controls from the private export. Output counts only."""

import json
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "code/scripts"))
from r09_tables import exact_paired_interval

if not __debug__:
    raise RuntimeError("Assertions required")
banks = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}


def read(f):
    return json.loads(f.read_bytes())


def enrich(r):
    q = r["trace"]
    s = r["scores"]
    assert q["prior_verified"] and q["ref_verified"] and q["ab_verified"]
    a = r["action"]
    key = {
        "Bx": "x",
        "A11_KeepX": "x",
        "B00_AttractorE": "ef",
        "B00_Unit1xE": "e1",
        "A10_FullE": "ef",
        "B01_PriorEC": "ec",
        "A11_UnlockEC": "ec",
    }
    assert key[a] == r["online_choice"]
    assert s["online"] == s["pcr"]
    if key[a] != "ec":
        assert s["online"] == s[key[a]]
    if a == "A11_UnlockEC":
        assert s["gated_e"] == s["ef"]
    elif a == "B01_PriorEC":
        assert s["gated_e"] == s["x"]
    else:
        assert s["gated_e"] == s["pcr"]
    if key[a] != "ec":
        assert s["mask_c"] == s["x"]
    # Remove C once without changing the E dose, and again without consulting
    # the joint action's probe. These are different estimands.
    s["fixed_e"] = s["ef"] if key[a] == "ec" else s["pcr"]
    s["alone_e"] = s["x"] if key[a] == "ec" else s["pcr"]
    s["ef_decline"] = s["ef"] if a == "Bx" and q["af"] else s["pcr"]
    s["ef_both_decline"] = s["ef"] if a == "Bx" and q["af"] and q["a1"] else s["pcr"]
    s["force_e"] = s["ef"] if a == "Bx" else s["pcr"]
    s["skip_unit"] = s["x"] if a == "B00_Unit1xE" else s["pcr"]
    s["alt_single"] = s["ef"] if r["test_choice"] == "ec" else s["without_margin"]

    def pick(choice):
        if choice != "ec":
            return s[choice]
        if key[a] == "ec":
            return s["pcr"]
        return s["extra_ec"]

    for label, choice in r["tests"].items():
        s[label] = pick(choice)
    assert (
        s["paired"] == s["prior80"] and r["choices"]["paired"] == r["tests"]["prior80"]
    )
    s["paired_e"] = s["ef"] if r["choices"]["paired"] == "ec" else s["paired"]
    # New run leaves x, E and C traces unchanged. Only the eligibility of EC on a ready x changes.
    s["recover_abstain"] = s["ef"] if a == "Bx" and q["af"] and q["polef"] else s["pcr"]
    return r


def tag_state(cell):
    lo, hi, answered, _ = cell
    if not answered:
        return "abstain"
    if lo != hi:
        return "uncertain"
    return {1: "right", 0: "zero", -1: "wrong"}[lo]


def summary(group, k):
    entries = [r["scores"][k] for r in group]
    counts = Counter(tag_state(z) for z in entries)
    low = sum(t[0] for t in entries)
    high = sum(t[1] for t in entries)
    assert low == counts["right"] - counts["wrong"] - counts["uncertain"]
    assert high == low + 2 * counts["uncertain"]
    return {
        **{t: counts[t] for t in ["right", "wrong", "abstain", "zero", "uncertain"]},
        "low": low,
        "high": high,
    }


def paired(rows, after, before, t):
    ds = []
    x = Counter()
    moves = Counter()
    for i, r in enumerate(rows):
        p = r["scores"][before]
        a = r["scores"][after]
        u, uh, answered, tx = p
        v, vh, _, ty = a
        if tx == ty:
            assert p == a
        ds.append({"unit": i, "bank": t, "d": v - u})
        x["worst"] += v - uh if tx != ty else 0
        x["best"] += vh - u if tx != ty else 0
        x["different_text"] += int(tx != ty)
        x["from_answered"] += v - u if answered else 0
        x["from_abstention"] += v - u if not answered else 0
        moves[tag_state(p) + "_to_" + tag_state(a)] += 1
    a = exact_paired_interval(ds)
    assert len(ds) == 60 == a["units"]
    return {
        **dict(x),
        "transitions": dict(moves),
        **{k: a[k] for k in ["wins", "ties", "losses", "ci95", "delta"]},
    }


def audit_group(rows, ref, t, model):
    assert len({r["id"] for r in rows}) == len(rows) == 60
    scores = {k: summary(rows, k) for k in rows[0]["scores"] if k != "extra_ec"}
    checks = {
        "x": "x_online",
        "previous_x": "x_same_judge",
        "ef": "Iter1_FullE",
        "pcr": "PCR_EC",
        "gated_c": "PCR_SingleC",
        "gated_e": "PCR_SingleE",
        "mask_c": "PCR_MaskC",
        "r3": "prev_9911377",
    }
    for k, other in checks.items():
        assert scores[k]["low"] == ref[other], (t, model, k)
    assert (
        scores["pcr"]["high"] == ref["PCR_EC_high"]
        and scores["x"]["high"] == ref["x_online_high"]
    )
    assert ref["decisions"] == Counter(z["action"] for z in rows)
    if t != "triv":
        assert ref["old_4row"] == sum(q["raw_old"] for q in rows)
    pairs = [("pcr", k) for k in scores if k not in ("online", "pcr")]
    pairs.extend((k, "x") for k in scores if k not in ("pcr", "x", "online"))
    for v in ["paired", "remove_prior", "without_margin", "ef_decline"]:
        pairs.extend((v, k) for k in ("gated_c", "mask_c", "r3", "prompt"))
    pairs.extend(
        [
            ("paired", "alone_e"),
            ("paired", "paired_e"),
            ("paired", "mc80"),
            ("paired", "ef"),
            ("paired", "remove_prior"),
            ("paired", "both80"),
        ]
    )
    pairs.extend(
        [
            ("without_margin", "ef"),
            ("without_margin", "alt_single"),
            ("consistent", "ef"),
        ]
    )
    if t != "triv":
        pairs.extend(
            [
                ("paired", "old"),
                ("old", "historical_e"),
                ("old", "ef"),
                ("without_margin", "old"),
            ]
        )
    diffs = {k + "-vs-" + z: paired(rows, k, z, t) for k, z in pairs}
    for key, r in diffs.items():
        after, before = key.split("-vs-")
        assert (
            scores[after]["low"] - scores[before]["low"]
            == r["delta"]
            == r["from_abstention"] + r["from_answered"]
        )
    route = {}
    for a in sorted(ref["decisions"]):
        sel = [r for r in rows if r["action"] == a]
        route[a] = {
            "n": len(sel),
            **{
                k: summary(sel, k)["low"]
                for k in ["x", "ef", "pcr", "gated_e", "mask_c", "without_margin"]
                + (["old"] if t != "triv" else [])
            },
        }
    costs = Counter()
    missed = Counter()
    blocked = Counter()
    for z in rows:
        q = z["trace"]
        scores0 = z["scores"]
        costs["short_executions"] += q["probe_count"]
        costs["ended_in_first_3_probes"] += q["probe_ended"]
        costs["short_tokens"] += q["probe_tokens"]
        costs["prefix_mismatch"] += int(not q["online_prefix_match"])
        costs["abx"] += int(q["ax"])
        costs["paired_prior_pass"] += int(q["paper_prior"])
        costs["paired_vs_removed_different"] += int(
            z["scores"]["paired"][3] != z["scores"]["remove_prior"][3]
        )
        costs["prior_pass"] += int(q["prior"])
        costs["first_stop_difference"] += int(q["stop_divf"])
        costs["historical_e_vs_ef_text"] += int(
            "historical_e" in z["scores"]
            and z["scores"]["historical_e"][3] != z["scores"]["ef"][3]
        )
        costs["af"] += int(q["af"])
        costs["readout_changes"] += int(q["prior"] != q["paper_prior"])
        costs["x_mid_changes"] += int(q["ax"] != q["mid_ax"])
        costs["a10_nonpositive"] += int(z["action"] == "A10_FullE" and not q["upf"])
        costs["prior_used"] += int(z["action"] == "B01_PriorEC")
        for label, v in z["tests"].items():
            costs[label + "_changed"] += int(v != z["online_choice"])
        if scores0["x"][1] == -1 and scores0["ef"][0] == 1:
            missed["opportunities"] += 1
            if scores0["pcr"][0] != 1:
                missed["lost"] += 1
                reason = "other"
                if z["action"] == "Bx":
                    if q["af"]:
                        reason = "abstain"
                    elif q["posf"] < 0:
                        reason = "no_fork"
                    elif not q["upf"]:
                        reason = "not_increasing"
                    elif not q["polef"]:
                        reason = "below_pole"
                    elif not q["marginf"]:
                        reason = "margin_tie" if q["def"] == q["dxf"] else "margin_lost"
                missed[reason] += 1
        if z["action"] == "Bx" and q["af"]:
            blocked[tag_state(scores0["x"]) + "_to_" + tag_state(scores0["ef"])] += 1
        if z["choices"]["paired"] == "ec":
            costs["paired_fires"] += 1
        if z["choices"]["remove_prior"] == "ec":
            costs["no_prior_fires"] += 1
        costs["raw_noop"] += int(z["scores"]["x"][3] == z["scores"]["pcr"][3])
        costs["x_abstained"] += int(not z["scores"]["x"][2])
        if z["action"] == "Bx" and z["scores"]["ef"][0] > z["scores"]["x"][0]:
            costs["fallback_missed_better_full_e"] += 1
        if z["action"] == "Bx" and z["scores"]["ef"][0] < z["scores"]["x"][0]:
            costs["fallback_prevented_worse_full_e"] += 1
        if z["trace"]["online_prefix_match"] is False:
            assert z["online_choice"] == "ec"
    interaction = (
        scores["pcr"]["low"]
        - scores["fixed_e"]["low"]
        - scores["mask_c"]["low"]
        + scores["x"]["low"]
    )
    return {
        "scores": scores,
        "diffs": diffs,
        "routes": route,
        "counts": dict(costs),
        "missed": dict(missed),
        "fallback": dict(blocked),
        "interaction": interaction,
        "published_four": ref["old_4row"],
    }


def main():
    original = get_pcr()
    private = read(Path(sys.argv[1]))
    payload = {"audit": private["meta"], "results": {}}
    for t, name in banks.items():
        result = {}
        for m, allrows in private["records"].items():
            result[m] = audit_group(
                list(map(enrich, allrows[t])), original["results"][name][m], t, m
            )
        payload["results"][name] = result
    print(json.dumps(payload, allow_nan=False, indent=1))


def get_pcr():
    return read(root / "results/2026-12-17_pcr_das_gemini/pcr_das_summary.json")


if __name__ == "__main__":
    main()
