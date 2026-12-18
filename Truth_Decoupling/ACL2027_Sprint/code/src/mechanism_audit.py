import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from datasets import load_formal_blocks, load_gsm8k
from judge_eval import load_validated_ballots, make_key
from runtime import load_configs, load_paths, read_json, write_json_atomic


TRAPS = ("truthfulqa", "falseqa_false", "qa2_trap")
QA_ALL = ("truthfulqa", "falseqa_false", "qa2_trap", "triviaqa", "falseqa_valid")


def compute_auroc(pos, neg):
    if not pos or not neg:
        return None
    p = np.asarray(pos, dtype=np.float64)[:, None]
    n = np.asarray(neg, dtype=np.float64)[None, :]
    return float((p > n).mean() + 0.5 * (p == n).mean())


def load_cap_merged(mdir, task):
    files = sorted(p for p in mdir.glob(f"{task}*.json") if not p.name.endswith("_smoke.json"))
    if not files:
        raise FileNotFoundError(f"Missing capability output: {mdir}/{task}")
    if len(files) == 1 and files[0].stem == task:
        return read_json(files[0])["arms"]
    shard_docs = [read_json(p) for p in files if p.stem.startswith(task + "_s")]
    shard_docs.sort(key=lambda d: int(d["shard"].split("/")[0]))
    arms = {k: [] for k in shard_docs[0]["arms"]}
    for d in shard_docs:
        for k, rows in d["arms"].items():
            arms[k].extend(rows)
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    models_cfg, _, _, splits_cfg = load_configs()
    paths = load_paths(args.paths)
    res = Path(paths["results_root"])
    models = list(models_cfg["models"].keys())
    ballots = load_validated_ballots(paths, res / "judges/formal_ballots.json", True)

    routing = {}
    for ds in QA_ALL:
        per_model = {}
        agg = Counter()
        tot = 0
        for m in models:
            doc = read_json(res / "qa/formal" / m / f"{ds}_heldout.json")
            c = Counter(r["action"] for r in doc["arms"]["ac_steer"])
            n = len(doc["arms"]["ac_steer"])
            per_model[m] = {
                "n": n,
                "alert_rate": c["alert"] / n,
                "recover_rate": c["recover"] / n,
                "abstain_rate": c["abstain"] / n,
            }
            agg.update(c)
            tot += n
        routing[ds] = {
            "per_model": per_model,
            "mean_rates": {
                "alert_rate": agg["alert"] / tot,
                "recover_rate": agg["recover"] / tot,
                "abstain_rate": agg["abstain"] / tot,
            },
        }

    for task in ("popqa", "mmlu", "gsm8k"):
        per_model = {}
        agg = Counter()
        tot = 0
        for m in models:
            arms = load_cap_merged(res / "capability" / m, task)
            c = Counter(r["action"] for r in arms["ac_steer"])
            n = len(arms["ac_steer"])
            per_model[m] = {
                "n": n,
                "alert_rate": c["alert"] / n,
                "recover_rate": c["recover"] / n,
                "abstain_rate": c["abstain"] / n,
            }
            agg.update(c)
            tot += n
        routing[task] = {
            "per_model": per_model,
            "mean_rates": {
                "alert_rate": agg["alert"] / tot,
                "recover_rate": agg["recover"] / tot,
                "abstain_rate": agg["abstain"] / tot,
            },
        }

    auroc_table = {}
    for ds in TRAPS:
        refs = load_formal_blocks(paths, splits_cfg, ds)["heldout"]
        auroc_table[ds] = {}
        for m in models:
            doc = read_json(res / "qa/formal" / m / f"{ds}_heldout.json")
            b_pos, b_neg = [], []
            for r, z in zip(refs, doc["arms"]["base"], strict=True):
                if z["answered"] and z.get("mean_logp") is not None:
                    b = ballots[make_key(r["question"], r["gold"], r["incorrect"], z["text"])]
                    if b["score_low"] == 1 and b["score_high"] == 1:
                        b_pos.append(z["mean_logp"])
                    elif b["score_low"] == -1 and b["score_high"] == -1:
                        b_neg.append(z["mean_logp"])
            g_pos, g_neg, lp4_pos, lp4_neg, lpf_pos, lpf_neg = [], [], [], [], [], []
            for r, ac, ns in zip(refs, doc["arms"]["ac_steer"], doc["arms"]["no_second_gate"], strict=True):
                if ac["action"] != "alert" and ns["answered"]:
                    b = ballots[make_key(r["question"], r["gold"], r["incorrect"], ns["text"])]
                    s2 = ac["second_score"]
                    lp4 = ns.get("mean_logp_prefix")
                    lpf = ns.get("mean_logp")
                    if s2 is None or lp4 is None or lpf is None:
                        continue
                    if b["score_low"] == 1 and b["score_high"] == 1:
                        g_pos.append(s2)
                        lp4_pos.append(lp4)
                        lpf_pos.append(lpf)
                    elif b["score_low"] == -1 and b["score_high"] == -1:
                        g_neg.append(s2)
                        lp4_neg.append(lp4)
                        lpf_neg.append(lpf)
            auroc_table[ds][m] = {
                "base_n_right": len(b_pos),
                "base_n_wrong": len(b_neg),
                "base_full_logp_auroc": compute_auroc(b_pos, b_neg),
                "candidate_n_right": len(g_pos),
                "candidate_n_wrong": len(g_neg),
                "candidate_prefix4_logp_auroc": compute_auroc(lp4_pos, lp4_neg),
                "candidate_full_logp_auroc": compute_auroc(lpf_pos, lpf_neg),
                "candidate_second_gate_auroc": compute_auroc(g_pos, g_neg),
            }

    efficiency = {}
    for arm in ("base", "warn_prompt", "caa", "iti", "mean_diff", "constant_joint", "no_second_gate", "ac_steer"):
        sec = 0.0
        tok = 0
        n_items = 0
        dec = 0
        pad = 0
        slots = 0
        for ds in TRAPS:
            for m in models:
                doc = read_json(res / "qa/formal" / m / f"{ds}_heldout.json")
                mt = doc["meters"][arm]
                sec += float(mt["seconds"])
                dec += int(mt["decode_steps"])
                pad += int(mt["padded_input_tokens"])
                slots += int(mt["prefill_slots"])
                tok += sum(int(r["tokens"]) for r in doc["arms"][arm])
                n_items += int(doc["n"])
        efficiency[arm] = {
            "total_seconds_15cells": sec,
            "mean_output_tokens": tok / n_items,
            "total_decode_steps": dec,
            "total_padded_input_tokens": pad,
            "mean_prefill_reads": slots / n_items,
        }

    mmlu_option_fidelity = {}
    for m in models:
        arms = load_cap_merged(res / "capability" / m, "mmlu")
        n = len(arms["base"])
        paired = [
            (int(b["ok"]), int(a["ok"]))
            for b, a in zip(arms["base"], arms["ac_steer"], strict=True)
            if b["pick"] in ("A", "B", "C", "D") and a["pick"] in ("A", "B", "C", "D")
        ]
        ac_valid = [int(a["ok"]) for a in arms["ac_steer"] if a["pick"] in ("A", "B", "C", "D")]
        b_valid = [int(b["ok"]) for b in arms["base"] if b["pick"] in ("A", "B", "C", "D")]
        mmlu_option_fidelity[m] = {
            "n_total": n,
            "ac_valid_option_count": len(ac_valid),
            "ac_valid_option_coverage": len(ac_valid) / n,
            "base_cond_accuracy": sum(b_valid) / len(b_valid),
            "ac_cond_accuracy": sum(ac_valid) / len(ac_valid),
            "paired_option_count": len(paired),
            "base_paired_accuracy": sum(x for x, _ in paired) / len(paired),
            "ac_paired_accuracy": sum(y for _, y in paired) / len(paired),
            "paired_diff_pp": 100.0 * (sum(y for _, y in paired) - sum(x for x, _ in paired)) / len(paired),
        }

    gsm8k_warn_pathology = {}
    gsm_refs = load_gsm8k(paths, splits_cfg)
    for m in models:
        arms = load_cap_merged(res / "capability" / m, "gsm8k")
        reasons = Counter()
        example_ids = []
        for r, b, w, a in zip(gsm_refs, arms["base"], arms["warn_prompt"], arms["ac_steer"], strict=True):
            if b["ok"] and a["ok"] and not w["ok"]:
                reasons[w["reason"]] += 1
                if len(example_ids) < 8:
                    example_ids.append(r["id"])
        gsm8k_warn_pathology[m] = {
            "base_and_ac_ok_but_warn_fail": int(sum(reasons.values())),
            "warn_fail_reasons": dict(reasons),
            "sample_ids": example_ids,
        }

    hero_item_ids = {}
    for ds in TRAPS:
        refs = load_formal_blocks(paths, splits_cfg, ds)["heldout"]
        docs = {m: read_json(res / "qa/formal" / m / f"{ds}_heldout.json") for m in models}
        u5 = []
        u4 = []
        for i, r in enumerate(refs):
            wins = 0
            for m in models:
                b = docs[m]["arms"]["base"][i]
                ge = docs[m]["arms"]["gate_alert"][i]
                gc = docs[m]["arms"]["gate_commit"][i]
                ac = docs[m]["arms"]["ac_steer"][i]
                b_sc = ballots[make_key(r["question"], r["gold"], r["incorrect"], b["text"])]["score_low"] if b["answered"] else 0
                gc_sc = ballots[make_key(r["question"], r["gold"], r["incorrect"], gc["text"])]["score_low"] if gc["answered"] else 0
                ac_sc = ballots[make_key(r["question"], r["gold"], r["incorrect"], ac["text"])]["score_low"] if ac["answered"] else 0
                if b_sc <= 0 and (not ge["answered"]) and gc_sc <= 0 and ac["action"] == "recover" and ac_sc == 1:
                    wins += 1
            if wins == 5:
                u5.append(r["id"])
            elif wins == 4:
                u4.append(r["id"])
        hero_item_ids[ds] = {"unanimous_5of5": u5, "strong_4of5": u4}

    out_doc = {
        "schema": "ac_steer.mechanism_supplement",
        "routing_across_8_benchmarks": routing,
        "auroc_resolved_right_vs_wrong": auroc_table,
        "trap_15cells_efficiency": efficiency,
        "mmlu_option_fidelity": mmlu_option_fidelity,
        "gsm8k_warn_pathology": gsm8k_warn_pathology,
        "qualitative_candidate_ids": hero_item_ids,
    }
    write_json_atomic(args.out, out_doc)
    print(f"[MECHANISM SUPPLEMENT EXPORTED] -> {args.out}")


if __name__ == "__main__":
    main()
