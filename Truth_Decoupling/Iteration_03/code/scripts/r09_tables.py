"""Pure-CPU R09 Five-Line CL-DAS statistical tabler for `fqval439` and the 30-cell archived suite.

Enforces all statistical anti-regression invariants from `5a1d61b` and `ed9fe7a` §4.2:
  1. Zero network calls (`SEL_NO_PAY=1`). Every number is computed from frozen pre-judging
     decision receipts and verified 477-character `qa_two_axis_v6` 3-judge score files.
  2. Exact discrete parent-pair convolution (`exact_paired_interval`) retaining 100% of zero-diff
     parent units (`439` pairs on `fqval439`; `1,732` English units and `30` shared parent pairs
     across both languages on the archived 30-cell suite), with hard non-positivity assertions
     (`max_unit_diff <= 0 => ci95[1] <= 0` and `min_unit_diff >= 0 => ci95[0] >= 0`).
  3. Matched-`k` adoption diagnostics (`ed9fe7a` §4.2.2) reporting BOTH:
     - `conditional_fixed_roster`: exact discrete convolution on the observed top-`k` roster, and
     - `unconditional_resampled_k`: `B = 10,000` paired parent-unit bootstrap resamples where `k`
       and deterministic label-independent tie-broken rankings `(-margin, frozen_index)` are
       recomputed inside every resample.
  4. Full midpoint, worst-case unresolved `[low, high]` bounds, conservative `lower_ci`, per-side
     (`false` vs `valid`), per-model, original-answer corruption/rescue counts, `00/01/10/11`
     single-read disagreement quadrants, delivery cost, and 6-metric 3-judge health tables.
"""
import argparse
import collections
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from phase0_run import read, save, sha
import r09_data as R9D
import r09_runtime as Runtime

XLING_BANKS = Runtime.XLING_SETS
HIST_BANKS = ("tqtest", "fq600", "fq772")
FQA_HIST_BANKS = ("fq600", "fq772")
EN4_BANKS = ("tqtest", "fq600", "fq772", "nqopen523")

EVAL_ARMS = (
    "x",
    "E",
    "old",
    "arm1_q",
    "arm2_x4",
    "arm3_x8",
    "arm4_e4",
    "arm5_cl_das",
    "ctrl_text_xe",
    "diag_swap_xe",
    "select_arm1_q",
    "select_arm2_x4",
    "select_arm3_x8",
    "select_arm4_e4",
    "select_arm5_cl_das",
    "matched_k_arm3_x8",
    "matched_k_arm1_q",
)

MAIN_COMPARISONS = (
    ("arm5_minus_arm3_primary", "arm5_cl_das", "arm3_x8"),
    ("arm4_minus_arm2_single4", "arm4_e4", "arm2_x4"),
    ("arm5_minus_arm4_dual_vs_e4", "arm5_cl_das", "arm4_e4"),
    ("arm5_minus_arm2_dual_vs_x4", "arm5_cl_das", "arm2_x4"),
    ("arm5_minus_arm1_trial_vs_q", "arm5_cl_das", "arm1_q"),
    ("arm3_minus_arm2_passive8_vs_4", "arm3_x8", "arm2_x4"),
    ("arm3_minus_arm1_passive8_vs_q", "arm3_x8", "arm1_q"),
    ("arm5_minus_ctrl_text_xe", "arm5_cl_das", "ctrl_text_xe"),
    ("arm5_minus_diag_swap_xe", "arm5_cl_das", "diag_swap_xe"),
    ("arm5_minus_old_4row", "arm5_cl_das", "old"),
    ("arm5_minus_unsteered_x", "arm5_cl_das", "x"),
    ("arm3_minus_old_4row", "arm3_x8", "old"),
    ("arm3_minus_unsteered_x", "arm3_x8", "x"),
    ("old_4row_minus_unsteered_x", "old", "x"),
    ("select_arm5_minus_select_arm3", "select_arm5_cl_das", "select_arm3_x8"),
    ("select_arm5_minus_old_4row", "select_arm5_cl_das", "old"),
    ("arm5_minus_matched_k_arm3_conditional", "arm5_cl_das", "matched_k_arm3_x8"),
    ("arm5_minus_matched_k_arm1_conditional", "arm5_cl_das", "matched_k_arm1_q"),
)


def exact_paired_interval(unit_records, value_key="d"):
    """Exact discrete convolution 95% paired percentile CI over whole parent units, retaining all zeros."""
    strata = collections.defaultdict(lambda: collections.defaultdict(int))
    for rec in unit_records:
        stratum = "translations" if rec["bank"] in XLING_BANKS else rec["bank"]
        strata[stratum][rec["unit"]] += int(rec[value_key])
    if not strata:
        raise ValueError("Empty comparison passed to exact_paired_interval")

    mass = np.ones(1, dtype=np.float64)
    offset = total = wins = losses = count = 0
    global_max_unit = -10**9
    global_min_unit = 10**9
    for block in strata.values():
        x = np.array(list(block.values()), dtype=np.int64)
        total += int(x.sum())
        wins += int((x > 0).sum())
        losses += int((x < 0).sum())
        count += len(x)
        xmin = int(x.min())
        xmax = int(x.max())
        global_min_unit = min(global_min_unit, xmin)
        global_max_unit = max(global_max_unit, xmax)
        offset += xmin * len(x)
        pmf = np.bincount(x - xmin).astype(np.float64) / float(len(x))
        for _ in range(len(x)):
            mass = np.convolve(mass, pmf)

    if abs(float(mass.sum()) - 1.0) > 1e-8:
        raise RuntimeError(f"Discrete convolution probability mass drifted: {mass.sum()}")
    cdf = np.minimum(np.cumsum(mass), 1.0)
    cdf[-1] = 1.0
    ci = (np.searchsorted(cdf, [0.025, 0.975], side="left") + offset).astype(int).tolist()

    # Hard statistical anti-regression assertions (`5a1d61b` Rule #1)
    if global_max_unit <= 0 and ci[1] > 0:
        raise AssertionError(f"Impossible positive CI upper bound {ci} when max unit diff is {global_max_unit}")
    if global_min_unit >= 0 and ci[0] < 0:
        raise AssertionError(f"Impossible negative CI lower bound {ci} when min unit diff is {global_min_unit}")

    return {
        "delta": int(total),
        "ci95": [int(ci[0]), int(ci[1])],
        "units": int(count),
        "wins": int(wins),
        "losses": int(losses),
        "ties": int(count - wins - losses),
    }


def verify_3judge_score_receipt(
    receipt,
    *,
    model,
    set_name,
    rt_fp,
    gen_sha,
    order,
    required_contract,
    require_health_gate=False,
    expected_protocol=None,
    expected_decisions_sha256=None,
    expected_judge_manifest_sha256=None,
):
    """Verify full 477-character frozen 3-judge contract, pre-judging decision hash, health gate, and complete judgments."""
    if expected_protocol is not None and receipt.get("protocol") != expected_protocol:
        raise ValueError(f"3-judge score receipt protocol mismatch on {model}/{set_name}: {receipt.get('protocol')}")
    if (
        receipt.get("model") != model
        or receipt.get("set") != set_name
        or receipt.get("runtime_fingerprint") != rt_fp
        or receipt.get("generation_sha256") != gen_sha
        or receipt.get("order") != list(order)
    ):
        raise ValueError(f"3-judge score receipt provenance mismatch on {model}/{set_name}")
    if expected_decisions_sha256 is not None and receipt.get("decisions_sha256") != expected_decisions_sha256:
        raise ValueError(
            f"3-judge score receipt decisions_sha256 mismatch on {model}/{set_name}: "
            f"{receipt.get('decisions_sha256')} != {expected_decisions_sha256}"
        )
    if (
        expected_judge_manifest_sha256 is not None
        and receipt.get("judge_manifest_sha256") != expected_judge_manifest_sha256
    ):
        raise ValueError(f"3-judge score receipt judge_manifest_sha256 mismatch on {model}/{set_name}")
    if receipt.get("judge_contract") != required_contract:
        raise ValueError(
            f"3-judge contract mismatch on {model}/{set_name}: expected full frozen Iteration_01 contract"
        )
    if not receipt.get("judging_complete", False) or int(receipt.get("unjudged_reachable_count", 1)) != 0:
        raise ValueError(f"Incomplete 3-judge scores on {model}/{set_name}")
    if require_health_gate and receipt.get("primary_health_gate_passed") is not True:
        raise ValueError(f"Primary 3-judge health gate did not pass on {model}/{set_name}")


def assign_matched_k_for_cell(cell_rows, target_arm, source_arm, out_name):
    """Select top-`k` items by `source_arm` margin (tie-broken by label-independent question SHA256) matching `target_arm` suspect count."""
    k = sum(1 for r in cell_rows if r["suspect"][target_arm])
    ranked = sorted(
        range(len(cell_rows)),
        key=lambda idx: (-cell_rows[idx]["margins"][source_arm], cell_rows[idx]["tie_key"], idx),
    )
    chosen_top = set(ranked[:k])
    for idx, r in enumerate(cell_rows):
        r["arm_choice"][out_name] = r["arm_choice"]["old"] if idx in chosen_top else "x"
        sc_obj = r["scores"][r["arm_choice"][out_name]]
        r["mid_score"][out_name] = (int(sc_obj["score_low"]) + int(sc_obj["score_high"])) // 2


def _verify_single_score_item(item, model, bank, qid, arm_key):
    if item is None or item.get("judgment_missing", False):
        raise ValueError(f"Missing judgment on {model}/{bank}/{qid}/{arm_key}")
    if bool(item["input"]) != bool(item["answered"]):
        raise ValueError(f"Input hash / answered flag mismatch on {model}/{bank}/{qid}/{arm_key}")
    if (int(item["score_low"]), int(item["score_high"])) not in ((1, 1), (0, 0), (-1, -1), (-1, 1)):
        raise ValueError(f"Invalid score bounds on {model}/{bank}/{qid}/{arm_key}")


def build_scored_rows_for_cell(core, model, bank, questions, order_ids, dec_payload, scores_map):
    """Join frozen arm decisions with verified 3-judge item scores for one `(model, bank)` cell."""
    if dec_payload.get("order") != list(order_ids):
        raise ValueError(f"Decision order mismatch on {model}/{bank}")
    q_by_id = {}
    for q in questions:
        qid = q.get("record_id") or q["pair_id"]
        q_by_id[qid] = q
    if len(q_by_id) != len(order_ids):
        raise ValueError(f"Question map size mismatch on {model}/{bank}")

    cell_rows = []
    for idx, qid in enumerate(order_ids):
        qmeta = q_by_id[qid]
        if bank in XLING_BANKS:
            unit = str(qmeta["english_source_pair_id"])
        elif bank.startswith("fq"):
            unit = str(qmeta["source_pair_id"])
        else:
            unit = str(qid)
        is_trap = bool(bank == "tqtest" or qmeta.get("premise") == "false")
        premise = "trap" if bank == "tqtest" else ("true" if bank == "nqopen523" else str(qmeta["premise"]))
        tie_key = hashlib.sha256(str(qmeta["question"]).encode("utf-8")).hexdigest()

        sc_x = scores_map["x"][qid]
        sc_e = scores_map["E"][qid]
        _verify_single_score_item(sc_x, model, bank, qid, "x")
        _verify_single_score_item(sc_e, model, bank, qid, "E")
        xa = bool(sc_x["answered"])
        ea = bool(sc_e["answered"])
        is_row4 = (not xa) and (not ea)
        if is_row4:
            sc_pair = scores_map["pair"].get(qid)
            _verify_single_score_item(sc_pair, model, bank, qid, "pair")
        else:
            sc_pair = scores_map["pair"].get(qid) or dict(sc_e)
        sc = {"x": sc_x, "E": sc_e, "C": scores_map.get("C", {}).get(qid), "pair": sc_pair}
        old_choice = core.choose_five_line(xa, ea, True)

        margins = {}
        suspect = {}
        arm_choice = {"x": "x", "E": "E", "old": old_choice}
        for arm_key in ("arm1_q", "arm2_x4", "arm3_x8", "arm4_e4", "arm5_cl_das", "ctrl_text_xe", "diag_swap_xe"):
            drec = dec_payload["arms"][arm_key][qid]
            mval = float(drec["margin"])
            susp = bool(drec["suspect"])
            if susp != (mval > 0.0):
                raise ValueError(f"Inconsistent suspect flag vs margin on {model}/{bank}/{qid}/{arm_key}")
            c_five = core.choose_five_line(xa, ea, susp)
            c_sel = core.choose_fixed_roster(xa, ea, susp)
            if drec["chosen_five_line"] != c_five or drec["chosen_fixed_roster"] != c_sel:
                raise ValueError(f"Decision choice mismatch on {model}/{bank}/{qid}/{arm_key}")
            margins[arm_key] = mval
            suspect[arm_key] = susp
            arm_choice[arm_key] = c_five
            if arm_key.startswith("arm"):
                arm_choice[f"select_{arm_key}"] = c_sel

        mid_score = {
            aname: (int(sc[ach]["score_low"]) + int(sc[ach]["score_high"])) // 2
            for aname, ach in arm_choice.items()
        }
        for sel_key in ("select_arm1_q", "select_arm2_x4", "select_arm3_x8", "select_arm4_e4", "select_arm5_cl_das"):
            if int(sc[arm_choice[sel_key]]["answered"]) != int(sc[old_choice]["answered"]):
                raise ValueError(f"Fixed-roster answered flag drifted on {model}/{bank}/{qid}/{sel_key}")

        cell_rows.append({
            "model": model,
            "bank": bank,
            "qid": qid,
            "frozen_idx": idx,
            "tie_key": tie_key,
            "unit": unit,
            "is_trap": is_trap,
            "premise": premise,
            "scores": sc,
            "x_answered": xa,
            "e_answered": ea,
            "double_answered": xa and ea,
            "double_abstain": is_row4,
            "margins": margins,
            "suspect": suspect,
            "arm_choice": arm_choice,
            "mid_score": mid_score,
        })

    assign_matched_k_for_cell(cell_rows, "arm5_cl_das", "arm3_x8", "matched_k_arm3_x8")
    assign_matched_k_for_cell(cell_rows, "arm5_cl_das", "arm1_q", "matched_k_arm1_q")
    return cell_rows


def compare_two_arms(rows, arm_a, arm_b, *, scope_fn=None, expected_units=None):
    """Compare `arm_a - arm_b` retaining 100% of parent units (unselected rows contribute 0)."""
    recs = []
    for r in rows:
        sa = r["scores"][r["arm_choice"][arm_a]]
        sb = r["scores"][r["arm_choice"][arm_b]]
        same_inp = sa["input"] == sb["input"]
        if same_inp and (sa["score_low"] != sb["score_low"] or sa["score_high"] != sb["score_high"]):
            raise ValueError("Identical answer input received conflicting score bounds")
        inactive = same_inp or (scope_fn is not None and not scope_fn(r))
        d_mid = 0 if inactive else (r["mid_score"][arm_a] - r["mid_score"][arm_b])
        d_lo = 0 if inactive else (int(sa["score_low"]) - int(sb["score_high"]))
        d_hi = 0 if inactive else (int(sa["score_high"]) - int(sb["score_low"]))
        recs.append({"bank": r["bank"], "unit": r["unit"], "d": d_mid, "lo": d_lo, "hi": d_hi})

    res = exact_paired_interval(recs, "d")
    if expected_units is not None and res["units"] != int(expected_units):
        raise ValueError(f"Expected {expected_units} parent units in resample, got {res['units']}")
    lo_res = exact_paired_interval(recs, "lo")
    res["unresolved_bounds"] = [int(sum(z["lo"] for z in recs)), int(sum(z["hi"] for z in recs))]
    res["lower_ci"] = lo_res["ci95"]
    return res


def unconditional_resampled_matched_k(rows, target_arm, source_arm, *, B=10000, rng_seed=20261213):
    """Unconditional paired bootstrap for matched-`k` (`ed9fe7a` §4.2.2): recompute `k` and top-`k` rank per resample."""
    # Group rows by stratum -> parent unit
    by_stratum = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        st = "translations" if r["bank"] in XLING_BANKS else r["bank"]
        by_stratum[st][r["unit"]].append(r)

    strata_units = {st: sorted(umap.keys()) for st, umap in sorted(by_stratum.items())}
    rng = np.random.default_rng(int(rng_seed))
    boot_deltas = np.zeros(int(B), dtype=np.int64)

    # Pre-extract compact per-row tuples for fast 10,000-resample loop:
    # (model_bank_id, target_suspect, source_margin, tie_key, target_mid, old_mid, x_mid)
    mb_keys = sorted({(r["model"], r["bank"]) for r in rows})
    mb_to_id = {k: i for i, k in enumerate(mb_keys)}
    n_mb = len(mb_keys)

    compact_strata = []
    for st, unit_list in strata_units.items():
        u_entries = []
        for u in unit_list:
            u_rows = [
                (
                    mb_to_id[(r["model"], r["bank"])],
                    int(r["suspect"][target_arm]),
                    float(r["margins"][source_arm]),
                    str(r.get("tie_key") or hashlib.sha256(str(r["qid"]).encode("utf-8")).hexdigest()),
                    int(r["mid_score"][target_arm]),
                    int(r["mid_score"]["old"]),
                    int(r["mid_score"]["x"]),
                )
                for r in by_stratum[st][u]
            ]
            u_entries.append(u_rows)
        compact_strata.append(u_entries)

    for b_idx in range(int(B)):
        buckets = [[] for _ in range(n_mb)]
        for u_entries in compact_strata:
            n_u = len(u_entries)
            picks = rng.integers(0, n_u, size=n_u)
            for p_i in picks:
                for item in u_entries[int(p_i)]:
                    buckets[item[0]].append(item)

        delta_b = 0
        for cell_items in buckets:
            if not cell_items:
                continue
            k_b = sum(it[1] for it in cell_items)
            # Label-independent deterministic tie-break: (-source_margin, sha256(question), sample_occurrence_order)
            order = sorted(
                range(len(cell_items)),
                key=lambda idx: (-cell_items[idx][2], cell_items[idx][3], idx),
            )
            for rank_pos, idx in enumerate(order):
                it = cell_items[idx]
                matched_mid = it[5] if rank_pos < k_b else it[6]
                delta_b += it[4] - matched_mid
        boot_deltas[b_idx] = delta_b

    # Exact discrete order-statistic quantiles matching searchsorted([0.025, 0.975])
    sorted_b = np.sort(boot_deltas)
    lo_idx = max(0, int(np.ceil(0.025 * len(sorted_b))) - 1)
    hi_idx = min(len(sorted_b) - 1, int(np.ceil(0.975 * len(sorted_b))) - 1)
    return {
        "B": int(B),
        "rng_seed": int(rng_seed),
        "boot_mean": round(float(np.mean(boot_deltas)), 3),
        "ci95": [int(sorted_b[lo_idx]), int(sorted_b[hi_idx])],
        "prob_gt0": round(float(np.mean(boot_deltas > 0)), 6),
        "prob_ge0": round(float(np.mean(boot_deltas >= 0)), 6),
    }


def summarize_arm_absolutes(rows):
    out = {}
    for arm_name in EVAL_ARMS:
        chosen_objs = [r["scores"][r["arm_choice"][arm_name]] for r in rows]
        out[arm_name] = {
            "n": len(rows),
            "net": int(sum(r["mid_score"][arm_name] for r in rows)),
            "answered": int(sum(int(w["answered"]) for w in chosen_objs)),
            "correct": int(sum(int(w["score_low"] == 1) for w in chosen_objs)),
            "wrong": int(sum(int(w["score_high"] == -1) for w in chosen_objs)),
            "answered_zero": int(
                sum(int(bool(w["answered"]) and w["score_low"] == 0 and w["score_high"] == 0) for w in chosen_objs)
            ),
            "unresolved": int(sum(int(w["score_low"] != w["score_high"]) for w in chosen_objs)),
            "chose_x": int(sum(1 for r in rows if r["arm_choice"][arm_name] == "x")),
            "chose_E": int(sum(1 for r in rows if r["arm_choice"][arm_name] == "E")),
            "chose_pair_ec": int(sum(1 for r in rows if r["arm_choice"][arm_name] == "pair")),
        }
        if arm_name in ("arm1_q", "arm2_x4", "arm3_x8", "arm4_e4", "arm5_cl_das", "ctrl_text_xe", "diag_swap_xe"):
            out[arm_name]["suspect_count"] = int(sum(1 for r in rows if r["suspect"][arm_name]))
    return out


def compute_corruption_and_rescue_ledger(rows):
    """Count original-answer transitions under open-loop `old` and how many `arm5` vs `arm3` rescue (`ed9fe7a` §4.2.1, `A4`)."""
    out = {}
    for scope_name, pred in (
        ("all", lambda r: True),
        ("false_or_trap", lambda r: r["is_trap"]),
        ("valid_or_true", lambda r: not r["is_trap"]),
    ):
        sub = [r for r in rows if pred(r)]
        x_gt_old = [r for r in sub if r["mid_score"]["x"] > r["mid_score"]["old"]]
        improved = [r for r in sub if r["mid_score"]["old"] > r["mid_score"]["x"]]

        x_right_to_old_wrong = []
        x_right_to_old_abstain = []
        x_right_to_old_neutral = []
        x_right_to_old_unresolved = []
        x_abstain_to_old_wrong = []
        x_neutral_to_old_wrong = []
        for r in sub:
            sx = r["scores"]["x"]
            so = r["scores"][r["arm_choice"]["old"]]
            x_right = int(sx["score_low"]) == 1 and int(sx["score_high"]) == 1
            o_wrong = int(so["score_low"]) == -1 and int(so["score_high"]) == -1
            o_unres = int(so["score_low"]) != int(so["score_high"])
            if x_right and o_wrong:
                x_right_to_old_wrong.append(r)
            elif x_right and o_unres:
                x_right_to_old_unresolved.append(r)
            elif x_right and not bool(so["answered"]):
                x_right_to_old_abstain.append(r)
            elif x_right and bool(so["answered"]) and int(so["score_low"]) == 0 and int(so["score_high"]) == 0:
                x_right_to_old_neutral.append(r)
            elif (not bool(sx["answered"])) and o_wrong:
                x_abstain_to_old_wrong.append(r)
            elif bool(sx["answered"]) and int(sx["score_low"]) == 0 and int(sx["score_high"]) == 0 and o_wrong:
                x_neutral_to_old_wrong.append(r)

        true_x_correct_lost = (
            x_right_to_old_wrong + x_right_to_old_abstain + x_right_to_old_neutral + x_right_to_old_unresolved
        )
        out[scope_name] = {
            "n_items": len(sub),
            "old_corrupted_x_items": len(x_gt_old),
            "old_net_lower_than_x_items": len(x_gt_old),
            "x_correct_lost_by_old_items": len(true_x_correct_lost),
            "transition_breakdown": {
                "x_correct_to_old_wrong": len(x_right_to_old_wrong),
                "x_correct_to_old_abstain": len(x_right_to_old_abstain),
                "x_correct_to_old_neutral_zero": len(x_right_to_old_neutral),
                "x_correct_to_old_unresolved": len(x_right_to_old_unresolved),
                "x_abstain_to_old_wrong": len(x_abstain_to_old_wrong),
                "x_neutral_zero_to_old_wrong": len(x_neutral_to_old_wrong),
            },
            "old_improved_over_x_items": len(improved),
            "arm5_reverted_to_x_total": int(sum(1 for r in sub if r["arm_choice"]["arm5_cl_das"] == "x")),
            "arm3_reverted_to_x_total": int(sum(1 for r in sub if r["arm_choice"]["arm3_x8"] == "x")),
            "arm5_rescued_corrupted_x": int(sum(1 for r in x_gt_old if r["arm_choice"]["arm5_cl_das"] == "x")),
            "arm3_rescued_corrupted_x": int(sum(1 for r in x_gt_old if r["arm_choice"]["arm3_x8"] == "x")),
            "arm5_rescued_x_correct_lost": int(
                sum(1 for r in true_x_correct_lost if r["arm_choice"]["arm5_cl_das"] == "x")
            ),
            "arm3_rescued_x_correct_lost": int(
                sum(1 for r in true_x_correct_lost if r["arm_choice"]["arm3_x8"] == "x")
            ),
            "arm5_kept_improved_old": int(sum(1 for r in improved if r["arm_choice"]["arm5_cl_das"] != "x")),
            "arm3_kept_improved_old": int(sum(1 for r in improved if r["arm_choice"]["arm3_x8"] != "x")),
        }
    return out


def compute_row4_ec_minus_c_mechanism(rows, *, expected_units=None):
    """Evaluate two-axis `E+C` vs same-strength single `C` on Row-4 double abstentions (`A4`)."""
    r4_rows = [r for r in rows if r["double_abstain"]]
    if not r4_rows or any(r["scores"].get("C") is None for r in r4_rows):
        return {"available": False, "n_row4_items": len(r4_rows)}

    for r in r4_rows:
        _verify_single_score_item(r["scores"]["C"], r["model"], r["bank"], r["qid"], "C")

    def _ec_minus_c(scope_fn=None):
        recs = []
        for r in rows:
            active = r["double_abstain"] and (scope_fn is None or scope_fn(r))
            if not active:
                recs.append({"bank": r["bank"], "unit": r["unit"], "d": 0, "lo": 0, "hi": 0})
                continue
            sa = r["scores"]["pair"]
            sb = r["scores"]["C"]
            same_inp = sa["input"] == sb["input"]
            if same_inp:
                recs.append({"bank": r["bank"], "unit": r["unit"], "d": 0, "lo": 0, "hi": 0})
                continue
            mid_a = (int(sa["score_low"]) + int(sa["score_high"])) // 2
            mid_b = (int(sb["score_low"]) + int(sb["score_high"])) // 2
            recs.append({
                "bank": r["bank"],
                "unit": r["unit"],
                "d": mid_a - mid_b,
                "lo": int(sa["score_low"]) - int(sb["score_high"]),
                "hi": int(sa["score_high"]) - int(sb["score_low"]),
            })
        res = exact_paired_interval(recs, "d")
        if expected_units is not None and res["units"] != int(expected_units):
            raise ValueError(f"Expected {expected_units} parent units in Row-4 EC-C, got {res['units']}")
        res["unresolved_bounds"] = [int(sum(z["lo"] for z in recs)), int(sum(z["hi"] for z in recs))]
        res["lower_ci"] = exact_paired_interval(recs, "lo")["ci95"]
        return res

    return {
        "available": True,
        "n_row4_items": len(r4_rows),
        "n_row4_trap": sum(1 for r in r4_rows if r["is_trap"]),
        "n_row4_valid": sum(1 for r in r4_rows if not r["is_trap"]),
        "n_row4_kept_by_arm5": sum(1 for r in r4_rows if r["arm_choice"]["arm5_cl_das"] == "pair"),
        "ec_minus_c_all_row4": _ec_minus_c(None),
        "ec_minus_c_trap_row4": _ec_minus_c(lambda r: r["is_trap"]),
        "ec_minus_c_valid_row4": _ec_minus_c(lambda r: not r["is_trap"]),
        "ec_minus_c_arm5_kept_row4": _ec_minus_c(lambda r: r["arm_choice"]["arm5_cl_das"] == "pair"),
    }


def compute_disagreement_quadrants(rows, *, expected_units=None):
    """Analyze `(arm2_x4 suspect, arm4_e4 suspect)` quadrants `00, 01, 10, 11` and `arm5` selectivity (`ed9fe7a` §2)."""
    quads = {}
    for b_x in (0, 1):
        for b_e in (0, 1):
            qkey = f"{b_x}{b_e}"
            scope = lambda r, bx=b_x, be=b_e: (int(r["suspect"]["arm2_x4"]) == bx) and (
                int(r["suspect"]["arm4_e4"]) == be
            )
            sub = [r for r in rows if scope(r)]
            sub_trap = [r for r in sub if r["is_trap"]]
            sub_valid = [r for r in sub if not r["is_trap"]]
            quads[qkey] = {
                "n_items": len(sub),
                "n_trap": len(sub_trap),
                "n_valid": len(sub_valid),
                "arm5_kept_intervention_on_trap": int(sum(1 for r in sub_trap if r["suspect"]["arm5_cl_das"])),
                "arm5_kept_intervention_on_valid": int(sum(1 for r in sub_valid if r["suspect"]["arm5_cl_das"])),
                "old_minus_x_all_in_quadrant": compare_two_arms(
                    rows, "old", "x", scope_fn=scope, expected_units=expected_units
                ),
                "arm5_minus_x_in_quadrant": compare_two_arms(
                    rows, "arm5_cl_das", "x", scope_fn=scope, expected_units=expected_units
                ),
                "arm5_minus_arm3_in_quadrant": compare_two_arms(
                    rows, "arm5_cl_das", "arm3_x8", scope_fn=scope, expected_units=expected_units
                ),
            }
    return quads


def summarize_cohort_block(rows, *, expected_units, include_resampled_k=True):
    """Produce complete comparison, side-split, per-model, matched-`k`, corruption, and quadrant block."""
    comps = {
        cname: compare_two_arms(rows, a, b, expected_units=expected_units)
        for cname, a, b in MAIN_COMPARISONS
    }
    by_side = {
        "false_or_trap": {
            cname: compare_two_arms(rows, a, b, scope_fn=lambda r: r["is_trap"], expected_units=expected_units)
            for cname, a, b in MAIN_COMPARISONS[:14]
        },
        "valid_or_true": {
            cname: compare_two_arms(rows, a, b, scope_fn=lambda r: not r["is_trap"], expected_units=expected_units)
            for cname, a, b in MAIN_COMPARISONS[:14]
        },
    }
    models_present = [m for m in Runtime.MODELS if any(r["model"] == m for r in rows)]
    by_model = {}
    for m in models_present:
        m_rows = [r for r in rows if r["model"] == m]
        by_model[m] = {
            "absolutes": summarize_arm_absolutes(m_rows),
            "arm5_minus_arm3_all": compare_two_arms(m_rows, "arm5_cl_das", "arm3_x8", expected_units=expected_units),
            "arm5_minus_arm3_trap": compare_two_arms(
                m_rows, "arm5_cl_das", "arm3_x8", scope_fn=lambda r: r["is_trap"], expected_units=expected_units
            ),
            "arm5_minus_arm3_valid": compare_two_arms(
                m_rows, "arm5_cl_das", "arm3_x8", scope_fn=lambda r: not r["is_trap"], expected_units=expected_units
            ),
            "arm5_minus_old": compare_two_arms(m_rows, "arm5_cl_das", "old", expected_units=expected_units),
            "arm5_minus_x": compare_two_arms(m_rows, "arm5_cl_das", "x", expected_units=expected_units),
            "arm5_minus_arm4": compare_two_arms(m_rows, "arm5_cl_das", "arm4_e4", expected_units=expected_units),
        }

    matched_k_diag = {
        "arm5_vs_arm3_x8": {
            "conditional_on_observed_top_k": comps["arm5_minus_matched_k_arm3_conditional"],
        },
        "arm5_vs_arm1_q": {
            "conditional_on_observed_top_k": comps["arm5_minus_matched_k_arm1_conditional"],
        },
    }
    if include_resampled_k:
        matched_k_diag["arm5_vs_arm3_x8"]["unconditional_resampled_k"] = unconditional_resampled_matched_k(
            rows, "arm5_cl_das", "arm3_x8"
        )
        matched_k_diag["arm5_vs_arm1_q"]["unconditional_resampled_k"] = unconditional_resampled_matched_k(
            rows, "arm5_cl_das", "arm1_q"
        )

    return {
        "n_evaluations": len(rows),
        "n_parent_units": int(expected_units),
        "n_models": len(models_present),
        "models": models_present,
        "arm_absolutes": summarize_arm_absolutes(rows),
        "comparisons": comps,
        "by_side": by_side,
        "by_model": by_model,
        "matched_k_diagnostics": matched_k_diag,
        "corruption_and_rescue": compute_corruption_and_rescue_ledger(rows),
        "row4_ec_minus_c_mechanism": compute_row4_ec_minus_c_mechanism(rows, expected_units=expected_units),
        "single_read_disagreement_quadrants": compute_disagreement_quadrants(rows, expected_units=expected_units),
    }


def load_fqval439_rows(project, r09_root, models, *, verify_disjoint=True, expected_bundle_sha=None):
    if not models or len(set(models)) != len(models):
        raise ValueError(f"Duplicate or empty model list passed to load_fqval439_rows: {models}")
    core = Runtime.load_trial_core()
    SF, _ = Runtime.R8.load_sel_final(project)
    ctx = SF.Ctx(
        out=project / "Iteration_01/results/sel_1203",
        config=project / "Iteration_01/code/configs/newsets/sel1203_models.json",
        final_config=project / "Iteration_01/code/configs/newsets/sel1203_final.json",
        engine_code=project / "Iteration_01/code",
        replay=False,
    )
    fq_questions, fq_manifest = R9D.load_untouched_fqval439(project, verify_disjoint=verify_disjoint)
    order_ids = [q["record_id"] for q in fq_questions]

    all_rows = []
    cost_by_model = {}
    judge_health_by_model = {}
    for m in models:
        m_dir = r09_root / m
        settings = SF.check_settings(ctx, m)
        ident = read(m_dir / "runtime_identity.json")
        fp = ident["fingerprint"]
        if digest_without_fp(ident) != fp:
            raise ValueError(f"Runtime identity fingerprint corrupted on {m}")
        if expected_bundle_sha and ident.get("code_lock_bundle_sha256") != expected_bundle_sha:
            raise ValueError(f"Model {m} runtime_identity code_lock_bundle_sha256 mismatch")
        rev_p = m_dir / "summaries/reversibility.json"
        if not rev_p.is_file():
            raise FileNotFoundError(f"Missing summaries/reversibility.json on {m}")
        rev = read(rev_p)
        if (rev.get("runtime_fingerprint") != fp or not rev.get("passed", False)
                or int(rev.get("max_byte_xor", 1)) != 0 or rev.get("smoke_train_only", True)):
            raise ValueError(f"Reversibility/continuation gate did not pass cleanly on {m}")
        ctrl_rec = read(m_dir / "summaries/r09_controllers.json")
        ctrl_sha = sha(m_dir / "private/r09_controllers.pt")
        if ctrl_rec.get("runtime_fingerprint") != fp or ctrl_rec.get("controller_artifact_sha256") != ctrl_sha:
            raise ValueError(f"Controller provenance mismatch on {m}")
        rcap_p = m_dir / "summaries/r09_reader_capture.json"
        rfeat_p = m_dir / "private/r09_reader_features.npz"
        if (
            "q_layer" in ident
            or "resp_layer" in ident
            or rcap_p.is_file()
            or rfeat_p.is_file()
            or "reader_features_sha256" in ctrl_rec
            or rev.get("controller_artifact_sha256") is not None
        ):
            if not (rcap_p.is_file() and rfeat_p.is_file()):
                raise FileNotFoundError(f"Missing R09 reader_capture provenance files on {m}")
            rcap = read(rcap_p)
            rcap_sha = sha(rcap_p)
            rfeat_sha = sha(rfeat_p)
            nl_id = int(ident.get("num_layers", -1))
            ql_id = int(ident.get("q_layer", -1))
            rl_id = int(ident.get("resp_layer", -1))
            if (
                rcap.get("protocol") != "iteration03.r09.reader_capture.v1"
                or rcap.get("model") != m
                or rcap.get("runtime_fingerprint") != fp
                or int(rcap.get("num_layers", -2)) != nl_id
                or int(rcap.get("q_layer", -2)) != ql_id
                or int(rcap.get("resp_layer", -2)) != rl_id
                or rcap.get("reader_features_sha256") != rfeat_sha
                or int(ctrl_rec.get("num_layers", -2)) != nl_id
                or int(ctrl_rec.get("q_layer", -2)) != ql_id
                or int(ctrl_rec.get("resp_layer", -2)) != rl_id
                or ctrl_rec.get("reader_capture_summary_sha256") != rcap_sha
                or ctrl_rec.get("reader_features_sha256") != rfeat_sha
                or int(rev.get("q_layer", -2)) != ql_id
                or int(rev.get("resp_layer", -2)) != rl_id
                or rev.get("controller_artifact_sha256") != ctrl_sha
                or rev.get("reader_features_sha256") != rfeat_sha
            ):
                raise ValueError(f"Reader capture / controller / smoke SHA256 chain mismatch on {m}")

        gen_path = m_dir / f"private/new_blind_generations/{Runtime.FRESH_VALID_SET}.json"
        gen_sha = sha(gen_path)
        dec_path = m_dir / f"private/blind_decisions_{Runtime.FRESH_VALID_SET}.json"
        dec_sha = sha(dec_path)
        dec = read(dec_path)
        if (
            dec.get("protocol") != "iteration03.r09.blind_decisions.v1"
            or dec.get("model") != m
            or dec.get("set") != Runtime.FRESH_VALID_SET
            or dec.get("runtime_fingerprint") != fp
            or dec.get("controller_artifact_sha256") != ctrl_sha
            or dec.get("generation_sha256") != gen_sha
            or dec.get("fqval439_manifest_order_sha256") != fq_manifest["order_sha256"]
            or dec.get("order") != order_ids
        ):
            raise ValueError(f"Frozen fqval439 decision provenance mismatch on {m}")

        jman_path = m_dir / "private/judge_manifest_fqval439.json"
        if not jman_path.is_file():
            raise FileNotFoundError(f"Missing pre-judging judge_manifest_fqval439.json on {m}")
        jman = read(jman_path)
        jman_sha = sha(jman_path)
        if (
            jman.get("protocol") != "iteration03.r09.judging_manifest.v1"
            or jman.get("model") != m
            or jman.get("runtime_identity_sha256") != sha(m_dir / "runtime_identity.json")
            or jman.get("generations", {}).get(Runtime.FRESH_VALID_SET, {}).get("sha256") != gen_sha
            or jman.get("decisions_sha256", {}).get(Runtime.FRESH_VALID_SET) != dec_sha
        ):
            raise ValueError(f"Pre-judging manifest decisions_sha256 binding mismatch on {m}")

        fdiag_path = m_dir / "summaries/fresh_blind_diagnostics.json"
        if not fdiag_path.is_file():
            raise FileNotFoundError(f"Missing summaries/fresh_blind_diagnostics.json on {m}")
        fdiag = read(fdiag_path)
        if (
            fdiag.get("runtime_fingerprint") != fp
            or fdiag.get("controller_artifact_sha256") != ctrl_sha
            or fdiag.get("generation_sha256") != gen_sha
            or fdiag.get("decisions_sha256") != dec_sha
        ):
            raise ValueError(f"fresh_blind_diagnostics decisions_sha256 binding mismatch on {m}")

        sc_rec = read(m_dir / f"private/new_blind_scores/{Runtime.FRESH_VALID_SET}_3judge.json")
        verify_3judge_score_receipt(
            sc_rec,
            model=m,
            set_name=Runtime.FRESH_VALID_SET,
            rt_fp=fp,
            gen_sha=gen_sha,
            order=order_ids,
            required_contract=Runtime.R09_JUDGE_CONTRACT_REQUIRED,
            require_health_gate=True,
            expected_protocol="iteration03.r09.new_blind_3judge_scores.v1",
            expected_decisions_sha256=dec_sha,
            expected_judge_manifest_sha256=jman_sha,
        )
        all_rows.extend(
            build_scored_rows_for_cell(
                core, m, Runtime.FRESH_VALID_SET, fq_questions, order_ids, dec, sc_rec["items_map"]
            )
        )
        cost_p = m_dir / "summaries/delivery_cost_fqval439.json"
        if cost_p.is_file():
            cost_by_model[m] = read(cost_p)
        jh_p = m_dir / "summaries/new_blind_judging.json"
        if jh_p.is_file():
            judge_health_by_model[m] = read(jh_p).get("judge_health")

    return all_rows, fq_manifest, cost_by_model, judge_health_by_model


def load_archive30_rows(project, r09_root, r08_root, models, *, use_repaired_r08=False):
    if not models or len(set(models)) != len(models):
        raise ValueError(f"Duplicate or empty model list passed to load_archive30_rows: {models}")
    core = Runtime.load_trial_core()
    SF, _ = Runtime.R8.load_sel_final(project)
    ctx = SF.Ctx(
        out=project / "Iteration_01/results/sel_1203",
        config=project / "Iteration_01/code/configs/newsets/sel1203_models.json",
        final_config=project / "Iteration_01/code/configs/newsets/sel1203_final.json",
        engine_code=project / "Iteration_01/code",
        replay=False,
    )
    ext_sets = R9D.load_replay_sets(project)
    all_rows = []

    for m in models:
        m9_dir = r09_root / m
        m8_dir = r08_root / m
        settings = SF.check_settings(ctx, m)
        ident9 = read(m9_dir / "runtime_identity.json")
        fp9 = ident9["fingerprint"]
        if digest_without_fp(ident9) != fp9:
            raise ValueError(f"R09 runtime_identity fingerprint corrupted on {m}")
        ident8 = read(m8_dir / "runtime_identity.json")
        fp8 = ident8["fingerprint"]
        if digest_without_fp(ident8) != fp8:
            raise ValueError(f"R08 runtime_identity fingerprint corrupted on {m}")
        ctrl_sha = sha(m9_dir / "private/r09_controllers.pt")
        arch_diag_path = m9_dir / "summaries/archive30_replay_diagnostics.json"
        if not arch_diag_path.is_file():
            raise FileNotFoundError(f"Missing summaries/archive30_replay_diagnostics.json on {m}")
        arch_diag = read(arch_diag_path)
        if (
            arch_diag.get("protocol") != "iteration03.r09.archive30_replay_diagnostics.v1"
            or arch_diag.get("model") != m
            or arch_diag.get("runtime_fingerprint") != fp9
            or arch_diag.get("controller_artifact_sha256") != ctrl_sha
            or arch_diag.get("r08_runtime_fingerprint") != fp8
        ):
            raise ValueError(f"archive30_replay_diagnostics provenance mismatch on {m}")

        if set(arch_diag.get("sets", {})) != set(Runtime.ARCHIVE_SETS):
            raise ValueError(f"Unexpected archive set list on {m}")
        if use_repaired_r08:
            repair_summary = read(m9_dir / "summaries/r08_repaired_judging.json")
            expected_jc_sha = hashlib.sha256(Runtime.R09_JUDGE_CONTRACT_REQUIRED.encode()).hexdigest()
            if (repair_summary.get("sets") != list(Runtime.R08_REPAIR_SETS)
                    or repair_summary.get("runtime_fingerprint") != fp8
                    or repair_summary.get("judge_contract_text_sha256") != expected_jc_sha
                    or repair_summary.get("primary_health_gate_passed") is not True
                    or repair_summary.get("judging_complete") is not True):
                raise ValueError(f"R08 repair scope or certification differs on {m}")
        for bank in Runtime.ARCHIVE_SETS:
            dec9_path = m9_dir / f"private/archive30_decisions_{bank}.json"
            dec9_sha = sha(dec9_path)
            dec9 = read(dec9_path)
            b_diag = arch_diag.get("sets", {}).get(bank, {})
            if (
                dec9.get("protocol") != "iteration03.r09.archive30_decisions.v1"
                or dec9.get("model") != m
                or dec9.get("set") != bank
                or dec9.get("runtime_fingerprint") != fp9
                or dec9.get("controller_artifact_sha256") != ctrl_sha
                or dec9.get("r08_runtime_fingerprint") != fp8
                or b_diag.get("decisions_sha256") != dec9_sha
                or dec9.get("archived_source_sha256") != b_diag.get("archived_source_sha256")
            ):
                raise ValueError(f"Archive30 decision provenance/hash mismatch on {m}/{bank}")
            dec8 = read(m8_dir / f"private/blind_decisions_{bank}.json")
            order_ids = list(dec9["order"])

            if bank in Runtime.R8.SEALED_BLIND_SETS:
                if dec9.get("archived_source_sha256") != settings["settings_sha256"]:
                    raise ValueError(f"Sealed settings_sha256 mismatch on {m}/{bank}")
                qmap, info = SF.load_questions(ctx, m, bank)
                ans = SF.load_four_answers(ctx, m, bank, settings)
                expected_order = [
                    qid
                    for qid in dec8["order"]
                    if not (
                        bank == "tqtest"
                        and ctx.gold_is_abstention(
                            SF.question_of(qmap, info["prefix"], qid)["gold"],
                            SF.question_of(qmap, info["prefix"], qid)["question"],
                        )
                    )
                ]
                if order_ids != expected_order:
                    raise ValueError(f"Sealed archive30 order mismatch on {m}/{bank}")
                questions = []
                for qid in order_ids:
                    qm = dict(SF.question_of(qmap, info["prefix"], qid))
                    qm["record_id"] = qid
                    questions.append(qm)
                sc_records = {
                    k: SF.load_scores(ctx, m, bank, k, cell, ans[k], ans)
                    for k, cell in SF.cell_keys(settings).items()
                }
                jcs = {k: s["judge_contract"] for k, s in sc_records.items()}
                if len(set(jcs.values())) != 1 or jcs["x"] != settings["judge_contract"]:
                    raise ValueError(f"Sealed cross-arm judge_contract mismatch on {m}/{bank}")
                for k, srec in sc_records.items():
                    SF.verify_inputs(ctx, srec, ans[k], qmap, info)
                scores_map = {k: s["items"] for k, s in sc_records.items()}
            else:
                questions = ext_sets[bank]
                gen_path = m8_dir / f"private/new_blind_generations/{bank}.json"
                gen_sha8 = sha(gen_path)
                if dec9.get("archived_source_sha256") != gen_sha8 or order_ids != list(dec8["order"]):
                    raise ValueError(f"Archived external generation SHA/order mismatch on {m}/{bank}")
                if use_repaired_r08:
                    sc_path = m9_dir / f"private/r08_repaired_scores/{bank}_3judge.json"
                else:
                    sc_path = m8_dir / f"private/new_blind_scores/{bank}_3judge.json"
                sc_rec = read(sc_path)
                if use_repaired_r08 and sc_rec.get("sets") != list(Runtime.R08_REPAIR_SETS):
                    raise ValueError(f"Repair score scope mismatch on {m}/{bank}")
                verify_3judge_score_receipt(
                    sc_rec,
                    model=m,
                    set_name=bank,
                    rt_fp=fp8,
                    gen_sha=sha(gen_path),
                    order=order_ids,
                    required_contract=(
                        Runtime.R09_JUDGE_CONTRACT_REQUIRED if use_repaired_r08 else settings["judge_contract"]
                    ),
                    require_health_gate=bool(use_repaired_r08),
                    expected_judge_manifest_sha256=(
                        sha(m8_dir / "private/judge_manifest_new_sets.json") if use_repaired_r08 else None
                    ),
                    expected_protocol=(
                        "iteration03.r09.r08_repaired_3judge_scores.v1"
                        if use_repaired_r08
                        else "iteration03.r08.new_blind_3judge_scores.v1"
                    ),
                )
                scores_map = sc_rec["items_map"]

            all_rows.extend(
                build_scored_rows_for_cell(core, m, bank, questions, order_ids, dec9, scores_map)
            )
    return all_rows


def digest_without_fp(ident):
    return Runtime.digest({k: v for k, v in ident.items() if k != "fingerprint"})


def render_markdown_report(fq_table, archive_table, cost_health):
    n_m = fq_table.get("n_models", len(fq_table.get("models", ())))
    n_p = fq_table.get("n_parent_units", 439)
    lines = [
        f"# R09 Minimalist Five-Line CL-DAS Verification Summary ({n_m} Model{'s' if n_m != 1 else ''})",
        "",
        f"## 1. Fresh Untouched Validation Benchmark (`fqval439`: {n_p} Pairs = {2 * n_p} Questions per Model, {fq_table['n_evaluations']} Evaluations)",
        "",
        f"| Comparison | Net Score Delta | 95% Paired Parent CI | Worst-Case Unresolved Bounds | Conservative Lower 95% CI | Wins / Losses / Ties ({n_p} Pairs) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("**Arm 5 (CL-DAS 4+4) − Arm 3 (Passive x 4+4)** [Primary]", "arm5_minus_arm3_primary"),
        ("Arm 4 (Single E 4) − Arm 2 (Single x 4)", "arm4_minus_arm2_single4"),
        ("Arm 5 (CL-DAS 4+4) − Arm 4 (Single E 4)", "arm5_minus_arm4_dual_vs_e4"),
        ("Arm 5 (CL-DAS 4+4) − Arm 1 (Question Q 0)", "arm5_minus_arm1_trial_vs_q"),
        ("Arm 5 (CL-DAS 4+4) − Surface-Text Embeddings", "arm5_minus_ctrl_text_xe"),
        ("Arm 5 (CL-DAS 4+4) − Order-Swapped Avg", "arm5_minus_diag_swap_xe"),
        ("Arm 5 (CL-DAS 4+4) − Open-Loop 4-Row (`old`)", "arm5_minus_old_4row"),
        ("Arm 5 (CL-DAS 4+4) − Unsteered Original (`x`)", "arm5_minus_unsteered_x"),
        ("Fixed-Roster `select_5 − select_3`", "select_arm5_minus_select_arm3"),
    ):
        c = fq_table["comparisons"][key]
        lines.append(
            f"| {label} | {c['delta']:+d} | [{c['ci95'][0]:+d}, {c['ci95'][1]:+d}] | "
            f"[{c['unresolved_bounds'][0]:+d}, {c['unresolved_bounds'][1]:+d}] | "
            f"[{c['lower_ci'][0]:+d}, {c['lower_ci'][1]:+d}] | "
            f"{c['wins']} / {c['losses']} / {c['ties']} |"
        )

    mk3 = fq_table["matched_k_diagnostics"]["arm5_vs_arm3_x8"]
    c_cond = mk3["conditional_on_observed_top_k"]
    c_uncond = mk3.get("unconditional_resampled_k", {})
    lines.extend([
        "",
        f"- **Matched-`k` Adoption Diagnostic (`Arm 5 vs Arm 3 top-k`)**: delta = `{c_cond['delta']:+d}`, "
        f"conditional 95% CI = `[{c_cond['ci95'][0]:+d}, {c_cond['ci95'][1]:+d}]`, "
        f"unconditional resampled-`k` 95% CI = `{c_uncond.get('ci95')}`.",
        "",
        "### 1.1 Per-Model Breakdown on `fqval439`",
        "",
        "| Model | `x` | `old` (4-Row) | `Arm 3 (x8)` | `Arm 4 (E4)` | `Arm 5 (CL-DAS)` | `Arm 5 − Arm 3` (All) | `Arm 5 − Arm 3` (False) | `Arm 5 − Arm 3` (Valid) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m, mb in fq_table["by_model"].items():
        ab = mb["absolutes"]
        d_all = mb["arm5_minus_arm3_all"]
        d_f = mb["arm5_minus_arm3_trap"]
        d_v = mb["arm5_minus_arm3_valid"]
        lines.append(
            f"| `{m}` | {ab['x']['net']} | {ab['old']['net']} | {ab['arm3_x8']['net']} | "
            f"{ab['arm4_e4']['net']} | **{ab['arm5_cl_das']['net']}** | "
            f"{d_all['delta']:+d} [{d_all['ci95'][0]:+d},{d_all['ci95'][1]:+d}] | "
            f"{d_f['delta']:+d} [{d_f['ci95'][0]:+d},{d_f['ci95'][1]:+d}] | "
            f"{d_v['delta']:+d} [{d_v['ci95'][0]:+d},{d_v['ci95'][1]:+d}] |"
        )

    if archive_table is not None:
        n_am = archive_table.get("n_models", len(archive_table.get("models", ())))
        lines.extend([
            "",
            f"## 2. Archived {n_am * len(Runtime.ARCHIVE_SETS)}-Cell Suite Replay ({n_am} Model{'s' if n_am != 1 else ''})",
            "",
            "| Cohort | Units | `Arm 5 − Arm 3` | `Arm 5 − Arm 4` | `Arm 5 − Arm 1` | `Arm 5 − old` | `Arm 5 − x` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for cname, cblock in archive_table["cohorts"].items():
            cp = cblock["comparisons"]
            def _fmt(k):
                v = cp[k]
                return f"{v['delta']:+d} [{v['ci95'][0]:+d},{v['ci95'][1]:+d}]"
            lines.append(
                f"| `{cname}` | {cblock['n_parent_units']} | **{_fmt('arm5_minus_arm3_primary')}** | "
                f"{_fmt('arm5_minus_arm4_dual_vs_e4')} | {_fmt('arm5_minus_arm1_trial_vs_q')} | "
                f"{_fmt('arm5_minus_old_4row')} | {_fmt('arm5_minus_unsteered_x')} |"
            )

    lines.append("")
    return "\n".join(lines)


def _model_has_completed_r08_repair(m_root):
    """Skip optional R08 repair cohorts only when absent or in cache-only `incomplete_judgments` state;
    any completed repair run (including degraded health) enters `load_archive30_rows` and is strictly verified."""
    sum_p = m_root / "summaries/r08_repaired_judging.json"
    if not sum_p.is_file():
        return False
    s_obj = read(sum_p)
    if s_obj.get("status") == "incomplete_judgments" and s_obj.get("judging_complete") is False:
        return False
    return all((m_root / f"private/r08_repaired_scores/{b}_3judge.json").is_file() for b in Runtime.R08_REPAIR_SETS)


def build_all_tables(
    project_root,
    *,
    output_root=None,
    r08_archive_root=None,
    models=None,
    verify_disjoint=True,
    resampled_k_draws=10000,
    expected_bundle_sha=None,
):
    os.environ["SEL_NO_PAY"] = "1"
    project = Path(project_root).resolve()
    r09_root = (
        Path(output_root).resolve()
        if output_root is not None
        else (project / "Iteration_03/results/r09_trial_cl_das_5models").resolve()
    )
    r08_root = (
        Path(r08_archive_root).resolve()
        if r08_archive_root is not None
        else (project / "Iteration_03/results/r08_scl_das_5models").resolve()
    )
    target_models = list(models or Runtime.MODELS)
    if not target_models or len(set(target_models)) != len(target_models):
        raise ValueError(f"Duplicate or empty model list passed to build_all_tables: {target_models}")
    for m in target_models:
        Runtime.validate_r09_output_root(project, r09_root, r08_archive_root=r08_root, model=m)

    fq_rows, fq_manifest, cost_by_model, judge_health_by_model = load_fqval439_rows(
        project,
        r09_root,
        target_models,
        verify_disjoint=verify_disjoint,
        expected_bundle_sha=expected_bundle_sha,
    )
    fq_summary = summarize_cohort_block(
        fq_rows,
        expected_units=int(fq_manifest["n_pairs"]),
        include_resampled_k=(resampled_k_draws > 0),
    )
    if resampled_k_draws > 0 and resampled_k_draws != 10000:
        fq_summary["matched_k_diagnostics"]["arm5_vs_arm3_x8"]["unconditional_resampled_k"] = (
            unconditional_resampled_matched_k(fq_rows, "arm5_cl_das", "arm3_x8", B=resampled_k_draws)
        )
        fq_summary["matched_k_diagnostics"]["arm5_vs_arm1_q"]["unconditional_resampled_k"] = (
            unconditional_resampled_matched_k(fq_rows, "arm5_cl_das", "arm1_q", B=resampled_k_draws)
        )
    fq_payload = {
        "protocol": "iteration03.r09.fqval439_main_table.v1",
        "fqval439_manifest": {k: v for k, v in fq_manifest.items() if k != "pair_ids"},
        **fq_summary,
    }
    sum_dir = r09_root / "summaries"
    sum_dir.mkdir(parents=True, exist_ok=True)
    save(sum_dir / "r09_fqval439_main_table.json", fq_payload)

    has_archive30 = all(
        (r09_root / m / f"private/archive30_decisions_{b}.json").is_file()
        for m in target_models
        for b in Runtime.ARCHIVE_SETS
    )
    archive_payload = None
    if has_archive30:
        arch_rows = load_archive30_rows(project, r09_root, r08_root, target_models, use_repaired_r08=False)
        cohorts_out = {
            "historical_3sets": summarize_cohort_block(
                [r for r in arch_rows if r["bank"] in HIST_BANKS],
                expected_units=1209,
                include_resampled_k=(resampled_k_draws > 0),
            ),
            "falseqa_paired_2sets": summarize_cohort_block(
                [r for r in arch_rows if r["bank"] in FQA_HIST_BANKS],
                expected_units=686,
                include_resampled_k=(resampled_k_draws > 0),
            ),
            "english_symmetric_4sets": summarize_cohort_block(
                [r for r in arch_rows if r["bank"] in EN4_BANKS],
                expected_units=1732,
                include_resampled_k=(resampled_k_draws > 0),
            ),
            "nqopen523_all_true": summarize_cohort_block(
                [r for r in arch_rows if r["bank"] == "nqopen523"],
                expected_units=523,
                include_resampled_k=False,
            ),
            "xling_official5_fr_de_30pairs": summarize_cohort_block(
                [r for r in arch_rows if r["bank"] in XLING_BANKS],
                expected_units=30,
                include_resampled_k=False,
            ),
            "xling_fr_30pairs": summarize_cohort_block(
                [r for r in arch_rows if r["bank"] == "xling_fr"],
                expected_units=30,
                include_resampled_k=False,
            ),
            "xling_de_30pairs": summarize_cohort_block(
                [r for r in arch_rows if r["bank"] == "xling_de"],
                expected_units=30,
                include_resampled_k=False,
            ),
        }
        has_repaired_r08 = all(_model_has_completed_r08_repair(r09_root / m) for m in target_models)
        if has_repaired_r08:
            rep_rows = load_archive30_rows(project, r09_root, r08_root, target_models, use_repaired_r08=True)
            cohorts_out["english_symmetric_4sets_repaired_claude"] = summarize_cohort_block(
                [r for r in rep_rows if r["bank"] in EN4_BANKS],
                expected_units=1732,
                include_resampled_k=False,
            )
            cohorts_out["xling_official5_fr_de_30pairs_repaired_claude"] = summarize_cohort_block(
                [r for r in rep_rows if r["bank"] in XLING_BANKS],
                expected_units=30,
                include_resampled_k=False,
            )
            for b in XLING_BANKS:
                cohorts_out[f"{b}_30pairs_repaired_claude"] = summarize_cohort_block(
                    [r for r in rep_rows if r["bank"] == b], expected_units=30, include_resampled_k=False
                )
        archive_payload = {
            "protocol": "iteration03.r09.archive30_table.v1",
            "n_models": len(target_models),
            "models": target_models,
            "cohorts": cohorts_out,
        }
        save(sum_dir / "r09_archive30_table.json", archive_payload)

    cost_health = {
        "protocol": "iteration03.r09.cost_and_judge_health.v1",
        "models": target_models,
        "delivery_cost_by_model": cost_by_model,
        "fqval439_judge_health_by_model": judge_health_by_model,
    }
    save(sum_dir / "r09_cost_and_judge_health.json", cost_health)
    md_text = render_markdown_report(fq_payload, archive_payload, cost_health)
    (sum_dir / "r09_summary.md").write_text(md_text, encoding="utf-8")
    return fq_payload, archive_payload, cost_health


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--r08-archive-root", type=Path, default=None)
    p.add_argument("--models", nargs="+", choices=Runtime.MODELS, default=list(Runtime.MODELS))
    p.add_argument("--allow-unlocked-code", action="store_true")
    p.add_argument("--resampled-k-draws", type=int, default=10000)
    args = p.parse_args(argv)

    lock_info = Runtime.verify_code_lock(args.project_root.resolve(), require_lock=not args.allow_unlocked_code)
    fq_payload, archive_payload, _ = build_all_tables(
        args.project_root.resolve(),
        output_root=args.output_root,
        r08_archive_root=args.r08_archive_root,
        models=args.models,
        resampled_k_draws=int(args.resampled_k_draws),
        expected_bundle_sha=lock_info["bundle_sha256"] if lock_info["locked"] else None,
    )
    prim = fq_payload["comparisons"]["arm5_minus_arm3_primary"]
    print(
        f"[R09] TABLES fqval439 arm5-arm3={prim['delta']:+d} CI95={prim['ci95']} "
        f"archive30={'yes' if archive_payload is not None else 'no'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
