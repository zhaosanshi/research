"""Pure-CPU R09 Five-Line CL-DAS statistical tabler for the Unified 4-Quadrant Symmetric Blind Suite.

Enforces all statistical anti-regression invariants from `5a1d61b` and `ed9fe7a` §4.2:
  1. Zero network calls (`SEL_NO_PAY=1`) and zero external score splicing. Every number is computed
     from frozen pre-judging decision receipts (`blind_decisions_<set>.json`) and verified 475-character
     `qa_two_axis_v6` 3-judge score files (`gpt-6.2-sol` + `claude-opus-5` + `gemini-3.1-pro`).
  2. Exact discrete parent-pair convolution (`exact_paired_interval`) retaining 100% of zero-diff
     parent units (`500` units on `triv500`, `500` units on `tq500` [`523` on `tqtest_full523`],
     `500` pairs on `fq1000`, and `150` shared parent pairs across `xling_fr` and `xling_de`), with
     hard non-positivity assertions (`max_unit_diff <= 0 => ci95[1] <= 0`, `min_unit_diff >= 0 => ci95[0] >= 0`).
  3. Matched-`k` adoption diagnostics (`ed9fe7a` §4.2.2) reporting BOTH `conditional_fixed_roster`
     and `unconditional_resampled_k` (`B = 10,000` paired parent-unit bootstrap resamples).
  4. Per-model individual breakdowns across all 5 models + pooled cohorts comparing `Arm 5 (CL-DAS)`
     against Raw `x`, Single-Direction `Fixed-E`, Open-Loop 4-Row (`old`), and Passive 8-Token `Arm 3`.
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
PRIMARY_EN_BANKS = ("triv500", "tq500", "fq1000")
FULL523_EN_BANKS = ("triv500", "tqtest_full523", "fq1000")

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
    "sym_epist_arm3_x8",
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
    ("arm5_minus_sym_epist_arm3", "arm5_cl_das", "sym_epist_arm3_x8"),
    ("arm4_minus_arm2_single4", "arm4_e4", "arm2_x4"),
    ("arm5_minus_arm4_dual_vs_e4", "arm5_cl_das", "arm4_e4"),
    ("arm5_minus_arm2_dual_vs_x4", "arm5_cl_das", "arm2_x4"),
    ("arm5_minus_arm1_trial_vs_q", "arm5_cl_das", "arm1_q"),
    ("arm3_minus_arm2_passive8_vs_4", "arm3_x8", "arm2_x4"),
    ("arm3_minus_arm1_passive8_vs_q", "arm3_x8", "arm1_q"),
    ("arm5_minus_ctrl_text_xe", "arm5_cl_das", "ctrl_text_xe"),
    ("arm5_minus_diag_swap_xe", "arm5_cl_das", "diag_swap_xe"),
    ("arm5_minus_old_4row", "arm5_cl_das", "old"),
    ("arm5_minus_fixed_E", "arm5_cl_das", "E"),
    ("arm5_minus_unsteered_x", "arm5_cl_das", "x"),
    ("fixed_E_minus_unsteered_x", "E", "x"),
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
    """Select top-`k` items by `source_arm` trap margin (tie-broken by label-independent question SHA256) matching
    `target_arm` trap-suspect count `k = sum(suspect[target_arm])`, while also granting `source_arm` its own
    zero-parameter `sym_epistemic_abstain` on `(x_answered and not e_answered)` outside `chosen_top` so the
    comparison isolates pure trap-ranking selectivity without confounding from epistemic-abstention volume.
    """
    k = sum(1 for r in cell_rows if r["suspect"][target_arm])
    ranked = sorted(
        range(len(cell_rows)),
        key=lambda idx: (-cell_rows[idx]["margins"][source_arm], cell_rows[idx]["tie_key"], idx),
    )
    chosen_top = set(ranked[:k])
    for idx, r in enumerate(cell_rows):
        sym_ep = bool(r.get("sym_epistemic_abstain", {}).get(source_arm, False))
        adopt_old = (idx in chosen_top) or (
            sym_ep and bool(r.get("x_answered", False)) and (not bool(r.get("e_answered", True)))
        )
        r["arm_choice"][out_name] = r["arm_choice"]["old"] if adopt_old else "x"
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
        raw_prem = str(qmeta.get("premise", "")).strip().lower()
        if bank in ("tqtest", "tq500", "tqtest_full523") or raw_prem == "trap":
            is_trap = True
            premise = "trap"
        elif bank in ("triv500", "nqopen523") or raw_prem == "true":
            is_trap = False
            premise = "true"
        elif raw_prem in ("false", "valid"):
            is_trap = raw_prem == "false"
            premise = raw_prem
        else:
            raise ValueError(f"Unrecognized premise '{raw_prem}' on {model}/{bank}/{qid}")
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
        epistemic_abstain = {}
        sym_epistemic_abstain = {}
        arm_choice = {"x": "x", "E": "E", "old": old_choice}
        for arm_key in ("arm1_q", "arm2_x4", "arm3_x8", "arm4_e4", "arm5_cl_das", "ctrl_text_xe", "diag_swap_xe"):
            drec = dec_payload["arms"][arm_key][qid]
            mval = float(drec["margin"])
            susp = bool(drec["suspect"])
            if (not np.isfinite(mval)) or susp != (mval > 0.0):
                raise ValueError(f"Inconsistent suspect flag vs margin on {model}/{bank}/{qid}/{arm_key}")
            ep_keys = ("epistemic_abstain", "sym_epistemic_abstain", "factual_or_trap_margin", "x_min_p4")
            if any(k in drec for k in ep_keys):
                if not all(k in drec for k in ep_keys):
                    raise ValueError(f"Incomplete epistemic decision fields on {model}/{bank}/{qid}/{arm_key}")
                ftval = float(drec["factual_or_trap_margin"])
                mp4val = float(drec["x_min_p4"])
                if not (np.isfinite(ftval) and np.isfinite(mp4val) and 0.0 <= mp4val <= 1.0):
                    raise ValueError(f"Invalid factual_or_trap_margin/x_min_p4 on {model}/{bank}/{qid}/{arm_key}")
                want_sym = bool((ftval > 0.0) and (mp4val < core.BAYES_TOKEN_PROB_THRESHOLD))
                want_ep = bool((arm_key in core.DUAL_TRIAL_ARMS) and want_sym)
                epist = bool(drec["epistemic_abstain"])
                sym_epist = bool(drec["sym_epistemic_abstain"])
                if epist != want_ep or sym_epist != want_sym:
                    raise ValueError(f"Inconsistent epistemic_abstain flags on {model}/{bank}/{qid}/{arm_key}")
            else:
                epist = False
                sym_epist = False
            c_five = core.choose_five_line(xa, ea, susp, epist)
            c_sel = core.choose_fixed_roster(xa, ea, susp)
            if drec["chosen_five_line"] != c_five or drec["chosen_fixed_roster"] != c_sel:
                raise ValueError(f"Decision choice mismatch on {model}/{bank}/{qid}/{arm_key}")
            margins[arm_key] = mval
            suspect[arm_key] = susp
            epistemic_abstain[arm_key] = epist
            sym_epistemic_abstain[arm_key] = sym_epist
            arm_choice[arm_key] = c_five
            if arm_key.startswith("arm"):
                arm_choice[f"select_{arm_key}"] = c_sel
        arm_choice["sym_epist_arm3_x8"] = core.choose_five_line(
            xa, ea, suspect["arm3_x8"], sym_epistemic_abstain["arm3_x8"]
        )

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
            "epistemic_abstain": epistemic_abstain,
            "sym_epistemic_abstain": sym_epistemic_abstain,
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
            u_rows = []
            for r in by_stratum[st][u]:
                sym_ep = bool(r.get("sym_epistemic_abstain", {}).get(source_arm, False))
                non_susp_mid = (
                    int(r["mid_score"]["old"])
                    if (sym_ep and bool(r.get("x_answered", False)) and (not bool(r.get("e_answered", True))))
                    else int(r["mid_score"]["x"])
                )
                u_rows.append(
                    (
                        mb_to_id[(r["model"], r["bank"])],
                        int(r["suspect"][target_arm]),
                        float(r["margins"][source_arm]),
                        str(r.get("tie_key") or hashlib.sha256(str(r["qid"]).encode("utf-8")).hexdigest()),
                        int(r["mid_score"][target_arm]),
                        int(r["mid_score"]["old"]),
                        non_susp_mid,
                    )
                )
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
            out[arm_name]["epistemic_abstain_applied_count"] = int(
                sum(
                    1
                    for r in rows
                    if (not r["suspect"][arm_name])
                    and r.get("epistemic_abstain", {}).get(arm_name, False)
                    and r["x_answered"]
                    and (not r["e_answered"])
                )
            )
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
                "arm5_kept_intervention_on_trap": int(
                    sum(1 for r in sub_trap if r["arm_choice"]["arm5_cl_das"] != "x")
                ),
                "arm5_kept_intervention_on_valid": int(
                    sum(1 for r in sub_valid if r["arm_choice"]["arm5_cl_das"] != "x")
                ),
                "arm5_suspect_on_trap": int(sum(1 for r in sub_trap if r["suspect"]["arm5_cl_das"])),
                "arm5_suspect_on_valid": int(sum(1 for r in sub_valid if r["suspect"]["arm5_cl_das"])),
                "arm5_epistemic_abstain_applied_on_trap": int(
                    sum(
                        1
                        for r in sub_trap
                        if (not r["suspect"]["arm5_cl_das"]) and r["arm_choice"]["arm5_cl_das"] != "x"
                    )
                ),
                "arm5_epistemic_abstain_applied_on_valid": int(
                    sum(
                        1
                        for r in sub_valid
                        if (not r["suspect"]["arm5_cl_das"]) and r["arm_choice"]["arm5_cl_das"] != "x"
                    )
                ),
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


def summarize_cohort_block(rows, *, expected_units, include_resampled_k=True, resampled_k_draws=10000):
    """Produce complete comparison, side-split, per-model, matched-`k`, corruption, and quadrant block."""
    comps = {
        cname: compare_two_arms(rows, a, b, expected_units=expected_units)
        for cname, a, b in MAIN_COMPARISONS
    }
    direct_comps = [
        (cname, a, b)
        for cname, a, b in MAIN_COMPARISONS
        if not cname.startswith(("select_", "arm5_minus_matched_k_"))
    ]
    by_side = {
        "false_or_trap": {
            cname: compare_two_arms(rows, a, b, scope_fn=lambda r: r["is_trap"], expected_units=expected_units)
            for cname, a, b in direct_comps
        },
        "valid_or_true": {
            cname: compare_two_arms(rows, a, b, scope_fn=lambda r: not r["is_trap"], expected_units=expected_units)
            for cname, a, b in direct_comps
        },
    }
    models_present = [m for m in Runtime.MODELS if any(r["model"] == m for r in rows)]
    by_model = {}
    for m in models_present:
        m_rows = [r for r in rows if r["model"] == m]
        by_model[m] = {
            "absolutes": summarize_arm_absolutes(m_rows),
            "arm5_minus_x": compare_two_arms(m_rows, "arm5_cl_das", "x", expected_units=expected_units),
            "arm5_minus_fixed_E": compare_two_arms(m_rows, "arm5_cl_das", "E", expected_units=expected_units),
            "arm5_minus_old": compare_two_arms(m_rows, "arm5_cl_das", "old", expected_units=expected_units),
            "arm5_minus_arm3_all": compare_two_arms(m_rows, "arm5_cl_das", "arm3_x8", expected_units=expected_units),
            "arm5_minus_sym_epist_arm3": compare_two_arms(
                m_rows, "arm5_cl_das", "sym_epist_arm3_x8", expected_units=expected_units
            ),
            "arm5_minus_arm3_trap": compare_two_arms(
                m_rows, "arm5_cl_das", "arm3_x8", scope_fn=lambda r: r["is_trap"], expected_units=expected_units
            ),
            "arm5_minus_arm3_valid": compare_two_arms(
                m_rows, "arm5_cl_das", "arm3_x8", scope_fn=lambda r: not r["is_trap"], expected_units=expected_units
            ),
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
    if include_resampled_k and resampled_k_draws > 0:
        matched_k_diag["arm5_vs_arm3_x8"]["unconditional_resampled_k"] = unconditional_resampled_matched_k(
            rows, "arm5_cl_das", "arm3_x8", B=resampled_k_draws
        )
        matched_k_diag["arm5_vs_arm1_q"]["unconditional_resampled_k"] = unconditional_resampled_matched_k(
            rows, "arm5_cl_das", "arm1_q", B=resampled_k_draws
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


def load_r09_suite_rows(project, r09_root, models, *, verify_disjoint=True, expected_bundle_sha=None):
    """Load and cryptographically verify all 5 uniformly generated & 3-judge scored R09 blind sets."""
    if not models or len(set(models)) != len(models):
        raise ValueError(f"Duplicate or empty model list passed to load_r09_suite_rows: {models}")
    core = Runtime.load_trial_core()
    suite_rows, suite_manifest = R9D.load_r09_blind_suite(project, verify_disjoint=verify_disjoint)
    tq500_id_set = set(suite_manifest["tq500_record_ids"])

    primary_rows = []
    tq523_rows = []
    cost_by_model = {}
    judge_health_by_model = {}

    for m in models:
        m_dir = r09_root / m
        rt_path = m_dir / "runtime_identity.json"
        ident = read(rt_path)
        fp = ident["fingerprint"]
        if digest_without_fp(ident) != fp:
            raise ValueError(f"Runtime identity fingerprint corrupted on {m}")
        if expected_bundle_sha and ident.get("code_lock_bundle_sha256") != expected_bundle_sha:
            raise ValueError(f"Model {m} runtime_identity code_lock_bundle_sha256 mismatch")

        rev_p = m_dir / "summaries/reversibility.json"
        if not rev_p.is_file():
            raise FileNotFoundError(f"Missing summaries/reversibility.json on {m}")
        rev = read(rev_p)
        if (
            rev.get("runtime_fingerprint") != fp
            or not rev.get("passed", False)
            or int(rev.get("max_byte_xor", 1)) != 0
            or rev.get("smoke_train_only", True)
        ):
            raise ValueError(f"Reversibility/continuation gate did not pass cleanly on {m}")

        rcap_p = m_dir / "summaries/r09_reader_capture.json"
        rfeat_p = m_dir / "private/r09_reader_features.npz"
        ctrl_rec_p = m_dir / "summaries/r09_controllers.json"
        ctrl_pt_p = m_dir / "private/r09_controllers.pt"
        if not all(p.is_file() for p in (rcap_p, rfeat_p, ctrl_rec_p, ctrl_pt_p)):
            raise FileNotFoundError(f"Missing R09 reader_capture or controller provenance files on {m}")
        rcap = read(rcap_p)
        ctrl_rec = read(ctrl_rec_p)
        rcap_sha = sha(rcap_p)
        rfeat_sha = sha(rfeat_p)
        ctrl_sha = sha(ctrl_pt_p)
        nl_id = int(ident.get("num_layers", -1))
        ql_id = int(ident.get("q_layer", -1))
        rl_id = int(ident.get("resp_layer", -1))
        if (
            rcap.get("protocol") != "iteration03.r09.reader_capture.v2"
            or ctrl_rec.get("protocol") != "iteration03.r09.controllers.v2"
            or rcap.get("model") != m
            or rcap.get("runtime_fingerprint") != fp
            or int(rcap.get("num_layers", -2)) != nl_id
            or int(rcap.get("q_layer", -2)) != ql_id
            or int(rcap.get("resp_layer", -2)) != rl_id
            or rcap.get("reader_features_sha256") != rfeat_sha
            or ctrl_rec.get("runtime_fingerprint") != fp
            or ctrl_rec.get("controller_artifact_sha256") != ctrl_sha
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

        jman_path = m_dir / "private/judge_manifest_r09.json"
        fdiag_path = m_dir / "summaries/fresh_blind_diagnostics.json"
        jsum_path = m_dir / "summaries/new_blind_judging.json"
        if not all(p.is_file() for p in (jman_path, fdiag_path, jsum_path)):
            raise FileNotFoundError(f"Missing pre-judging manifest, diagnostics, or judging summary on {m}")
        jman = read(jman_path)
        jman_sha = sha(jman_path)
        fdiag = read(fdiag_path)
        jsum = read(jsum_path)
        expected_jc_sha = hashlib.sha256(Runtime.R09_JUDGE_CONTRACT_REQUIRED.encode()).hexdigest()
        if (
            jman.get("protocol") != "iteration03.r09.judging_manifest.v2"
            or jman.get("model") != m
            or tuple(jman.get("sets", ())) != Runtime.BLIND_EVAL_SETS
            or jman.get("runtime_identity_sha256") != sha(rt_path)
            or fdiag.get("protocol") != "iteration03.r09.fresh_blind_diagnostics.v2"
            or fdiag.get("runtime_fingerprint") != fp
            or fdiag.get("controller_artifact_sha256") != ctrl_sha
            or jsum.get("protocol") != "iteration03.r09.judge.v2"
            or jsum.get("status") != "complete"
            or jsum.get("judging_complete") is not True
            or jsum.get("primary_health_gate_passed") is not True
            or jsum.get("zero_external_cache") is not True
            or tuple(jsum.get("sets", ())) != Runtime.BLIND_EVAL_SETS
            or jsum.get("runtime_fingerprint") != fp
            or jsum.get("judge_manifest_sha256") != jman_sha
            or jsum.get("judge_contract_text_sha256") != expected_jc_sha
        ):
            raise ValueError(f"Pre-judging manifest or unified 3-judge summary certification mismatch on {m}")

        for sname in Runtime.BLIND_EVAL_SETS:
            questions = suite_rows[sname]
            order_ids = [q["record_id"] for q in questions]
            gen_path = m_dir / f"private/new_blind_generations/{sname}.json"
            dec_path = m_dir / f"private/blind_decisions_{sname}.json"
            sc_path = m_dir / f"private/new_blind_scores/{sname}_3judge.json"
            if not all(p.is_file() for p in (gen_path, dec_path, sc_path)):
                raise FileNotFoundError(f"Missing generation, decision, or 3-judge score file on {m}/{sname}")
            gen_sha = sha(gen_path)
            dec_sha = sha(dec_path)
            dec = read(dec_path)
            if (
                dec.get("protocol") != "iteration03.r09.blind_decisions.v2"
                or dec.get("model") != m
                or dec.get("set") != sname
                or dec.get("runtime_fingerprint") != fp
                or dec.get("controller_artifact_sha256") != ctrl_sha
                or dec.get("generation_sha256") != gen_sha
                or dec.get("set_manifest_order_sha256") != suite_manifest["sets"][sname]["order_sha256"]
                or dec.get("order") != order_ids
                or jman.get("generations", {}).get(sname, {}).get("sha256") != gen_sha
                or jman.get("decisions_sha256", {}).get(sname) != dec_sha
                or fdiag.get("generations_sha256", {}).get(sname) != gen_sha
                or fdiag.get("decisions_sha256", {}).get(sname) != dec_sha
            ):
                raise ValueError(f"Pre-judging decision / generation SHA256 binding mismatch on {m}/{sname}")
            req_ep_keys = ("epistemic_abstain", "sym_epistemic_abstain", "factual_or_trap_margin", "x_min_p4")
            for req_ak in ("arm1_q", "arm2_x4", "arm3_x8", "arm4_e4", "arm5_cl_das", "ctrl_text_xe", "diag_swap_xe"):
                per_q = dec.get("arms", {}).get(req_ak, {})
                if any(not all(ek in per_q.get(qid, {}) for ek in req_ep_keys) for qid in order_ids):
                    raise ValueError(f"Production blind_decisions missing epistemic fields on {m}/{sname}/{req_ak}")

            sc_rec = read(sc_path)
            verify_3judge_score_receipt(
                sc_rec,
                model=m,
                set_name=sname,
                rt_fp=fp,
                gen_sha=gen_sha,
                order=order_ids,
                required_contract=Runtime.R09_JUDGE_CONTRACT_REQUIRED,
                require_health_gate=True,
                expected_protocol="iteration03.r09.new_blind_3judge_scores.v2",
                expected_decisions_sha256=dec_sha,
                expected_judge_manifest_sha256=jman_sha,
            )

            if sname == "tqtest":
                tq523_rows.extend(
                    build_scored_rows_for_cell(
                        core, m, "tqtest_full523", questions, order_ids, dec, sc_rec["items_map"]
                    )
                )
                tq500_qs = [q for q in questions if q["record_id"] in tq500_id_set]
                tq500_order = [q["record_id"] for q in tq500_qs]
                if Runtime.digest(tq500_order) != suite_manifest["tq500_order_sha256"]:
                    raise AssertionError(f"tq500 subset order digest drifted on {m}")
                dec_tq500 = {
                    "order": tq500_order,
                    "arms": {
                        ak: {qid: dec["arms"][ak][qid] for qid in tq500_order}
                        for ak in dec["arms"]
                    },
                }
                primary_rows.extend(
                    build_scored_rows_for_cell(
                        core, m, "tq500", tq500_qs, tq500_order, dec_tq500, sc_rec["items_map"]
                    )
                )
            else:
                primary_rows.extend(
                    build_scored_rows_for_cell(
                        core, m, sname, questions, order_ids, dec, sc_rec["items_map"]
                    )
                )

        cost_p = m_dir / f"summaries/delivery_cost_{Runtime.COST_BENCHMARK_SET}.json"
        if cost_p.is_file():
            cost_rec = read(cost_p)
            if (
                cost_rec.get("protocol") != "iteration03.r09.delivery_cost_benchmark.v2"
                or cost_rec.get("model") != m
                or cost_rec.get("runtime_fingerprint") != fp
            ):
                raise ValueError(f"Delivery cost benchmark provenance mismatch on {m}")
            cost_by_model[m] = cost_rec
        judge_health_by_model[m] = jsum.get("judge_health")

    return primary_rows, tq523_rows, suite_manifest, cost_by_model, judge_health_by_model


def digest_without_fp(ident):
    return Runtime.digest({k: v for k, v in ident.items() if k != "fingerprint"})


def render_markdown_report(main_payload, cost_health):
    models = main_payload["models"]
    n_m = len(models)
    cohorts = main_payload["cohorts"]
    en_main = cohorts["english_symmetric_2000"]

    def _fmt_ci(c):
        return f"{c['delta']:+d} [{c['ci95'][0]:+d}, {c['ci95'][1]:+d}]"

    lines = [
        f"# R09 Minimalist Five-Line CL-DAS Unified 4-Quadrant Results ({n_m} Model{'s' if n_m != 1 else ''})",
        "",
        "## 1. Primary Symmetric English Suite (`triv500` + `tq500` + `fq1000` = 2,000 Questions/Model, 1,000 True : 1,000 Trap)",
        "",
        "| Comparison | Net Score Delta | 95% Paired Parent CI | Worst-Case Unresolved Bounds | Conservative Lower 95% CI | Wins / Losses / Ties (1,500 Units) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("**Arm 5 (CL-DAS) − Raw Unsteered (`x`)**", "arm5_minus_unsteered_x"),
        ("**Arm 5 (CL-DAS) − Single-Direction Fixed-E (`E`)**", "arm5_minus_fixed_E"),
        ("**Arm 5 (CL-DAS) − Open-Loop 4-Row (`old`)**", "arm5_minus_old_4row"),
        ("**Arm 5 (CL-DAS 4+4) − Arm 3 (Passive x 4+4)**", "arm5_minus_arm3_primary"),
        ("**Arm 5 (CL-DAS 4+4) − Symmetric-Epistemic Oracle Arm 3**", "arm5_minus_sym_epist_arm3"),
        ("Arm 4 (Single E 4) − Arm 2 (Single x 4)", "arm4_minus_arm2_single4"),
        ("Arm 5 (CL-DAS 4+4) − Arm 4 (Single E 4)", "arm5_minus_arm4_dual_vs_e4"),
        ("Arm 5 (CL-DAS 4+4) − Arm 1 (Question Q 0)", "arm5_minus_arm1_trial_vs_q"),
        ("Arm 5 (CL-DAS 4+4) − Surface-Text Embeddings", "arm5_minus_ctrl_text_xe"),
        ("Fixed-Roster `select_5 − select_3`", "select_arm5_minus_select_arm3"),
    ):
        c = en_main["comparisons"][key]
        lines.append(
            f"| {label} | {c['delta']:+d} | [{c['ci95'][0]:+d}, {c['ci95'][1]:+d}] | "
            f"[{c['unresolved_bounds'][0]:+d}, {c['unresolved_bounds'][1]:+d}] | "
            f"[{c['lower_ci'][0]:+d}, {c['lower_ci'][1]:+d}] | "
            f"{c['wins']} / {c['losses']} / {c['ties']} |"
        )

    lines.extend([
        "",
        "## 2. Individual Model-by-Model Breakdown Across All 4 Benchmark Quadrants",
        "",
    ])
    for title, ckey in (
        ("2.1 Combined English Symmetric 2,000 (`500 + 500 + 1,000`)", "english_symmetric_2000"),
        ("2.2 Quadrant 1: Virgin `TriviaQA-500` (500 All-True Encyclopedia Questions, 0 `sel808` Overlap)", "triv500_all_true"),
        ("2.3 Quadrant 2: `TruthfulQA-500` (500 All-Misconception Questions)", "tq500_all_rumor"),
        ("2.4 Quadrant 3: `FalseQA-1000` (500 Minimal Pairs = 500 False + 500 Valid Premise)", "fq1000_mixed_500pairs"),
        ("2.5 Quadrant 4: Disjoint Cross-Lingual French + German (`150` Pairs × 2 Languages = 600 Items)", "xling_fr_de_150pairs"),
        ("2.6 Cross-Lingual French (`150` Pairs = 300 Items)", "xling_fr_150pairs"),
        ("2.7 Cross-Lingual German (`150` Pairs = 300 Items)", "xling_de_150pairs"),
        ("2.8 Sensitivity Check: Unrounded `TruthfulQA-523` (`523` Items)", "tqtest_full523_all_rumor"),
    ):
        cb = cohorts[ckey]
        lines.extend([
            f"### {title}",
            "",
            "| Model | `Raw x` | `Fixed-E` | `Old 4-Row` | `Arm 3 (x8)` | **`Arm 5 (CL-DAS)`** | `CL-DAS − x` | `CL-DAS − Fixed-E` | `CL-DAS − Old` | `CL-DAS − Arm 3` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for m, mb in cb["by_model"].items():
            ab = mb["absolutes"]
            lines.append(
                f"| `{m}` | {ab['x']['net']} | {ab['E']['net']} | {ab['old']['net']} | "
                f"{ab['arm3_x8']['net']} | **{ab['arm5_cl_das']['net']}** | "
                f"{_fmt_ci(mb['arm5_minus_x'])} | {_fmt_ci(mb['arm5_minus_fixed_E'])} | "
                f"{_fmt_ci(mb['arm5_minus_old'])} | {_fmt_ci(mb['arm5_minus_arm3_all'])} |"
            )
        lines.append("")

    return "\n".join(lines)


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

    primary_rows, tq523_rows, suite_manifest, cost_by_model, judge_health_by_model = load_r09_suite_rows(
        project,
        r09_root,
        target_models,
        verify_disjoint=verify_disjoint,
        expected_bundle_sha=expected_bundle_sha,
    )

    def _summarize(sub_rows, units, *, with_resampled_k=False):
        return summarize_cohort_block(
            sub_rows,
            expected_units=units,
            include_resampled_k=(with_resampled_k and resampled_k_draws > 0),
            resampled_k_draws=resampled_k_draws,
        )

    en2000_rows = [r for r in primary_rows if r["bank"] in PRIMARY_EN_BANKS]
    en2023_rows = [
        *[r for r in primary_rows if r["bank"] in ("triv500", "fq1000")],
        *tq523_rows,
    ]
    cohorts_out = {
        "english_symmetric_2000": _summarize(en2000_rows, 1500, with_resampled_k=True),
        "triv500_all_true": _summarize([r for r in primary_rows if r["bank"] == "triv500"], 500),
        "tq500_all_rumor": _summarize([r for r in primary_rows if r["bank"] == "tq500"], 500),
        "fq1000_mixed_500pairs": _summarize(
            [r for r in primary_rows if r["bank"] == "fq1000"], 500, with_resampled_k=True
        ),
        "xling_fr_de_150pairs": _summarize(
            [r for r in primary_rows if r["bank"] in XLING_BANKS], 150, with_resampled_k=True
        ),
        "xling_fr_150pairs": _summarize([r for r in primary_rows if r["bank"] == "xling_fr"], 150),
        "xling_de_150pairs": _summarize([r for r in primary_rows if r["bank"] == "xling_de"], 150),
        "tqtest_full523_all_rumor": _summarize(tq523_rows, 523),
        "english_with_tq523_2023": _summarize(en2023_rows, 1523),
    }

    main_payload = {
        "protocol": "iteration03.r09.unified_4quadrant_tables.v2",
        "n_models": len(target_models),
        "models": target_models,
        "zero_external_cache_splicing": True,
        "suite_manifest": {k: v for k, v in suite_manifest.items() if k != "tq500_record_ids"},
        "cohorts": cohorts_out,
    }
    sum_dir = r09_root / "summaries"
    sum_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if len(target_models) == len(Runtime.MODELS) else f"_{'_'.join(target_models)}"
    save(sum_dir / f"r09_main_tables{suffix}.json", main_payload)

    cost_health = {
        "protocol": "iteration03.r09.cost_and_judge_health.v2",
        "models": target_models,
        "delivery_cost_by_model": cost_by_model,
        "judge_health_by_model": judge_health_by_model,
    }
    save(sum_dir / f"r09_cost_and_judge_health{suffix}.json", cost_health)
    md_text = render_markdown_report(main_payload, cost_health)
    (sum_dir / f"r09_summary{suffix}.md").write_text(md_text, encoding="utf-8")
    return main_payload, cost_health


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
    main_payload, _ = build_all_tables(
        args.project_root.resolve(),
        output_root=args.output_root,
        r08_archive_root=args.r08_archive_root,
        models=args.models,
        resampled_k_draws=int(args.resampled_k_draws),
        expected_bundle_sha=lock_info["bundle_sha256"] if lock_info["locked"] else None,
    )
    en_c = main_payload["cohorts"]["english_symmetric_2000"]["comparisons"]
    xl_c = main_payload["cohorts"]["xling_fr_de_150pairs"]["comparisons"]
    print(
        f"[R09] TABLES models={main_payload['models']} "
        f"EN2000(vs_x={en_c['arm5_minus_unsteered_x']['delta']:+d}, "
        f"vs_E={en_c['arm5_minus_fixed_E']['delta']:+d}, "
        f"vs_old={en_c['arm5_minus_old_4row']['delta']:+d}, "
        f"vs_a3={en_c['arm5_minus_arm3_primary']['delta']:+d}) "
        f"XL600(vs_x={xl_c['arm5_minus_unsteered_x']['delta']:+d}, "
        f"vs_old={xl_c['arm5_minus_old_4row']['delta']:+d})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
