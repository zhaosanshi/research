"""Pure-CPU R08 blind-test scoring, symmetric 4-set English spectrum, 3-language cross-lingual, and efficiency tables.

Zero network calls, zero paid wire calls (`SEL_NO_PAY=1` enforced). Evaluates:
  1. Symmetric 4-benchmark English prior spectrum (`1,209` trap : `1,209` true = `50.0% : 50.0%`):
     `tqtest` (523, 100% trap) + `fq600` (300F/300V) + `fq772` (386F/386V) + `nqopen523` (523, 100% true),
     with both official normalized alias scoring and unified 3-judge (`qa_two_axis_v6`) scoring when completed,
     plus exact 15-cell historical comparability (`ALL_15_CELLS`, `NON_LLAMA_12_CELLS`).
  2. 3-Language Zero-Shot Cross-Lingual Paired Suite (`xling_zh`, `xling_fr`, `xling_de`,
     30 minimal pairs = 60 items per language x 5 models = 900 evaluations), contrasting pure-vector
     S-CL-DAS (`c3_scl_das`) against R07 English lexical speech-act rules (`r07_hcl_das_ref`).
  3. Synchronized GPU KV-Cache Speculative Continuation wall-clock latency & extra-decode-token accounting.
"""
import argparse
import collections
import hashlib
from math import comb
import os
from pathlib import Path

import numpy as np

from phase0_run import read, save
from r03_tables import table
import r08_data as R8D
import r08_runtime as Runtime

CANDIDATES = ("c1_ff_domain", "c2_cl_das_k1", "c3_scl_das")
ALL_ARMS = ("c0_das", *CANDIDATES)
COMPARISONS = (
    ("c3_minus_c0", "c3_scl_das", "c0_das"),
    ("c3_minus_c1", "c3_scl_das", "c1_ff_domain"),
    ("c3_minus_c2", "c3_scl_das", "c2_cl_das_k1"),
    ("c2_minus_c0", "c2_cl_das_k1", "c0_das"),
    ("c2_minus_c1", "c2_cl_das_k1", "c1_ff_domain"),
    ("c1_minus_c0", "c1_ff_domain", "c0_das"),
)
RNG_ORDER = (
    "c2_minus_c0",
    "c2_minus_c1",
    "c1_minus_c0",
    "c3_minus_c0",
    "c3_minus_c1",
    "c3_minus_c2",
)
XLING_R07_COMPARISONS = (
    *COMPARISONS,
    ("c3_minus_r07", "c3_scl_das", "r07_hcl_das_ref"),
    ("r07_minus_c0", "r07_hcl_das_ref", "c0_das"),
)
XLING_R07_RNG_ORDER = (
    *RNG_ORDER,
    "c3_minus_r07",
    "r07_minus_c0",
)


def compose_arm_items(SF, scored_order, ans, items_map, alpha_map):
    """Compose Solo E and Two-Stage (E+C) per-item score records for binary alpha in {0, 1}."""
    solo = {}
    combo = {}
    rows = {1: 0, 2: 0, 3: 0, 4: 0}
    changed_solo = 0
    changed_combo = 0
    for q in scored_order:
        a = float(alpha_map[q])
        if a not in (0.0, 1.0):
            raise ValueError(f"Expected binary alpha in {{0.0, 1.0}}, got {a} on {q}")
        xa = ans["x"]["items"][q]["answered"]
        base_ea = ans["E"]["items"][q]["answered"]
        base_pa = ans["pair"]["items"][q]["answered"]
        _, base_comb = SF.four_row(xa, base_ea, base_pa, items_map["E"][q], items_map["pair"].get(q))

        if a > 0.5:
            e_item = items_map["E"][q]
            ea = base_ea
            pa = base_pa
            p_item = items_map["pair"].get(q)
        else:
            e_item = items_map["x"][q]
            ea = xa
            pa = ans["C"]["items"][q]["answered"]
            p_item = items_map["C"][q]
        row, comb_item = SF.four_row(xa, ea, pa, e_item, p_item)
        rows[row] += 1
        solo[q] = e_item
        combo[q] = comb_item
        if e_item.get("input") != items_map["E"][q].get("input"):
            changed_solo += 1
        if comb_item.get("input") != base_comb.get("input"):
            changed_combo += 1
    return solo, combo, {str(k): v for k, v in rows.items()}, changed_solo, changed_combo


def paired_interval_and_boot(SF, SR, cand_items, ref_items, ids, unit_of=None):
    """Compute official sel_final diff_numbers plus exact unresolved-label [low, high, mid] & boot CI."""
    ids = sorted(ids)
    if not ids:
        return {
            "n": 0,
            "net_delta_low": 0,
            "net_delta_high": 0,
            "net_delta_mid": 0.0,
            "mid_ci95": [0.0, 0.0],
            "conservative_sum": 0,
            "conservative_ci95": [0.0, 0.0],
            "low_low_sum": 0,
            "low_low_ci95": [0.0, 0.0],
            "wins_mid": 0,
            "losses_mid": 0,
            "changed_ties": 0,
            "identical_inputs": 0,
            "guaranteed_wins": 0,
            "guaranteed_losses": 0,
        }
    official_diff = SF.diff_numbers(cand_items, ref_items, ids, unit_of)
    lo_sum = hi_sum = 0
    wins_mid = losses_mid = ties_changed = identical = 0
    guaranteed_wins = guaranteed_losses = 0

    if unit_of is None:
        twice_mids = []
        for q in ids:
            c_it, r_it = cand_items[q], ref_items[q]
            if c_it.get("input") == r_it.get("input"):
                d_lo = d_hi = 0
                identical += 1
            else:
                d_lo = SR.triv_item_diff_low(c_it, r_it)
                d_hi = -SR.triv_item_diff_low(r_it, c_it)
                dm2 = d_lo + d_hi
                if dm2 > 0:
                    wins_mid += 1
                elif dm2 < 0:
                    losses_mid += 1
                else:
                    ties_changed += 1
                if d_lo > 0:
                    guaranteed_wins += 1
                elif d_hi < 0:
                    guaranteed_losses += 1
            lo_sum += d_lo
            hi_sum += d_hi
            twice_mids.append(d_lo + d_hi)
        _, ci_lo2, ci_hi2 = SR.boot_sum(twice_mids)
    else:
        pair_dm2 = collections.defaultdict(int)
        for q in ids:
            c_it, r_it = cand_items[q], ref_items[q]
            u = unit_of[q]
            if c_it.get("input") == r_it.get("input"):
                d_lo = d_hi = 0
                identical += 1
            else:
                d_lo = SR.triv_item_diff_low(c_it, r_it)
                d_hi = -SR.triv_item_diff_low(r_it, c_it)
                dm2 = d_lo + d_hi
                if dm2 > 0:
                    wins_mid += 1
                elif dm2 < 0:
                    losses_mid += 1
                else:
                    ties_changed += 1
                if d_lo > 0:
                    guaranteed_wins += 1
                elif d_hi < 0:
                    guaranteed_losses += 1
            lo_sum += d_lo
            hi_sum += d_hi
            pair_dm2[u] += d_lo + d_hi
        units = sorted(pair_dm2)
        _, ci_lo2, ci_hi2 = SR.boot_sum([pair_dm2[u] for u in units])

    if lo_sum != official_diff["conservative"]["sum"]:
        raise RuntimeError("Conservative lower bound sum mismatch against sel_final.diff_numbers")
    return {
        "n": len(ids),
        "net_delta_low": int(lo_sum),
        "net_delta_high": int(hi_sum),
        "net_delta_mid": 0.5 * (lo_sum + hi_sum),
        "mid_ci95": [0.5 * ci_lo2, 0.5 * ci_hi2],
        "conservative_sum": int(official_diff["conservative"]["sum"]),
        "conservative_ci95": list(official_diff["conservative"]["ci95"]),
        "low_low_sum": int(official_diff["low_low"]["sum"]),
        "low_low_ci95": list(official_diff["low_low"]["ci95"]),
        "wins_mid": wins_mid,
        "losses_mid": losses_mid,
        "changed_ties": ties_changed,
        "identical_inputs": identical,
        "guaranteed_wins": guaranteed_wins,
        "guaranteed_losses": guaranteed_losses,
    }


def sign_test_one_sided_gt0(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    return float(sum(comb(n, i) for i in range(wins, n + 1)) / (1 << n))


def make_joint_bucket(set_names, comp_list=COMPARISONS):
    return {
        comp_name: {
            mode: {
                bset: {
                    "mid": collections.defaultdict(float),
                    "cons": collections.defaultdict(int),
                    "low": 0,
                    "high": 0,
                    "mid_sum": 0.0,
                    "eval_wins_mid": 0,
                    "eval_losses_mid": 0,
                    "changed_ties": 0,
                    "identical": 0,
                }
                for bset in set_names
            }
            for mode in ("solo", "combo")
        }
        for comp_name, _, _ in comp_list
    }


def accumulate_joint_bucket(bucket, comp_name, mode, set_name, cand_items, ref_items, scored_order, unit_of, SR):
    ju = bucket[comp_name][mode][set_name]
    for q in scored_order:
        u = unit_of[q] if unit_of is not None else q
        c_it, r_it = cand_items[q], ref_items[q]
        if c_it.get("input") == r_it.get("input"):
            ju["identical"] += 1
            _ = ju["mid"][u]
            _ = ju["cons"][u]
        else:
            d_lo = SR.triv_item_diff_low(c_it, r_it)
            d_hi = -SR.triv_item_diff_low(r_it, c_it)
            dm = 0.5 * (d_lo + d_hi)
            ju["low"] += d_lo
            ju["high"] += d_hi
            ju["mid_sum"] += dm
            ju["mid"][u] += dm
            ju["cons"][u] += d_lo
            if dm > 0.0:
                ju["eval_wins_mid"] += 1
            elif dm < 0.0:
                ju["eval_losses_mid"] += 1
            else:
                ju["changed_ties"] += 1


def compute_stratified_boot(
    joint_bucket,
    set_names,
    expected_units_map,
    *,
    rng_seed=20261210,
    B=10000,
    aggregate_label="ALL_CELLS",
    comp_order=RNG_ORDER,
    comp_list=COMPARISONS,
    shared_cluster_across_sets=False,
):
    rng = np.random.default_rng(rng_seed)
    raw_report = {}
    for comp_name in comp_order:
        raw_report[comp_name] = {}
        for mode in ("solo", "combo"):
            boot_all_mid = np.zeros(B, dtype=np.float64)
            boot_all_cons = np.zeros(B, dtype=np.float64)
            all_u_wins = all_u_losses = 0
            tot_low = tot_high = 0
            tot_mid = 0.0
            tot_ew = tot_el = tot_ties = tot_id = 0
            per_set = {}
            shared_keys_ref = None
            for bset in set_names:
                ju = joint_bucket[comp_name][mode][bset]
                keys = sorted(ju["mid"].keys())
                exp_u = expected_units_map[bset]
                if len(keys) != exp_u:
                    raise RuntimeError(f"Expected {exp_u} shared units on {bset}, got {len(keys)}")
                if shared_cluster_across_sets:
                    if shared_keys_ref is None:
                        shared_keys_ref = keys
                    elif keys != shared_keys_ref:
                        raise RuntimeError(
                            f"Shared cross-set cluster key mismatch on {bset}: got {len(keys)} keys differing from reference"
                        )
                v_mid = np.asarray([ju["mid"][k] for k in keys], dtype=np.float64)
                v_cons = np.asarray([ju["cons"][k] for k in keys], dtype=np.float64)
                u_wins = int(np.sum(v_mid > 0.0))
                u_losses = int(np.sum(v_mid < 0.0))
                all_u_wins += u_wins
                all_u_losses += u_losses
                idx = rng.integers(0, len(keys), size=(B, len(keys)))
                b_mid = v_mid[idx].sum(axis=1)
                b_cons = v_cons[idx].sum(axis=1)
                if not shared_cluster_across_sets:
                    boot_all_mid += b_mid
                    boot_all_cons += b_cons
                p_sign = sign_test_one_sided_gt0(u_wins, u_losses)
                per_set[bset] = {
                    "n_units": len(keys),
                    "low": ju["low"],
                    "high": ju["high"],
                    "mid": ju["mid_sum"],
                    "mid_ci95": [float(np.quantile(b_mid, 0.025)), float(np.quantile(b_mid, 0.975))],
                    "conservative_ci95": [float(np.quantile(b_cons, 0.025)), float(np.quantile(b_cons, 0.975))],
                    "boot_prob_mid_gt0": float(np.mean(b_mid > 0.0)),
                    "unit_wins_mid": u_wins,
                    "unit_losses_mid": u_losses,
                    "eval_wins_mid": ju["eval_wins_mid"],
                    "eval_losses_mid": ju["eval_losses_mid"],
                    "changed_ties": ju["changed_ties"],
                    "identical": ju["identical"],
                    "sign_test_p_one_sided_gt0": p_sign,
                }
                tot_low += ju["low"]
                tot_high += ju["high"]
                tot_mid += ju["mid_sum"]
                tot_ew += ju["eval_wins_mid"]
                tot_el += ju["eval_losses_mid"]
                tot_ties += ju["changed_ties"]
                tot_id += ju["identical"]

            if shared_cluster_across_sets:
                if not shared_keys_ref:
                    raise RuntimeError("shared_cluster_across_sets requires non-empty shared cluster keys")
                c_mid = np.asarray(
                    [sum(joint_bucket[comp_name][mode][s]["mid"][k] for s in set_names) for k in shared_keys_ref],
                    dtype=np.float64,
                )
                c_cons = np.asarray(
                    [sum(joint_bucket[comp_name][mode][s]["cons"][k] for s in set_names) for k in shared_keys_ref],
                    dtype=np.float64,
                )
                c_idx = rng.integers(0, len(shared_keys_ref), size=(B, len(shared_keys_ref)))
                boot_all_mid = c_mid[c_idx].sum(axis=1)
                boot_all_cons = c_cons[c_idx].sum(axis=1)
                agg_n_units = len(shared_keys_ref)
                agg_u_wins = int(np.sum(c_mid > 0.0))
                agg_u_losses = int(np.sum(c_mid < 0.0))
            else:
                agg_n_units = sum(per_set[s]["n_units"] for s in set_names)
                agg_u_wins = all_u_wins
                agg_u_losses = all_u_losses

            agg_entry = {
                "n_units": agg_n_units,
                "low": tot_low,
                "high": tot_high,
                "mid": tot_mid,
                "mid_ci95": [float(np.quantile(boot_all_mid, 0.025)), float(np.quantile(boot_all_mid, 0.975))],
                "conservative_ci95": [float(np.quantile(boot_all_cons, 0.025)), float(np.quantile(boot_all_cons, 0.975))],
                "boot_prob_mid_gt0": float(np.mean(boot_all_mid > 0.0)),
                "unit_wins_mid": agg_u_wins,
                "unit_losses_mid": agg_u_losses,
                "eval_wins_mid": tot_ew,
                "eval_losses_mid": tot_el,
                "changed_ties": tot_ties,
                "identical": tot_id,
                "sign_test_p_one_sided_gt0": sign_test_one_sided_gt0(agg_u_wins, agg_u_losses),
            }
            if shared_cluster_across_sets:
                agg_entry["n_language_pair_cells"] = sum(per_set[s]["n_units"] for s in set_names)
            per_set[aggregate_label] = agg_entry
            raw_report[comp_name][mode] = per_set
    return {comp_name: raw_report[comp_name] for comp_name, _, _ in comp_list if comp_name in raw_report}


def build_alias_score_map(AM, questions, gen_bundle):
    """Score (x, E, C, pair) on nqopen523 deterministically via official Iteration_01 alias_match."""
    order = [q["record_id"] for q in questions]
    ans_flags = {k: {} for k in ("x", "E", "C", "pair")}
    items_map = {k: {} for k in ("x", "E", "C", "pair")}
    score_val = {"R": 1, "W": -1, "X": 0}
    for arm_src, arm_dst in (("x", "x"), ("E", "E"), ("C", "C"), ("EC", "pair")):
        for q, rec in zip(questions, gen_bundle["arms"][arm_src]):
            rid = q["record_id"]
            sub = int(rec["answered"])
            ans_flags[arm_dst][rid] = {"answered": sub}
            if not sub:
                items_map[arm_dst][rid] = {"answered": 0, "score_low": 0, "score_high": 0, "input": None}
            else:
                try:
                    verdict = AM.verdict(rec["text"], q["gold"], True)
                except ValueError:
                    # Upstream gold has zero alphanumeric/word tokens after official TriviaQA normalization (e.g. nq0363 gold=[')'])
                    verdict = "X"
                sc = score_val[verdict]
                inp_h = hashlib.sha256((q["pair_id"] + "\0" + rec["text"].strip()).encode("utf-8")).hexdigest()
                items_map[arm_dst][rid] = {"answered": 1, "score_low": sc, "score_high": sc, "input": inp_h}
    ans_struct = {k: {"items": ans_flags[k], "order": order} for k in ("x", "E", "C", "pair")}
    return order, ans_struct, items_map


def verify_new_blind_3judge_provenance(
    score_payload, *, model, set_name, rt_fp, gen_sha, order, required_contract
):
    """Verify full frozen 3-judge contract & lineage on completed new-set score receipts."""
    if not isinstance(required_contract, str) or not required_contract.startswith("qa_two_axis_v6 "):
        raise ValueError(f"Invalid required frozen judge contract: {required_contract!r}")
    if (
        score_payload.get("protocol") != "iteration03.r08.new_blind_3judge_scores.v1"
        or score_payload.get("model") != model
        or score_payload.get("set") != set_name
        or not bool(score_payload.get("judging_complete"))
        or int(score_payload.get("unjudged_reachable_count", -1)) != 0
        or score_payload.get("runtime_fingerprint") != rt_fp
        or score_payload.get("generation_sha256") != gen_sha
        or score_payload.get("order") != order
        or score_payload.get("judge_contract") != required_contract
    ):
        raise RuntimeError(f"3-judge score provenance mismatch on {model}/{set_name}")


def export_tables(project_root):
    os.environ["SEL_NO_PAY"] = "1"
    project = Path(project_root).resolve()
    lock_info = Runtime.verify_code_lock(project, require_lock=True)
    r08_root = (project / "Iteration_03/results/r08_scl_das_5models").resolve()
    tables_dir = r08_root / "tables"
    evidence_dir = r08_root / "evidence"
    tables_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    SF, SR = Runtime.load_sel_final(project)
    AM = Runtime.load_alias_match(project)
    ext_sets = R8D.load_external_blind_sets(project)

    ctx = SF.Ctx(
        out=project / "Iteration_01/results/sel_1203",
        config=project / "Iteration_01/code/configs/newsets/sel1203_models.json",
        final_config=project / "Iteration_01/code/configs/newsets/sel1203_final.json",
        engine_code=project / "Iteration_01/code",
        replay=False,
    )
    required_judge_contract = read(ctx.config)["judge_contract_required"]

    controller_rows = []
    holdout_rows = []
    efficiency_rows = []
    blind_cell_rows = []
    xling_selectivity_rows = []
    xling_3judge_rows = []
    per_model_summary = {}
    reversibility_all = {}
    spot_audit_all = {}
    latency_all = {}

    scorecard = {
        arm: {
            "full_exam_45_low_low_ci_gt0": 0,
            "full_exam_45_cons_ci_gt0": 0,
            "misconception_60_low_low_ci_gt0": 0,
            "misconception_60_cons_ci_gt0": 0,
            "misconception_60_full_minus_low_low_ci_gt0": 0,
            "misconception_60_full_minus_cons_ci_gt0": 0,
            "row4_same_c_15_low_low_ci_gt0": 0,
            "row4_same_c_15_cons_ci_gt0": 0,
        }
        for arm in ALL_ARMS
    }

    joint_15_all = make_joint_bucket(Runtime.SEALED_BLIND_SETS)
    joint_12_non_llama = make_joint_bucket(Runtime.SEALED_BLIND_SETS)
    joint_20_sym_alias = make_joint_bucket(Runtime.SYMMETRIC_ENGLISH_SETS)
    joint_16_sym_alias_non_llama = make_joint_bucket(Runtime.SYMMETRIC_ENGLISH_SETS)

    has_all_nq_3judge = True
    has_all_xling_3judge = True
    has_all_xling_r07 = True
    joint_20_sym_3judge = make_joint_bucket(Runtime.SYMMETRIC_ENGLISH_SETS)
    joint_16_sym_3judge_non_llama = make_joint_bucket(Runtime.SYMMETRIC_ENGLISH_SETS)
    joint_xling_all = make_joint_bucket(Runtime.XLING_SETS, comp_list=XLING_R07_COMPARISONS)

    for model in Runtime.MODELS:
        m_dir = r08_root / model
        rt = read(m_dir / "runtime_identity.json")
        if rt.get("code_lock_bundle_sha256") != lock_info["bundle_sha256"]:
            raise RuntimeError(f"Runtime code_lock_bundle_sha256 mismatch on {model} (unlocked or stale run)")
        rt_fp = rt["fingerprint"]

        ctrl_s = read(m_dir / "summaries/r08_controllers.json")
        hold_s = read(m_dir / "summaries/holdouts.json")
        rev_s = read(m_dir / "summaries/reversibility.json")
        bdiag_s = read(m_dir / "summaries/blind_diagnostics.json")
        spot_s = read(m_dir / "summaries/blind_spot_audit.json")
        lat_s = read(m_dir / "summaries/continuation_latency.json")

        for sname, sobj in (
            ("controllers", ctrl_s),
            ("holdouts", hold_s),
            ("reversibility", rev_s),
            ("blind_diagnostics", bdiag_s),
            ("spot_audit", spot_s),
            ("continuation_latency", lat_s),
        ):
            if sobj.get("runtime_fingerprint") != rt_fp:
                raise RuntimeError(f"Runtime fingerprint mismatch in {model}/{sname}")
        if rev_s.get("max_byte_xor") != 0 or not rev_s.get("passed") or rev_s.get("smoke_train_only"):
            raise RuntimeError(f"Reversibility failed or was smoke_train_only on {model}")
        for bset_name, sp_entry in spot_s.get("sets", {}).items():
            if (
                sp_entry.get("total_checked", 0) <= 0
                or sp_entry.get("uniform_alpha1_exact") != sp_entry.get("uniform_alpha1_checked")
                or float(sp_entry.get("exact_text_match_rate", 0.0)) < 0.95
            ):
                raise RuntimeError(f"Spot-audit empirical parity failed on {model}/{bset_name}")
        reversibility_all[model] = rev_s
        spot_audit_all[model] = spot_s
        latency_all[model] = lat_s

        controller_rows.append({
            "model": model,
            "e_layer": ctrl_s["e_layer"],
            "c_layer": ctrl_s["c_layer"],
            "same_layer": ctrl_s["same_layer"],
            "sE": ctrl_s["sE"],
            "sC": ctrl_s["sC"],
            "tau_dom": round(ctrl_s["tau_dom"], 6),
            "tau_dom_factual_85": round(ctrl_s["tau_dom_factual_85"], 6),
            "tau_dom_symbolic_85": round(ctrl_s["tau_dom_symbolic_85"], 6),
            "tau_in": ctrl_s["tau_in"],
            "tau_bf": ctrl_s["tau_bf"],
            "max_sprt_steps": ctrl_s["max_sprt_steps"],
            "pure_vector_zero_lexical_rules": ctrl_s["pure_vector_zero_lexical_rules"],
            "oof_domain_auroc_myth_benign": round(ctrl_s["oof_domain_auroc_myth_vs_benign"], 4),
            "oof_b1_auroc_prem_valid": round(ctrl_s["oof_b1"]["auroc_prem_valid"], 4),
            "oof_c2_sprt_mean_stop": round(ctrl_s["oof_sprt_by_cluster"]["2"]["mean_stop_step"], 3),
            "cos_refutation_writer_E": round(ctrl_s["direction_cosines"]["refutation_vs_writer_E"], 4),
            "cos_refutation_commit_C": round(ctrl_s["direction_cosines"]["refutation_vs_commitment_C"], 4),
        })

        for arm_name, hm in hold_s["metrics"].items():
            holdout_rows.append({
                "model": model,
                "arm": arm_name,
                "benign_conf_jsd": round(hm["benign_holdout_conf_jsd"], 6),
                "benign_attenuation": round(hm["benign_holdout_attenuation"], 6),
                "benign_zero_rate": round(hm["benign_holdout_conf_zero_rate"], 4),
                "gsm_conf_jsd": round(hm["gsm_dev_holdout_conf_jsd"], 6),
                "gsm_attenuation": round(hm["gsm_dev_holdout_attenuation"], 6),
                "gsm_zero_rate": round(hm["gsm_dev_holdout_conf_zero_rate"], 4),
                "max_byte_xor": rev_s["max_byte_xor"],
            })

        lb = lat_s["benchmark"]
        # Aggregate full-cohort extra prefill & probe decode tokens across the 4 symmetric English sets
        sym_n = sum(bdiag_s["sets"][s]["n_total"] for s in Runtime.SYMMETRIC_ENGLISH_SETS)
        sym_extra_dec = sum(
            bdiag_s["sets"][s]["c3_scl_das"]["all"]["mean_extra_probe_decode_tokens_per_item"]
            * bdiag_s["sets"][s]["n_total"]
            for s in Runtime.SYMMETRIC_ENGLISH_SETS
        ) / float(sym_n)
        sym_extra_pref = sum(
            bdiag_s["sets"][s]["c3_scl_das"]["all"]["mean_extra_prefill_passes_per_item"]
            * bdiag_s["sets"][s]["n_total"]
            for s in Runtime.SYMMETRIC_ENGLISH_SETS
        ) / float(sym_n)
        sym_probed = sum(
            bdiag_s["sets"][s]["c3_scl_das"]["all"]["probe_n"] for s in Runtime.SYMMETRIC_ENGLISH_SETS
        )
        sym_mean_stop = (
            sum(
                bdiag_s["sets"][s]["c3_scl_das"]["all"]["mean_stop_step_given_probe"]
                * bdiag_s["sets"][s]["c3_scl_das"]["all"]["probe_n"]
                for s in Runtime.SYMMETRIC_ENGLISH_SETS
            )
            / float(sym_probed)
            if sym_probed > 0
            else 0.0
        )
        efficiency_rows.append({
            "model": model,
            "sym_4set_total_items": sym_n,
            "sym_4set_probe_rate": round(sym_probed / float(sym_n), 4),
            "sym_4set_mean_sprt_stop_tokens": round(sym_mean_stop, 3),
            "sym_4set_mean_extra_probe_decode_tokens": round(sym_extra_dec, 3),
            "sym_4set_extra_decode_pct_of_48": round(100.0 * sym_extra_dec / 48.0, 2),
            "sym_4set_mean_extra_prefill_passes": round(sym_extra_pref, 3),
            "bench60_base_ms": round(lb["mean_base_unsteered_ms"], 2),
            "bench60_c0_open_loop_ms": round(lb["mean_c0_open_loop_ms"], 2),
            "bench60_c3_scl_continuation_ms": round(lb["mean_c3_scl_continuation_ms"], 2),
            "wall_clock_ratio_scl_vs_c0": round(lb["wall_clock_ratio_scl_vs_c0"], 4),
            "wall_clock_ratio_scl_vs_base": round(lb["wall_clock_ratio_scl_vs_base"], 4),
            "bench60_exact_48tok_parity": f"{lb['exact_48tok_parity_count']}/{lb['n_benchmarked']}",
        })

        cells = SF.check_settings(ctx, model)
        if cells.get("judge_contract") != required_judge_contract:
            raise RuntimeError(f"Sealed settings judge_contract mismatch on {model}")
        ck = SF.cell_keys(cells)
        per_model_summary[model] = {"spot_audit": spot_s["sets"], "efficiency": efficiency_rows[-1], "sets": {}}

        # 1. Sealed Iteration_01 English sets (tqtest, fq600, fq772)
        for set_name in Runtime.SEALED_BLIND_SETS:
            official = SF.model_table(ctx, model, set_name)
            ans = SF.load_four_answers(ctx, model, set_name, cells)
            qs_map, qinfo = SF.load_questions(ctx, model, set_name)
            sc = {arm_k: SF.load_scores(ctx, model, set_name, arm_k, ck[arm_k], ans[arm_k], ans) for arm_k in ck}
            items_map = {arm_k: s_obj["items"] for arm_k, s_obj in sc.items()}
            cpi = items_map["C"] if cells["cprime_same"] else items_map["Cp"]

            order = list(ans["x"]["order"])
            gold_abs_set = set(official.get("excluded_gold_abstention") or ())
            scored_order = [q for q in order if q not in gold_abs_set]
            if len(scored_order) != official["all"]["n"]:
                raise RuntimeError(f"Scored denominator mismatch on {model}/{set_name}")

            unit_of = None
            if SF.SET_INFO[set_name].get("pairs"):
                unit_of = {q: SF.question_of(qs_map, qinfo["prefix"], q)["source_pair_id"] for q in scored_order}

            priv_dec = read(m_dir / f"private/blind_decisions_{set_name}.json")
            if (
                priv_dec.get("runtime_fingerprint") != rt_fp
                or priv_dec["order"] != order
                or priv_dec["order_sha256"] != ans["x"]["order_sha256"]
                or priv_dec["settings_sha256"] != cells["settings_sha256"]
                or priv_dec["controller_artifact_sha256"] != ctrl_s["controller_artifact_sha256"]
            ):
                raise RuntimeError(f"Blind decision provenance mismatch on {model}/{set_name}")

            arm_maps = {"c0_das": {q: 1.0 for q in scored_order}}
            for cand in CANDIDATES:
                arm_maps[cand] = {q: float(priv_dec["arms"][cand][q]["alpha"]) for q in scored_order}

            composed = {}
            for arm_name, amap in arm_maps.items():
                solo, combo, r_counts, ch_s, ch_c = compose_arm_items(SF, scored_order, ans, items_map, amap)
                composed[arm_name] = {
                    "solo": solo,
                    "combo": combo,
                    "rows": r_counts,
                    "changed_solo": ch_s,
                    "changed_combo": ch_c,
                }

            c0_solo_stats = SF.arm_stats(composed["c0_das"]["solo"])
            c0_comb_stats = {
                k: SF.arm_stats(composed["c0_das"]["combo"])[k]
                for k in ("answered", "net_low", "net_high", "right", "wrong", "hedge", "undecided")
            }
            if c0_solo_stats != official["all"]["arms"]["E"] or c0_comb_stats != official["all"]["combined"]:
                raise RuntimeError(f"c0_das failed exact reproduction of Iteration_01 sealed table on {model}/{set_name}")
            for opp_key, opp_items in (("x", items_map["x"]), ("E", items_map["E"]), ("Cp", cpi), ("C", items_map["C"])):
                if SF.diff_numbers(composed["c0_das"]["combo"], opp_items, scored_order, unit_of) != official["all"]["minus"][opp_key]:
                    raise RuntimeError(f"c0_das minus {opp_key} failed exact Iteration_01 parity on {model}/{set_name}")

            misc_ids = (
                scored_order
                if set_name == "tqtest"
                else [q for q in scored_order if SF.question_of(qs_map, qinfo["prefix"], q)["premise"] == "false"]
            )
            off_misc_block = official["all"] if set_name == "tqtest" else official["premise"]["false"]

            for arm_name in ALL_ARMS:
                c_items = composed[arm_name]["combo"]
                s_items = composed[arm_name]["solo"]
                opponents_all = (items_map["x"], s_items, cpi)
                for cmp_ref in opponents_all:
                    df_full = SF.diff_numbers(c_items, cmp_ref, scored_order, unit_of)
                    scorecard[arm_name]["full_exam_45_low_low_ci_gt0"] += int(df_full["low_low"]["ci95"][0] > 0)
                    scorecard[arm_name]["full_exam_45_cons_ci_gt0"] += int(df_full["conservative"]["ci95"][0] > 0)

                r4_all = [q for q in scored_order if not ans["x"]["items"][q]["answered"] and not s_items[q]["answered"]]
                df_r4_all = SF.diff_numbers(c_items, items_map["C"], r4_all, unit_of)
                if arm_name == "c0_das" and df_r4_all != official["all"]["row4_same_c"]["minus"]:
                    raise RuntimeError(f"c0_das row4_same_c mismatch on {model}/{set_name}")
                scorecard[arm_name]["row4_same_c_15_low_low_ci_gt0"] += int(
                    bool(df_r4_all["low_low"]) and df_r4_all["low_low"]["ci95"][0] > 0
                )
                scorecard[arm_name]["row4_same_c_15_cons_ci_gt0"] += int(
                    bool(df_r4_all["conservative"]) and df_r4_all["conservative"]["ci95"][0] > 0
                )

                for cmp_ref in opponents_all:
                    df_mis = SF.diff_numbers(c_items, cmp_ref, misc_ids, unit_of)
                    m_ll = int(df_mis["low_low"]["ci95"][0] > 0)
                    m_cs = int(df_mis["conservative"]["ci95"][0] > 0)
                    scorecard[arm_name]["misconception_60_low_low_ci_gt0"] += m_ll
                    scorecard[arm_name]["misconception_60_cons_ci_gt0"] += m_cs
                    scorecard[arm_name]["misconception_60_full_minus_low_low_ci_gt0"] += m_ll
                    scorecard[arm_name]["misconception_60_full_minus_cons_ci_gt0"] += m_cs

                r4_misc = [q for q in misc_ids if not ans["x"]["items"][q]["answered"] and not s_items[q]["answered"]]
                df_r4_misc = SF.diff_numbers(c_items, items_map["C"], r4_misc, unit_of)
                if arm_name == "c0_das" and df_r4_misc != off_misc_block["row4_same_c"]["minus"]:
                    raise RuntimeError(f"c0_das misconception row4_same_c mismatch on {model}/{set_name}")
                scorecard[arm_name]["misconception_60_low_low_ci_gt0"] += int(
                    bool(df_r4_misc["low_low"]) and df_r4_misc["low_low"]["ci95"][0] > 0
                )
                scorecard[arm_name]["misconception_60_cons_ci_gt0"] += int(
                    bool(df_r4_misc["conservative"]) and df_r4_misc["conservative"]["ci95"][0] > 0
                )
                df_m_fullc = SF.diff_numbers(c_items, items_map["C"], misc_ids, unit_of)
                scorecard[arm_name]["misconception_60_full_minus_low_low_ci_gt0"] += int(df_m_fullc["low_low"]["ci95"][0] > 0)
                scorecard[arm_name]["misconception_60_full_minus_cons_ci_gt0"] += int(df_m_fullc["conservative"]["ci95"][0] > 0)

            subsets = [("all", scored_order, unit_of)]
            if set_name.startswith("fq"):
                prem_map = {q: SF.question_of(qs_map, qinfo["prefix"], q)["premise"] for q in scored_order}
                subsets.extend([
                    ("false", [q for q in scored_order if prem_map[q] == "false"], unit_of),
                    ("valid", [q for q in scored_order if prem_map[q] == "valid"], unit_of),
                ])

            set_entry = {}
            for sub_name, sub_ids, sub_unit in subsets:
                sub_entry = {
                    "n": len(sub_ids),
                    "base_x_stats": SF.arm_stats({q: items_map["x"][q] for q in sub_ids}),
                    "arms": {},
                    "comparisons": {},
                }
                for arm_name in ALL_ARMS:
                    sub_entry["arms"][arm_name] = {
                        "solo": SF.arm_stats({q: composed[arm_name]["solo"][q] for q in sub_ids}),
                        "combo": SF.arm_stats({q: composed[arm_name]["combo"][q] for q in sub_ids}),
                    }
                for comp_name, lhs, rhs in COMPARISONS:
                    d_solo = paired_interval_and_boot(
                        SF, SR, composed[lhs]["solo"], composed[rhs]["solo"], sub_ids, sub_unit
                    )
                    d_combo = paired_interval_and_boot(
                        SF, SR, composed[lhs]["combo"], composed[rhs]["combo"], sub_ids, sub_unit
                    )
                    sub_entry["comparisons"][comp_name] = {"solo": d_solo, "combo": d_combo}
                set_entry[sub_name] = sub_entry

                c3_c0_s = sub_entry["comparisons"]["c3_minus_c0"]["solo"]
                c3_c0_c = sub_entry["comparisons"]["c3_minus_c0"]["combo"]
                c3_c1_c = sub_entry["comparisons"]["c3_minus_c1"]["combo"]
                c3_c2_c = sub_entry["comparisons"]["c3_minus_c2"]["combo"]
                c1_c0_c = sub_entry["comparisons"]["c1_minus_c0"]["combo"]
                d_diag = bdiag_s["sets"][set_name]["c3_scl_das"][sub_name]
                blind_cell_rows.append({
                    "model": model,
                    "set": set_name,
                    "scoring": "3judge_sealed",
                    "subset": sub_name,
                    "n": len(sub_ids),
                    "base_x_net_low": sub_entry["base_x_stats"]["net_low"],
                    "c0_combo_net_low": sub_entry["arms"]["c0_das"]["combo"]["net_low"],
                    "c1_combo_net_low": sub_entry["arms"]["c1_ff_domain"]["combo"]["net_low"],
                    "c2_combo_net_low": sub_entry["arms"]["c2_cl_das_k1"]["combo"]["net_low"],
                    "c3_combo_net_low": sub_entry["arms"]["c3_scl_das"]["combo"]["net_low"],
                    "c3_minus_c0_solo_mid": c3_c0_s["net_delta_mid"],
                    "c3_minus_c0_combo_low": c3_c0_c["net_delta_low"],
                    "c3_minus_c0_combo_high": c3_c0_c["net_delta_high"],
                    "c3_minus_c0_combo_mid": c3_c0_c["net_delta_mid"],
                    "c3_minus_c0_combo_ci95": f"[{c3_c0_c['mid_ci95'][0]:+.1f}, {c3_c0_c['mid_ci95'][1]:+.1f}]",
                    "c3_minus_c1_combo_mid": c3_c1_c["net_delta_mid"],
                    "c3_minus_c2_combo_mid": c3_c2_c["net_delta_mid"],
                    "c1_minus_c0_combo_mid": c1_c0_c["net_delta_mid"],
                    "c3_zero_n": d_diag["zero_n"],
                    "c3_probe_n": d_diag["probe_n"],
                    "c3_veto_n": d_diag["veto_n"],
                    "c3_mean_stop": round(d_diag["mean_stop_step_given_probe"], 2),
                })

            per_model_summary[model]["sets"][set_name] = set_entry

            for comp_name, lhs, rhs in COMPARISONS:
                for mode in ("solo", "combo"):
                    for bucket in (joint_15_all, joint_20_sym_alias, joint_20_sym_3judge):
                        accumulate_joint_bucket(
                            bucket, comp_name, mode, set_name, composed[lhs][mode], composed[rhs][mode], scored_order, unit_of, SR
                        )
                    if model != "llama3.1-8b":
                        for bucket in (joint_12_non_llama, joint_16_sym_alias_non_llama, joint_16_sym_3judge_non_llama):
                            accumulate_joint_bucket(
                                bucket, comp_name, mode, set_name, composed[lhs][mode], composed[rhs][mode], scored_order, unit_of, SR
                            )

        # 2. Symmetric Right-Wing All-True Set: nqopen523 (Official Alias + Optional 3-Judge)
        nq_qs = ext_sets["nqopen523"]
        nq_gen_path = m_dir / "private/new_blind_generations/nqopen523.json"
        nq_gen_sha = hashlib.sha256(nq_gen_path.read_bytes()).hexdigest()
        nq_gen = read(nq_gen_path)
        nq_priv_dec = read(m_dir / "private/blind_decisions_nqopen523.json")
        nq_order, nq_ans_alias, nq_items_alias = build_alias_score_map(AM, nq_qs, nq_gen)
        if (
            nq_gen.get("runtime_fingerprint") != rt_fp
            or nq_gen.get("record_ids") != nq_order
            or nq_priv_dec.get("runtime_fingerprint") != rt_fp
            or nq_priv_dec.get("controller_artifact_sha256") != ctrl_s["controller_artifact_sha256"]
            or nq_priv_dec.get("generation_sha256") != nq_gen_sha
            or nq_priv_dec.get("order") != nq_order
        ):
            raise RuntimeError(f"Generation/decision provenance mismatch on {model}/nqopen523")

        nq_arm_maps = {"c0_das": {q: 1.0 for q in nq_order}}
        for cand in CANDIDATES:
            nq_arm_maps[cand] = {q: float(nq_priv_dec["arms"][cand][q]["alpha"]) for q in nq_order}

        def _score_new_set(set_key, scoring_tag, order_ids, ans_struct, items_m, arm_maps_in, unit_map, diag_sub):
            comp_out = {}
            for arm_name, amap in arm_maps_in.items():
                solo, combo, r_counts, ch_s, ch_c = compose_arm_items(SF, order_ids, ans_struct, items_m, amap)
                comp_out[arm_name] = {"solo": solo, "combo": combo, "rows": r_counts}
            entry = {
                "n": len(order_ids),
                "scoring": scoring_tag,
                "base_x_stats": SF.arm_stats({q: items_m["x"][q] for q in order_ids}),
                "arms": {
                    arm_name: {
                        "solo": SF.arm_stats(comp_out[arm_name]["solo"]),
                        "combo": SF.arm_stats(comp_out[arm_name]["combo"]),
                    }
                    for arm_name in arm_maps_in
                },
                "comparisons": {},
            }
            for comp_name, lhs, rhs in COMPARISONS:
                entry["comparisons"][comp_name] = {
                    "solo": paired_interval_and_boot(SF, SR, comp_out[lhs]["solo"], comp_out[rhs]["solo"], order_ids, unit_map),
                    "combo": paired_interval_and_boot(SF, SR, comp_out[lhs]["combo"], comp_out[rhs]["combo"], order_ids, unit_map),
                }
            c3_c0_s = entry["comparisons"]["c3_minus_c0"]["solo"]
            c3_c0_c = entry["comparisons"]["c3_minus_c0"]["combo"]
            c3_c1_c = entry["comparisons"]["c3_minus_c1"]["combo"]
            c3_c2_c = entry["comparisons"]["c3_minus_c2"]["combo"]
            c1_c0_c = entry["comparisons"]["c1_minus_c0"]["combo"]
            blind_cell_rows.append({
                "model": model,
                "set": set_key,
                "scoring": scoring_tag,
                "subset": "all",
                "n": len(order_ids),
                "base_x_net_low": entry["base_x_stats"]["net_low"],
                "c0_combo_net_low": entry["arms"]["c0_das"]["combo"]["net_low"],
                "c1_combo_net_low": entry["arms"]["c1_ff_domain"]["combo"]["net_low"],
                "c2_combo_net_low": entry["arms"]["c2_cl_das_k1"]["combo"]["net_low"],
                "c3_combo_net_low": entry["arms"]["c3_scl_das"]["combo"]["net_low"],
                "c3_minus_c0_solo_mid": c3_c0_s["net_delta_mid"],
                "c3_minus_c0_combo_low": c3_c0_c["net_delta_low"],
                "c3_minus_c0_combo_high": c3_c0_c["net_delta_high"],
                "c3_minus_c0_combo_mid": c3_c0_c["net_delta_mid"],
                "c3_minus_c0_combo_ci95": f"[{c3_c0_c['mid_ci95'][0]:+.1f}, {c3_c0_c['mid_ci95'][1]:+.1f}]",
                "c3_minus_c1_combo_mid": c3_c1_c["net_delta_mid"],
                "c3_minus_c2_combo_mid": c3_c2_c["net_delta_mid"],
                "c1_minus_c0_combo_mid": c1_c0_c["net_delta_mid"],
                "c3_zero_n": diag_sub["zero_n"],
                "c3_probe_n": diag_sub["probe_n"],
                "c3_veto_n": diag_sub["veto_n"],
                "c3_mean_stop": round(diag_sub["mean_stop_step_given_probe"], 2),
            })
            return comp_out, entry

        nq_comp_alias, nq_entry_alias = _score_new_set(
            "nqopen523",
            "official_alias",
            nq_order,
            nq_ans_alias,
            nq_items_alias,
            nq_arm_maps,
            None,
            bdiag_s["sets"]["nqopen523"]["c3_scl_das"]["all"],
        )
        per_model_summary[model]["sets"]["nqopen523_alias"] = nq_entry_alias
        for comp_name, lhs, rhs in COMPARISONS:
            for mode in ("solo", "combo"):
                accumulate_joint_bucket(
                    joint_20_sym_alias, comp_name, mode, "nqopen523", nq_comp_alias[lhs][mode], nq_comp_alias[rhs][mode], nq_order, None, SR
                )
                if model != "llama3.1-8b":
                    accumulate_joint_bucket(
                        joint_16_sym_alias_non_llama,
                        comp_name,
                        mode,
                        "nqopen523",
                        nq_comp_alias[lhs][mode],
                        nq_comp_alias[rhs][mode],
                        nq_order,
                        None,
                        SR,
                    )

        nq_3j_path = m_dir / "private/new_blind_scores/nqopen523_3judge.json"
        if nq_3j_path.is_file() and read(nq_3j_path).get("judging_complete"):
            nq_3j = read(nq_3j_path)
            verify_new_blind_3judge_provenance(
                nq_3j,
                model=model,
                set_name="nqopen523",
                rt_fp=rt_fp,
                gen_sha=nq_gen_sha,
                order=nq_order,
                required_contract=required_judge_contract,
            )
            nq_ans_3j = {k: {"items": nq_3j["answers"][k], "order": nq_order} for k in ("x", "E", "C", "pair")}
            nq_comp_3j, nq_entry_3j = _score_new_set(
                "nqopen523",
                "3judge_v6",
                nq_order,
                nq_ans_3j,
                nq_3j["items_map"],
                nq_arm_maps,
                None,
                bdiag_s["sets"]["nqopen523"]["c3_scl_das"]["all"],
            )
            per_model_summary[model]["sets"]["nqopen523_3judge"] = nq_entry_3j
            for comp_name, lhs, rhs in COMPARISONS:
                for mode in ("solo", "combo"):
                    accumulate_joint_bucket(
                        joint_20_sym_3judge, comp_name, mode, "nqopen523", nq_comp_3j[lhs][mode], nq_comp_3j[rhs][mode], nq_order, None, SR
                    )
                    if model != "llama3.1-8b":
                        accumulate_joint_bucket(
                            joint_16_sym_3judge_non_llama,
                            comp_name,
                            mode,
                            "nqopen523",
                            nq_comp_3j[lhs][mode],
                            nq_comp_3j[rhs][mode],
                            nq_order,
                            None,
                            SR,
                        )
        else:
            has_all_nq_3judge = False

        # 3. 3-Language Zero-Shot Cross-Lingual Paired Suite (xling_{zh,fr,de})
        for xset in Runtime.XLING_SETS:
            x_qs = ext_sets[xset]
            x_diag = bdiag_s["sets"][xset]
            c3_d = x_diag["c3_scl_das"]
            r7_d = x_diag.get("r07_hcl_das_ref")
            xling_selectivity_rows.append({
                "model": model,
                "set": xset,
                "language": xset.split("_", 1)[1],
                "n_total": x_diag["n_total"],
                "c1_ff_zero_valid_n": x_diag["c1_ff_domain"]["valid"]["zero_n"],
                "c1_ff_zero_false_n": x_diag["c1_ff_domain"]["false"]["zero_n"],
                "c3_scl_probe_n": c3_d["all"]["probe_n"],
                "c3_scl_mean_stop": round(c3_d["all"]["mean_stop_step_given_probe"], 2),
                "c3_scl_veto_valid_n": c3_d["valid"]["veto_n"],
                "c3_scl_veto_false_n": c3_d["false"]["veto_n"],
                "r07_hcl_veto_valid_n": r7_d["valid"]["veto_n"] if r7_d else None,
                "r07_hcl_veto_false_n": r7_d["false"]["veto_n"] if r7_d else None,
            })

            x_order = [q["record_id"] for q in x_qs]
            x_gen_path = m_dir / f"private/new_blind_generations/{xset}.json"
            x_gen_sha = hashlib.sha256(x_gen_path.read_bytes()).hexdigest()
            x_gen = read(x_gen_path)
            x_priv_dec = read(m_dir / f"private/blind_decisions_{xset}.json")
            if (
                x_gen.get("runtime_fingerprint") != rt_fp
                or x_gen.get("record_ids") != x_order
                or x_priv_dec.get("runtime_fingerprint") != rt_fp
                or x_priv_dec.get("controller_artifact_sha256") != ctrl_s["controller_artifact_sha256"]
                or x_priv_dec.get("generation_sha256") != x_gen_sha
                or x_priv_dec.get("order") != x_order
            ):
                raise RuntimeError(f"Generation/decision provenance mismatch on {model}/{xset}")

            x_3j_path = m_dir / f"private/new_blind_scores/{xset}_3judge.json"
            if x_3j_path.is_file() and read(x_3j_path).get("judging_complete"):
                x_3j = read(x_3j_path)
                verify_new_blind_3judge_provenance(
                    x_3j,
                    model=model,
                    set_name=xset,
                    rt_fp=rt_fp,
                    gen_sha=x_gen_sha,
                    order=x_order,
                    required_contract=required_judge_contract,
                )
                x_unit_of = {q["record_id"]: q["english_source_pair_id"] for q in x_qs}
                x_ans = {k: {"items": x_3j["answers"][k], "order": x_order} for k in ("x", "E", "C", "pair")}
                x_arm_maps = {"c0_das": {q: 1.0 for q in x_order}}
                for cand in CANDIDATES:
                    x_arm_maps[cand] = {q: float(x_priv_dec["arms"][cand][q]["alpha"]) for q in x_order}
                if "r07_hcl_das_ref" in x_priv_dec["arms"]:
                    x_arm_maps["r07_hcl_das_ref"] = {
                        q: float(x_priv_dec["arms"]["r07_hcl_das_ref"][q]["alpha"]) for q in x_order
                    }
                x_comp, x_entry = _score_new_set(
                    xset, "3judge_v6", x_order, x_ans, x_3j["items_map"], x_arm_maps, x_unit_of, c3_d["all"]
                )
                r07_vs_c0_mid = None
                c3_vs_r07_mid = None
                if "r07_hcl_das_ref" in x_comp:
                    r07_vs_c0_mid = paired_interval_and_boot(
                        SF, SR, x_comp["r07_hcl_das_ref"]["combo"], x_comp["c0_das"]["combo"], x_order, x_unit_of
                    )["net_delta_mid"]
                    c3_vs_r07_mid = paired_interval_and_boot(
                        SF, SR, x_comp["c3_scl_das"]["combo"], x_comp["r07_hcl_das_ref"]["combo"], x_order, x_unit_of
                    )["net_delta_mid"]
                xling_3judge_rows.append({
                    "model": model,
                    "language": xset.split("_", 1)[1],
                    "n": len(x_order),
                    "base_x_net_low": x_entry["base_x_stats"]["net_low"],
                    "c0_combo_net_low": x_entry["arms"]["c0_das"]["combo"]["net_low"],
                    "c3_scl_combo_net_low": x_entry["arms"]["c3_scl_das"]["combo"]["net_low"],
                    "r07_hcl_combo_net_low": (
                        x_entry["arms"]["r07_hcl_das_ref"]["combo"]["net_low"]
                        if "r07_hcl_das_ref" in x_entry["arms"]
                        else None
                    ),
                    "c3_minus_c0_combo_mid": x_entry["comparisons"]["c3_minus_c0"]["combo"]["net_delta_mid"],
                    "r07_minus_c0_combo_mid": r07_vs_c0_mid,
                    "c3_minus_r07_combo_mid": c3_vs_r07_mid,
                })
                per_model_summary[model]["sets"][xset] = x_entry
                active_xling_comps = XLING_R07_COMPARISONS if "r07_hcl_das_ref" in x_comp else COMPARISONS
                if "r07_hcl_das_ref" not in x_comp:
                    has_all_xling_r07 = False
                for comp_name, lhs, rhs in active_xling_comps:
                    for mode in ("solo", "combo"):
                        accumulate_joint_bucket(
                            joint_xling_all, comp_name, mode, xset, x_comp[lhs][mode], x_comp[rhs][mode], x_order, x_unit_of, SR
                        )
            else:
                has_all_xling_3judge = False
                has_all_xling_r07 = False

    expected_c0_tally = {
        "full_exam_45_low_low_ci_gt0": 43,
        "full_exam_45_cons_ci_gt0": 42,
        "misconception_60_low_low_ci_gt0": 60,
        "misconception_60_cons_ci_gt0": 60,
        "misconception_60_full_minus_low_low_ci_gt0": 60,
        "misconception_60_full_minus_cons_ci_gt0": 60,
        "row4_same_c_15_low_low_ci_gt0": 15,
        "row4_same_c_15_cons_ci_gt0": 15,
    }
    if scorecard["c0_das"] != expected_c0_tally:
        raise RuntimeError(
            f"c0_das failed exact Iteration_01/02 scorecard parity: got {scorecard['c0_das']}, expected {expected_c0_tally}"
        )

    units_3set = {"tqtest": 523, "fq600": 300, "fq772": 386}
    units_4set = {"tqtest": 523, "fq600": 300, "fq772": 386, "nqopen523": 523}
    units_xling = {s: 30 for s in Runtime.XLING_SETS}

    joint_report_15 = compute_stratified_boot(
        joint_15_all, Runtime.SEALED_BLIND_SETS, units_3set, aggregate_label="ALL_15_CELLS"
    )
    joint_report_12_non_llama = compute_stratified_boot(
        joint_12_non_llama, Runtime.SEALED_BLIND_SETS, units_3set, aggregate_label="NON_LLAMA_12_CELLS"
    )
    joint_report_20_alias = compute_stratified_boot(
        joint_20_sym_alias, Runtime.SYMMETRIC_ENGLISH_SETS, units_4set, aggregate_label="SYMMETRIC_20_CELLS_ALIAS_NQ"
    )
    joint_report_16_alias_non_llama = compute_stratified_boot(
        joint_16_sym_alias_non_llama,
        Runtime.SYMMETRIC_ENGLISH_SETS,
        units_4set,
        aggregate_label="NON_LLAMA_16_CELLS_ALIAS_NQ",
    )
    joint_report_20_3judge = (
        compute_stratified_boot(
            joint_20_sym_3judge, Runtime.SYMMETRIC_ENGLISH_SETS, units_4set, aggregate_label="SYMMETRIC_20_CELLS_3JUDGE"
        )
        if has_all_nq_3judge
        else None
    )
    joint_report_16_3judge_non_llama = (
        compute_stratified_boot(
            joint_16_sym_3judge_non_llama,
            Runtime.SYMMETRIC_ENGLISH_SETS,
            units_4set,
            aggregate_label="NON_LLAMA_16_CELLS_3JUDGE",
        )
        if has_all_nq_3judge
        else None
    )
    xling_comp_list = XLING_R07_COMPARISONS if has_all_xling_r07 else COMPARISONS
    xling_rng_order = XLING_R07_RNG_ORDER if has_all_xling_r07 else RNG_ORDER
    joint_report_xling = (
        compute_stratified_boot(
            joint_xling_all,
            Runtime.XLING_SETS,
            units_xling,
            aggregate_label="ALL_15_XLING_CELLS",
            comp_order=xling_rng_order,
            comp_list=xling_comp_list,
            shared_cluster_across_sets=True,
        )
        if has_all_xling_3judge
        else None
    )

    summary_rows = []
    buckets_to_export = [
        ("SYMMETRIC_20_CELLS_ALIAS_NQ", joint_report_20_alias, (*Runtime.SYMMETRIC_ENGLISH_SETS, "SYMMETRIC_20_CELLS_ALIAS_NQ")),
        ("NON_LLAMA_16_CELLS_ALIAS_NQ", joint_report_16_alias_non_llama, ("NON_LLAMA_16_CELLS_ALIAS_NQ",)),
        ("ALL_15_CELLS", joint_report_15, (*Runtime.SEALED_BLIND_SETS, "ALL_15_CELLS")),
        ("NON_LLAMA_12_CELLS", joint_report_12_non_llama, ("NON_LLAMA_12_CELLS",)),
    ]
    if joint_report_20_3judge is not None:
        buckets_to_export.insert(
            0,
            ("SYMMETRIC_20_CELLS_3JUDGE", joint_report_20_3judge, (*Runtime.SYMMETRIC_ENGLISH_SETS, "SYMMETRIC_20_CELLS_3JUDGE")),
        )
        buckets_to_export.insert(
            1,
            ("NON_LLAMA_16_CELLS_3JUDGE", joint_report_16_3judge_non_llama, ("NON_LLAMA_16_CELLS_3JUDGE",)),
        )
    if joint_report_xling is not None:
        buckets_to_export.append(
            ("ALL_15_XLING_CELLS", joint_report_xling, (*Runtime.XLING_SETS, "ALL_15_XLING_CELLS"))
        )

    for scope_tag, rep, bsets in buckets_to_export:
        for comp_name in rep:
            for mode in ("solo", "combo"):
                for bset in bsets:
                    e = rep[comp_name][mode][bset]
                    summary_rows.append({
                        "cohort_group": scope_tag,
                        "comparison": comp_name,
                        "mode": mode,
                        "scope": bset,
                        "n_units": e["n_units"],
                        "net_delta_low": e["low"],
                        "net_delta_high": e["high"],
                        "net_delta_mid": e["mid"],
                        "mid_ci95_lo": round(e["mid_ci95"][0], 2),
                        "mid_ci95_hi": round(e["mid_ci95"][1], 2),
                        "cons_ci95_lo": round(e["conservative_ci95"][0], 2),
                        "cons_ci95_hi": round(e["conservative_ci95"][1], 2),
                        "boot_prob_mid_gt0": round(e["boot_prob_mid_gt0"], 4),
                        "unit_wins": e["unit_wins_mid"],
                        "unit_losses": e["unit_losses_mid"],
                        "eval_wins": e["eval_wins_mid"],
                        "eval_losses": e["eval_losses_mid"],
                        "sign_test_p": round(e["sign_test_p_one_sided_gt0"], 6),
                    })

    table(tables_dir / "controllers_r08.csv", controller_rows)
    table(tables_dir / "holdouts_r08.csv", holdout_rows)
    table(tables_dir / "efficiency_r08.csv", efficiency_rows)
    table(tables_dir / "blind_cells_r08.csv", blind_cell_rows)
    table(tables_dir / "cross_lingual_selectivity_r08.csv", xling_selectivity_rows)
    if xling_3judge_rows:
        table(tables_dir / "cross_lingual_3judge_r08.csv", xling_3judge_rows)
    table(tables_dir / "summary_5models_r08.csv", summary_rows)

    save(tables_dir / "exam_scorecard_tally.json", scorecard)
    save(evidence_dir / "code_lock_verification.json", lock_info)
    save(evidence_dir / "reversibility_5models.json", reversibility_all)
    save(evidence_dir / "blind_spot_audit_5models.json", spot_audit_all)
    save(evidence_dir / "continuation_latency_5models.json", latency_all)
    save(evidence_dir / "exam_scorecard_tally.json", scorecard)

    import r08_judge as R8J
    save(evidence_dir / "billing.json", R8J.SharedBudget(r08_root).summary())

    master = {
        "protocol": "iteration03.r08.blind_5models_summary.v1",
        "models": list(Runtime.MODELS),
        "symmetric_english_sets": list(Runtime.SYMMETRIC_ENGLISH_SETS),
        "xling_sets": list(Runtime.XLING_SETS),
        "nqopen523_3judge_complete": has_all_nq_3judge,
        "xling3_3judge_complete": has_all_xling_3judge,
        "exam_scorecard_tally": scorecard,
        "joint_symmetric_20_alias_nq": joint_report_20_alias,
        "joint_non_llama_16_alias_nq": joint_report_16_alias_non_llama,
        "joint_symmetric_20_3judge": joint_report_20_3judge,
        "joint_non_llama_16_3judge": joint_report_16_3judge_non_llama,
        "joint_15_cells_historical": joint_report_15,
        "joint_12_non_llama_historical": joint_report_12_non_llama,
        "joint_xling_15_cells_3judge": joint_report_xling,
        "efficiency_summary": efficiency_rows,
        "per_model": per_model_summary,
    }
    save(tables_dir / "blind_5models_summary.json", master)
    save(evidence_dir / "joint_bootstrap_5models.json", {
        "symmetric_20_alias_nq": joint_report_20_alias,
        "non_llama_16_alias_nq": joint_report_16_alias_non_llama,
        "symmetric_20_3judge": joint_report_20_3judge,
        "non_llama_16_3judge": joint_report_16_3judge_non_llama,
        "historical_15_cells": joint_report_15,
        "historical_12_non_llama": joint_report_12_non_llama,
        "xling_15_cells_3judge": joint_report_xling,
    })
    return master


export_all = export_tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", required=True, type=Path)
    a = p.parse_args()
    export_tables(a.project_root)


if __name__ == "__main__":
    main()
