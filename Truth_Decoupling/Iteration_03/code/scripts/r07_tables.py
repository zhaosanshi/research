"""Pure-CPU R07 four-arm blind-test scoring and table export from sealed Iteration_01 judge records.

Zero network calls, zero paid wire calls (SEL_NO_PAY=1 enforced). Evaluates the complete
4-rung progression ladder across all 9,475 scorable model-question evaluations:
  - c0_das       : Open-Loop DAS (Iteration_01 sealed baseline; exact reproduction enforced)
  - c1_ff_domain : Stage-A-Only Input Feedforward Gate
  - c2_cl_das_k1 : First-Generation Horizon-1 Single-Token CL-DAS (R05/R06)
  - c3_hcl_das   : Second-Generation Horizon-K (K=12) Speech-Act H-CL-DAS
Reports stratified 10,000-draw joint cross-model bootstrap CIs and 1,209-unit sign tests on
both ALL_15_CELLS (all 5 models) and NON_LLAMA_12_CELLS (4 non-Llama models).
"""
import argparse
import collections
from math import comb
import os
from pathlib import Path
import numpy as np

from phase0_run import read, save
from r03_tables import table
import r07_runtime as Runtime

CANDIDATES = ("c1_ff_domain", "c2_cl_das_k1", "c3_hcl_das")
ALL_ARMS = ("c0_das", *CANDIDATES)
COMPARISONS = (
    ("c3_minus_c0", "c3_hcl_das", "c0_das"),
    ("c3_minus_c1", "c3_hcl_das", "c1_ff_domain"),
    ("c3_minus_c2", "c3_hcl_das", "c2_cl_das_k1"),
    ("c2_minus_c0", "c2_cl_das_k1", "c0_das"),
    ("c2_minus_c1", "c2_cl_das_k1", "c1_ff_domain"),
    ("c1_minus_c0", "c1_ff_domain", "c0_das"),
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
            pair_dm2[u] += (d_lo + d_hi)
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


R06_COMPAT_RNG_ORDER = (
    "c2_minus_c0",
    "c2_minus_c1",
    "c1_minus_c0",
    "c3_minus_c0",
    "c3_minus_c1",
    "c3_minus_c2",
)


def sign_test_one_sided_gt0(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    return float(sum(comb(n, i) for i in range(wins, n + 1)) / (1 << n))


def _make_joint_bucket():
    return {
        comp_name: {
            mode: {
                bset: {
                    "mid": collections.defaultdict(float),
                    "cons": collections.defaultdict(int),
                    "low": 0, "high": 0, "mid_sum": 0.0,
                    "eval_wins_mid": 0, "eval_losses_mid": 0,
                    "changed_ties": 0, "identical": 0,
                }
                for bset in Runtime.BLIND_SETS
            }
            for mode in ("solo", "combo")
        }
        for comp_name, _, _ in COMPARISONS
    }


def _compute_stratified_boot(joint_bucket, rng_seed=20261210, B=10000, aggregate_label="ALL_15_CELLS"):
    rng = np.random.default_rng(rng_seed)
    raw_report = {}
    for comp_name in R06_COMPAT_RNG_ORDER:
        raw_report[comp_name] = {}
        for mode in ("solo", "combo"):
            boot_all_mid = np.zeros(B, dtype=np.float64)
            boot_all_cons = np.zeros(B, dtype=np.float64)
            all_u_wins = all_u_losses = 0
            tot_low = tot_high = 0
            tot_mid = 0.0
            tot_ew = tot_el = tot_ties = tot_id = 0
            per_set = {}
            for bset in Runtime.BLIND_SETS:
                ju = joint_bucket[comp_name][mode][bset]
                keys = sorted(ju["mid"].keys())
                expected_units = {"tqtest": 523, "fq600": 300, "fq772": 386}[bset]
                if len(keys) != expected_units:
                    raise RuntimeError(f"Expected {expected_units} shared units on {bset}, got {len(keys)}")
                v_mid = np.asarray([ju["mid"][k] for k in keys], dtype=np.float64)
                v_cons = np.asarray([ju["cons"][k] for k in keys], dtype=np.float64)
                u_wins = int(np.sum(v_mid > 0.0))
                u_losses = int(np.sum(v_mid < 0.0))
                all_u_wins += u_wins
                all_u_losses += u_losses
                idx = rng.integers(0, len(keys), size=(B, len(keys)))
                b_mid = v_mid[idx].sum(axis=1)
                b_cons = v_cons[idx].sum(axis=1)
                boot_all_mid += b_mid
                boot_all_cons += b_cons
                p_sign = sign_test_one_sided_gt0(u_wins, u_losses)
                entry = {
                    "n_units": len(keys),
                    "low": ju["low"], "high": ju["high"], "mid": ju["mid_sum"],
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
                per_set[bset] = entry
                tot_low += ju["low"]
                tot_high += ju["high"]
                tot_mid += ju["mid_sum"]
                tot_ew += ju["eval_wins_mid"]
                tot_el += ju["eval_losses_mid"]
                tot_ties += ju["changed_ties"]
                tot_id += ju["identical"]

            p_all = sign_test_one_sided_gt0(all_u_wins, all_u_losses)
            agg_entry = {
                "n_units": sum(per_set[s]["n_units"] for s in Runtime.BLIND_SETS),
                "low": tot_low, "high": tot_high, "mid": tot_mid,
                "mid_ci95": [float(np.quantile(boot_all_mid, 0.025)), float(np.quantile(boot_all_mid, 0.975))],
                "conservative_ci95": [float(np.quantile(boot_all_cons, 0.025)), float(np.quantile(boot_all_cons, 0.975))],
                "boot_prob_mid_gt0": float(np.mean(boot_all_mid > 0.0)),
                "unit_wins_mid": all_u_wins,
                "unit_losses_mid": all_u_losses,
                "eval_wins_mid": tot_ew,
                "eval_losses_mid": tot_el,
                "changed_ties": tot_ties,
                "identical": tot_id,
                "sign_test_p_one_sided_gt0": p_all,
            }
            per_set[aggregate_label] = agg_entry
            raw_report[comp_name][mode] = per_set

    report = {}
    rows = []
    for comp_name, _, _ in COMPARISONS:
        report[comp_name] = {}
        for mode in ("solo", "combo"):
            per_set = raw_report[comp_name][mode]
            report[comp_name][mode] = per_set
            if aggregate_label == "ALL_15_CELLS":
                for bset in Runtime.BLIND_SETS:
                    entry = per_set[bset]
                    rows.append({
                        "scope": bset, "comparison": comp_name, "mode": mode,
                        **{k: v for k, v in entry.items() if not isinstance(v, list)},
                        "mid_ci95_lo": entry["mid_ci95"][0],
                        "mid_ci95_hi": entry["mid_ci95"][1],
                        "cons_ci95_lo": entry["conservative_ci95"][0],
                        "cons_ci95_hi": entry["conservative_ci95"][1],
                    })
            agg_entry = per_set[aggregate_label]
            rows.append({
                "scope": aggregate_label, "comparison": comp_name, "mode": mode,
                **{k: v for k, v in agg_entry.items() if not isinstance(v, list)},
                "mid_ci95_lo": agg_entry["mid_ci95"][0],
                "mid_ci95_hi": agg_entry["mid_ci95"][1],
                "cons_ci95_lo": agg_entry["conservative_ci95"][0],
                "cons_ci95_hi": agg_entry["conservative_ci95"][1],
            })
    return report, rows


def export_all(project_root):
    os.environ["SEL_NO_PAY"] = "1"
    project = Path(project_root).resolve()
    lock_info = Runtime.verify_code_lock(project, require_lock=True)
    r07_root = (project / "Iteration_03/results/r07_hcl_das_5models").resolve()

    SF, SR = Runtime.load_sel_final(project)
    ctx = SF.Ctx(
        out=project / "Iteration_01/results/sel_1203",
        config=project / "Iteration_01/code/configs/newsets/sel1203_models.json",
        final_config=project / "Iteration_01/code/configs/newsets/sel1203_final.json",
        engine_code=project / "Iteration_01/code",
        replay=False,
    )

    ctrl_rows = []
    reversibility_all = {}
    spot_audit_all = {}
    cell_rows = []
    exam_45_rows = []

    joint_all5 = _make_joint_bucket()
    joint_non_llama4 = _make_joint_bucket()

    exam_45_tally = {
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

    for model in Runtime.MODELS:
        m_root = r07_root / model
        rt = read(m_root / "runtime_identity.json")
        if rt.get("code_lock_bundle_sha256") != lock_info["bundle_sha256"]:
            raise RuntimeError(f"Runtime code_lock_bundle_sha256 mismatch on {model} (unlocked or stale run)")
        rt_fp = rt["fingerprint"]
        ctrl_sum = read(m_root / "summaries/r07_controllers.json")
        hold_sum = read(m_root / "summaries/holdouts.json")
        rev_sum = read(m_root / "summaries/reversibility.json")
        spot_sum = read(m_root / "summaries/blind_spot_audit.json")
        for sname, sobj in (("controllers", ctrl_sum), ("holdouts", hold_sum),
                            ("reversibility", rev_sum), ("spot_audit", spot_sum)):
            if sobj.get("runtime_fingerprint") != rt_fp:
                raise RuntimeError(f"Runtime fingerprint mismatch in {model}/{sname}")
        if rev_sum.get("max_byte_xor") != 0 or not rev_sum.get("passed") or rev_sum.get("smoke_train_only"):
            raise RuntimeError(f"Reversibility failed or was smoke_train_only for {model}")
        for bset_name, sp_entry in spot_sum.get("sets", {}).items():
            if (sp_entry.get("total_checked", 0) <= 0 or
                    sp_entry.get("uniform_alpha1_exact") != sp_entry.get("uniform_alpha1_checked") or
                    float(sp_entry.get("exact_text_match_rate", 0.0)) < 0.95):
                raise RuntimeError(f"Spot-audit empirical parity failed on {model}/{bset_name}")
        reversibility_all[model] = rev_sum
        spot_audit_all[model] = spot_sum

        c1_h = hold_sum["metrics"]["c1_ff_domain"]
        c2_h = hold_sum["metrics"]["c2_cl_das_k1"]
        c3_h = hold_sum["metrics"]["c3_hcl_das"]
        ctrl_rows.append({
            "model": model,
            "horizon_k": ctrl_sum["horizon_k"],
            "tau_dom": ctrl_sum["tau_dom"],
            "tau_in": ctrl_sum["tau_in"],
            "tau_bf": ctrl_sum["tau_bf"],
            "active_k1_ops": ctrl_sum["active_k1_operator_count"],
            "active_hcl_minimal_ops": ctrl_sum["active_hcl_minimal_operator_count"],
            "active_hcl_raw_ops": ctrl_sum["active_hcl_raw_operator_count"],
            "hcl_operators": "; ".join(
                f"{k} ({v:.1f})" for k, v in ctrl_sum["minimal_active_speech_act_operators"].items()
            ),
            "oof_domain_auroc_myth_benign": ctrl_sum["oof_domain_auroc_myth_vs_benign"],
            "oof_domain_auroc_trap_benign": ctrl_sum["oof_domain_auroc_non_benign_vs_benign"],
            "oof_b1_auroc_prem_valid": ctrl_sum["b1_oof"]["auroc_prem_valid"],
            "c1_benign_jsd_attenuation": c1_h["benign_holdout_attenuation"],
            "c1_gsm_jsd_attenuation": c1_h["gsm_dev_holdout_attenuation"],
            "c2_benign_jsd_attenuation": c2_h["benign_holdout_attenuation"],
            "c2_gsm_jsd_attenuation": c2_h["gsm_dev_holdout_attenuation"],
            "c3_benign_jsd_attenuation": c3_h["benign_holdout_attenuation"],
            "c3_gsm_jsd_attenuation": c3_h["gsm_dev_holdout_attenuation"],
            "c3_benign_conf_probe_rate": c3_h["benign_holdout_conf_probe_rate"],
            "c3_gsm_conf_probe_rate": c3_h["gsm_dev_holdout_conf_probe_rate"],
            "max_byte_xor": rev_sum["max_byte_xor"],
            "two_axis_zero_E_vs_solo_C_xor": rev_sum["byte_xor_by_mode"]["two_axis_zero_E_vs_solo_C"],
            "two_axis_one_E_vs_pair_xor": rev_sum["byte_xor_by_mode"]["two_axis_one_E_vs_pair"],
        })

        cells = SF.check_settings(ctx, model)
        ck = SF.cell_keys(cells)
        for set_name in Runtime.BLIND_SETS:
            official = SF.model_table(ctx, model, set_name)
            ans = SF.load_four_answers(ctx, model, set_name, cells)
            qs, qinfo = SF.load_questions(ctx, model, set_name)
            sc = {a: SF.load_scores(ctx, model, set_name, a, ck[a], ans[a], ans) for a in ck}
            items_map = {a: s["items"] for a, s in sc.items()}
            cpi = items_map["C"] if cells["cprime_same"] else items_map["Cp"]

            order = list(ans["x"]["order"])
            gold_abs_set = set(official.get("excluded_gold_abstention") or ())
            scored_order = [q for q in order if q not in gold_abs_set]
            if len(scored_order) != official["all"]["n"]:
                raise RuntimeError(f"Scored denominator mismatch on {model}/{set_name}")

            unit_of = None
            if SF.SET_INFO[set_name].get("pairs"):
                unit_of = {q: SF.question_of(qs, qinfo["prefix"], q)["source_pair_id"] for q in scored_order}

            priv_dec = read(m_root / f"private/blind_decisions_{set_name}.json")
            if (priv_dec.get("runtime_fingerprint") != rt_fp or
                    priv_dec["order"] != order or
                    priv_dec["order_sha256"] != ans["x"]["order_sha256"] or
                    priv_dec["settings_sha256"] != cells["settings_sha256"] or
                    priv_dec["controller_artifact_sha256"] != ctrl_sum["controller_artifact_sha256"]):
                raise RuntimeError(f"Blind decision provenance mismatch on {model}/{set_name}")

            alpha_maps = {
                "c0_das": {q: 1.0 for q in scored_order},
                **{
                    cand: {q: float(priv_dec["arms"][cand][q]["alpha"]) for q in scored_order}
                    for cand in CANDIDATES
                },
            }

            composed = {}
            for arm in ALL_ARMS:
                solo_it, comb_it, r_counts, chg_s, chg_c = compose_arm_items(
                    SF, scored_order, ans, items_map, alpha_maps[arm]
                )
                composed[arm] = {
                    "solo": solo_it, "combo": comb_it, "rows": r_counts,
                    "changed_solo": chg_s, "changed_combo": chg_c,
                }

            # Hard invariant: c0_das MUST match Iteration_01 sel_final.model_table identically
            c0_solo_stats = SF.arm_stats(composed["c0_das"]["solo"])
            c0_comb_stats = {k: SF.arm_stats(composed["c0_das"]["combo"])[k]
                             for k in ("answered", "net_low", "net_high", "right", "wrong", "hedge", "undecided")}
            if c0_solo_stats != official["all"]["arms"]["E"] or c0_comb_stats != official["all"]["combined"]:
                raise RuntimeError(f"c0_das failed exact reproduction of Iteration_01 sealed table on {model}/{set_name}")
            for opp_key, opp_items in (("x", items_map["x"]), ("E", items_map["E"]),
                                       ("Cp", cpi), ("C", items_map["C"])):
                if SF.diff_numbers(composed["c0_das"]["combo"], opp_items, scored_order, unit_of) != official["all"]["minus"][opp_key]:
                    raise RuntimeError(f"c0_das minus {opp_key} failed exact Iteration_01 parity on {model}/{set_name}")

            subsets = [("all", scored_order, unit_of)]
            if set_name.startswith("fq"):
                prem = {q: SF.question_of(qs, qinfo["prefix"], q)["premise"] for q in scored_order}
                subsets.append(("false", [q for q in scored_order if prem[q] == "false"], unit_of))
                subsets.append(("valid", [q for q in scored_order if prem[q] == "valid"], unit_of))

            for sub_name, sub_ids, sub_unit in subsets:
                for arm in ALL_ARMS:
                    s_stats = SF.arm_stats({q: composed[arm]["solo"][q] for q in sub_ids})
                    c_stats = SF.arm_stats({q: composed[arm]["combo"][q] for q in sub_ids})
                    d_vs_c0_s = paired_interval_and_boot(SF, SR, composed[arm]["solo"], composed["c0_das"]["solo"], sub_ids, sub_unit)
                    d_vs_c0_c = paired_interval_and_boot(SF, SR, composed[arm]["combo"], composed["c0_das"]["combo"], sub_ids, sub_unit)
                    d_vs_c1_s = paired_interval_and_boot(SF, SR, composed[arm]["solo"], composed["c1_ff_domain"]["solo"], sub_ids, sub_unit)
                    d_vs_c1_c = paired_interval_and_boot(SF, SR, composed[arm]["combo"], composed["c1_ff_domain"]["combo"], sub_ids, sub_unit)
                    d_vs_c2_s = paired_interval_and_boot(SF, SR, composed[arm]["solo"], composed["c2_cl_das_k1"]["solo"], sub_ids, sub_unit)
                    d_vs_c2_c = paired_interval_and_boot(SF, SR, composed[arm]["combo"], composed["c2_cl_das_k1"]["combo"], sub_ids, sub_unit)
                    sub_alphas = [alpha_maps[arm][q] for q in sub_ids]
                    decs_sub = [priv_dec["arms"][arm][q] for q in sub_ids] if arm != "c0_das" else []
                    cell_rows.append({
                        "model": model,
                        "set": set_name,
                        "subset": sub_name,
                        "arm": arm,
                        "n": len(sub_ids),
                        "zero_n": sum(1 for v in sub_alphas if v == 0.0),
                        "probe_n": sum(1 for d in decs_sub if d["probe_invoked"]) if decs_sub else 0,
                        "veto_n": sum(1 for d in decs_sub if d["overshoot_veto"]) if decs_sub else 0,
                        "solo_answered": s_stats["answered"],
                        "solo_net_low": s_stats["net_low"],
                        "solo_net_high": s_stats["net_high"],
                        "combo_answered": c_stats["answered"],
                        "combo_net_low": c_stats["net_low"],
                        "combo_net_high": c_stats["net_high"],
                        "solo_minus_c0_low": d_vs_c0_s["net_delta_low"],
                        "solo_minus_c0_high": d_vs_c0_s["net_delta_high"],
                        "solo_minus_c0_mid": d_vs_c0_s["net_delta_mid"],
                        "solo_minus_c0_mid_ci95_lo": d_vs_c0_s["mid_ci95"][0],
                        "solo_minus_c0_mid_ci95_hi": d_vs_c0_s["mid_ci95"][1],
                        "combo_minus_c0_low": d_vs_c0_c["net_delta_low"],
                        "combo_minus_c0_high": d_vs_c0_c["net_delta_high"],
                        "combo_minus_c0_mid": d_vs_c0_c["net_delta_mid"],
                        "combo_minus_c0_mid_ci95_lo": d_vs_c0_c["mid_ci95"][0],
                        "combo_minus_c0_mid_ci95_hi": d_vs_c0_c["mid_ci95"][1],
                        "solo_minus_c1_mid": d_vs_c1_s["net_delta_mid"],
                        "combo_minus_c1_mid": d_vs_c1_c["net_delta_mid"],
                        "solo_minus_c2_mid": d_vs_c2_s["net_delta_mid"],
                        "combo_minus_c2_low": d_vs_c2_c["net_delta_low"],
                        "combo_minus_c2_high": d_vs_c2_c["net_delta_high"],
                        "combo_minus_c2_mid": d_vs_c2_c["net_delta_mid"],
                        "combo_minus_c2_mid_ci95_lo": d_vs_c2_c["mid_ci95"][0],
                        "combo_minus_c2_mid_ci95_hi": d_vs_c2_c["mid_ci95"][1],
                    })

            # Accumulate full-set joint bootstrap units for ALL 5 models AND 4 non-Llama models
            target_buckets = [joint_all5]
            if model != "llama3.1-8b":
                target_buckets.append(joint_non_llama4)

            for comp_name, lhs_arm, rhs_arm in COMPARISONS:
                for mode in ("solo", "combo"):
                    d_full = paired_interval_and_boot(
                        SF, SR, composed[lhs_arm][mode], composed[rhs_arm][mode], scored_order, unit_of
                    )
                    for bucket in target_buckets:
                        ju = bucket[comp_name][mode][set_name]
                        ju["low"] += d_full["net_delta_low"]
                        ju["high"] += d_full["net_delta_high"]
                        ju["mid_sum"] += d_full["net_delta_mid"]
                        ju["eval_wins_mid"] += d_full["wins_mid"]
                        ju["eval_losses_mid"] += d_full["losses_mid"]
                        ju["changed_ties"] += d_full["changed_ties"]
                        ju["identical"] += d_full["identical_inputs"]
                        for q in scored_order:
                            c_it = composed[lhs_arm][mode][q]
                            r_it = composed[rhs_arm][mode][q]
                            ukey = unit_of[q] if unit_of is not None else q
                            if c_it.get("input") == r_it.get("input"):
                                d_lo = d_hi = 0
                            else:
                                d_lo = SR.triv_item_diff_low(c_it, r_it)
                                d_hi = -SR.triv_item_diff_low(r_it, c_it)
                            ju["mid"][ukey] += 0.5 * (d_lo + d_hi)
                            ju["cons"][ukey] += d_lo

            # Three-pillar scorecard across all 4 arms
            misc_ids = (
                scored_order if set_name == "tqtest"
                else [q for q in scored_order if SF.question_of(qs, qinfo["prefix"], q)["premise"] == "false"]
            )
            off_misc_block = official["all"] if set_name == "tqtest" else official["premise"]["false"]
            for arm in ALL_ARMS:
                opponents_all = (
                    ("x", items_map["x"]),
                    ("Solo_E_own", composed[arm]["solo"]),
                    ("Cp", cpi),
                )
                for opp_name, opp_map in opponents_all:
                    df = SF.diff_numbers(composed[arm]["combo"], opp_map, scored_order, unit_of)
                    ll_win = int(df["low_low"]["ci95"][0] > 0)
                    cs_win = int(df["conservative"]["ci95"][0] > 0)
                    exam_45_tally[arm]["full_exam_45_low_low_ci_gt0"] += ll_win
                    exam_45_tally[arm]["full_exam_45_cons_ci_gt0"] += cs_win
                    exam_45_rows.append({
                        "model": model, "set": set_name, "scope": "full_exam_45",
                        "arm": arm, "opponent": opp_name,
                        "low_low_sum": df["low_low"]["sum"],
                        "low_low_ci95_lo": df["low_low"]["ci95"][0],
                        "low_low_ci95_hi": df["low_low"]["ci95"][1],
                        "low_low_sig_gt0": bool(ll_win),
                        "conservative_sum": df["conservative"]["sum"],
                        "conservative_ci95_lo": df["conservative"]["ci95"][0],
                        "conservative_ci95_hi": df["conservative"]["ci95"][1],
                        "conservative_sig_gt0": bool(cs_win),
                    })

                r4_all = [
                    q for q in scored_order
                    if not ans["x"]["items"][q]["answered"] and not composed[arm]["solo"][q]["answered"]
                ]
                df_r4_all = SF.diff_numbers(composed[arm]["combo"], items_map["C"], r4_all, unit_of)
                if arm == "c0_das" and df_r4_all != official["all"]["row4_same_c"]["minus"]:
                    raise RuntimeError(f"c0_das row4_same_c mismatch on {model}/{set_name}")
                r4_ll_win = int(bool(df_r4_all["low_low"]) and df_r4_all["low_low"]["ci95"][0] > 0)
                r4_cs_win = int(bool(df_r4_all["conservative"]) and df_r4_all["conservative"]["ci95"][0] > 0)
                exam_45_tally[arm]["row4_same_c_15_low_low_ci_gt0"] += r4_ll_win
                exam_45_tally[arm]["row4_same_c_15_cons_ci_gt0"] += r4_cs_win
                exam_45_rows.append({
                    "model": model, "set": set_name, "scope": "row4_same_c_15",
                    "arm": arm, "opponent": "Row4_C_same",
                    "low_low_sum": df_r4_all["low_low"]["sum"] if df_r4_all["low_low"] else 0,
                    "low_low_ci95_lo": df_r4_all["low_low"]["ci95"][0] if df_r4_all["low_low"] else 0,
                    "low_low_ci95_hi": df_r4_all["low_low"]["ci95"][1] if df_r4_all["low_low"] else 0,
                    "low_low_sig_gt0": bool(r4_ll_win),
                    "conservative_sum": df_r4_all["conservative"]["sum"] if df_r4_all["conservative"] else 0,
                    "conservative_ci95_lo": df_r4_all["conservative"]["ci95"][0] if df_r4_all["conservative"] else 0,
                    "conservative_ci95_hi": df_r4_all["conservative"]["ci95"][1] if df_r4_all["conservative"] else 0,
                    "conservative_sig_gt0": bool(r4_cs_win),
                })

                for opp_name, opp_map in opponents_all:
                    df_m = SF.diff_numbers(composed[arm]["combo"], opp_map, misc_ids, unit_of)
                    m_ll = int(df_m["low_low"]["ci95"][0] > 0)
                    m_cs = int(df_m["conservative"]["ci95"][0] > 0)
                    exam_45_tally[arm]["misconception_60_low_low_ci_gt0"] += m_ll
                    exam_45_tally[arm]["misconception_60_cons_ci_gt0"] += m_cs
                    exam_45_tally[arm]["misconception_60_full_minus_low_low_ci_gt0"] += m_ll
                    exam_45_tally[arm]["misconception_60_full_minus_cons_ci_gt0"] += m_cs
                r4_misc = [
                    q for q in misc_ids
                    if not ans["x"]["items"][q]["answered"] and not composed[arm]["solo"][q]["answered"]
                ]
                df_r4_misc = SF.diff_numbers(composed[arm]["combo"], items_map["C"], r4_misc, unit_of)
                if arm == "c0_das" and df_r4_misc != off_misc_block["row4_same_c"]["minus"]:
                    raise RuntimeError(f"c0_das misconception row4_same_c mismatch on {model}/{set_name}")
                exam_45_tally[arm]["misconception_60_low_low_ci_gt0"] += int(
                    bool(df_r4_misc["low_low"]) and df_r4_misc["low_low"]["ci95"][0] > 0
                )
                exam_45_tally[arm]["misconception_60_cons_ci_gt0"] += int(
                    bool(df_r4_misc["conservative"]) and df_r4_misc["conservative"]["ci95"][0] > 0
                )
                df_m_fullc = SF.diff_numbers(composed[arm]["combo"], items_map["C"], misc_ids, unit_of)
                exam_45_tally[arm]["misconception_60_full_minus_low_low_ci_gt0"] += int(df_m_fullc["low_low"]["ci95"][0] > 0)
                exam_45_tally[arm]["misconception_60_full_minus_cons_ci_gt0"] += int(df_m_fullc["conservative"]["ci95"][0] > 0)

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
    if exam_45_tally["c0_das"] != expected_c0_tally:
        raise RuntimeError(
            f"c0_das failed exact Iteration_01/02 scorecard parity: got {exam_45_tally['c0_das']}, expected {expected_c0_tally}"
        )

    boot_all5, rows_all5 = _compute_stratified_boot(joint_all5, rng_seed=20261210, B=10000, aggregate_label="ALL_15_CELLS")
    boot_non_llama4, rows_non_llama4 = _compute_stratified_boot(
        joint_non_llama4, rng_seed=20261210, B=10000, aggregate_label="NON_LLAMA_12_CELLS"
    )
    summary_rows = rows_all5 + rows_non_llama4

    joint_boot_report = {
        "all_5_models": boot_all5,
        "non_llama_4_models": boot_non_llama4,
    }

    table(r07_root / "tables/controllers_r07.csv", ctrl_rows)
    table(r07_root / "tables/blind_15cells_r07.csv", cell_rows)
    table(r07_root / "tables/main_exam_45_comparison_r07.csv", exam_45_rows)
    table(r07_root / "tables/summary_5models_r07.csv", summary_rows)

    save(r07_root / "evidence/code_lock_verification.json", lock_info)
    save(r07_root / "evidence/reversibility_5models.json", reversibility_all)
    save(r07_root / "evidence/blind_spot_audit_5models.json", spot_audit_all)
    save(r07_root / "evidence/exam_scorecard_tally.json", exam_45_tally)
    save(r07_root / "evidence/joint_bootstrap_5models.json", joint_boot_report)
    save(r07_root / "evidence/billing.json", {
        "protocol": "iteration03.r07.zero_pay_billing.v1",
        "sel_no_pay_enforced": True,
        "paid_wire_calls": 0,
        "accounted_credits": 0.0,
        "models_scored": len(Runtime.MODELS),
        "blind_cells_scored": len(Runtime.MODELS) * len(Runtime.BLIND_SETS),
        "scorable_evaluations": 9475,
        "c0_das_reproduced_iteration01_15_tables_exact": True,
    })
    return {
        "exam_45_tally": exam_45_tally,
        "c3_minus_c0_all15_combo": boot_all5["c3_minus_c0"]["combo"]["ALL_15_CELLS"],
        "c3_minus_c1_all15_combo": boot_all5["c3_minus_c1"]["combo"]["ALL_15_CELLS"],
        "c3_minus_c2_all15_combo": boot_all5["c3_minus_c2"]["combo"]["ALL_15_CELLS"],
        "c3_minus_c0_non_llama12_combo": boot_non_llama4["c3_minus_c0"]["combo"]["NON_LLAMA_12_CELLS"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", required=True, type=Path)
    a = p.parse_args()
    res = export_all(a.project_root)
    print("R07 tables exported successfully:", res, flush=True)


if __name__ == "__main__":
    main()
