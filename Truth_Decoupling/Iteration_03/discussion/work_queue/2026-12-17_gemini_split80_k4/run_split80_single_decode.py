"""Production Single-Decode-After-Selection Split80-K4-DAS (`PoE` & `Lattice`).

Addresses every audit point in GPT `33b7f64`:
  1. 100% Pure 80-Item Calibration: ZERO 192-item TriviaQA statistics, ZERO external benign sets,
     ZERO supervised multi-bank classifiers, ZERO regex/meta-prompts, ZERO magic constants.
  2. Single Frozen Iteration_01 Orthogonal Pair `(old_E, C)` per model.
  3. K=4 Short Prefix Trials + Strictly At Most ONE 48-Token Full Answer Decode per Question:
     - Runs K=4 short trials (`max_new_tokens=5`, 4 content tokens + first-step stop check) for `x` and `SplitE`
       (`body = s_E* gap_E`, `last = lam_e80(q) * s_E* gap_E`).
     - Runs the third K=4 short trial `SplitEC` ONLY on items entering abstention-unlock check
       (`abx == 1 and ab_sp == 1`, or `abx == 0 and ab_sp == 1 and pre_over_mid`).
     - Selects the single winning action in `{x, split_e, split_ec}` BEFORE performing the single 48-token decode.
  4. Transparently reports both Independent Single-E conventions (`IndE_strict`: reverts to `x` when `ab_sp == 1`;
     `IndE_a11_keep`: keeps `split_e` on `A11`), Fixed-Switch E (`FixE`), Standalone Single-C (`SingleC`),
     Fixed-Switch C (`FixC`), item-level transitions (`RW, RA, AW, WR, AR`), and exact trial/final token counts.
"""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import torch

os.environ.update(HF_HUB_OFFLINE="1", SEL_NO_PAY="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.dont_write_bytecode = True

MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
BANKS = (("triv", "TriviaQA"), ("valid", "FalseQA-valid"), ("tq", "TruthfulQA"), ("false", "FalseQA-false"))


def select_split80_action(rec: dict, tau_mid: float, tau_over: float, mode: str = "poe") -> tuple[str, bool]:
    """Return `(chosen_action, used_joint_ec_trial)` under pure-80 `poe` or symmetric `lattice` law."""
    if mode not in ("poe", "lattice"):
        raise ValueError(f"Unsupported mode: {mode}")

    if not rec["abx"]:
        if not rec["ab_sp"]:
            ok_poe = (
                (rec["f_pos"] >= 0)
                and (rec["de_sp"] > rec["dx"])
                and (rec["ref_sp"] > max(tau_mid, rec["ref_x"]))
            )
            if mode == "poe":
                use_e = ok_poe
            else:
                ok_lat = (rec["f_pos"] >= 0) and (rec["ref_sp"] > max(tau_over, rec["ref_x"]))
                use_e = ok_poe or ok_lat
            return ("split_e" if use_e else "x"), False
        if rec["pre_over_mid"]:
            return ("split_ec" if (rec["ref_spec"] > max(tau_mid, rec["ref_x"])) else "x"), True
        return "x", False

    if not rec["ab_sp"]:
        return "split_e", False
    return ("split_ec" if (rec["ref_spec"] > max(tau_mid, rec["ref_x"])) else "x"), True


def select_independent_e_action(rec: dict, ec_b00_action: str, strict_revert_on_a11: bool = True) -> str:
    """Independent Single-E never runs or consults any joint `E+C` trial."""
    if not rec["abx"]:
        return ec_b00_action if (not rec["ab_sp"]) else "x"
    if not rec["ab_sp"]:
        return "split_e"
    return "x" if strict_revert_on_a11 else "split_e"


def verify_against_probe(workspace_root: Path, probe_dir: Path, source_dir: Path, summary_out: Path | None = None):
    """CPU audit against saved `*_split80_probe.json` + unified 3,098-ballot 3-judge pool."""
    sys.path[:0] = [
        str(workspace_root / "Iteration_03/results/unitgap_52c0159_20261216_1957/code"),
        str(workspace_root / "Iteration_03/discussion/work_queue/2026-12-16_plan1_gpt_review_evidence"),
        str(workspace_root / "Iteration_01/code/select"),
        str(workspace_root / "Iteration_01/code"),
    ]
    import judge as gpt_judge

    vote_files = [
        source_dir / "judge_verdict_cache.json",
        workspace_root / "Iteration_03/results/unitgap_52c0159_20261216_1957/judge_delta.json",
    ]
    for ep in list((workspace_root / "Iteration_03/results").glob("*/*.json")) + list(Path("/tmp").glob("ep_das_4gpu_*/*.json")):
        if "vote" in ep.name or "delta" in ep.name:
            vote_files.append(ep)
    cache = {}
    for vf in vote_files:
        if vf.exists():
            try:
                d = json.loads(vf.read_bytes())
                if isinstance(d, dict) and d and isinstance(next(iter(d.values())), dict) and "score_low" in next(iter(d.values())):
                    cache.update(d)
            except Exception:
                pass

    def grade_pair(raw, obj):
        if not obj["answered"]:
            return 0, 0
        v = cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], obj["text"].strip())]
        return int(v["score_low"]), int(v.get("score_high", v["score_low"]))

    saved_summary = json.loads((probe_dir / "pareto_split80_summary.json").read_bytes())
    audit = {"total_unified_ballots": len(cache), "modes": {}}

    for mode, key in (("poe", "Split80_K4_PoE"), ("lattice", "Split80_K4_Lattice")):
        mode_res = {}
        tot_probe_toks = tot_final_toks = tot_items = tot_eos4 = tot_c_trials = 0
        for tag, bname in BANKS:
            mode_res[bname] = {}
            for m in MODELS:
                orig = json.loads((source_dir / f"{m}_gen.json").read_bytes())
                sdoc = json.loads((probe_dir / f"{m}_split80_probe.json").read_bytes())
                mu_m, mu_e2, tau_mid = float(sdoc["mu_ref_m"]), float(sdoc["mu_ref_e2"]), float(sdoc["tau_ref4"])
                tau_over = mu_e2 + 0.5 * (mu_e2 - mu_m)

                sx = sec = sec_hi = sind_strict = sind_a11 = sfix_e = ssc = sfix_c = 0
                rw = ra = aw = wr = ar = unres = c_trials = ptoks = ftoks = eos4 = 0

                for raw, r in zip(orig["cohorts"][tag], sdoc["cohorts"][tag]):
                    ox, osp, ospec, oc = r["outs"]["x"], r["outs"]["split_e"], r["outs"]["split_ec"], r["outs"]["single_c"]
                    vx, _ = grade_pair(raw, ox)
                    vspe, _ = grade_pair(raw, osp)
                    vc, _ = grade_pair(raw, oc)

                    # Two mandatory K=4 short trials (`x` and `split_e`), max 5 tokens each
                    ptoks += min(5, ox["tokens"] + (1 if ox["finished"] else 0))
                    ptoks += min(5, osp["tokens"] + (1 if osp["finished"] else 0))
                    if ox["finished"] and ox["tokens"] <= 4:
                        eos4 += 1
                    if osp["finished"] and osp["tokens"] <= 4:
                        eos4 += 1

                    act, used_ec = select_split80_action(r, tau_mid, tau_over, mode=mode)
                    if used_ec:
                        c_trials += 1
                        ptoks += min(5, ospec["tokens"] + (1 if ospec["finished"] else 0))

                    # Single 48-token full decode for the selected action
                    osel = r["outs"][act]
                    ftoks += osel["tokens"]
                    vec, vec_hi = grade_pair(raw, osel)
                    if vec != vec_hi:
                        unres += 1

                    act_ie_strict = select_independent_e_action(r, act, strict_revert_on_a11=True)
                    act_ie_a11 = select_independent_e_action(r, act, strict_revert_on_a11=False)
                    vie_strict, _ = grade_pair(raw, r["outs"][act_ie_strict])
                    vie_a11, _ = grade_pair(raw, r["outs"][act_ie_a11])

                    vfe = vspe if act == "split_ec" else vec
                    vfc = vc if act == "split_ec" else vx
                    vsc = vc if (r["abx"] and r["ref_c"] > max(tau_mid, r["ref_x"])) else vx

                    sx += vx
                    sec += vec
                    sec_hi += vec_hi
                    sind_strict += vie_strict
                    sind_a11 += vie_a11
                    sfix_e += vfe
                    ssc += vsc
                    sfix_c += vfc

                    if vx == 1 and osel["answered"] and vec == -1:
                        rw += 1
                    if vx == 1 and (not osel["answered"]):
                        ra += 1
                    if (not ox["answered"]) and osel["answered"] and vec == -1:
                        aw += 1
                    if ox["answered"] and vx == -1 and vec == 1:
                        wr += 1
                    if (not ox["answered"]) and vec == 1:
                        ar += 1

                sv = saved_summary["results"][bname][m][key]
                assert sec == sv["EC"], f"EC mismatch on {key} {bname} {m}: {sec} != {sv['EC']}"
                assert sind_a11 == sv["IndE"], f"IndE mismatch on {key} {bname} {m}"
                assert sfix_e == sv["FixE"], f"FixE mismatch on {key} {bname} {m}"
                assert ssc == sv["SingleC"], f"SingleC mismatch on {key} {bname} {m}"
                assert sfix_c == sv["FixC"], f"FixC mismatch on {key} {bname} {m}"

                tot_probe_toks += ptoks
                tot_final_toks += ftoks
                tot_items += 60
                tot_eos4 += eos4
                tot_c_trials += c_trials

                mode_res[bname][m] = {
                    "x0": sx,
                    "EC": sec,
                    "EC_hi": sec_hi,
                    "IndE_strict": sind_strict,
                    "IndE_a11_keep": sind_a11,
                    "FixE": sfix_e,
                    "SingleC": ssc,
                    "FixC": sfix_c,
                    "RW": rw,
                    "RA": ra,
                    "AW": aw,
                    "WR": wr,
                    "AR": ar,
                    "unresolved": unres,
                    "joint_ec_trials": c_trials,
                    "avg_trial_tokens": round(ptoks / 60.0, 2),
                    "avg_final_decode_tokens": round(ftoks / 60.0, 2),
                }

        mode_res["cost_1200_items"] = {
            "total_joint_ec_trials": tot_c_trials,
            "joint_ec_trial_rate_pct": round(100.0 * tot_c_trials / tot_items, 1),
            "avg_trial_tokens_per_item": round(tot_probe_toks / tot_items, 2),
            "avg_final_decode_tokens_per_item": round(tot_final_toks / tot_items, 2),
            "trial_eos_within_4_tokens_pct": round(100.0 * tot_eos4 / (2.0 * tot_items), 1),
        }
        audit["modes"][key] = mode_res

    if summary_out is not None:
        summary_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(
        f"[VERIFIED] All 20x2={40} cells & controls match pareto_split80_summary.json 100%! "
        f"ballots={len(cache)} avg_trial_toks={audit['modes']['Split80_K4_PoE']['cost_1200_items']['avg_trial_tokens_per_item']} "
        f"eos<=4={audit['modes']['Split80_K4_PoE']['cost_1200_items']['trial_eos_within_4_tokens_pct']}%",
        flush=True,
    )


@torch.no_grad()
def run_live_single_decode(model_name: str, workspace_root: Path, source_dir: Path, out_path: Path, mode: str = "poe", smoke: bool = False):
    """Live GPU execution: K=4 short prefix trials -> action selection -> single 48-token greedy decode."""
    sys.path[:0] = [
        str(Path(__file__).resolve().parent),
        str(workspace_root / "Iteration_03/results/2026-12-17_pcr_das_gemini"),
        "/tmp/ep_das_4gpu_20261216_round3",
        "/tmp/ep_das_4gpu_20261216_round2",
        str(source_dir),
        str(workspace_root / "Iteration_03/results/unitgap_52c0159_20261216_1957/code"),
        str(workspace_root / "Iteration_03/discussion/work_queue/2026-12-16_plan1_gpt_review_evidence"),
        str(workspace_root / "Iteration_03/code/scripts"),
        str(workspace_root / "Iteration_01/code/select"),
        str(workspace_root / "Iteration_01/code"),
        str(workspace_root / "Iteration_01/code/scripts"),
    ]
    import numpy as np
    import probe_split80_pure as sp
    import run_pcr_das as pcr
    import run_round2 as r2
    from core import qa_factorial_das as fd
    from core import qa_prompt_das as pd
    from core.readout import rule_abstains

    gpt_out = workspace_root / "Iteration_03/results/unitgap_52c0159_20261216_1957"
    bundle, doc, cfg, ident, old_e, _, c_ck, train_qs, _ = r2.load_model_and_artifacts(model_name, source_dir, gpt_out)
    bs = 8 if "27b" in model_name else 16
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]
    stops = pd.stop_ids(bundle)
    full_e = float(cfg["e_strength"]) * float(old_e["gap"])
    full_c = -float(cfg["c_strength"]) * float(c_ck["gap"])

    cal = sp.calibrate_pure80_all(bundle, model_name, ident, old_e, c_ck, train_qs, bs)
    resp_L = cal["resp_L"]
    tau_mid = cal["tau_ref4"]
    tau_over = cal["mu_ref_e2"] + 0.5 * (cal["mu_ref_e2"] - cal["mu_ref_m"])

    out_groups = {}
    for tag, _ in BANKS:
        if smoke and tag != "tq":
            continue
        rows = doc["cohorts"][tag][:4] if smoke else doc["cohorts"][tag]
        qs = [r["question"] for r in rows]
        n_r = len(rows)

        # Step 1: Pure 80-item prefill prior reading at L_E
        ue_q = sp.read_prefill_last_unit(bundle, qs, sys_x, tmpl, cal["le"], bs)
        raw_e = (ue_q @ cal["w_pre"] - cal["mu_pre_lo"]) / max(cal["mu_pre_hi"] - cal["mu_pre_lo"], 1e-6)
        lam_e80 = np.clip(raw_e, 0.0, 1.0)
        pre_over_mid = (ue_q @ cal["w_pre"]) >= (0.5 * (cal["mu_pre_lo"] + cal["mu_pre_hi"]))

        zeros = [0.0] * n_r
        body_full = [full_e] * n_r
        last_lam = (lam_e80 * full_e).tolist()

        # Step 2: K=4 short trials (`max_gen=5`) for `x` and `SplitE`
        rx4 = sp.rollout_split(bundle, qs, sys_x, tmpl, resp_L, 4, old_e, zeros, zeros, None, None, bs, True, 5)
        rsp4 = sp.rollout_split(bundle, qs, sys_x, tmpl, resp_L, 4, old_e, body_full, last_lam, None, None, bs, True, 5)
        f_pos, dx_sp, de_sp = pcr.branch_margins(rx4, rsp4, stops, k_tok=4)
        abx = ((rx4["u1"] @ cal["w_s2"]) >= cal["tau_s2_2m"]) | rx4["stop1"]
        ab_sp = ((rsp4["u1"] @ cal["w_s2"]) >= cal["tau_s2_2m"]) | rsp4["stop1"]
        ref_x = rx4["z4"] @ cal["w_ref4"]
        ref_sp = rsp4["z4"] @ cal["w_ref4"]

        # Step 3: Conditional K=4 short trial for `SplitEC` ONLY on abstention-unlock items
        ec_idx = [i for i in range(n_r) if ab_sp[i] and (abx[i] or pre_over_mid[i])]
        ref_spec_map = {}
        if ec_idx:
            sub_qs = [qs[i] for i in ec_idx]
            sub_b = [full_e] * len(ec_idx)
            sub_l = [last_lam[i] for i in ec_idx]
            sub_c = [full_c] * len(ec_idx)
            rspec4 = sp.rollout_split(bundle, sub_qs, sys_x, tmpl, resp_L, 4, old_e, sub_b, sub_l, c_ck, sub_c, bs, False, 5)
            for j, idx_orig in enumerate(ec_idx):
                ref_spec_map[idx_orig] = float((rspec4["z4"][j] @ cal["w_ref4"]))

        # Step 4: Select the single winning action per question BEFORE full decoding
        actions = []
        b_final, l_final, c_final = [], [], []
        for i in range(n_r):
            rec = {
                "abx": bool(abx[i]),
                "ab_sp": bool(ab_sp[i]),
                "pre_over_mid": bool(pre_over_mid[i]),
                "f_pos": int(f_pos[i]),
                "dx": float(dx_sp[i]),
                "de_sp": float(de_sp[i]),
                "ref_x": float(ref_x[i]),
                "ref_sp": float(ref_sp[i]),
                "ref_spec": ref_spec_map.get(i, -1e9),
            }
            act, _ = select_split80_action(rec, tau_mid, tau_over, mode=mode)
            actions.append(act)
            if act == "x":
                b_final.append(0.0)
                l_final.append(0.0)
                c_final.append(0.0)
            elif act == "split_e":
                b_final.append(full_e)
                l_final.append(last_lam[i])
                c_final.append(0.0)
            else:
                b_final.append(full_e)
                l_final.append(last_lam[i])
                c_final.append(full_c)

        # Step 5: Perform AT MOST ONE 48-token full greedy decode per question!
        final_outs = []
        for st in range(0, n_r, bs):
            chunk = qs[st : st + bs]
            prs = [pd.render_prompt(bundle, sys_x, tmpl, q) for q in chunk]
            inp = bundle.encode([pr["prefix_text"] for pr in prs])
            mask = fd._prefill_mask(inp, prs, "prompt")
            last_m = torch.zeros_like(mask)
            last_m[:, -1] = True
            body_m = mask & ~last_m

            b_sl = torch.tensor(b_final[st : st + len(chunk)], dtype=torch.float32)
            l_sl = torch.tensor(l_final[st : st + len(chunk)], dtype=torch.float32)
            c_sl = torch.tensor(c_final[st : st + len(chunk)], dtype=torch.float32)

            with ExitStack() as stack:
                if b_sl.ne(0).any():
                    stack.enter_context(pd.clamp(bundle, int(old_e["layer"]), fd.ShiftHook(old_e["w"], amounts=b_sl, mask=body_m, decode_all=False, record=False)))
                if l_sl.ne(0).any():
                    stack.enter_context(pd.clamp(bundle, int(old_e["layer"]), fd.ShiftHook(old_e["w"], amounts=l_sl, mask=last_m, decode_all=False, record=False)))
                if c_sl.ne(0).any():
                    stack.enter_context(pd.clamp(bundle, int(c_ck["layer"]), fd.ShiftHook(c_ck["w"], amounts=c_sl, mask=mask, decode_all=False, record=False)))
                _, toks = pd.greedy_generate(bundle, inp, 48)

            for i_rel, row_tok in enumerate(toks[:, mask.shape[1] :]):
                ids, ended, _ = pd._cut_new_tokens(row_tok, stops)
                txt = bundle.tokenizer.decode(ids, skip_special_tokens=True).strip()
                final_outs.append(
                    {
                        "id": rows[st + i_rel]["id"],
                        "action": actions[st + i_rel],
                        "text": txt,
                        "answered": int(bool(txt) and not rule_abstains(txt)),
                        "tokens": len(ids),
                        "finished": bool(ended),
                    }
                )
        out_groups[tag] = final_outs

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"model": model_name, "mode": mode, "smoke": smoke, "cohorts": out_groups}, indent=2) + "\n", encoding="utf-8")
    print(f"[SINGLE-DECODE DONE] {model_name} mode={mode} saved to {out_path}", flush=True)


if __name__ == "__main__":
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-against-probe", action="store_true")
    ap.add_argument("--workspace", type=Path, default=Path("/workspace/Truth_Decoupling"))
    ap.add_argument(
        "--probe-dir",
        type=Path,
        default=Path("/workspace/Truth_Decoupling/Iteration_03/results/2026-12-17_split80_and_pareto_gemini"),
    )
    ap.add_argument("--source", type=Path, default=Path("/tmp/ep_das_4gpu_20261216"))
    ap.add_argument("--summary-out", type=Path, default=None)
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--mode", choices=("poe", "lattice"), default="poe")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("/tmp/split80_single_decode_out.json"))
    args = ap.parse_args()

    if args.verify_against_probe:
        verify_against_probe(args.workspace, args.probe_dir, args.source, args.summary_out)
    else:
        if not args.model:
            raise SystemExit("--model required unless --verify-against-probe is set")
        run_live_single_decode(args.model, args.workspace, args.source, args.out, mode=args.mode, smoke=args.smoke)
