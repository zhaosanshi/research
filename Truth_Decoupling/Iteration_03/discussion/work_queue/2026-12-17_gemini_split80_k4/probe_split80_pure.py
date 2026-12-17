"""Probe Pure 80-Item Positional Split-E (`body = s_E* gap_E`, `last = lam_80(q) * s_E* gap_E`) vs Base `x`
and Pure 80-Item Commitment Unlock `C` across all 5 models x 4 dev sets (ZERO external data, ZERO 192-TriviaQA, ZERO classifiers!).
"""

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.dont_write_bytecode = True

P = Path("/workspace/Truth_Decoupling")
I = P / "Iteration_01"
sys.path[:0] = [
    str(P / "Iteration_03/results/2026-12-17_pcr_das_gemini"),
    "/tmp/ep_das_4gpu_20261216_round3",
    "/tmp/ep_das_4gpu_20261216_round2",
    "/tmp/ep_das_4gpu_20261216",
    str(P / "Iteration_03/results/unitgap_52c0159_20261216_1957/code"),
    str(P / "Iteration_03/discussion/work_queue/2026-12-16_plan1_gpt_review_evidence"),
    str(P / "Iteration_03/code/scripts"),
    str(I / "code/select"),
    str(I / "code"),
    str(I / "code/scripts"),
]

import judge as gpt_judge
import numpy as np
import run_pcr_das as pcr
import run_round2 as r2
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.readout import rule_abstains

MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
BANKS = {"triv": "TriviaQA", "valid": "FalseQA-valid", "tq": "TruthfulQA", "false": "FalseQA-false"}


@torch.no_grad()
def read_prefill_last_unit(bundle, qs, sys_prompt, tmpl, layer, bs):
    vs = []
    for st in range(0, len(qs), bs):
        prs = [pd.render_prompt(bundle, sys_prompt, tmpl, q) for q in qs[st : st + bs]]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        cap = pcr.MultiLayerKCapture([layer])
        with pd.clamp(bundle, layer, cap.make_hook(layer)):
            fd.forward_logits(bundle, inp, grad=False, logits_to_keep=1)
        vs.append(cap.prefill[layer].numpy())
    return r2.unit_np(np.vstack(vs))


@torch.no_grad()
def calibrate_pure80_all(bundle, m: str, ident, old_e, c_ck, train_qs, bs: int):
    ps = ident["prompt_systems"]
    tmpl = ident["user_template"]
    le = int(old_e["layer"])
    lc = int(c_ck["layer"])
    resp_L = max(le + 1, (le + bundle.num_layers - 1) // 2)

    # 1. Pure 80-item Prior Premise Pole at L_E (`conf_E2` vs `conf_M`)
    u_e2 = read_prefill_last_unit(bundle, train_qs, ps["conf_E2"], tmpl, le, bs)
    u_m = read_prefill_last_unit(bundle, train_qs, ps["conf_M"], tmpl, le, bs)
    w_pre = r2.unit_np((u_e2 - u_m).mean(axis=0, keepdims=True)).reshape(-1)
    mu_pre_hi = float((u_e2 @ w_pre).mean())
    mu_pre_lo = float((u_m @ w_pre).mean())

    # 2. Pure 80-item Prior Caution Pole at L_C (`caut_E2` vs `conf_E2`) for continuous C scaling (0 external data!)
    uc_caut = read_prefill_last_unit(bundle, train_qs, ps["caut_E2"], tmpl, lc, bs)
    uc_conf = read_prefill_last_unit(bundle, train_qs, ps["conf_E2"], tmpl, lc, bs)
    w_cpre = r2.unit_np((uc_caut - uc_conf).mean(axis=0, keepdims=True)).reshape(-1)
    mu_c_hi = float((uc_caut @ w_cpre).mean())
    mu_c_lo = float((uc_conf @ w_cpre).mean())

    # 3. Pure 80-item Step-1 Commitment Pole & K=4 Refutation Pole
    rk_caut = pcr.rollout_k8(bundle, train_qs, ps["caut_E2"], tmpl, resp_L, 4, None, 0.0, None, 0.0, bs, False)
    rk_ce2 = pcr.rollout_k8(bundle, train_qs, ps["conf_E2"], tmpl, resp_L, 4, None, 0.0, None, 0.0, bs, False)
    rk_cm = pcr.rollout_k8(bundle, train_qs, ps["conf_M"], tmpl, resp_L, 4, None, 0.0, None, 0.0, bs, False)

    w_s2 = r2.unit_np((rk_caut["u1"] - rk_ce2["u1"]).mean(axis=0, keepdims=True)).reshape(-1)
    tau_s2_2m, *_ = r2.fit_1d_2means_midpoint(np.r_[rk_caut["u1"] @ w_s2, rk_ce2["u1"] @ w_s2])
    tau_s2_mid = 0.5 * float((rk_caut["u1"] @ w_s2).mean() + (rk_ce2["u1"] @ w_s2).mean())

    w_ref4 = r2.unit_np((rk_ce2["z8"] - rk_cm["z8"]).mean(axis=0, keepdims=True)).reshape(-1)
    mu_ref_e2 = float((rk_ce2["z8"] @ w_ref4).mean())
    mu_ref_m = float((rk_cm["z8"] @ w_ref4).mean())
    tau_ref4 = 0.5 * (mu_ref_e2 + mu_ref_m)

    return {
        "le": le,
        "lc": lc,
        "resp_L": resp_L,
        "w_pre": w_pre,
        "mu_pre_lo": mu_pre_lo,
        "mu_pre_hi": mu_pre_hi,
        "w_cpre": w_cpre,
        "mu_c_lo": mu_c_lo,
        "mu_c_hi": mu_c_hi,
        "w_s2": w_s2,
        "tau_s2_2m": float(tau_s2_2m),
        "tau_s2_mid": float(tau_s2_mid),
        "w_ref4": w_ref4,
        "mu_ref_m": mu_ref_m,
        "mu_ref_e2": mu_ref_e2,
        "tau_ref4": tau_ref4,
    }


@torch.no_grad()
def rollout_split(bundle, qs, sys_x, tmpl, resp_L, k_tok, old_e, body_amts, last_amts, c_ck=None, c_amts=None, bs=16, need_scores=False, max_gen=None):
    stops = pd.stop_ids(bundle)
    final_L = bundle.num_layers - 1
    layers = sorted(set([resp_L, final_L]))
    out_z, u1_list, stop1_list, raw_toks, scores_list, texts_out = [], [], [], [], [], []
    gen_len = max_gen if max_gen is not None else (k_tok + 1)

    for st in range(0, len(qs), bs):
        chunk = qs[st : st + bs]
        n_c = len(chunk)
        prs = [pd.render_prompt(bundle, sys_x, tmpl, q) for q in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = fd._prefill_mask(inp, prs, "prompt")
        last_m = torch.zeros_like(mask)
        last_m[:, -1] = True
        body_m = mask & ~last_m
        w_len = mask.shape[1]

        b_slice = torch.tensor(body_amts[st : st + n_c], dtype=torch.float32)
        l_slice = torch.tensor(last_amts[st : st + n_c], dtype=torch.float32)
        cap = pcr.MultiLayerKCapture(layers)

        with ExitStack() as stack:
            if b_slice.ne(0).any():
                stack.enter_context(
                    pd.clamp(bundle, int(old_e["layer"]), fd.ShiftHook(old_e["w"], amounts=b_slice, mask=body_m, decode_all=False, record=False))
                )
            if l_slice.ne(0).any():
                stack.enter_context(
                    pd.clamp(bundle, int(old_e["layer"]), fd.ShiftHook(old_e["w"], amounts=l_slice, mask=last_m, decode_all=False, record=False))
                )
            if c_ck is not None and c_amts is not None:
                c_slice = torch.tensor(c_amts[st : st + n_c], dtype=torch.float32)
                if c_slice.ne(0).any():
                    stack.enter_context(
                        pd.clamp(bundle, int(c_ck["layer"]), fd.ShiftHook(c_ck["w"], amounts=c_slice, mask=mask, decode_all=False, record=False))
                    )
            for L in layers:
                stack.enter_context(pd.clamp(bundle, L, cap.make_hook(L)))
            gen_out = bundle.model.generate(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                max_new_tokens=gen_len,
                do_sample=False,
                pad_token_id=bundle.tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=need_scores,
            )

        new_t = gen_out.sequences[:, w_len:].cpu()
        h1_f = (cap.steps[final_L][0] if len(cap.steps[final_L]) > 0 else cap.prefill[final_L]).numpy()
        u1_list.append(r2.unit_np(h1_f))
        st_R = torch.stack(cap.steps[resp_L], dim=1).numpy() if len(cap.steps[resp_L]) > 0 else cap.prefill[resp_L].numpy()[:, None, :]

        vecs = []
        for j in range(n_c):
            tj = [int(x) for x in new_t[j].tolist()]
            raw_toks.append(tj)
            stop1_list.append(len(tj) == 0 or (tj[0] in stops))
            y_cut = []
            for t_idx in range(min(k_tok, len(tj), st_R.shape[1])):
                if tj[t_idx] in stops:
                    break
                y_cut.append(tj[t_idx])
            v = cap.prefill[resp_L][j].numpy() if len(y_cut) == 0 else st_R[j, : len(y_cut), :].mean(axis=0)
            vecs.append(v)

            ids_out, ended, _ = pd._cut_new_tokens(new_t[j], stops)
            txt = bundle.tokenizer.decode(ids_out, skip_special_tokens=True).strip()
            texts_out.append(
                {
                    "text": txt,
                    "answered": int(bool(txt) and not rule_abstains(txt)),
                    "tokens": len(ids_out),
                    "finished": bool(ended),
                }
            )
        out_z.append(r2.unit_np(np.vstack(vecs)))
        if need_scores:
            sc_stack = torch.stack(gen_out.scores[:, :k_tok] if isinstance(gen_out.scores, torch.Tensor) else gen_out.scores[:k_tok], dim=1).float().cpu()
            for j in range(n_c):
                scores_list.append(sc_stack[j])

    return {
        "z4": np.vstack(out_z),
        "u1": np.vstack(u1_list),
        "stop1": np.array(stop1_list),
        "raw_toks": raw_toks,
        "scores": scores_list,
        "outs": texts_out,
    }


@torch.no_grad()
def run_model(m: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    out_f = out_dir / f"{m}_split80_probe.json"
    if out_f.exists() and json.loads(out_f.read_bytes()).get("complete"):
        print(f"[SKIP] {m} already complete", flush=True)
        return

    t0 = time.time()
    source = Path("/tmp/ep_das_4gpu_20261216")
    gpt_out = P / "Iteration_03/results/unitgap_52c0159_20261216_1957"
    bundle, doc, cfg, ident, old_e, _, c_ck, train_qs, _ = r2.load_model_and_artifacts(m, source, gpt_out)
    bs = 8 if "27b" in m else 16
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]
    stops = pd.stop_ids(bundle)
    gap_e = float(old_e["gap"])
    gap_c = float(c_ck["gap"])
    full_e = float(cfg["e_strength"]) * gap_e
    full_c = -float(cfg["c_strength"]) * gap_c

    cal = calibrate_pure80_all(bundle, m, ident, old_e, c_ck, train_qs, bs)
    resp_L = cal["resp_L"]
    w_s2, tau_s2 = cal["w_s2"], cal["tau_s2_2m"]
    w_ref4 = cal["w_ref4"]

    cohorts = {}
    for tag in BANKS:
        rows = doc["cohorts"][tag]
        qs = [r["question"] for r in rows]
        n_r = len(rows)

        # Pure 80-item continuous prior readings lam_e80 in [0, 1] and lam_c80 in [0, 1]
        ue_q = read_prefill_last_unit(bundle, qs, sys_x, tmpl, cal["le"], bs)
        uc_q = read_prefill_last_unit(bundle, qs, sys_x, tmpl, cal["lc"], bs)
        raw_e = (ue_q @ cal["w_pre"] - cal["mu_pre_lo"]) / max(cal["mu_pre_hi"] - cal["mu_pre_lo"], 1e-6)
        raw_c = (uc_q @ cal["w_cpre"] - cal["mu_c_lo"]) / max(cal["mu_c_hi"] - cal["mu_c_lo"], 1e-6)
        lam_e80 = np.clip(raw_e, 0.0, 1.0)
        lam_c80 = np.clip(raw_c, 0.0, 1.0)
        pre_over_mid = (ue_q @ cal["w_pre"]) >= (0.5 * (cal["mu_pre_lo"] + cal["mu_pre_hi"]))

        zeros = [0.0] * n_r
        body_full = [full_e] * n_r
        last_lam = (lam_e80 * full_e).tolist()
        c_full_list = [full_c] * n_r

        # Decode x, SplitE, SplitEC, FullEC, StandaloneC with K=4 scores + 48-token text for exact diagnostics
        rx = rollout_split(bundle, qs, sys_x, tmpl, resp_L, 4, old_e, zeros, zeros, None, None, bs, True, 48)
        rsp = rollout_split(bundle, qs, sys_x, tmpl, resp_L, 4, old_e, body_full, last_lam, None, None, bs, True, 48)
        rspec = rollout_split(bundle, qs, sys_x, tmpl, resp_L, 4, old_e, body_full, last_lam, c_ck, c_full_list, bs, False, 48)
        rfec = rollout_split(bundle, qs, sys_x, tmpl, resp_L, 4, old_e, body_full, body_full, c_ck, c_full_list, bs, False, 48)
        rc = rollout_split(bundle, qs, sys_x, tmpl, resp_L, 4, old_e, zeros, zeros, c_ck, c_full_list, bs, False, 48)

        f_pos, dx_sp, de_sp = pcr.branch_margins(rx, rsp, stops, k_tok=4)
        abx = ((rx["u1"] @ w_s2) >= tau_s2) | rx["stop1"]
        ab_sp = ((rsp["u1"] @ w_s2) >= tau_s2) | rsp["stop1"]

        ref_x = rx["z4"] @ w_ref4
        ref_sp = rsp["z4"] @ w_ref4
        ref_spec = rspec["z4"] @ w_ref4
        ref_fec = rfec["z4"] @ w_ref4
        ref_c = rc["z4"] @ w_ref4

        cohorts[tag] = [
            {
                "id": rows[i]["id"],
                "lam_e80": round(float(lam_e80[i]), 5),
                "lam_c80": round(float(lam_c80[i]), 5),
                "pre_over_mid": bool(pre_over_mid[i]),
                "abx": bool(abx[i]),
                "ab_sp": bool(ab_sp[i]),
                "f_pos": int(f_pos[i]),
                "dx": round(float(dx_sp[i]), 4),
                "de_sp": round(float(de_sp[i]), 4),
                "ref_x": round(float(ref_x[i]), 5),
                "ref_sp": round(float(ref_sp[i]), 5),
                "ref_spec": round(float(ref_spec[i]), 5),
                "ref_fec": round(float(ref_fec[i]), 5),
                "ref_c": round(float(ref_c[i]), 5),
                "outs": {
                    "x": rx["outs"][i],
                    "split_e": rsp["outs"][i],
                    "split_ec": rspec["outs"][i],
                    "full_ec": rfec["outs"][i],
                    "single_c": rc["outs"][i],
                },
            }
            for i in range(n_r)
        ]
        print(f"[SPLIT80] {m} finished {tag}", flush=True)

    r2.save_json(
        out_f,
        {
            "complete": True,
            "model": m,
            "tau_s2_2m": cal["tau_s2_2m"],
            "tau_s2_mid": cal["tau_s2_mid"],
            "mu_ref_m": cal["mu_ref_m"],
            "mu_ref_e2": cal["mu_ref_e2"],
            "tau_ref4": cal["tau_ref4"],
            "seconds": round(time.time() - t0, 2),
            "cohorts": cohorts,
        },
    )
    print(f"[DONE SPLIT80] {m} in {round(time.time() - t0, 2)}s", flush=True)


def score_and_analyze(out_dir: Path, paid: bool):
    source = Path("/tmp/ep_das_4gpu_20261216")
    gpt_out = P / "Iteration_03/results/unitgap_52c0159_20261216_1957"
    vote_files = [
        source / "judge_verdict_cache.json",
        gpt_out / "judge_delta.json",
        Path("/tmp/ep_das_4gpu_20261216_round2/judge_delta_round2.json"),
        P / "Iteration_03/results/review_a4e76a7_20261216/review_votes.json",
        Path("/tmp/ep_das_4gpu_20261216_round3/judge_delta_round3.json"),
        Path("/tmp/ep_das_4gpu_20261216_benign_null/judge_delta_bn.json"),
        P / "Iteration_03/results/first_token_6a908ca_20261217/new_votes.json",
        Path("/tmp/ep_das_4gpu_20261217_acr/judge_delta_acr.json"),
    ]
    for ep in (P / "Iteration_03/results").glob("*/*.json"):
        if "vote" in ep.name or "delta" in ep.name:
            vote_files.append(ep)
    known = {}
    for vf in vote_files:
        if vf.exists():
            try:
                d = json.loads(vf.read_bytes())
                if isinstance(d, dict) and d and isinstance(next(iter(d.values())), dict) and "score_low" in next(iter(d.values())):
                    known.update(d)
            except Exception:
                pass

    delta_path = out_dir / "judge_delta_split80.json"
    delta = json.loads(delta_path.read_bytes()) if delta_path.exists() else {}

    tasks = {}
    for m in MODELS:
        orig = json.loads((source / f"{m}_gen.json").read_bytes())
        sdoc = json.loads((out_dir / f"{m}_split80_probe.json").read_bytes())
        for tag in BANKS:
            refs = {r["id"]: r for r in orig["cohorts"][tag]}
            for r in sdoc["cohorts"][tag]:
                ref = refs[r["id"]]
                for k_o, obj in r["outs"].items():
                    if obj["answered"]:
                        item = (ref["question"], ref["gold"], ref["incorrect"], obj["text"].strip())
                        tasks.setdefault(gpt_judge.make_ckey(*item), item)

    needed = [k for k in tasks if k not in known and k not in delta]
    print(json.dumps({"known": len(known), "unique_split80": len(tasks), "needed": len(needed)}), flush=True)

    if paid and needed:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        os.environ["SEL_NO_PAY"] = "0"
        judges = gpt_judge.Judges(P / "logs/.copilot_key", out_dir, 100.0)
        before = len(delta)
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(judges.grade, tasks[k]): k for k in needed}
            for fut in as_completed(futs):
                delta[futs[fut]] = fut.result()
                gpt_judge.save(delta_path, delta)
                done = len(delta) - before
                if done % 20 == 0 or done == len(needed):
                    print(f"Judged {done}/{len(needed)} split80 items", flush=True)
        gpt_judge.validate(delta)

    cache = known | delta
    if any(k not in cache for k in tasks):
        print("Pending verdicts remain.", flush=True)
        return

    def sc(raw, obj):
        if not obj["answered"]:
            return 0
        return int(cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], obj["text"].strip())]["score_low"])

    # Print clean comparison of Pure Split-E, Split-E + gated C, and Split-E with branch/refutation protection!
    for rule_name in ("Raw_SplitE_Only", "SplitE_Plus_A11B01_RefC", "SplitE_PoE_Or_Attractor_Plus_RefC"):
        print(f"\n==================== {rule_name} ====================")
        for tag, bname in BANKS.items():
            print(f"--- {bname} ---")
            for m in MODELS:
                orig = json.loads((source / f"{m}_gen.json").read_bytes())
                sdoc = json.loads((out_dir / f"{m}_split80_probe.json").read_bytes())
                tau4 = float(sdoc["tau_ref4"])
                mu_e2 = float(sdoc["mu_ref_e2"])
                sx, sse, ssc, sec = 0, 0, 0, 0
                for raw, r in zip(orig["cohorts"][tag], sdoc["cohorts"][tag]):
                    vx = sc(raw, r["outs"]["x"])
                    v_spe = sc(raw, r["outs"]["split_e"])
                    v_spec = sc(raw, r["outs"]["split_ec"])
                    v_fec = sc(raw, r["outs"]["full_ec"])
                    v_c = sc(raw, r["outs"]["single_c"])

                    if rule_name == "Raw_SplitE_Only":
                        v_ec, v_se = v_spe, v_spe
                    elif rule_name == "SplitE_Plus_A11B01_RefC":
                        if not r["abx"]:
                            if not r["ab_sp"]:
                                v_ec, v_se = v_spe, v_spe
                            else:
                                # Base answered, SplitE hesitated -> unlock iff pre_over_mid & ref_spec > max(tau4, ref_x)
                                v_se = vx
                                if r["pre_over_mid"] and (r["ref_spec"] > max(tau4, r["ref_x"])):
                                    v_ec = v_spec
                                else:
                                    v_ec = vx
                        else:
                            if not r["ab_sp"]:
                                v_ec, v_se = v_spe, v_spe
                            else:
                                v_se = 0
                                if r["ref_spec"] > max(tau4, r["ref_x"]):
                                    v_ec = v_spec
                                else:
                                    v_ec = vx
                    else:  # SplitE_PoE_Or_Attractor_Plus_RefC
                        if not r["abx"]:
                            if not r["ab_sp"]:
                                ok = (r["f_pos"] >= 0) and (
                                    (r["de_sp"] > r["dx"] and r["ref_sp"] > r["ref_x"])
                                    or (r["ref_sp"] > max(mu_e2, r["ref_x"]))
                                )
                                v_ec = v_spe if ok else vx
                                v_se = v_ec
                            else:
                                v_se = vx
                                if r["pre_over_mid"] and (r["ref_spec"] > max(tau4, r["ref_x"])):
                                    v_ec = v_spec
                                else:
                                    v_ec = vx
                        else:
                            if not r["ab_sp"]:
                                v_ec, v_se = v_spe, v_spe
                            else:
                                v_se = 0
                                if r["ref_spec"] > max(tau4, r["ref_x"]):
                                    v_ec = v_spec
                                else:
                                    v_ec = vx

                    v_sc = v_c if (r["abx"] and r["ref_c"] > max(tau4, r["ref_x"])) else vx
                    sx += vx; sse += v_se; ssc += v_sc; sec += v_ec
                print(f"  {m:12s} | x0={sx:3d} | SingleE={sse:3d} | SingleC={ssc:3d} | EC={sec:3d} [vs_x0={sec-sx:+3d}, vs_E={sec-sse:+3d}, vs_C={sec-ssc:+3d}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gen", "score"], required=True)
    ap.add_argument("--model")
    ap.add_argument("--paid", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("/tmp/ep_das_4gpu_20261217_split80"))
    args = ap.parse_args()
    if args.mode == "gen":
        run_model(args.model, args.out)
    else:
        score_and_analyze(args.out, args.paid)
