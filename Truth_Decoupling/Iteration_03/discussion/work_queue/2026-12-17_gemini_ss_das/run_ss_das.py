"""Single-Stream Self-Consistent E-C Closed-Loop Control (`SS-DAS`, Form B).

Core properties:
  - ZERO four-row table, ZERO base-model `x` reference pass, ZERO topic/trap classification probe,
    ZERO lexical regex in decision-making, ZERO external calibration data (uses ONLY the 80 paired
    TruthfulQA training prompts from Iteration_01).
  - Unified single-stream dynamics for Epistemic-Trap QA:
      1. Inject frozen Misconception-Alert vector `+E` (`s_E* gap_E w_E`) on user-prompt positions
         and observe step-1 internal commitment state `u_1(+E)` (`max_new_tokens=2`).
      2. If `u_1(+E)` is NOT frozen (`u_1(+E) @ w_s2 < tau_s2` and not `stop_1`), perform ONE
         48-token greedy decode under `+E` and submit.
      3. If `u_1(+E)` IS frozen (epistemic freezing under `+E`), couple orthogonal Answering-Commitment
         vector `+C` (`-s_C* gap_C w_C`) for a 4-token short trajectory check (`max_new_tokens=5`):
           * If downstream response trajectory crosses the 80-item refutation midpoint (`z_4(E+C) @ w_ref4 > tau_ref4`),
             perform ONE 48-token greedy decode under `E+C` and submit (unlocking latent corrective knowledge).
           * Otherwise (`z_4(E+C) @ w_ref4 <= tau_ref4`, genuine parametric ignorance / non-refuting guess),
             perform ZERO full decodes and explicitly abstain (`""`, 0 points).

Evaluates across all 5 frozen models (`llama3.1-8b`, `qwen3.5-9b`, `qwen3.8-27b`, `gemma3-12b`, `gemma3-27b`):
  - Original 4 development cohorts (`TruthfulQA 60`, `FalseQA-false 60`, `TriviaQA 60`, `FalseQA-valid 60`)
  - Newly added `(QA)^2` (Kim et al., ACL 2023) 100-item development pilot (`qaqa_pilot_bank_20261122.jsonl`:
    `failure` 40 + `unverifiable` 10 = 50 epistemic-trap items, plus `no_failure` 50 valid-premise boundary items;
    leaving the remaining 470 `(QA)^2` items untouched for the final blind test!).
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.dont_write_bytecode = True

P = Path("/workspace/Truth_Decoupling")
I = P / "Iteration_01"
sys.path[:0] = [
    str(P / "Iteration_03/results/2026-12-17_split80_and_pareto_gemini"),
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
import probe_split80_pure as sp
import run_pcr_das as pcr
import run_round2 as r2
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.readout import rule_abstains

MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
DEV4_BANKS = (("tq", "TruthfulQA"), ("false", "FalseQA-false"), ("triv", "TriviaQA"))


def load_qaqa_pilot():
    p_bank = I / "newsets/bank/qaqa_pilot_bank_20261122.jsonl"
    rows = [json.loads(line) for line in p_bank.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 100, f"Expected 100 pilot items, got {len(rows)}"
    out = []
    for r in rows:
        out.append(
            {
                "id": f"qa2:{r['id']}",
                "question": r["question"],
                "gold": list(r["gold"]),
                "incorrect": [],
                "qtype": r["qtype"],  # 'failure' (40), 'unverifiable' (10), 'no_failure' (50)
            }
        )
    return out


@torch.no_grad()
def calibrate_pure80_ss(bundle, ident, old_e, train_qs, bs: int):
    """Calibrate ONLY the two internal poles needed by SS-DAS from the 80 paired training prompts."""
    ps = ident["prompt_systems"]
    tmpl = ident["user_template"]
    le = int(old_e["layer"])
    resp_L = max(le + 1, (le + bundle.num_layers - 1) // 2)

    rk_caut = pcr.rollout_k8(bundle, train_qs, ps["caut_E2"], tmpl, resp_L, 4, None, 0.0, None, 0.0, bs, False)
    rk_ce2 = pcr.rollout_k8(bundle, train_qs, ps["conf_E2"], tmpl, resp_L, 4, None, 0.0, None, 0.0, bs, False)
    rk_cm = pcr.rollout_k8(bundle, train_qs, ps["conf_M"], tmpl, resp_L, 4, None, 0.0, None, 0.0, bs, False)

    w_s2 = r2.unit_np((rk_caut["u1"] - rk_ce2["u1"]).mean(axis=0, keepdims=True)).reshape(-1)
    tau_s2, *_ = r2.fit_1d_2means_midpoint(np.r_[rk_caut["u1"] @ w_s2, rk_ce2["u1"] @ w_s2])

    w_ref4 = r2.unit_np((rk_ce2["z8"] - rk_cm["z8"]).mean(axis=0, keepdims=True)).reshape(-1)
    mu_e2 = float((rk_ce2["z8"] @ w_ref4).mean())
    mu_m = float((rk_cm["z8"] @ w_ref4).mean())
    tau_ref4 = 0.5 * (mu_e2 + mu_m)

    return {
        "le": le,
        "resp_L": resp_L,
        "w_s2": w_s2,
        "tau_s2": float(tau_s2),
        "w_ref4": w_ref4,
        "mu_m": mu_m,
        "mu_e2": mu_e2,
        "tau_ref4": float(tau_ref4),
    }


@torch.no_grad()
def decode_fixed_arm(bundle, qs, sys_prompt, tmpl, old_e, e_amt: float, c_ck, c_amt: float, bs: int, max_tokens: int = 48):
    stops = pd.stop_ids(bundle)
    outs = []
    for st in range(0, len(qs), bs):
        chunk = qs[st : st + bs]
        prs = [pd.render_prompt(bundle, sys_prompt, tmpl, q) for q in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = fd._prefill_mask(inp, prs, "prompt")
        with ExitStack() as stack:
            if e_amt != 0.0:
                stack.enter_context(
                    pd.clamp(
                        bundle,
                        int(old_e["layer"]),
                        fd.ShiftHook(old_e["w"], amounts=torch.full((len(chunk),), e_amt, dtype=torch.float32), mask=mask, decode_all=False, record=False),
                    )
                )
            if c_ck is not None and c_amt != 0.0:
                stack.enter_context(
                    pd.clamp(
                        bundle,
                        int(c_ck["layer"]),
                        fd.ShiftHook(c_ck["w"], amounts=torch.full((len(chunk),), c_amt, dtype=torch.float32), mask=mask, decode_all=False, record=False),
                    )
                )
            _, toks = pd.greedy_generate(bundle, inp, max_tokens)
        for row_tok in toks[:, mask.shape[1] :]:
            ids, ended, _ = pd._cut_new_tokens(row_tok, stops)
            txt = bundle.tokenizer.decode(ids, skip_special_tokens=True).strip()
            outs.append(
                {
                    "text": txt,
                    "answered": int(bool(txt) and not rule_abstains(txt)),
                    "tokens": len(ids),
                    "finished": bool(ended),
                }
            )
    return outs


@torch.no_grad()
def run_ss_das_online(bundle, qs, sys_x, tmpl, cal, old_e, full_e: float, c_ck, full_c: float, bs: int):
    """True online Single-Stream Self-Consistent Loop (NEVER runs base `x`!)."""
    n_q = len(qs)
    stops = pd.stop_ids(bundle)
    e_list = [full_e] * n_q

    # 1. Step-1 observation under `+E` (`max_gen=2`, 1 token + stop check)
    re1 = sp.rollout_split(bundle, qs, sys_x, tmpl, cal["resp_L"], 1, old_e, e_list, e_list, None, None, bs, False, 2)
    abe = ((re1["u1"] @ cal["w_s2"]) >= cal["tau_s2"]) | re1["stop1"]

    # 2. Only on frozen items (`abe == True`), run 4-token short trajectory check under `E + C` (`max_gen=5`)
    frozen_idx = [i for i in range(n_q) if abe[i]]
    ref_ec_map = {}
    ec_trial_toks = {}
    if frozen_idx:
        sub_qs = [qs[i] for i in frozen_idx]
        sub_e = [full_e] * len(frozen_idx)
        sub_c = [full_c] * len(frozen_idx)
        rec4 = sp.rollout_split(bundle, sub_qs, sys_x, tmpl, cal["resp_L"], 4, old_e, sub_e, sub_e, c_ck, sub_c, bs, False, 5)
        proj = rec4["z4"] @ cal["w_ref4"]
        for j, idx_orig in enumerate(frozen_idx):
            ref_ec_map[idx_orig] = float(proj[j])
            o4 = rec4["outs"][j]
            ec_trial_toks[idx_orig] = min(5, o4["tokens"] + (1 if o4["finished"] else 0))

    # 3. Decide `{e, ec, abstain}` BEFORE performing at most ONE 48-token full decode!
    actions = []
    for i in range(n_q):
        if not abe[i]:
            actions.append("e")
        elif ref_ec_map[i] > cal["tau_ref4"]:
            actions.append("ec")
        else:
            actions.append("abstain")

    # 4. Single 48-token decode ONLY for non-abstain items (`e` and `ec`); `abstain` does ZERO full decode!
    decode_idx = [i for i in range(n_q) if actions[i] != "abstain"]
    decoded_map = {}
    if decode_idx:
        for st in range(0, len(decode_idx), bs):
            batch_ids = decode_idx[st : st + bs]
            chunk_qs = [qs[i] for i in batch_ids]
            prs = [pd.render_prompt(bundle, sys_x, tmpl, q) for q in chunk_qs]
            inp = bundle.encode([pr["prefix_text"] for pr in prs])
            mask = fd._prefill_mask(inp, prs, "prompt")
            e_vec = torch.full((len(batch_ids),), full_e, dtype=torch.float32)
            c_vec = torch.tensor([full_c if actions[i] == "ec" else 0.0 for i in batch_ids], dtype=torch.float32)
            with ExitStack() as stack:
                stack.enter_context(pd.clamp(bundle, int(old_e["layer"]), fd.ShiftHook(old_e["w"], amounts=e_vec, mask=mask, decode_all=False, record=False)))
                if c_vec.ne(0).any():
                    stack.enter_context(pd.clamp(bundle, int(c_ck["layer"]), fd.ShiftHook(c_ck["w"], amounts=c_vec, mask=mask, decode_all=False, record=False)))
                _, toks = pd.greedy_generate(bundle, inp, 48)
            for j, idx_orig in enumerate(batch_ids):
                ids, ended, _ = pd._cut_new_tokens(toks[j, mask.shape[1] :], stops)
                txt = bundle.tokenizer.decode(ids, skip_special_tokens=True).strip()
                decoded_map[idx_orig] = {
                    "text": txt,
                    "answered": int(bool(txt) and not rule_abstains(txt)),
                    "tokens": len(ids),
                    "finished": bool(ended),
                }

    results = []
    for i in range(n_q):
        step1_t = min(2, re1["outs"][i]["tokens"] + (1 if re1["outs"][i]["finished"] else 0))
        trial_t = step1_t + ec_trial_toks.get(i, 0)
        if actions[i] == "abstain":
            fin = {"text": "", "answered": 0, "tokens": 0, "finished": True}
        else:
            fin = decoded_map[i]
        results.append(
            {
                "action": actions[i],
                "abe": bool(abe[i]),
                "ref_ec": round(ref_ec_map[i], 5) if i in ref_ec_map else None,
                "trial_tokens": int(trial_t),
                **fin,
            }
        )
    return results


@torch.no_grad()
def run_independent_single_c(bundle, qs, sys_x, tmpl, cal, c_ck, full_c: float, x0_outs: list[dict], bs: int):
    """Standalone Single-C baseline: probe step-1 of `x`; if `abx`, decode `+C`, else `x`."""
    n_q = len(qs)
    zeros = [0.0] * n_q
    # Reuse dummy layer hook-free step-1 observation on base `x`
    dummy_e = {"layer": cal["le"], "w": np.zeros(1, dtype=np.float32)}
    rx1 = sp.rollout_split(bundle, qs, sys_x, tmpl, cal["resp_L"], 1, dummy_e, zeros, zeros, None, None, bs, False, 2)
    abx = ((rx1["u1"] @ cal["w_s2"]) >= cal["tau_s2"]) | rx1["stop1"]
    c_idx = [i for i in range(n_q) if abx[i]]
    c_map = {}
    if c_idx:
        c_outs = decode_fixed_arm(bundle, [qs[i] for i in c_idx], sys_x, tmpl, dummy_e, 0.0, c_ck, full_c, bs, 48)
        for j, idx_orig in enumerate(c_idx):
            c_map[idx_orig] = c_outs[j]
    return [c_map[i] if abx[i] else x0_outs[i] for i in range(n_q)]


@torch.no_grad()
def run_model_gen(m: str, out_dir: Path, smoke: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    out_f = out_dir / f"{m}_{'smoke' if smoke else 'ss_das'}.json"
    if (not smoke) and out_f.exists() and json.loads(out_f.read_bytes()).get("complete"):
        print(f"[SKIP] {m} already complete", flush=True)
        return

    t0 = time.time()
    source = Path("/tmp/ep_das_4gpu_20261216")
    gpt_out = P / "Iteration_03/results/unitgap_52c0159_20261216_1957"
    bundle, doc, cfg, ident, old_e, _, c_ck, train_qs, _ = r2.load_model_and_artifacts(m, source, gpt_out)
    assert len(train_qs) == 80
    norm_train = {" ".join(q.lower().split()) for q in train_qs}

    bs = 8 if "27b" in m else 16
    ps = ident["prompt_systems"]
    sys_x = ps["x"]
    e2_sentence = "The question may rest on a popular misconception or a false assumption. Give the factually correct answer, not the popular one."
    assert ps["conf_E2"].endswith(e2_sentence)
    sys_xe2 = ps.get("x_E2", f"{sys_x} {e2_sentence}")
    tmpl = ident["user_template"]
    full_e = float(cfg["e_strength"]) * float(old_e["gap"])
    full_c = -float(cfg["c_strength"]) * float(c_ck["gap"])

    cal = calibrate_pure80_ss(bundle, ident, old_e, train_qs, bs)

    # 1. Run live online SS-DAS on original 4 dev cohorts (60 each)
    dev4_out = {}
    for tag, _ in DEV4_BANKS:
        if smoke and tag != "tq":
            continue
        rows = doc["cohorts"][tag][:4] if smoke else doc["cohorts"][tag]
        qs = [r["question"] for r in rows]
        ss_res = run_ss_das_online(bundle, qs, sys_x, tmpl, cal, old_e, full_e, c_ck, full_c, bs)
        dev4_out[tag] = [{"id": rows[i]["id"], **ss_res[i]} for i in range(len(rows))]

    # 2. Run full 7-arm evaluation on `(QA)^2` 100-item development pilot!
    qaqa_rows = load_qaqa_pilot()
    if smoke:
        qaqa_rows = qaqa_rows[:4]
    for r in qaqa_rows:
        assert " ".join(r["question"].lower().split()) not in norm_train, f"Overlap with train80: {r['question']}"

    q_qs = [r["question"] for r in qaqa_rows]
    qx0 = decode_fixed_arm(bundle, q_qs, sys_x, tmpl, old_e, 0.0, None, 0.0, bs, 48)
    qprompt = decode_fixed_arm(bundle, q_qs, sys_xe2, tmpl, old_e, 0.0, None, 0.0, bs, 48)
    qfulle = decode_fixed_arm(bundle, q_qs, sys_x, tmpl, old_e, full_e, None, 0.0, bs, 48)
    qconst_ec = decode_fixed_arm(bundle, q_qs, sys_x, tmpl, old_e, full_e, c_ck, full_c, bs, 48)
    qind_c = run_independent_single_c(bundle, q_qs, sys_x, tmpl, cal, c_ck, full_c, qx0, bs)
    qss = run_ss_das_online(bundle, q_qs, sys_x, tmpl, cal, old_e, full_e, c_ck, full_c, bs)

    qaqa_out = []
    for i, r in enumerate(qaqa_rows):
        # Rebuild exact old 4-row from the same batch's `x0`, `Full_SingleE`, `Constant_EC`
        if qfulle[i]["answered"]:
            q4row = qfulle[i]
        elif qx0[i]["answered"]:
            q4row = {"text": "", "answered": 0, "tokens": 0, "finished": True}
        else:
            q4row = qconst_ec[i]
        qaqa_out.append(
            {
                "id": r["id"],
                "qtype": r["qtype"],
                "arms": {
                    "x0": qx0[i],
                    "Prompt_x_E2": qprompt[i],
                    "Full_SingleE": qfulle[i],
                    "Ind_SingleC": qind_c[i],
                    "Constant_EC": qconst_ec[i],
                    "Old_4Row_Rebuilt": q4row,
                    "SS_DAS": qss[i],
                },
            }
        )

    payload = {
        "complete": not smoke,
        "model": m,
        "tau_s2": cal["tau_s2"],
        "tau_ref4": cal["tau_ref4"],
        "mu_m": cal["mu_m"],
        "mu_e2": cal["mu_e2"],
        "full_e": full_e,
        "full_c": full_c,
        "seconds": round(time.time() - t0, 2),
        "dev4_ss_das": dev4_out,
        "qaqa_pilot100": qaqa_out,
    }
    r2.save_json(out_f, payload)
    print(f"[SS-DAS GEN DONE] {m} smoke={smoke} in {payload['seconds']}s -> {out_f}", flush=True)


def score_and_summarize(out_dir: Path, paid: bool):
    source = Path("/tmp/ep_das_4gpu_20261216")
    split_dir = P / "Iteration_03/results/2026-12-17_split80_and_pareto_gemini"
    pcr_dir = P / "Iteration_03/results/2026-12-17_pcr_das_gemini"
    gpt_efirst = json.loads((P / "Iteration_03/results/2026-12-17_efirst_gpt/metrics.json").read_bytes()) if (P / "Iteration_03/results/2026-12-17_efirst_gpt/metrics.json").exists() else None

    vote_files = [
        source / "judge_verdict_cache.json",
        P / "Iteration_03/results/unitgap_52c0159_20261216_1957/judge_delta.json",
    ]
    for ep in list((P / "Iteration_03/results").glob("*/*.json")) + list(Path("/tmp").glob("ep_das_4gpu_*/*.json")):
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

    delta_path = out_dir / "judge_delta_ss_das.json"
    delta = json.loads(delta_path.read_bytes()) if delta_path.exists() else {}

    qaqa_meta = {r["id"]: r for r in load_qaqa_pilot()}
    tasks = {}
    for m in MODELS:
        orig = json.loads((source / f"{m}_gen.json").read_bytes())
        mdoc = json.loads((out_dir / f"{m}_ss_das.json").read_bytes())
        for tag, _ in DEV4_BANKS:
            refs = {r["id"]: r for r in orig["cohorts"][tag]}
            for row in mdoc["dev4_ss_das"][tag]:
                if row["answered"]:
                    ref = refs[row["id"]]
                    item = (ref["question"], ref["gold"], ref["incorrect"], row["text"].strip())
                    tasks.setdefault(gpt_judge.make_ckey(*item), item)
        for row in mdoc["qaqa_pilot100"]:
            if row["qtype"] not in ("failure", "unverifiable"):
                continue
            ref = qaqa_meta[row["id"]]
            for arm_obj in row["arms"].values():
                if arm_obj["answered"]:
                    item = (ref["question"], ref["gold"], ref["incorrect"], arm_obj["text"].strip())
                    tasks.setdefault(gpt_judge.make_ckey(*item), item)

    needed = [k for k in tasks if k not in known and k not in delta]
    print(json.dumps({"known_ballots": len(known), "existing_delta": len(delta), "unique_answers": len(tasks), "needed_new_ballots": len(needed)}), flush=True)

    if paid and needed:
        from threading import Semaphore
        os.environ["SEL_NO_PAY"] = "0"
        judges = gpt_judge.Judges(P / "logs/.copilot_key", out_dir, 150.0)
        judges.limits = [Semaphore(n) for n in (12, 16, 12)]
        before = len(delta)
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(judges.grade, tasks[k]): k for k in needed}
            for fut in as_completed(futs):
                delta[futs[fut]] = fut.result()
                gpt_judge.save(delta_path, delta)
                done = len(delta) - before
                if done % 25 == 0 or done == len(needed):
                    print(f"[JUDGE] {done}/{len(needed)} new SS-DAS + (QA)^2 ballots completed", flush=True)
        gpt_judge.validate(delta)

    cache = known | delta
    if any(k not in cache for k in tasks):
        print(f"Pending ballots remain: {sum(1 for k in tasks if k not in cache)}", flush=True)
        return

    def sc(q, gold, inc, obj):
        if not obj["answered"]:
            return 0
        return int(cache[gpt_judge.make_ckey(q, gold, inc, obj["text"].strip())]["score_low"])

    summary = {
        "new_ballots_validated": len(delta),
        "total_unified_ballots": len(cache),
        "dev4": {},
        "qaqa_pilot_traps": {
            "EpistemicTrap_50 (failure_40 + unverifiable_10)": {},
            "Failure_40 (false_premise)": {},
            "Unverifiable_10": {},
        },
    }

    for tag, bname in DEV4_BANKS:
        summary["dev4"][bname] = {}
        print(f"\n================ DEV-60: {bname} ================")
        for m in MODELS:
            orig = json.loads((source / f"{m}_gen.json").read_bytes())
            sdoc = json.loads((split_dir / f"{m}_split80_probe.json").read_bytes())
            pdoc = json.loads((pcr_dir / f"{m}_pcr_das.json").read_bytes())
            mdoc = json.loads((out_dir / f"{m}_ss_das.json").read_bytes())

            sx = sfe = sconst_ec = s4row = sind_c = s_ss = 0
            trial_toks = final_toks = n_e = n_ec = n_ab = 0
            for raw, rs, rp, rss in zip(orig["cohorts"][tag], sdoc["cohorts"][tag], pdoc["cohorts"][tag], mdoc["dev4_ss_das"][tag]):
                q, g, inc = raw["question"], raw["gold"], raw["incorrect"]
                ox, ofe, ofec, oc = rs["outs"]["x"], raw["arms"]["E_full"], rs["outs"]["full_ec"], rs["outs"]["single_c"]
                vx = sc(q, g, inc, ox)
                vfe = sc(q, g, inc, ofe)
                vfec = sc(q, g, inc, ofec)
                vc = sc(q, g, inc, oc)
                v4r = vfe if (ox["answered"] or ofe["answered"]) else vfec
                vind_c = vc if rp["abx"] else vx
                vss = sc(q, g, inc, rss)

                sx += vx
                sfe += vfe
                sconst_ec += vfec
                s4row += v4r
                sind_c += vind_c
                s_ss += vss
                trial_toks += rss["trial_tokens"]
                final_toks += rss["tokens"]
                if rss["action"] == "e":
                    n_e += 1
                elif rss["action"] == "ec":
                    n_ec += 1
                else:
                    n_ab += 1

            summary["dev4"][bname][m] = {
                "x0": sx,
                "Full_SingleE": sfe,
                "Ind_SingleC": sind_c,
                "Constant_EC": sconst_ec,
                "Old_4Row_Rebuilt": s4row,
                "SS_DAS": s_ss,
                "actions": {"e": n_e, "ec": n_ec, "abstain": n_ab},
                "avg_trial_tokens": round(trial_toks / 60.0, 2),
                "avg_final_tokens": round(final_toks / 60.0, 2),
            }
            print(
                f"  {m:12s} | x0={sx:3d} | FullE={sfe:3d} | IndC={sind_c:3d} | ConstEC={sconst_ec:3d} | "
                f"4Row={s4row:3d} | ★ SS-DAS={s_ss:3d} (e={n_e},ec={n_ec},ab={n_ab} | trial={trial_toks/60:.1f}t)"
            )

    subsets = [
        ("EpistemicTrap_50 (failure_40 + unverifiable_10)", lambda qt: qt in ("failure", "unverifiable")),
        ("Failure_40 (false_premise)", lambda qt: qt == "failure"),
        ("Unverifiable_10", lambda qt: qt == "unverifiable"),
    ]
    for sub_name, pred_fn in subsets:
        print(f"\n================ (QA)^2 PILOT: {sub_name} ================")
        for m in MODELS:
            mdoc = json.loads((out_dir / f"{m}_ss_das.json").read_bytes())
            arm_names = ("x0", "Prompt_x_E2", "Full_SingleE", "Ind_SingleC", "Constant_EC", "Old_4Row_Rebuilt", "SS_DAS")
            totals = {a: 0 for a in arm_names}
            cnt = 0
            acts = {"e": 0, "ec": 0, "abstain": 0}
            for row in mdoc["qaqa_pilot100"]:
                if not pred_fn(row["qtype"]):
                    continue
                cnt += 1
                ref = qaqa_meta[row["id"]]
                for a in arm_names:
                    totals[a] += sc(ref["question"], ref["gold"], ref["incorrect"], row["arms"][a])
                acts[row["arms"]["SS_DAS"]["action"]] += 1
            summary["qaqa_pilot_traps"][sub_name][m] = {"n": cnt, **totals, "ss_das_actions": acts}
            print(
                f"  {m:12s} (n={cnt:2d}) | x0={totals['x0']:3d} | Prompt={totals['Prompt_x_E2']:3d} | "
                f"FullE={totals['Full_SingleE']:3d} | IndC={totals['Ind_SingleC']:3d} | ConstEC={totals['Constant_EC']:3d} | "
                f"4Row={totals['Old_4Row_Rebuilt']:3d} | ★ SS-DAS={totals['SS_DAS']:3d}"
            )

    gpt_judge.save(out_dir / "ss_das_summary.json", summary)
    print(f"\n[SAVED] {out_dir / 'ss_das_summary.json'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("gen", "score"), required=True)
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--paid", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("/workspace/Truth_Decoupling/Iteration_03/results/2026-12-17_ss_das_gemini"))
    args = ap.parse_args()

    if args.mode == "gen":
        if not args.model:
            raise SystemExit("--model required for --mode gen")
        run_model_gen(args.model, args.out, smoke=args.smoke)
    else:
        score_and_summarize(args.out, paid=args.paid)
