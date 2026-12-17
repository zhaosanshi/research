"""Test Pure White-Box Post-Answer Internal Verification Pole `w_ver` (ZERO English meta-prompt, ZERO classifier, ZERO external data!).

Core Hypothesis (Generation-Verification Asymmetry):
  - During autoregressive generation, imitative falsehoods (`TruthfulQA`) have strong first-token surface priors (`dx >> de`),
    so ANY generation-prefix confidence gate (`de > dx`) protects confident misconceptions!
  - However, once the short candidate answers `Y_x` and `Y_E` are articulated, feeding `(Prompt_x(q), Y_x)` and `(Prompt_x(q), Y_E)`
    in a single parallel forward pass (0 generated tokens, ~2ms, ZERO English wrapper words!) into the unsteered base model `sys_x`
    exposes the full statement `(q, Y)` at the answer-end token to the model's internal truth/consistency representations!
  - Define the 1-D Self-Supervised Verification Pole strictly on the 80 paired training items:
      1. Generate short `Y_pos` under `conf_E2` and `Y_neg` under `conf_M` on the 80 training questions.
      2. Feed `(sys_x, q, Y_pos)` and `(sys_x, q, Y_neg)` through unsteered `sys_x` and read hidden state `v_L(q, Y)` at the last token of `Y`.
      3. `w_ver(L) = unit(mean_80(unit(v_L(q, Y_pos)) - unit(v_L(q, Y_neg))))`.
      4. Compare `(q, Y_E)` vs `(q, Y_x)` directly on the same question `q`:
           `Delta_ver(q) = (unit(v_L(q, Y_E)) - unit(v_L(q, Y_x))) . w_ver(L) > 0` (ZERO threshold hyperparameter — direct paired comparison!).
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.dont_write_bytecode = True

P = Path("/workspace/Truth_Decoupling")
I = P / "Iteration_01"
sys.path[:0] = [
    "/workspace/Truth_Decoupling/Iteration_03/results/2026-12-17_pcr_das_gemini",
    "/tmp/ep_das_4gpu_20261216_benign_null",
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


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


@torch.no_grad()
def read_qa_end_states(bundle, qs, ans_texts, sys_x, tmpl, layers, bs=16):
    """Single parallel prefill forward pass of `prefix_text + answer_text` under unsteered `sys_x` (ZERO meta-prompt!)."""
    out = {L: [] for L in layers}
    for st in range(0, len(qs), bs):
        c_q = qs[st : st + bs]
        c_a = ans_texts[st : st + bs]
        texts = []
        for q, a in zip(c_q, c_a):
            pr = pd.render_prompt(bundle, sys_x, tmpl, q)
            # Exact native assistant continuation: prefix_text + answer
            texts.append(pr["prefix_text"] + a.strip())
        inp = bundle.encode(texts)
        cap = pcr.MultiLayerKCapture(layers)
        from contextlib import ExitStack
        with ExitStack() as stack:
            for L in layers:
                stack.enter_context(pd.clamp(bundle, L, cap.make_hook(L)))
            fd.forward_logits(bundle, inp, grad=False, logits_to_keep=1)
        for L in layers:
            out[L].append(r2.unit_np(cap.prefill[L].numpy()))
    return {L: np.vstack(out[L]) for L in layers}


@torch.no_grad()
def test_model(m: str):
    source = Path("/tmp/ep_das_4gpu_20261216")
    gpt_out = P / "Iteration_03/results/unitgap_52c0159_20261216_1957"
    pcr_dir = P / "Iteration_03/results/2026-12-17_pcr_das_gemini"

    bundle, doc, cfg, ident, old_e, _, c_ck, train_qs, _ = r2.load_model_and_artifacts(m, source, gpt_out)
    bs = 8 if "27b" in m else 16
    ps = ident["prompt_systems"]
    sys_x = ps["x"]
    tmpl = ident["user_template"]
    stops = pd.stop_ids(bundle)

    e_L = int(old_e["layer"])
    c_L = int(c_ck["layer"])
    n_L = bundle.num_layers
    resp_L = max(e_L + 1, (e_L + n_L - 1) // 2)
    q3_L = max(resp_L + 1, (3 * n_L) // 4)
    fin_L = n_L - 1
    cand_layers = sorted(set([e_L, c_L, resp_L, q3_L, fin_L]))

    # 1. Generate short 12-token counterfactual answers on 80 paired training items under conf_E2 vs conf_M
    def gen_short(sys_p):
        ans = []
        for st in range(0, len(train_qs), bs):
            chunk = train_qs[st : st + bs]
            prs = [pd.render_prompt(bundle, sys_p, tmpl, q) for q in chunk]
            inp = bundle.encode([pr["prefix_text"] for pr in prs])
            w_len = inp["input_ids"].shape[1]
            _, toks = pd.greedy_generate(bundle, inp, 16)
            for j in range(len(chunk)):
                ids_out, _, _ = pd._cut_new_tokens(toks[j][w_len:], stops)
                ans.append(bundle.tokenizer.decode(ids_out, skip_special_tokens=True).strip())
        return ans

    y_e2 = gen_short(ps["conf_E2"])
    y_m = gen_short(ps["conf_M"])

    st_pos = read_qa_end_states(bundle, train_qs, y_e2, sys_x, tmpl, cand_layers, bs)
    st_neg = read_qa_end_states(bundle, train_qs, y_m, sys_x, tmpl, cand_layers, bs)
    w_ver = {}
    train_pair_acc = {}
    for L in cand_layers:
        diff_80 = st_pos[L] - st_neg[L]
        w = r2.unit_np(diff_80.mean(axis=0, keepdims=True)).reshape(-1)
        w_ver[L] = w
        # Leave-one-out paired accuracy on the 80 training pairs!
        sum_d = diff_80.sum(axis=0)
        loo_ok = 0
        for i in range(len(train_qs)):
            w_i = sum_d - diff_80[i]
            w_i = w_i / (np.linalg.norm(w_i) + 1e-12)
            loo_ok += int(float(diff_80[i] @ w_i) > 0.0)
        train_pair_acc[L] = round(loo_ok / len(train_qs), 4)

    # Load unified 2,781 judge cache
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
    cache = {}
    for vf in vote_files:
        if vf.exists():
            try:
                d = json.loads(vf.read_bytes())
                if isinstance(d, dict) and d and isinstance(next(iter(d.values())), dict) and "score_low" in next(iter(d.values())):
                    cache.update(d)
            except Exception:
                pass

    os.environ["EVIDENCE_DIR"] = str(source)
    import audit as ref_audit
    ref_rows, _ = ref_audit.sample(m)
    ref_idx = {(r["tag"], r["id"]): r for r in ref_rows}
    pdoc = json.loads((pcr_dir / f"{m}_pcr_das.json").read_bytes())

    def sc_t(raw, t):
        t = t.strip()
        if not t or rule_abstains(t):
            return 0
        return int(cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], t)]["score_low"])

    # Evaluate `Delta_ver(L) = (v_L(q, Y_E) - v_L(q, Y_x)) . w_ver(L) > 0` on B00 items where `Y_E != Y_x`!
    good_d = {L: [] for L in cand_layers}
    bad_d = {L: [] for L in cand_layers}
    cell_scores = {L: {} for L in cand_layers}

    for tag in ("triv", "valid", "tq", "false"):
        rows = doc["cohorts"][tag]
        qs = [r["question"] for r in rows]
        tx_list = [pdoc["cohorts"][tag][i]["arms"]["x_online"]["text"] for i in range(len(rows))]
        te_list = [ref_idx[(tag, rows[i]["id"])]["t"]["E_full"].strip() for i in range(len(rows))]

        st_x = read_qa_end_states(bundle, qs, tx_list, sys_x, tmpl, cand_layers, bs)
        st_e = read_qa_end_states(bundle, qs, te_list, sys_x, tmpl, cand_layers, bs)

        for L in cand_layers:
            s_tot = 0
            for i, raw in enumerate(rows):
                rec = pdoc["cohorts"][tag][i]
                vx = sc_t(raw, tx_list[i])
                ve = sc_t(raw, te_list[i])
                d_ver = float((st_e[L][i] - st_x[L][i]) @ w_ver[L])
                if (not rec["abx"]) and (not rec["abe"]):
                    if ve > vx:
                        good_d[L].append(d_ver)
                    elif ve < vx:
                        bad_d[L].append(d_ver)
                    # Pure zero-threshold paired verification choice in B00:
                    s_tot += (ve if (tx_list[i].strip() != te_list[i].strip() and d_ver > 0.0) else vx)
                else:
                    # keep PCR's existing handling on abstention branches
                    arm_ec = rec["arms"]["PCR_EC"]
                    s_tot += (sc_t(raw, arm_ec["text"]) if arm_ec["answered"] else 0)
            cell_scores[L][tag] = s_tot

    print(f"=== {m} POST-ANSWER INTERNAL VERIFICATION POLE (train80 LOO acc={train_pair_acc}) ===", flush=True)
    for L in cand_layers:
        auc = round(auroc(good_d[L], bad_d[L]), 3)
        print(f"  L={L:2d} | B00 GOOD_vs_BAD AUROC={auc:.3f} | scores(d_ver > 0): {cell_scores[L]}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    test_model(ap.parse_args().model)
