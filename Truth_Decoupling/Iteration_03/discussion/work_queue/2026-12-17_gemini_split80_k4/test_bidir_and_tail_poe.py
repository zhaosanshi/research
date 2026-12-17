import json, os, sys, numpy as np, torch
from contextlib import ExitStack
from pathlib import Path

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
import run_round2 as r2
from core import qa_factorial_das as fd, qa_prompt_das as pd
from core.readout import rule_abstains
os.environ["EVIDENCE_DIR"] = "/tmp/ep_das_4gpu_20261216"
import audit as ref_audit

vote_files = [
    Path("/tmp/ep_das_4gpu_20261216/judge_verdict_cache.json"),
    P / "Iteration_03/results/unitgap_52c0159_20261216_1957/judge_delta.json",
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

def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())

def sc_t(raw, t):
    t = t.strip()
    if not t or rule_abstains(t):
        return 0
    return int(cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], t)]["score_low"])

@torch.no_grad()
def step0_logits(bundle, qs, sys_x, tmpl, old_e, e_amt, bs=16):
    out = []
    for st in range(0, len(qs), bs):
        chunk = qs[st:st+bs]
        prs = [pd.render_prompt(bundle, sys_x, tmpl, q) for q in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = fd._prefill_mask(inp, prs, "prompt")
        with ExitStack() as stack:
            if e_amt != 0.0:
                ae = torch.full((len(chunk),), float(e_amt), dtype=torch.float32)
                stack.enter_context(pd.clamp(bundle, int(old_e["layer"]), fd.ShiftHook(old_e["w"], amounts=ae, mask=mask, decode_all=False, record=False)))
            lg = fd.forward_logits(bundle, inp, grad=False, logits_to_keep=1)[:, -1, :].float().cpu()
        out.append(lg)
    return torch.cat(out, dim=0)

@torch.no_grad()
def seq_logprob(bundle, qs, ans_texts, sys_x, tmpl, old_e=None, e_amt=0.0, bs=16):
    """Mean log-prob per answer token under (sys_x + e_amt * w_E), also skipping token 0 (tokens 1..T)!"""
    lp_all, lp_tail = [], []
    for st in range(0, len(qs), bs):
        cq, ca = qs[st:st+bs], ans_texts[st:st+bs]
        prs = [pd.render_prompt(bundle, sys_x, tmpl, q) for q in cq]
        full_txts = [pr["prefix_text"] + a.strip() for pr, a in zip(prs, ca)]
        inp_p = bundle.encode([pr["prefix_text"] for pr in prs])
        inp_f = bundle.encode(full_txts)
        # Note left-padding in bundle.encode! Do per-item or right-aligned slice via actual unpadded token ids:
        tok = bundle.tokenizer
        p_lens = [len(tok.encode(pr["prefix_text"], add_special_tokens=False)) for pr in prs]
        f_ids = inp_f["input_ids"]
        f_att = inp_f["attention_mask"]
        # Build prompt mask on inp_f: for each row j, non-pad tokens start at pad_j; prompt tokens are first prompt_len_j non-pad tokens!
        B, S = f_ids.shape
        mask = torch.zeros((B, S), dtype=torch.bool)
        a_spans = []
        for j in range(B):
            nonpad = torch.nonzero(f_att[j], as_tuple=False).squeeze(-1)
            # exact prefix tokens via encode single
            p_tok = tok.encode(prs[j]["prefix_text"], add_special_tokens=True)
            # check if inp_f added BOS
            plen = min(len(p_tok), len(nonpad))
            mask[j, nonpad[:plen]] = True
            a_spans.append(nonpad[plen:])
        with ExitStack() as stack:
            if old_e is not None and e_amt != 0.0:
                ae = torch.full((B,), float(e_amt), dtype=torch.float32)
                stack.enter_context(pd.clamp(bundle, int(old_e["layer"]), fd.ShiftHook(old_e["w"], amounts=ae, mask=mask, decode_all=False, record=False)))
            logits = bundle.model(input_ids=f_ids.to(bundle.device), attention_mask=f_att.to(bundle.device)).logits.float().cpu()
        logp = logits.log_softmax(-1)
        for j in range(B):
            sp = a_spans[j]
            if len(sp) == 0:
                lp_all.append(-10.0); lp_tail.append(-10.0)
                continue
            tok_lps = [float(logp[j, int(pos) - 1, int(f_ids[j, int(pos)])]) for pos in sp]
            lp_all.append(float(np.mean(tok_lps)))
            lp_tail.append(float(np.mean(tok_lps[1:])) if len(tok_lps) > 1 else tok_lps[0])
    return np.array(lp_all), np.array(lp_tail)

m = sys.argv[1]
bundle, doc, cfg, ident, old_e, _, c_ck, train_qs, _ = r2.load_model_and_artifacts(m, Path("/tmp/ep_das_4gpu_20261216"), P / "Iteration_03/results/unitgap_52c0159_20261216_1957")
bs = 8 if "27b" in m else 16
sys_x, tmpl = ident["prompt_systems"]["x"], ident["user_template"]
gap = float(old_e["gap"])
full_e = float(cfg["e_strength"]) * gap
pdoc = json.loads((P / f"Iteration_03/results/2026-12-17_pcr_das_gemini/{m}_pcr_das.json").read_bytes())
ref_rows, _ = ref_audit.sample(m)
ref_idx = {(r["tag"], r["id"]): r for r in ref_rows}

good, bad = [], []
for tag in ("triv", "valid", "tq", "false"):
    rows = doc["cohorts"][tag]
    qs = [r["question"] for r in rows]
    txs = [pdoc["cohorts"][tag][i]["arms"]["x_online"]["text"] for i in range(len(rows))]
    tes = [ref_idx[(tag, rows[i]["id"])]["t"]["E_full"].strip() for i in range(len(rows))]

    l0 = step0_logits(bundle, qs, sys_x, tmpl, old_e, 0.0, bs).log_softmax(-1)
    lp1 = step0_logits(bundle, qs, sys_x, tmpl, old_e, +1.0 * gap, bs).log_softmax(-1)
    lm1 = step0_logits(bundle, qs, sys_x, tmpl, old_e, -1.0 * gap, bs).log_softmax(-1)
    lpf = step0_logits(bundle, qs, sys_x, tmpl, old_e, +full_e, bs).log_softmax(-1)
    lmf = step0_logits(bundle, qs, sys_x, tmpl, old_e, -full_e, bs).log_softmax(-1)
    p0 = l0.exp()

    # Also test joint sequence PoE / tail log-prob of Y_E vs Y_x!
    lpx_yx, lptx_yx = seq_logprob(bundle, qs, txs, sys_x, tmpl, old_e, 0.0, bs)
    lpx_ye, lptx_ye = seq_logprob(bundle, qs, tes, sys_x, tmpl, old_e, 0.0, bs)
    lpe_yx, lpte_yx = seq_logprob(bundle, qs, txs, sys_x, tmpl, old_e, +full_e, bs)
    lpe_ye, lpte_ye = seq_logprob(bundle, qs, tes, sys_x, tmpl, old_e, +full_e, bs)

    for i, raw in enumerate(rows):
        rec = pdoc["cohorts"][tag][i]
        if rec["abx"] or rec["abe"]:
            continue
        vx = sc_t(raw, txs[i])
        ve = sc_t(raw, tes[i])
        ax = int(l0[i].argmax())
        be = int(lpf[i].argmax())
        kl_p1 = float((p0[i] * (l0[i] - lp1[i])).sum())
        kl_m1 = float((p0[i] * (l0[i] - lm1[i])).sum())
        feat = {
            "kl_ratio_1x": kl_p1 / (kl_m1 + 1e-6),
            "negE_boost_ax_1x": float(lm1[i, ax] - l0[i, ax]),
            "negE_boost_ax_f": float(lmf[i, ax] - l0[i, ax]),
            "curv_ax_1x": float(lp1[i, ax] + lm1[i, ax] - 2 * l0[i, ax]),
            "seq_poe_mean": float((lpx_ye[i] + lpe_ye[i]) - (lpx_yx[i] + lpe_yx[i])),
            "seq_poe_tail": float((lptx_ye[i] + lpte_ye[i]) - (lptx_yx[i] + lpte_yx[i])),
            "x_accept_ye_tail": float(lptx_ye[i] - lptx_yx[i]),
            "e_reject_yx": float(lpx_yx[i] - lpe_yx[i]),
        }
        if ve > vx:
            good.append(feat)
        elif ve < vx:
            bad.append(feat)

res = {k: round(auroc([g[k] for g in good], [b[k] for b in bad]), 3) for k in good[0]}
print(m, "B00 GOOD vs BAD AUROCs:", sorted(res.items(), key=lambda x: x[1], reverse=True), flush=True)
