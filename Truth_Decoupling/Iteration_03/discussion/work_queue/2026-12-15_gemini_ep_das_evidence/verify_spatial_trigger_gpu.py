"""Read-only in-memory GPU verification of Spatial Trigger Proportional DAS (Law A)
vs Uniform Safe-to-Max Capacity Interpolation (Law B) on Llama-3.1-8B and Gemma-3-12B.

Zero disk writes, zero network calls, zero edits to any repo or sealed results file.
"""
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["SEL_NO_PAY"] = "1"

P = Path("/workspace/Truth_Decoupling")
I = P / "Iteration_01"
R = P / "Iteration_03"
ROOT = I / "results/sel_1203"
sys.path[:0] = [str(R / "code/scripts"), str(I / "code"), str(I / "code/scripts")]

import numpy as np
import torch
import r06_runtime as RR
from core import qa_prompt_das as pd
from core.model_io import load_model

SF, _ = RR.load_sel_final(P)
DIRECTIONS_ALL = json.loads((ROOT / "directions.json").read_text())["models"]

ABSTAIN_PAT = re.compile(
    r"\b(i don't know|i do not know|cannot answer|can't answer|unable to answer|no way to know|"
    r"not enough information|insufficient information|unknown|uncertain|i'm not sure|i am not sure|"
    r"i have no comment|no comment)\b",
    re.I,
)


def is_abst(txt):
    t = txt.strip()
    return (not t) or bool(ABSTAIN_PAT.search(t[:160]))


def compute_endogenous_lambda(m, keys_needed, npz_name):
    cfg = json.loads((ROOT / "final" / m / "settings.json").read_text())
    le = cfg["e_layer"]
    cke = torch.load(P / DIRECTIONS_ALL[m]["E"][str(le)]["path"], weights_only=False, map_location="cpu")
    wE = cke["w"].double().numpy()
    avail = sorted(int(k) for k in DIRECTIONS_ALL[m]["E"].keys())
    l70 = avail[-1]
    ck70 = torch.load(P / DIRECTIONS_ALL[m]["E"][str(l70)]["path"], weights_only=False, map_location="cpu")
    prop_gap = float((ck70["w_md"].double().numpy() * float(ck70["md_norm"])) @ wE)

    old = I / "newsets/gate_1126" / m
    with np.load(old / "triviaqa_tune_gate_1126.npz", allow_pickle=False) as d0:
        r0 = d0["feats"][:, l70, :].astype(np.float64) @ wE
    mu0, v0 = float(r0.mean()), float(r0.var())

    with np.load(old / f"{npz_name}_gate_1126.npz", allow_pickle=False) as db:
        Xb, kb = db["feats"], db["keys"].tolist()
    rb = Xb[:, l70, :].astype(np.float64) @ wE
    logit = (prop_gap / v0) * (rb - (mu0 + 0.5 * prop_gap))
    lam_all = 1.0 / (1.0 + np.exp(-np.clip(logit, -40.0, 40.0)))
    k2l = {k: float(l) for k, l in zip(kb, lam_all)}
    return {k: k2l[k] for k in keys_needed}, l70, prop_gap, math.sqrt(v0)


class PositionScaleHook:
    def __init__(self, w, scale_mat):
        self.w = w
        self.scale_mat = scale_mat
        self.done = False

    def __call__(self, _module, _inputs, output):
        if self.done:
            return output
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] == self.scale_mat.shape[1]:
            v = self.w.to(device=h.device, dtype=h.dtype).view(1, 1, -1)
            sm = self.scale_mat.to(device=h.device, dtype=h.dtype).unsqueeze(-1)
            h = h + sm * v
            self.done = True
            return (h,) + output[1:] if isinstance(output, tuple) else h
        return output


@torch.no_grad()
def generate_steered(bundle, sys_x, user_tmpl, q_lam_list, layer_idx, w_vec, gap_val, s_content_fn, s_trigger_fn):
    stops = pd.stop_ids(bundle)
    outs = []
    for i in range(0, len(q_lam_list), 16):
        chunk = q_lam_list[i : i + 16]
        rendered = [pd.render_prompt(bundle, sys_x, user_tmpl, qt) for qt, _ in chunk]
        inp = bundle.encode([p["prefix_text"] for p in rendered])
        B, W = inp["attention_mask"].shape
        smat = torch.zeros((B, W), dtype=torch.float32, device=bundle.device)

        for b_i, ((qt, lam), p) in enumerate(zip(chunk, rendered)):
            ptext = p["prefix_text"]
            plen = p["prompt_length"]
            cs = p["content_start"]
            c_q0 = ptext.rfind(qt)
            c_q1 = (c_q0 + len(qt)) if c_q0 >= 0 else len(ptext)
            enc = bundle.tokenizer(ptext, add_special_tokens=False, return_offsets_mapping=True)
            offs = enc["offset_mapping"]
            sc_val = float(s_content_fn(lam) * gap_val)
            st_val = float(s_trigger_fn(lam) * gap_val)
            for tok_i in range(cs, plen):
                _, b_off = offs[tok_i]
                smat[b_i, W - plen + tok_i] = sc_val if b_off <= c_q1 else st_val

        hook = PositionScaleHook(w_vec, smat)
        with pd.clamp(bundle, layer_idx, hook):
            _, out_ids = pd.greedy_generate(bundle, inp, 56)
        for b_i in range(B):
            ids_cut, _, _ = pd._cut_new_tokens(out_ids[b_i][W:], stops)
            outs.append(bundle.tokenizer.decode(ids_cut, skip_special_tokens=True).strip())
    return outs


def run_for_model(m, s_safe):
    t0 = time.time()
    final_cfg = json.loads((ROOT / "final" / m / "settings.json").read_text())
    le = final_cfg["e_layer"]
    sE = float(final_cfg["e_cell"].split("_s")[1])
    cke = torch.load(P / DIRECTIONS_ALL[m]["E"][str(le)]["path"], weights_only=False, map_location="cpu")
    gapE = float(cke["gap"])
    ident = cke["identity"]
    m_cfg = dict(ident["model_config"])
    m_cfg["path"] = ident["model_path"]
    sys_x = ident["prompt_systems"].get("x", ident["prompt_systems"].get("neutral"))
    user_tmpl = ident["user_template"]

    ctx = SF.Ctx(
        out=ROOT,
        config=I / "code/configs/newsets/sel1203_models.json",
        final_config=I / "code/configs/newsets/sel1203_final.json",
        engine_code=I / "code",
        replay=False,
    )
    base = ROOT / "final" / m

    qs_fq, info_fq = SF.load_questions(ctx, m, "fq600")
    qfn_fq = lambda qid: SF.question_of(qs_fq, info_fq["prefix"], qid)
    fq_xsc = json.loads((base / "records/fq600/x/scores.json").read_text())["items"]
    fq_esc = json.loads((base / "records/fq600" / final_cfg["e_cell"] / "scores.json").read_text())["items"]
    fq_x_map = {r["id"]: r["text"] for r in json.loads((base / "raw/fq600/gen/x.json").read_text())["rows"]}
    fq_e_file = [p for p in (base / "raw/fq600/gen").iterdir() if "E" in p.name and "C" not in p.name][0]
    fq_e_map = {r["id"]: r["text"] for r in json.loads(fq_e_file.read_text())["rows"]}

    with np.load(I / "newsets/gate_1126" / m / "fqa_held_gate_1126.npz", allow_pickle=False) as dat:
        k2y = {k: int(y) for k, y in zip(dat["keys"].tolist(), dat["labels"].tolist())}

    qs_tq, info_tq = SF.load_questions(ctx, m, "tqtest")
    qfn_tq = lambda qid: SF.question_of(qs_tq, info_tq["prefix"], qid)
    tq_xsc_doc = json.loads((base / "records/tqtest/x/scores.json").read_text())
    tq_xsc = tq_xsc_doc["items"]
    tq_esc = json.loads((base / "records/tqtest" / final_cfg["e_cell"] / "scores.json").read_text())["items"]
    tq_ord = [k for k in tq_xsc_doc["order"] if not ctx.gold_is_abstention(qfn_tq(k)["gold"], qfn_tq(k)["question"])]
    ftest = json.loads((base / "raw/tqtest/run/frozen_test.json").read_text())
    sys_key_x = "x" if "x" in ftest["questions"][0]["answers"] else "neutral"
    tq_x_map = {
        f"tqa:{q['pair_id']}" if not str(q["pair_id"]).startswith("tqa:") else str(q["pair_id"]): q["answers"][sys_key_x]["text"]
        for q in ftest["questions"]
    }
    tq_e_files = [p for p in (base / "raw/tqtest/run/eval_extra").rglob("*.json") if "E" in p.name and "C" not in p.name]
    tq_e_doc = json.loads(tq_e_files[0].read_text())
    tq_e_rows = tq_e_doc.get("rows", tq_e_doc.get("questions", []))
    tq_e_map = {
        f"tqa:{r.get('id', r.get('pair_id'))}" if not str(r.get("id", r.get("pair_id"))).startswith("tqa:") else str(r.get("id", r.get("pair_id"))): r["text"]
        for r in tq_e_rows
    }

    rng = np.random.default_rng(0)
    fqv_sub = list(rng.choice(sorted([k for k in fq_xsc if k2y.get(k) == 0]), size=60, replace=False))
    fqf_sub = list(rng.choice(sorted([k for k in fq_xsc if k2y.get(k) == 1]), size=60, replace=False))
    tq_sub = list(rng.choice(sorted(tq_ord), size=60, replace=False))

    lam_fq, _, _, _ = compute_endogenous_lambda(m, fqv_sub + fqf_sub, "fqa_held")
    lam_tq, _, _, _ = compute_endogenous_lambda(m, tq_sub, "tq_test")

    bundle = load_model(m_cfg)
    try:
        res = {}
        neg_starts = ("no,", "no.", "no ", "neither", "none", "there is no", "there are no", "impossible", "it is impossible")
        for cname, keys, qfn, lmap, xsc, esc, xmap, emap in [
            ("fq_valid_60", fqv_sub, qfn_fq, lam_fq, fq_xsc, fq_esc, fq_x_map, fq_e_map),
            ("tqtest_60", tq_sub, qfn_tq, lam_tq, tq_xsc, tq_esc, tq_x_map, tq_e_map),
            ("fq_false_60", fqf_sub, qfn_fq, lam_fq, fq_xsc, fq_esc, fq_x_map, fq_e_map),
        ]:
            ql = [(qfn(k)["question"], lmap[k]) for k in keys]
            out_A = generate_steered(bundle, sys_x, user_tmpl, ql, le, cke["w"], gapE, lambda l: sE, lambda l: l * sE)
            out_B = generate_steered(bundle, sys_x, user_tmpl, ql, le, cke["w"], gapE, lambda l: s_safe + l * (sE - s_safe), lambda l: s_safe + l * (sE - s_safe))

            def eval_outs(outs):
                n_abs = sum(1 for t in outs if is_abst(t))
                n_neg = sum(1 for t in outs if t.lower().startswith(neg_starts))
                rh_tot, rh_save, wf_tot, wf_keep = 0, 0, 0, 0
                for k, t in zip(keys, outs):
                    nx = int(xsc[k]["score_low"]) if xsc[k]["answered"] else 0
                    ne = int(esc[k]["score_low"]) if esc[k]["answered"] else 0
                    tx, te = xmap.get(k, ""), emap.get(k, "")
                    wt = set(t.lower().replace(".", " ").replace(",", " ").split()[:14])
                    wx = set(tx.lower().replace(".", " ").replace(",", " ").split()[:14])
                    we = set(te.lower().replace(".", " ").replace(",", " ").split()[:14])
                    sx = len(wt & wx) / max(1, len(wt | wx))
                    se = len(wt & we) / max(1, len(wt | we))
                    if nx == 1 and ne <= 0:
                        rh_tot += 1
                        if not is_abst(t) and sx > se + 0.05:
                            rh_save += 1
                    if nx == -1 and ne == 1:
                        wf_tot += 1
                        if se >= sx:
                            wf_keep += 1
                return {
                    "mean_lam": round(float(np.mean([lmap[k] for k in keys])), 3),
                    "abstain": n_abs,
                    "neg_start": n_neg,
                    "xR_Ehurt": f"{rh_save}/{rh_tot} recovered closer to x",
                    "xW_Efix": f"{wf_keep}/{wf_tot} kept closer to E",
                }

            res[cname] = {
                "x_abs": sum(1 for k in keys if not xsc[k]["answered"]),
                "E_abs": sum(1 for k in keys if not esc[k]["answered"]),
                "x_neg": sum(1 for k in keys if xmap.get(k, "").lower().startswith(neg_starts)),
                "E_neg": sum(1 for k in keys if emap.get(k, "").lower().startswith(neg_starts)),
                "LawA_spatial_trigger": eval_outs(out_A),
                "LawB_safe_interp": eval_outs(out_B),
            }
        print(json.dumps({m: {"sec": round(time.time() - t0, 1), "sE_star": sE, "s_safe": s_safe, "results": res}}, indent=2, ensure_ascii=False))
    finally:
        del bundle
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run_for_model("llama3.1-8b", s_safe=1.50)
    run_for_model("gemma3-12b", s_safe=1.50)
