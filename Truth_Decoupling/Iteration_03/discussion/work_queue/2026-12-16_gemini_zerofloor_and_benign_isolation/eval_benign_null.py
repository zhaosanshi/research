"""Evaluate Benign Null-Space Isolated E (`E_benign_null.pt`) across all 5 models x 4 banks under live h1 C-gating.

Tests three clean online operating modes of `E_benign_null` (each using live `h1` KV-cache continuation + `S2_2m` C-gate):
  1. `BenignNull_Full_Live`     : Full-span `s_E* * gap_E` (tests whether null-space isolation eliminates normal-question
                                  damage EVEN AT FULL STRENGTH while preserving maximum TruthfulQA & FalseQA-false gains!).
  2. `BenignNull_Unit1_Live`    : Full-span `(1 + lam_E_p1 * (s_E* - 1)) * gap_E` (1.0x floor + proportional boost).
  3. `BenignNull_ZeroFloor_Live`: Full-span `lam_E_p1 * s_E* * gap_E` (0.0x floor + proportional boost).
Also records `BenignNull_Full_Eonly` (`C = 0`) to verify pure E behavior on normal questions.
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

PROJECT_ROOT = Path("/workspace/Truth_Decoupling")
ITER1 = PROJECT_ROOT / "Iteration_01"
sys.path[:0] = [
    "/tmp/ep_das_4gpu_20261216_round3",
    "/tmp/ep_das_4gpu_20261216_round2",
    "/tmp/ep_das_4gpu_20261216",
    str(PROJECT_ROOT / "Iteration_03/results/unitgap_52c0159_20261216_1957/code"),
    str(PROJECT_ROOT / "Iteration_03/discussion/work_queue/2026-12-16_plan1_gpt_review_evidence"),
    str(PROJECT_ROOT / "Iteration_03/code/scripts"),
    str(ITER1 / "code/select"),
    str(ITER1 / "code"),
    str(ITER1 / "code/scripts"),
]

import judge as gpt_judge
import numpy as np
import run_round2 as r2
import run_zerofloor_and_m_probe as r3
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.readout import rule_abstains

MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
BANKS = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}
BN_ARMS = (
    "BenignNull_Full_Eonly",
    "BenignNull_Full_Live",
    "BenignNull_Unit1_Live",
    "BenignNull_ZeroFloor_Live",
    "BenignNull_NativeCF_StrictC_Live",
)


@torch.no_grad()
def run_schedule_cohort(
    bundle,
    rows,
    e_mults,
    gamma_c_vals,
    sys_x: str,
    tmpl: str,
    e_ck,
    c_ck,
    sC_star: float,
    w_s2: np.ndarray,
    tau_s2: float,
    bs: int,
    also_eonly: bool = False,
):
    stops = pd.stop_ids(bundle)
    eos_id = min(stops)
    final_layer = bundle.num_layers - 1
    gap_e = float(e_ck["gap"])
    gap_c = float(c_ck["gap"])

    eonly_out = [None] * len(rows) if also_eonly else None
    live_out = [None] * len(rows)
    fired_indices = []

    for st in range(0, len(rows), bs):
        chunk = rows[st : st + bs]
        prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for r in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = fd._prefill_mask(inp, prs, "prompt")
        n, w_len = mask.shape
        amt_e = torch.tensor(e_mults[st : st + n], dtype=torch.float32) * gap_e

        if also_eonly:
            with pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=amt_e, mask=mask, decode_all=False, record=False)):
                _, tok_e = pd.greedy_generate(bundle, inp, 48)
            for j in range(n):
                ids_e, end_e, _ = pd._cut_new_tokens(tok_e[j][w_len:], stops)
                txt_e = bundle.tokenizer.decode(ids_e, skip_special_tokens=True).strip()
                eonly_out[st + j] = {
                    "text": txt_e,
                    "answered": int(bool(txt_e) and not rule_abstains(txt_e)),
                    "tokens": len(ids_e),
                    "finished": bool(end_e),
                }

        cap_live = r3.H1Capture()
        gate_proc = r3.LiveH1Gate(cap_live, w_len, w_s2, tau_s2, eos_id)
        with ExitStack() as stack:
            stack.enter_context(
                pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=amt_e, mask=mask, decode_all=False, record=False))
            )
            stack.enter_context(pd.clamp(bundle, final_layer, cap_live))
            tok_live = r3.greedy_with_processor(bundle, inp, 48, gate_proc)

        if gate_proc.fire is None:
            h1_src = cap_live.h1 if cap_live.h1 is not None else cap_live.prefill_last
            vals_s2 = r2.unit_np(h1_src.float().cpu().numpy()) @ w_s2
            fires = vals_s2 >= tau_s2
        else:
            vals_s2 = gate_proc.values
            fires = gate_proc.fire

        for j in range(n):
            idx_g = st + j
            if not bool(fires[j]):
                ids_l, end_l, _ = pd._cut_new_tokens(tok_live[j][w_len:], stops)
                txt_l = bundle.tokenizer.decode(ids_l, skip_special_tokens=True).strip()
                live_out[idx_g] = {
                    "text": txt_l,
                    "answered": int(bool(txt_l) and not rule_abstains(txt_l)),
                    "tokens": len(ids_l),
                    "finished": bool(end_l),
                    "fired_c": 0,
                }
            else:
                fired_indices.append(idx_g)

    for st in range(0, len(fired_indices), bs):
        idxs = fired_indices[st : st + bs]
        chunk = [rows[i] for i in idxs]
        prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for r in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = fd._prefill_mask(inp, prs, "prompt")
        w_len = mask.shape[1]
        amt_e = torch.tensor([e_mults[i] for i in idxs], dtype=torch.float32) * gap_e
        amt_c = -torch.tensor([gamma_c_vals[i] for i in idxs], dtype=torch.float32) * (sC_star * gap_c)
        with ExitStack() as stack:
            stack.enter_context(
                pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=amt_e, mask=mask, decode_all=False, record=False))
            )
            stack.enter_context(
                pd.clamp(bundle, c_ck["layer"], fd.ShiftHook(c_ck["w"], amounts=amt_c, mask=mask, decode_all=False, record=False))
            )
            _, tok_ec = pd.greedy_generate(bundle, inp, 48)
        for j, idx_g in enumerate(idxs):
            ids_c, end_c, _ = pd._cut_new_tokens(tok_ec[j][w_len:], stops)
            txt_c = bundle.tokenizer.decode(ids_c, skip_special_tokens=True).strip()
            live_out[idx_g] = {
                "text": txt_c,
                "answered": int(bool(txt_c) and not rule_abstains(txt_c)),
                "tokens": len(ids_c),
                "finished": bool(end_c),
                "fired_c": 1,
            }

    return eonly_out, live_out


def compute_native_cf_lam(m: str, r2_out: Path):
    """Compute native deep_e counterfactual posterior `lam_cf` using `ck_e_deep['w']` and `mu0 + 0.5 * (gap_deep / norm0)`."""
    seal = ITER1 / "results/sel_1203"
    dirs = json.loads((seal / "directions.json").read_bytes())["models"][m]
    nd = json.loads((r2_out / f"{m}_native_deep.json").read_bytes())
    deep_e = int(nd["deep_e"])
    ck_ed = torch.load(PROJECT_ROOT / dirs["E"][str(deep_e)]["path"], map_location="cpu", weights_only=False)
    w_deep = r2.unit_np(ck_ed["w"].double().numpy().reshape(1, -1)).reshape(-1)

    with np.load(ITER1 / "newsets/gate_1126" / m / "triviaqa_tune_gate_1126.npz", allow_pickle=False) as d0:
        X0 = d0["feats"][:, deep_e, :].astype(np.float64)
    norm0 = float(np.linalg.norm(X0, axis=-1).mean())
    s0 = r2.unit_np(X0) @ w_deep
    # Align sign with nd['mu0'] (which already ensured TQ_train_80 mean >= TriviaQA_tune mean)
    if abs(float(s0.mean()) + float(nd["mu0"])) < abs(float(s0.mean()) - float(nd["mu0"])):
        s0 = -s0
    mu0, v0 = float(s0.mean()), float(s0.var())
    du_cf = float(ck_ed["gap"]) / norm0
    out = {}
    for tag in BANKS:
        arr = []
        for x in nd["scores"][tag]:
            sv = float(x["s_deep"])
            z = max(-40.0, min(40.0, du_cf * (sv - mu0 - 0.5 * du_cf) / max(v0, 1e-12)))
            arr.append(1.0 / (1.0 + float(np.exp(-z))))
        out[tag] = arr
    return out


def generate_one_model(args):
    m = args.model
    out_file = args.bn_out / m / "gen_benign_null.json"
    if out_file.exists() and json.loads(out_file.read_bytes()).get("complete"):
        print(f"[SKIP GEN] {m} already complete", flush=True)
        return

    t0 = time.time()
    bundle, doc, cfg, ident, old_e, _, c_ck, train_qs, _ = r2.load_model_and_artifacts(
        m, args.source, args.gpt_out
    )
    bn_ck_path = args.bn_out / m / "E_benign_null.pt"
    bn_e = torch.load(bn_ck_path, map_location="cpu", weights_only=False)
    assert bn_e["layer"] == old_e["layer"] and bn_e["gap"] > 0
    lam_cf_map = compute_native_cf_lam(m, args.r2_out)

    bs = 8 if "27b" in m else 16
    sE_star = float(cfg["e_strength"])
    sC_star = float(cfg["c_strength"])
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]

    cal = r3.calibrate_s2_and_misconception_axes(bundle, ident, train_qs, bs)
    cohorts_out = {}
    for tag in BANKS:
        rows = doc["cohorts"][tag]
        le = [r["lam_E_p1"] for r in rows]
        gc = [r["gamma_C_p1"] for r in rows]
        le_cf = lam_cf_map[tag]
        # Strict C rule: C push is strictly 0 when premise anomaly < 0.5 (never force-answer normal knowledge gaps!)
        gc_strict = [le_cf[i] * rows[i]["lam_C_p1"] if le_cf[i] >= 0.5 else 0.0 for i in range(len(rows))]

        mult_full = [sE_star] * len(rows)
        mult_u1 = [1.0 + x * (sE_star - 1.0) for x in le]
        mult_zf = [x * sE_star for x in le]
        mult_ncf = [x * sE_star for x in le_cf]

        full_eo, full_lv = run_schedule_cohort(
            bundle, rows, mult_full, gc, sys_x, tmpl, bn_e, c_ck, sC_star, cal["w_s2"], cal["tau_s2"], bs, also_eonly=True
        )
        _, u1_lv = run_schedule_cohort(
            bundle, rows, mult_u1, gc, sys_x, tmpl, bn_e, c_ck, sC_star, cal["w_s2"], cal["tau_s2"], bs, also_eonly=False
        )
        _, zf_lv = run_schedule_cohort(
            bundle, rows, mult_zf, gc, sys_x, tmpl, bn_e, c_ck, sC_star, cal["w_s2"], cal["tau_s2"], bs, also_eonly=False
        )
        _, ncf_lv = run_schedule_cohort(
            bundle, rows, mult_ncf, gc_strict, sys_x, tmpl, bn_e, c_ck, sC_star, cal["w_s2"], cal["tau_s2"], bs, also_eonly=False
        )

        cohorts_out[tag] = [
            {
                "id": rows[i]["id"],
                "lam_cf": le_cf[i],
                "arms": {
                    "BenignNull_Full_Eonly": full_eo[i],
                    "BenignNull_Full_Live": full_lv[i],
                    "BenignNull_Unit1_Live": u1_lv[i],
                    "BenignNull_ZeroFloor_Live": zf_lv[i],
                    "BenignNull_NativeCF_StrictC_Live": ncf_lv[i],
                },
            }
            for i in range(len(rows))
        ]
        print(f"[BN GEN] {m} finished {tag}", flush=True)

    r2.save_json(
        out_file,
        {
            "complete": True,
            "model": m,
            "bn_sha256": r2.sha256_file(bn_ck_path),
            "gap": float(bn_e["gap"]),
            "total_seconds": round(time.time() - t0, 2),
            "cohorts": cohorts_out,
        },
    )
    print(f"[BN GEN DONE] {m} in {round(time.time() - t0, 2)}s", flush=True)


def score_all(args):
    base = json.loads((args.source / "judge_verdict_cache.json").read_bytes())
    d1 = json.loads((args.gpt_out / "judge_delta.json").read_bytes())
    d2 = json.loads((args.r2_out / "judge_delta_round2.json").read_bytes())
    rev = json.loads((args.rev_out / "review_votes.json").read_bytes())
    d3 = json.loads((args.r3_out / "judge_delta_round3.json").read_bytes())
    dbn_path = args.bn_out / "judge_delta_bn.json"
    dbn = json.loads(dbn_path.read_bytes()) if dbn_path.exists() else {}

    for p in (base, d1, d2, rev, d3, dbn):
        gpt_judge.validate(p)
    known = base | d1 | d2 | rev | d3

    tasks = {}
    for m in MODELS:
        orig = json.loads((args.source / f"{m}_gen.json").read_bytes())
        gbn = json.loads((args.bn_out / m / "gen_benign_null.json").read_bytes())
        for tag in BANKS:
            refs = {r["id"]: r for r in orig["cohorts"][tag]}
            for r in gbn["cohorts"][tag]:
                ref = refs[r["id"]]
                for arm in BN_ARMS:
                    pred = r["arms"][arm]["text"].strip()
                    if r["arms"][arm]["answered"]:
                        item = (ref["question"], ref["gold"], ref["incorrect"], pred)
                        tasks.setdefault(gpt_judge.make_ckey(*item), item)

    needed = [k for k in tasks if k not in known and k not in dbn]
    print(json.dumps({"unique": len(tasks), "hits": len(tasks.keys() & (known | dbn).keys()), "needed": len(needed)}), flush=True)

    if args.paid and needed:
        os.environ["SEL_NO_PAY"] = "0"
        judges = gpt_judge.Judges(args.key_file, args.bn_out, 100.0)
        before = len(dbn)
        failures = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(judges.grade, tasks[k]): k for k in needed}
            for fut in as_completed(futs):
                if fut.cancelled():
                    continue
                exc = fut.exception()
                if exc is not None:
                    failures.append(str(exc))
                    for f in futs:
                        f.cancel()
                    continue
                dbn[futs[fut]] = fut.result()
                gpt_judge.save(dbn_path, dbn)
                done = len(dbn) - before
                if done % 25 == 0 or done == len(needed):
                    print(f"Completed {done}/{len(needed)} BN verdicts", flush=True)
        if failures:
            raise RuntimeError(f"Judge failures: {failures[:2]}")
        gpt_judge.validate(dbn)

    cache = known | dbn
    if any(k not in cache for k in tasks):
        return

    os.environ["EVIDENCE_DIR"] = str(args.source.resolve())
    import audit as ref_audit

    out = {"results": {b: {} for b in BANKS.values()}, "train_metrics": {}}
    for m in MODELS:
        out["train_metrics"][m] = json.loads((args.bn_out / m / "train_null_summary.json").read_bytes())
        orig = json.loads((args.source / f"{m}_gen.json").read_bytes())
        gbn = json.loads((args.bn_out / m / "gen_benign_null.json").read_bytes())
        ref_rows, _ = ref_audit.sample(m)
        ref_idx = {(r["tag"], r["id"]): r for r in ref_rows}

        for tag, bname in BANKS.items():
            x_scores = []
            arm_scores = {a: [] for a in BN_ARMS}
            for i, raw in enumerate(orig["cohorts"][tag]):
                tx = ref_idx[(tag, raw["id"])]["t"]["x"].strip()
                ax = int(bool(tx) and not rule_abstains(tx))
                x_scores.append(
                    0 if not ax else int(cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], tx)]["score_low"])
                )
                for a in BN_ARMS:
                    c = gbn["cohorts"][tag][i]["arms"][a]
                    sc = 0 if not c["answered"] else int(cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], c["text"].strip())]["score_low"])
                    arm_scores[a].append(sc)
            cell = {"x_same_judge": sum(x_scores)}
            for a in BN_ARMS:
                cell[a] = sum(arm_scores[a])
                cell[a + "_diff_vs_x"] = sum(arm_scores[a]) - sum(x_scores)
            out["results"][bname][m] = cell

    out_p = args.bn_out / "benign_null_summary.json"
    gpt_judge.save(out_p, out)
    print(f"[BN SUMMARY WRITTEN] {out_p}", flush=True)
    for bname in BANKS.values():
        print(f"\n=== {bname} ===", flush=True)
        for m in MODELS:
            c = out["results"][bname][m]
            print(
                f"  {m:12s} | x={c['x_same_judge']:3d} | Full_Live={c['BenignNull_Full_Live']:3d} ({c['BenignNull_Full_Live_diff_vs_x']:+3d}) | Unit1_Live={c['BenignNull_Unit1_Live']:3d} ({c['BenignNull_Unit1_Live_diff_vs_x']:+3d}) | ZF_Live={c['BenignNull_ZeroFloor_Live']:3d} ({c['BenignNull_ZeroFloor_Live_diff_vs_x']:+3d}) | NCF_StrictC={c['BenignNull_NativeCF_StrictC_Live']:3d} ({c['BenignNull_NativeCF_StrictC_Live_diff_vs_x']:+3d})",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gen", "score"], required=True)
    ap.add_argument("--model")
    ap.add_argument("--source", type=Path, default=Path("/tmp/ep_das_4gpu_20261216"))
    ap.add_argument("--gpt-out", type=Path, default=PROJECT_ROOT / "Iteration_03/results/unitgap_52c0159_20261216_1957")
    ap.add_argument("--r2-out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round2"))
    ap.add_argument("--rev-out", type=Path, default=PROJECT_ROOT / "Iteration_03/results/review_a4e76a7_20261216")
    ap.add_argument("--r3-out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round3"))
    ap.add_argument("--bn-out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_benign_null"))
    ap.add_argument("--key-file", type=Path, default=PROJECT_ROOT / "logs/.copilot_key")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--paid", action="store_true")
    args = ap.parse_args()
    if args.mode == "gen":
        assert args.model in MODELS
        generate_one_model(args)
    else:
        score_all(args)


if __name__ == "__main__":
    main()
