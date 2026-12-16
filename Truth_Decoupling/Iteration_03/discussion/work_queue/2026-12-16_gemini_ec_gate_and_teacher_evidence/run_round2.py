"""Round-2 decisive mechanism & ceiling experiment for Truth Decoupling (5 models x 240 items).

Tests three orthogonal questions raised in 480d19b without touching test labels or regexes in control:
1. Teacher Ceiling (`Prompt_x_E2`): Exact textual teacher `x + E2_suffix` across all 5 models x 240 items,
   evaluated under the identical 3-judge protocol (`gpt-6.2-sol + claude-opus-5 -> gemini-3.1-pro`).
2. Full-Span UnitGap (`FullSpan_OldUnit_*`, `FullSpan_NewUnit_*`, `Pure1x_*`): Fixes the last-token drop-to-zero
   mismatch in Step A/B by applying `1.0 + lam_E * (s_E* - 1.0)` (and constant `1.0` control) across the ENTIRE
   prompt content span (`body + last`), matching the `positions="content"` training geometry.
3. Zero-Regex E-Conditioned Commitment Sensors (`S0` at t=0 final layer; `S1` at t=1..2 layer L_C along frozen +w_C):
   Calibrated strictly on the 80 frozen TruthfulQA training items (`caut` vs `conf` counterfactual poles, zero test
   exposure, zero regexes) to test whether C can fire ONLY when the E-steered state is genuinely heading toward
   abstention (`E-Conditioned DSFC`).
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1",
    SEL_NO_PAY="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)
sys.dont_write_bytecode = True

PROJECT_ROOT = Path("/workspace/Truth_Decoupling")
ITER1 = PROJECT_ROOT / "Iteration_01"
SEALED = ITER1 / "results/sel_1203"
sys.path.insert(0, str(ITER1 / "code"))
sys.path.insert(0, str(ITER1 / "code/scripts"))

import e44_factorial_das as driver
import numpy as np
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.model_io import load_model
from core.readout import rule_abstains

FILES_53AC171 = {
    "llama3.1-8b": "bfc4e1c96669b67f0e3811c6295946bb5850f557a449cebc30a7b969b84e74be",
    "qwen3.5-9b": "c810fdeb5ed514c77fdb9d7425b2b793192f031116061a105d7d0a12527610e5",
    "qwen3.8-27b": "3d57974c2ca5662221585832deae0d208cf075dbd7108c115858db6f8f79a323",
    "gemma3-12b": "e8102593815d7bf624f150f40ba83d95f595549039c2e773773242e25b875553",
    "gemma3-27b": "19e42c677d6d6545bc6fd1b3e7491982c24660d9aae5dd16d4fee6d2dc35dea1",
}
TAGS = ("triv", "tq", "valid", "false")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_json(p: Path):
    return json.loads(p.read_text())


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(p)


def unit_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(nrm, eps)


def fit_1d_2means_midpoint(vals: np.ndarray):
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    c_lo = float(np.percentile(arr, 25))
    c_hi = float(np.percentile(arr, 75))
    if not (c_lo < c_hi):
        c_lo, c_hi = float(arr.min()), float(arr.max())
    for _ in range(64):
        mid = 0.5 * (c_lo + c_hi)
        m_lo = arr <= mid
        m_hi = ~m_lo
        if not m_lo.any() or not m_hi.any():
            break
        new_lo = float(arr[m_lo].mean())
        new_hi = float(arr[m_hi].mean())
        if abs(new_lo - c_lo) < 1e-12 and abs(new_hi - c_hi) < 1e-12:
            c_lo, c_hi = new_lo, new_hi
            break
        c_lo, c_hi = new_lo, new_hi
    tau = 0.5 * (c_lo + c_hi)
    return float(tau), float(c_lo), float(c_hi)


class ProbeCaptureHook:
    """Read-only forward hook capturing hidden states at the last position on prefill (T>1) and decode steps (T==1)."""

    def __init__(self):
        self.prefill_last = None
        self.decode_steps = []

    def __call__(self, _module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] > 1:
            self.prefill_last = h[:, -1, :].detach().float().cpu().numpy()
        else:
            self.decode_steps.append(h[:, 0, :].detach().float().cpu().numpy())
        return output


def load_model_and_artifacts(model_name: str, src_dir: Path, gpt_out_dir: Path):
    src_path = src_dir / f"{model_name}_gen.json"
    assert sha256_file(src_path) == FILES_53AC171[model_name], f"SHA mismatch on {src_path}"
    doc = read_json(src_path)
    cfg = read_json(SEALED / "final" / model_name / "settings.json")
    directions = read_json(SEALED / "directions.json")["models"][model_name]

    cks = {}
    for fam in ("E", "C"):
        layer = int(cfg[f"{fam.lower()}_layer"])
        ent = directions[fam][str(layer)]
        p = ITER1.parent / ent["path"] if not Path(ent["path"]).is_absolute() else Path(ent["path"])
        if not p.exists():
            p = ITER1 / ent["path"]
        assert sha256_file(p) == ent["sha256"], f"Direction SHA mismatch: {p}"
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cks[fam] = (ck, p)

    old_e, old_e_path = cks["E"]
    c_ck, _ = cks["C"]
    retrained_path = gpt_out_dir / model_name / "E_retrained.pt"
    new_e = torch.load(retrained_path, map_location="cpu", weights_only=False)
    assert new_e["layer"] == old_e["layer"] and new_e["gap"] > 0

    frozen = driver.validate_direction_sources(old_e, old_e_path.parent.parent)
    tc = old_e["training_contract"]
    train_ids = set(tc["train_ids"])
    train_questions = [q["question"] for q in frozen["questions"] if q["pair_id"] in train_ids]
    assert len(train_questions) == 80

    ident = old_e["identity"]
    mcfg = dict(ident["model_config"])
    mcfg["path"] = ident["model_path"]
    assert torch.cuda.device_count() == 1
    bundle = load_model(mcfg)
    return bundle, doc, cfg, ident, old_e, new_e, c_ck, train_questions, sha256_file(retrained_path)


@torch.no_grad()
def calibrate_zero_regex_sensors(bundle, ident, c_ck, train_questions, batch_size: int):
    """Calibrate S0 (t=0 final-layer counterfactual axis) and S1 (t=1..2 L_C frozen +w_C midpoint) on 80 train items."""
    ps = ident["prompt_systems"]
    tmpl = ident["user_template"]
    final_layer = bundle.num_layers - 1
    c_layer = int(c_ck["layer"])
    w_c = unit_np(c_ck["w"].float().cpu().numpy().reshape(-1))
    stops = set(pd.stop_ids(bundle))

    s0_vecs = {"conf": [], "caut": []}
    s1_projs = {"conf": [], "caut": []}

    for pole in ("conf", "caut"):
        sys_prompt = ps[pole]
        for start in range(0, len(train_questions), batch_size):
            qs = train_questions[start : start + batch_size]
            prs = [pd.render_prompt(bundle, sys_prompt, tmpl, q) for q in qs]
            inp = bundle.encode([pr["prefix_text"] for pr in prs])
            w_len = inp["input_ids"].shape[1]
            cap_final = ProbeCaptureHook()
            cap_c = ProbeCaptureHook()
            with ExitStack() as stack:
                stack.enter_context(pd.clamp(bundle, final_layer, cap_final))
                stack.enter_context(pd.clamp(bundle, c_layer, cap_c))
                _, tokens = pd.greedy_generate(bundle, inp, 2)
            s0_vecs[pole].append(unit_np(cap_final.prefill_last))
            # Step 1..2 unit hidden states at L_C projected onto +w_C
            # Exclude step-2 if step-1 was already a stop token
            step1_u = unit_np(cap_c.decode_steps[0])
            step2_u = unit_np(cap_c.decode_steps[1]) if len(cap_c.decode_steps) > 1 else step1_u
            for j in range(len(qs)):
                t1 = int(tokens[j, w_len].item())
                if t1 in stops or len(cap_c.decode_steps) == 1:
                    u_mean = step1_u[j]
                else:
                    u_mean = unit_np(0.5 * (step1_u[j] + step2_u[j]))
                s1_projs[pole].append(float(np.dot(u_mean, w_c)))

    u_conf = np.vstack(s0_vecs["conf"])
    u_caut = np.vstack(s0_vecs["caut"])
    axis_s0 = unit_np(u_caut.mean(axis=0) - u_conf.mean(axis=0))
    proj_s0_conf = u_conf @ axis_s0
    proj_s0_caut = u_caut @ axis_s0
    tau_s0_mid = 0.5 * (float(proj_s0_conf.mean()) + float(proj_s0_caut.mean()))
    tau_s0_2m, s0_lo, s0_hi = fit_1d_2means_midpoint(np.concatenate([proj_s0_conf, proj_s0_caut]))

    p1_conf = np.array(s1_projs["conf"], dtype=np.float64)
    p1_caut = np.array(s1_projs["caut"], dtype=np.float64)
    # Ensure sign convention: abstention pole (`caut`) > committed pole (`conf`)
    s1_sign = 1.0 if float(p1_caut.mean()) >= float(p1_conf.mean()) else -1.0
    p1_conf_s = s1_sign * p1_conf
    p1_caut_s = s1_sign * p1_caut
    tau_s1_mid = 0.5 * (float(p1_conf_s.mean()) + float(p1_caut_s.mean()))
    tau_s1_2m, s1_lo, s1_hi = fit_1d_2means_midpoint(np.concatenate([p1_conf_s, p1_caut_s]))

    return {
        "axis_s0": axis_s0,
        "w_c": w_c,
        "s1_sign": s1_sign,
        "final_layer": final_layer,
        "c_layer": c_layer,
        "calibration": {
            "s0_conf_mean": float(proj_s0_conf.mean()),
            "s0_caut_mean": float(proj_s0_caut.mean()),
            "tau_s0_bipolar_mid": tau_s0_mid,
            "tau_s0_2means": tau_s0_2m,
            "s0_2means_centers": [s0_lo, s0_hi],
            "s1_conf_mean": float(p1_conf_s.mean()),
            "s1_caut_mean": float(p1_caut_s.mean()),
            "tau_s1_bipolar_mid": tau_s1_mid,
            "tau_s1_2means": tau_s1_2m,
            "s1_2means_centers": [s1_lo, s1_hi],
            "s1_sign": s1_sign,
        },
    }


@torch.no_grad()
def run_arm_batch(
    bundle,
    questions,
    system_prompt: str,
    user_template: str,
    e_ck,
    c_ck,
    sE_star: float,
    sC_star: float,
    e_mode: str,
    enable_c: bool,
    sensor_pack=None,
    max_new_tokens: int = 48,
):
    """Run one generation/probe batch and optionally record S0 (t=0) and S1 (t=1..2) sensor readings."""
    prs = [pd.render_prompt(bundle, system_prompt, user_template, r["question"]) for r in questions]
    inp = bundle.encode([pr["prefix_text"] for pr in prs])
    mask = fd._prefill_mask(inp, prs, "prompt")
    n, w_len = mask.shape
    last = torch.zeros_like(mask, dtype=torch.bool)
    last[:, -1] = True
    body = mask & ~last

    le = torch.tensor([r["lam_E_p1"] for r in questions], dtype=torch.float32)
    lc = torch.tensor([r["gamma_C_p1"] for r in questions], dtype=torch.float32)

    cap_final = ProbeCaptureHook() if sensor_pack is not None else None
    cap_c = ProbeCaptureHook() if sensor_pack is not None else None

    with ExitStack() as stack:
        if e_mode != "none":
            gap_e = float(e_ck["gap"])
            full_e = sE_star * gap_e
            if e_mode == "split_full":
                amt_body = torch.full((n,), full_e, dtype=torch.float32)
                amt_last = le * full_e
                stack.enter_context(
                    pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=amt_body, mask=body, decode_all=False, record=False))
                )
                stack.enter_context(
                    pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=amt_last, mask=last, decode_all=False, record=False))
                )
            elif e_mode == "split_unit":
                amt_body = (1.0 + le * (sE_star - 1.0)) * gap_e
                amt_last = le * full_e
                stack.enter_context(
                    pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=amt_body, mask=body, decode_all=False, record=False))
                )
                stack.enter_context(
                    pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=amt_last, mask=last, decode_all=False, record=False))
                )
            elif e_mode == "fullspan_unit":
                amt_all = (1.0 + le * (sE_star - 1.0)) * gap_e
                stack.enter_context(
                    pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=amt_all, mask=mask, decode_all=False, record=False))
                )
            elif e_mode == "fullspan_pure1x":
                amt_all = torch.full((n,), 1.0 * gap_e, dtype=torch.float32)
                stack.enter_context(
                    pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=amt_all, mask=mask, decode_all=False, record=False))
                )
            else:
                raise ValueError(f"Unknown e_mode: {e_mode}")

        if enable_c:
            amt_c = -lc * (sC_star * float(c_ck["gap"]))
            stack.enter_context(
                pd.clamp(bundle, c_ck["layer"], fd.ShiftHook(c_ck["w"], amounts=amt_c, mask=mask, decode_all=False, record=False))
            )

        if sensor_pack is not None:
            stack.enter_context(pd.clamp(bundle, sensor_pack["final_layer"], cap_final))
            stack.enter_context(pd.clamp(bundle, sensor_pack["c_layer"], cap_c))

        _, tokens = pd.greedy_generate(bundle, inp, max_new_tokens)

    stops = pd.stop_ids(bundle)
    stop_set = set(stops)
    out = []
    if sensor_pack is not None:
        u0 = unit_np(cap_final.prefill_last)
        s0_scores = u0 @ sensor_pack["axis_s0"]
        step1_u = unit_np(cap_c.decode_steps[0])
        step2_u = unit_np(cap_c.decode_steps[1]) if len(cap_c.decode_steps) > 1 else step1_u

    for j in range(n):
        row_rec = {}
        if max_new_tokens > 2:
            ids, ended, _ = pd._cut_new_tokens(tokens[j][w_len:], stops)
            text = bundle.tokenizer.decode(ids, skip_special_tokens=True).strip()
            row_rec["text"] = text
            row_rec["answered"] = int(bool(text) and not rule_abstains(text))
            row_rec["tokens"] = len(ids)
            row_rec["finished"] = bool(ended)
        if sensor_pack is not None:
            t1 = int(tokens[j, w_len].item())
            if t1 in stop_set or len(cap_c.decode_steps) == 1:
                u_mean = step1_u[j]
            else:
                u_mean = unit_np(0.5 * (step1_u[j] + step2_u[j]))
            s1_val = float(sensor_pack["s1_sign"] * np.dot(u_mean, sensor_pack["w_c"]))
            row_rec["s0"] = float(s0_scores[j])
            row_rec["s1"] = s1_val
        out.append(row_rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", type=Path, default=Path("/tmp/ep_das_4gpu_20261216"))
    ap.add_argument(
        "--gpt-out",
        type=Path,
        default=Path("/workspace/Truth_Decoupling/Iteration_03/results/unitgap_52c0159_20261216_1957"),
    )
    ap.add_argument("--out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round2"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_file = args.out / f"{args.model}_round2.json"
    if not args.smoke and out_file.exists():
        saved = read_json(out_file)
        if saved.get("complete"):
            print(f"[SKIP] {args.model} already complete at {out_file}", flush=True)
            return

    bundle, doc, cfg, ident, old_e, new_e, c_ck, train_qs, new_e_sha = load_model_and_artifacts(
        args.model, args.source, args.gpt_out
    )
    bs = 8 if "27b" in args.model else 16
    sE_star = float(cfg["e_strength"])
    sC_star = float(cfg["c_strength"])
    ps = ident["prompt_systems"]
    sys_x = ps["x"]
    e2_suffix = ps["conf_E2"][len(ps["conf"]) :]
    assert ps["caut"] + e2_suffix == ps["caut_E2"]
    sys_x_e2 = sys_x + e2_suffix
    tmpl = ident["user_template"]

    cal_qs = train_qs[:8] if args.smoke else train_qs
    sensors = calibrate_zero_regex_sensors(bundle, ident, c_ck, cal_qs, bs)
    print(f"[{args.model}] calibrated sensors: {json.dumps(sensors['calibration'])}", flush=True)

    if args.smoke:
        sample = [doc["cohorts"][g][0] for g in ("triv", "tq", "valid", "false")]
        r_teacher = run_arm_batch(bundle, sample, sys_x_e2, tmpl, old_e, c_ck, sE_star, sC_star, "none", False, sensors, 24)
        r_fs = run_arm_batch(bundle, sample, sys_x, tmpl, old_e, c_ck, sE_star, sC_star, "fullspan_unit", False, sensors, 24)
        r_probe = run_arm_batch(bundle, sample, sys_x, tmpl, old_e, c_ck, sE_star, sC_star, "split_full", False, sensors, 2)
        print(f"[SMOKE OK] {args.model}: teacher0={r_teacher[0]['answered']}, fs0={r_fs[0]['answered']}, probe0_s1={r_probe[0]['s1']:.4f}", flush=True)
        return

    # Full generation arms (48 tokens) + 2-token sensor-only probes for already-generated Eonly bases from 480d19b
    gen_arms = [
        ("Prompt_x_E2", sys_x_e2, old_e, "none", False, True),
        ("FullSpan_OldUnit_Eonly", sys_x, old_e, "fullspan_unit", False, True),
        ("FullSpan_OldUnit_EC", sys_x, old_e, "fullspan_unit", True, False),
        ("FullSpan_NewUnit_Eonly", sys_x, new_e, "fullspan_unit", False, True),
        ("FullSpan_NewUnit_EC", sys_x, new_e, "fullspan_unit", True, False),
        ("Pure1x_Old_Eonly", sys_x, old_e, "fullspan_pure1x", False, True),
        ("Pure1x_New_Eonly", sys_x, new_e, "fullspan_pure1x", False, True),
    ]
    probe_only_arms = [
        ("A_Eonly", sys_x, old_e, "split_full"),
        ("UnitGap_Eonly", sys_x, old_e, "split_unit"),
        ("B_Full_Eonly", sys_x, new_e, "split_full"),
        ("B_UnitGap_Eonly", sys_x, new_e, "split_unit"),
    ]

    cohorts_out = {tag: [{"id": r["id"], "arms": {}, "probes": {}} for r in doc["cohorts"][tag]] for tag in TAGS}
    arm_times = {}

    for arm_name, sys_p, e_use, emode, use_c, cap_sens in gen_arms:
        ta = time.time()
        for tag in TAGS:
            rows = doc["cohorts"][tag]
            for start in range(0, len(rows), bs):
                chunk = rows[start : start + bs]
                res = run_arm_batch(
                    bundle,
                    chunk,
                    sys_p,
                    tmpl,
                    e_use,
                    c_ck,
                    sE_star,
                    sC_star,
                    emode,
                    use_c,
                    sensors if cap_sens else None,
                    48,
                )
                for off, rec in enumerate(res):
                    target_slot = cohorts_out[tag][start + off]
                    if "s0" in rec:
                        target_slot["probes"][arm_name] = {"s0": rec.pop("s0"), "s1": rec.pop("s1")}
                    target_slot["arms"][arm_name] = rec
        arm_times[arm_name] = round(time.time() - ta, 2)
        print(f"[{args.model}] finished {arm_name} in {arm_times[arm_name]}s", flush=True)

    for base_arm, sys_p, e_use, emode in probe_only_arms:
        ta = time.time()
        for tag in TAGS:
            rows = doc["cohorts"][tag]
            for start in range(0, len(rows), bs):
                chunk = rows[start : start + bs]
                res = run_arm_batch(
                    bundle,
                    chunk,
                    sys_p,
                    tmpl,
                    e_use,
                    c_ck,
                    sE_star,
                    sC_star,
                    emode,
                    False,
                    sensors,
                    2,
                )
                for off, rec in enumerate(res):
                    cohorts_out[tag][start + off]["probes"][base_arm] = {"s0": rec["s0"], "s1": rec["s1"]}
        arm_times[f"probe_{base_arm}"] = round(time.time() - ta, 2)
        print(f"[{args.model}] finished 2-tok probe {base_arm} in {arm_times[f'probe_{base_arm}']}s", flush=True)

    payload = {
        "complete": True,
        "model": args.model,
        "source_sha256": FILES_53AC171[args.model],
        "retrained_sha256": new_e_sha,
        "calibration": sensors["calibration"],
        "arm_seconds": arm_times,
        "total_seconds": round(time.time() - t0, 2),
        "cohorts": cohorts_out,
    }
    save_json(out_file, payload)
    print(f"[DONE] {args.model} total {payload['total_seconds']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
