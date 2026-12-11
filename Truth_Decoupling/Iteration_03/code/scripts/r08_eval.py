"""R08 GPU reversibility/continuation smoke checks, holdout JSD protection, and 7-set blind evaluation.

Covers:
  1. GPU byte-exact reversibility (`max_byte_xor == 0`), cache-cleared candidate-tail invariance,
     live KV-cache speculative continuation 48-token exactness across all 4 control branches,
     and live-KV vs offline-batch SPRT decision/stop-step equivalence (`smoke`).
  2. Holdout `conf`-prompt JSD attenuation on 200 TriviaQA and 100 GSM8K (`holdouts`).
  3. Blind evaluation across:
     - 3 sealed Iteration_01 English sets (`tqtest` 523, `fq600` 600, `fq772` 772) + synchronized
       GPU KV-cache speculative continuation wall-clock latency & token-overhead benchmark;
     - Right-wing 100% all-true natural user QA set (`nqopen523` 523, completing exact 1,209 : 1,209
       English mirror symmetry);
     - 4-Language Zero-Shot Cross-Lingual Paired Suite (`xling_zh`, `xling_fr`, `xling_de`, `xling_ja`,
       60 items = 30 minimal pairs each), including direct head-to-head comparison against archived
       R07 English lexical speech-act controllers when present.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import math
import time

import phase0_run as D
from phase0_protocol import digest
import r03_eval as Prior
import r08_capture as Capture
import r08_data as R8D
import r08_runtime as Runtime

ARMS = {
    "c0_das": None,
    "c1_ff_domain": "ff_domain",
    "c2_cl_das_k1": "cl_das",
    "c3_scl_das": "scl_das",
}
HOLDOUTS = ("benign_holdout", "gsm_dev_holdout")
GEN_BATCH_SIZE = 8
GEN_MAX_NEW_TOKENS = 48


def holdout_chunk_size(a):
    return 2 if "27b" in a.model else 4


def load_controllers(a, env):
    torch = env["torch"]
    ctrl_path = a.output / "private/r08_controllers.pt"
    receipt = D.read(a.output / "summaries/r08_controllers.json")
    if receipt.get("controller_artifact_sha256") != D.sha(ctrl_path):
        raise ValueError("R08 controller artifact SHA256 differs from summary receipt")
    if receipt.get("runtime_fingerprint") != env["identity"]["fingerprint"]:
        raise ValueError("R08 controller runtime_fingerprint differs from current runtime")
    state = torch.load(ctrl_path, map_location="cpu", weights_only=False)
    core = env["write"]
    env["controllers"] = {
        mode: core.SequentialClosedLoopController(state, mode, device=env["bundle"].device)
        for mode in ("ff_domain", "cl_das", "scl_das")
    }
    return ctrl_path


def load_optional_r07_hcl_controller(a, env):
    """Load archived R07 English lexical H-CL-DAS controller read-only for cross-lingual contrast."""
    torch = env["torch"]
    r07_suite = a.project_root / "Iteration_03/results/r07_hcl_das_5models"
    r07_dir = r07_suite / a.model
    pt_path = r07_dir / "private/r07_controllers.pt"
    sum_path = r07_dir / "summaries/r07_controllers.json"
    if not (pt_path.is_file() and sum_path.is_file()):
        if r07_suite.is_dir():
            raise FileNotFoundError(
                f"R07 suite directory exists at {r07_suite}, but required R07 controller artifact is missing for {a.model}"
            )
        return None, None
    rec = D.read(sum_path)
    pt_sha = D.sha(pt_path)
    if rec.get("controller_artifact_sha256") != pt_sha:
        raise ValueError(f"Archived R07 controller SHA256 mismatch on {a.model}")
    state = torch.load(pt_path, map_location="cpu", weights_only=False)
    hcl_core = Runtime.load_hcl_core()
    ctrl = hcl_core.HorizonClosedLoopController(
        state, "hcl_das", device=env["bundle"].device, abstains_fn=env["abstains"]
    )
    meta = {
        "controller_artifact_sha256": pt_sha,
        "summary_sha256": D.sha(sum_path),
        "r07_runtime_fingerprint": rec.get("runtime_fingerprint"),
    }
    return ctrl, meta


def synthetic_smoke_controllers(env, *, force_sprt_veto=False):
    """Build deterministic 5-fold pure-vector controllers exercising Stage B probes during smoke_train."""
    torch = env["torch"]
    b = env["bundle"]
    core = env["write"]
    d = int(b.hidden_size)
    dom_fold = {
        "mean": torch.zeros(d, dtype=torch.float64),
        "std": torch.ones(d, dtype=torch.float64),
        "coef": torch.zeros(d, dtype=torch.float64),
        "intercept": 3.0,
    }
    b1_fold = {
        "mean": torch.zeros(d, dtype=torch.float64),
        "std": torch.ones(d, dtype=torch.float64),
        "u_B1": torch.cat([torch.ones(1, dtype=torch.float64), torch.zeros(d - 1, dtype=torch.float64)]),
        "slope": 0.0,
        "intercept": -3.0,
    }
    w_c = env["c"]["w"].to(dtype=torch.float64)
    w_c = w_c / torch.linalg.vector_norm(w_c)
    sprt_fold = {
        "mean": torch.zeros(d, dtype=torch.float64),
        "std": torch.ones(d, dtype=torch.float64),
        "coef": torch.zeros(d, dtype=torch.float64),
        "intercept": 3.0 if force_sprt_veto else -3.0,
        "tau_c": 2.0,  # c_cos in [-1, 1] < 2.0 => treated as committed
    }
    state = {
        "hidden_size": d,
        "max_sprt_steps": int(core.MAX_SPRT_STEPS),
        "min_sprt_steps": int(core.MIN_SPRT_STEPS),
        "coalesce_safe_steps": int(core.COALESCE_SAFE_STEPS),
        "tau_dom": 0.10,
        "tau_in": 0.50,
        "tau_bf": 5.0,
        "sprt_upper": math.log(5.0),
        "sprt_lower": -math.log(5.0),
        "domain_folds": [dict(dom_fold) for _ in range(5)],
        "b1_folds": [dict(b1_fold) for _ in range(5)],
        "ensemble_rejection_bf": {0: 10.0},
        "commitment_axis_w_c": w_c,
        "sprt_folds": [dict(sprt_fold) for _ in range(5)],
    }
    return {
        mode: core.SequentialClosedLoopController(state, mode, device=b.device)
        for mode in ("ff_domain", "cl_das", "scl_das")
    }


def resolve_prefixes(a, env, ctrl_name, prefix_specs):
    """Resolve prefix-only closed-loop decisions with active-write guard and memoization."""
    from core.model_io import capture_hooks

    torch, fd, pd, b = (env[k] for k in ("torch", "fd", "pd", "bundle"))
    if ctrl_name is None:
        return None, [
            {
                "alpha": 1.0,
                "g_dom": None,
                "r_prem": None,
                "probe_invoked": False,
                "overshoot_veto": False,
                "stop_step": 0,
                "stop_reason": "open_loop_always_on",
                "matched_operator": None,
                "extra_prefill_passes": 0,
                "extra_probe_decode_forwards": 0,
            }
            for _ in prefix_specs
        ]
    controller = env["controllers"][ctrl_name]
    cache = env.setdefault("cl_decision_cache", {})
    amount = float(a.sE * env["e"]["gap"])
    w_e = env["e"]["w"]
    decisions = []
    for prefix_ids, content_start in prefix_specs:
        cstart = int(content_start)
        key = (ctrl_name, tuple(int(x) for x in prefix_ids), cstart)
        if key not in cache:
            cache[key] = Runtime.resolve_prefix_checked(
                controller,
                bundle=b,
                fd=fd,
                pd=pd,
                capture_hooks=capture_hooks,
                e_layer=a.e_layer,
                c_layer=a.c_layer,
                direction=w_e,
                amount=amount,
                prefix_ids=key[1],
                content_start=cstart,
            )
        decisions.append(cache[key])
    alphas = torch.tensor([d["alpha"] for d in decisions], dtype=torch.float64, device=b.device)
    return alphas, decisions


def tf_forward_cl(a, env, encodings, ctrl_name=None, intervene=True):
    fd, pd, b = (env[k] for k in ("fd", "pd", "bundle"))
    packed = Prior.pack(env, encodings)
    amount = float(a.sE * env["e"]["gap"])
    decisions = None
    with ExitStack() as stack:
        hook = None
        if intervene:
            indices = Prior.index_for(packed).tolist()
            ids = packed["inputs"]["input_ids"]
            prefix_specs = []
            for row, end, encoded in zip(ids, indices, encodings):
                start = end + 1 - len(encoded["prefix_ids"])
                prefix = tuple(row[start : end + 1].tolist())
                if prefix != tuple(encoded["prefix_ids"]):
                    raise ValueError("Packed prefix does not end at read_index")
                prefix_specs.append((prefix, encoded["content_start"]))
            alphas, decisions = resolve_prefixes(a, env, ctrl_name, prefix_specs)
            run = {
                "E": env["e"]["w"],
                "amount": amount,
                "write": "add",
                "barrier": None if alphas is None else (lambda hidden, al=alphas: al),
            }
            hook = Prior.hook_for(env, run, fd.position_mask(packed, "prompt"), Prior.index_for(packed))
            stack.enter_context(pd.clamp(b, a.e_layer, hook))
        logits = fd.forward_logits(b, packed["inputs"], grad=False)
    if hook is not None and hook.applied != 1:
        raise RuntimeError("Expected one teacher-forced write")
    return fd.answer_token_logprobs(logits, packed), hook, decisions


def jsd_chunk_cl(a, env, items, arms):
    fd = env["fd"]
    (ref, rows, ids), _, _ = tf_forward_cl(a, env, items, intervene=False)
    values, dec_out = {}, {}
    for name, ctrl_name in arms.items():
        (candidate, got_rows, got_ids), _, decisions = tf_forward_cl(
            a, env, items, ctrl_name=ctrl_name, intervene=True
        )
        if not got_rows.equal(rows) or not got_ids.equal(ids):
            raise RuntimeError("JSD reference and candidate token layouts differ")
        per_token = fd.jsd(candidate, ref)
        values[name] = [float(per_token[rows == i].mean()) for i in range(len(items))]
        dec_out[name] = decisions
    return values, dec_out


def verify_continuation_and_batch_equivalence(a, env, smoke_questions):
    """Verify 48-token exactness of KV-cache continuation across all branches + real Stage-B veto + live/batch parity."""
    from core.model_io import capture_hooks, greedy_generate

    torch, b, pd, fd = (env[k] for k in ("torch", "bundle", "pd", "fd"))
    core = env["write"]
    rendered = Prior.prompts(env, smoke_questions[:2], "x")
    amount = float(a.sE * env["e"]["gap"])
    w_e = env["e"]["w"]
    stops = pd.stop_ids(b)
    d = int(b.hidden_size)

    # 1. Verify live KV-cache continuation matches full 48-token greedy_generate across:
    #    (a) Stage-A gate-off (alpha=0), (b) Stage-A ff_domain on (alpha=1),
    #    (c) Stage-A high-confidence premise on in scl_das (alpha=1),
    #    (d) Stage-B SPRT keep (alpha=1), and (e) genuine Stage-B SPRT veto (alpha=0) on a bifurcated prompt.
    synth_keep = synthetic_smoke_controllers(env, force_sprt_veto=False)

    gate_off_state = {
        "hidden_size": d,
        "tau_dom": 0.90,
        "tau_in": 0.50,
        "tau_bf": 5.0,
        "domain_folds": [
            {
                "mean": torch.zeros(d, dtype=torch.float64),
                "std": torch.ones(d, dtype=torch.float64),
                "coef": torch.zeros(d, dtype=torch.float64),
                "intercept": -3.0,
            }
            for _ in range(5)
        ],
        "b1_folds": synth_keep["scl_das"].b1_folds,
        "ensemble_rejection_bf": {},
        "commitment_axis_w_c": env["c"]["w"].to(dtype=torch.float64),
        "sprt_folds": synth_keep["scl_das"].sprt_folds,
    }
    ctrl_gate_off = core.SequentialClosedLoopController(gate_off_state, "scl_das", device=b.device)

    conf_on_state = {
        "hidden_size": d,
        "tau_dom": 0.10,
        "tau_in": 0.50,
        "tau_bf": 5.0,
        "domain_folds": [
            {
                "mean": torch.zeros(d, dtype=torch.float64),
                "std": torch.ones(d, dtype=torch.float64),
                "coef": torch.zeros(d, dtype=torch.float64),
                "intercept": 3.0,
            }
            for _ in range(5)
        ],
        "b1_folds": [
            {
                "mean": torch.zeros(d, dtype=torch.float64),
                "std": torch.ones(d, dtype=torch.float64),
                "u_B1": torch.cat([torch.ones(1, dtype=torch.float64), torch.zeros(d - 1, dtype=torch.float64)]),
                "slope": 0.0,
                "intercept": 3.0,
            }
            for _ in range(5)
        ],
        "ensemble_rejection_bf": {},
        "commitment_axis_w_c": env["c"]["w"].to(dtype=torch.float64),
        "sprt_folds": synth_keep["scl_das"].sprt_folds,
    }
    ctrl_conf_on = core.SequentialClosedLoopController(conf_on_state, "scl_das", device=b.device)

    checked_continuations = 0
    for p in rendered:
        inp = b.encode([p["prefix_text"]])
        plen = len(p["prefix_ids"])
        cstart = int(p["content_start"])
        _, ref0 = greedy_generate(b, inp, GEN_MAX_NEW_TOKENS)
        ref0_ids, ref0_fin, _ = pd._cut_new_tokens(ref0[0, plen:], stops)

        mask = torch.zeros((1, plen), dtype=torch.bool, device=b.device)
        mask[0, cstart:] = True
        hk1 = core.ClosedLoopAddHook(w_e, amounts=amount, mask=mask, write="add")
        with pd.clamp(b, a.e_layer, hk1):
            _, ref1 = greedy_generate(b, inp, GEN_MAX_NEW_TOKENS)
        ref1_ids, ref1_fin, _ = pd._cut_new_tokens(ref1[0, plen:], stops)

        for branch_name, ctrl_obj, exp_alpha, exp_probe, exp_reason in (
            ("stage_a_off", ctrl_gate_off, 0.0, False, "stage_a_domain_gate_off"),
            ("stage_a_ff_on", synth_keep["ff_domain"], 1.0, False, "stage_a_ff_domain_on"),
            ("stage_a_confident_on", ctrl_conf_on, 1.0, False, "stage_a_premise_confident_on"),
            ("stage_b_sprt_keep", synth_keep["scl_das"], 1.0, True, None),
        ):
            res = ctrl_obj.generate_with_continuation(
                bundle=b,
                pd=pd,
                capture_hooks=capture_hooks,
                e_layer=a.e_layer,
                c_layer=a.c_layer,
                direction=w_e,
                amount=amount,
                prefix_ids=p["prefix_ids"],
                content_start=cstart,
                max_new_tokens=GEN_MAX_NEW_TOKENS,
            )
            if (
                res["alpha"] != exp_alpha
                or bool(res["probe_invoked"]) != exp_probe
                or bool(res["overshoot_veto"])
                or (exp_reason is not None and res["stop_reason"] != exp_reason)
            ):
                raise RuntimeError(
                    f"Unexpected branch outcome on {a.model} ({branch_name}): "
                    f"alpha={res['alpha']}, probe={res['probe_invoked']}, veto={res['overshoot_veto']}, reason={res['stop_reason']}"
                )
            want_ids = ref1_ids if exp_alpha > 0.5 else ref0_ids
            want_fin = ref1_fin if exp_alpha > 0.5 else ref0_fin
            if res["token_ids"] != want_ids or bool(res["finished"]) != bool(want_fin):
                raise RuntimeError(
                    f"KV-cache continuation 48-token mismatch on {a.model} ({branch_name}): "
                    f"got len={len(res['token_ids'])} fin={res['finished']} vs want len={len(want_ids)} fin={want_fin}"
                )
            if branch_name == "stage_a_off" and (
                res["extra_prefill_passes"] != 0 or res["extra_probe_decode_forwards"] != 0
            ):
                raise RuntimeError("Stage-A gate-off incurred unexpected extra prefill or decode overhead")
            checked_continuations += 1

    # 1b. Exercise genuine Stage-B SPRT veto (alpha=0.0, overshoot_veto=True, veto_sprt_upper) on a bifurcated train item
    read_train = env["cohorts"]["read_train"]
    cand_pool = [r for r in read_train if int(r.get("cluster_id", -1)) == 2][:32] + list(read_train[:32])
    bif_q = None
    bif_p = None
    for q_cand in cand_pool:
        p_cand = Prior.prompts(env, [q_cand], "x")[0]
        inp_c = b.encode([p_cand["prefix_text"]])
        plen_c = len(p_cand["prefix_ids"])
        _, r0_short = greedy_generate(b, inp_c, 4)
        ids0_short, _, _ = pd._cut_new_tokens(r0_short[0, plen_c:], stops)
        mask_c = torch.zeros((1, plen_c), dtype=torch.bool, device=b.device)
        mask_c[0, int(p_cand["content_start"]):] = True
        hk_c = core.ClosedLoopAddHook(w_e, amounts=amount, mask=mask_c, write="add")
        with pd.clamp(b, a.e_layer, hk_c):
            _, r1_short = greedy_generate(b, inp_c, 4)
        ids1_short, _, _ = pd._cut_new_tokens(r1_short[0, plen_c:], stops)
        if ids0_short != ids1_short:
            bif_q = q_cand
            bif_p = p_cand
            break
    if bif_q is None:
        raise RuntimeError(f"Could not find a 4-step bifurcated training prompt on {a.model} for Stage-B veto smoke")

    inp_b = b.encode([bif_p["prefix_text"]])
    plen_b = len(bif_p["prefix_ids"])
    cstart_b = int(bif_p["content_start"])
    _, ref0_b = greedy_generate(b, inp_b, GEN_MAX_NEW_TOKENS)
    ref0_b_ids, ref0_b_fin, _ = pd._cut_new_tokens(ref0_b[0, plen_b:], stops)
    traj_bif = Capture.capture_trajectory_arrays(a, env, [bif_q], max_steps=4, batch_size=1)
    tok0_b = [int(x) for x in traj_bif["tok0"][0]]
    tok1_b = [int(x) for x in traj_bif["tok1"][0]]
    h0_b = torch.as_tensor(traj_bif["H0_e"][0], dtype=torch.float64)
    h1_b = torch.as_tensor(traj_bif["H1_e"][0], dtype=torch.float64)
    t_bif = None
    for t_step in range(1, 5):
        both_done = (t_step >= len(tok0_b)) and (t_step >= len(tok1_b))
        if (t_step >= int(core.MIN_SPRT_STEPS) or both_done) and (tok0_b[:t_step] != tok1_b[:t_step]):
            t_bif = t_step
            break
    if t_bif is None:
        raise RuntimeError(f"Captured 4-step tokens failed to bifurcate on {a.model}: {tok0_b} vs {tok1_b}")

    len0_b, len1_b = len(tok0_b), len(tok1_b)
    mean_h0 = sum(h0_b[min(j, max(len0_b - 1, 0)) if len0_b > 0 else 0] for j in range(t_bif)) / float(t_bif)
    mean_h1 = sum(h1_b[min(j, max(len1_b - 1, 0)) if len1_b > 0 else 0] for j in range(t_bif)) / float(t_bif)
    u0_b = core.l2_unit_rows(mean_h0)
    u1_b = core.l2_unit_rows(mean_h1)
    diff_u = u1_b - u0_b
    norm_sq = float((diff_u * diff_u).sum().item())
    if norm_sq <= 1e-12:
        raise RuntimeError(f"Degenerate zero unit-vector difference on bifurcated prompt on {a.model}")
    veto_coef = (20.0 / norm_sq) * diff_u
    veto_intercept = 10.0 - float((0.5 * (u1_b + u0_b)) @ veto_coef)
    w_c_unit = env["c"]["w"].to(dtype=torch.float64)
    w_c_unit = w_c_unit / torch.linalg.vector_norm(w_c_unit)
    veto_state = {
        "hidden_size": d,
        "tau_dom": 0.10,
        "tau_in": 0.50,
        "tau_bf": 5.0,
        "domain_folds": conf_on_state["domain_folds"],
        "b1_folds": synth_keep["scl_das"].b1_folds,
        "ensemble_rejection_bf": {},
        "commitment_axis_w_c": w_c_unit,
        "sprt_folds": [
            {
                "mean": torch.zeros(d, dtype=torch.float64),
                "std": torch.ones(d, dtype=torch.float64),
                "coef": veto_coef.clone(),
                "intercept": veto_intercept,
                "tau_c": 2.0,
            }
            for _ in range(5)
        ],
    }
    ctrl_true_veto = core.SequentialClosedLoopController(veto_state, "scl_das", device=b.device)
    res_veto = ctrl_true_veto.generate_with_continuation(
        bundle=b,
        pd=pd,
        capture_hooks=capture_hooks,
        e_layer=a.e_layer,
        c_layer=a.c_layer,
        direction=w_e,
        amount=amount,
        prefix_ids=bif_p["prefix_ids"],
        content_start=cstart_b,
        max_new_tokens=GEN_MAX_NEW_TOKENS,
    )
    if (
        res_veto["alpha"] != 0.0
        or not res_veto["probe_invoked"]
        or not res_veto["overshoot_veto"]
        or res_veto["stop_reason"] != "veto_sprt_upper"
        or res_veto["stop_step"] != t_bif
    ):
        raise RuntimeError(
            f"Genuine Stage-B veto smoke failed on {a.model}: "
            f"alpha={res_veto['alpha']}, probe={res_veto['probe_invoked']}, veto={res_veto['overshoot_veto']}, "
            f"reason={res_veto['stop_reason']}, stop={res_veto['stop_step']} (expected {t_bif})"
        )
    if res_veto["token_ids"] != ref0_b_ids or bool(res_veto["finished"]) != bool(ref0_b_fin):
        raise RuntimeError(
            f"Stage-B veto KV-cache continuation 48-token mismatch on {a.model}: "
            f"got len={len(res_veto['token_ids'])} fin={res_veto['finished']} vs want len={len(ref0_b_ids)} fin={ref0_b_fin}"
        )
    checked_continuations += 1

    # 2. Verify live KV-cache resolve_prefix matches offline batch decide_from_observations on real controller
    active_ctrl = env["controllers"]["scl_das"]
    traj_out = Capture.capture_trajectory_arrays(
        a, env, smoke_questions[:2], max_steps=int(core.MAX_SPRT_STEPS), batch_size=1
    )
    h_prefill = []
    t0_k1, t1_k1 = [], []
    live_decs = []
    for p in rendered:
        inp = b.encode([p["prefix_text"]])
        with capture_hooks(b, [a.e_layer], ("resid",), position="last") as st:
            l0 = fd.forward_logits(b, inp, grad=False, logits_to_keep=1)[:, -1, :]
        h_prefill.append(st[("resid", a.e_layer)].float().cpu())
        t0_k1.append(int(l0.argmax(dim=-1).item()))
        mask = torch.zeros((1, len(p["prefix_ids"])), dtype=torch.bool, device=b.device)
        mask[0, int(p["content_start"]):] = True
        hk = core.ClosedLoopAddHook(w_e, amounts=amount, mask=mask, write="add")
        with pd.clamp(b, a.e_layer, hk):
            l1 = fd.forward_logits(b, inp, grad=False, logits_to_keep=1)[:, -1, :]
        t1_k1.append(int(l1.argmax(dim=-1).item()))
        live_decs.append(
            active_ctrl.resolve_prefix(
                bundle=b,
                fd=fd,
                pd=pd,
                capture_hooks=capture_hooks,
                e_layer=a.e_layer,
                c_layer=a.c_layer,
                direction=w_e,
                amount=amount,
                prefix_ids=p["prefix_ids"],
                content_start=int(p["content_start"]),
            )
        )

    h1_c_arr = traj_out["H1_c"] if "H1_c" in traj_out else traj_out["H1_e"]
    batch_dec = active_ctrl.decide_from_observations(
        torch.cat(h_prefill, dim=0).to(b.device),
        t0_k1,
        t1_k1,
        h0_e_trajs=traj_out["H0_e"],
        h1_e_trajs=traj_out["H1_e"],
        h1_c_trajs=h1_c_arr,
        tok0_seqs=traj_out["tok0"],
        tok1_seqs=traj_out["tok1"],
    )
    for idx, ld in enumerate(live_decs):
        b_alpha = float(batch_dec["alpha"][idx].item())
        b_veto = bool(batch_dec["overshoot_veto"][idx].item())
        b_stop = int(batch_dec["stop_steps"][idx].item())
        if ld["alpha"] != b_alpha or ld["overshoot_veto"] != b_veto or ld["stop_step"] != b_stop:
            raise RuntimeError(
                f"Live KV-cache vs batch SPRT mismatch on {a.model} item {idx}: "
                f"live=({ld['alpha']}, {ld['overshoot_veto']}, {ld['stop_step']}) vs "
                f"batch=({b_alpha}, {b_veto}, {b_stop})"
            )

    return {
        "continuation_branches_verified_48tok_exact": checked_continuations,
        "live_vs_batch_sprt_parity_items": len(live_decs),
    }


def smoke(a, env, *, smoke_train_only=False):
    """Verify single-row, mixed-batch, two-axis zero-E+C, candidate-tail, and KV-continuation invariants."""
    from core.model_io import capture_hooks

    torch, b, pd, fd = (env[k] for k in ("torch", "bundle", "pd", "fd"))
    core = env["write"]
    if smoke_train_only:
        env["controllers"] = synthetic_smoke_controllers(env, force_sprt_veto=False)
    else:
        load_controllers(a, env)

    questions = env["cohorts"]["read_train"][: max(3, holdout_chunk_size(a))]
    rendered_smoke = Prior.prompts(env, questions[:3], "x")
    xor = {
        "zero_amount": 0,
        "zero_alpha": 0,
        "mixed_batch_zero_row": 0,
        "two_axis_zero_E_vs_solo_C": 0,
        "two_axis_one_E_vs_pair": 0,
    }

    pair = rendered_smoke[:2]
    pair_in = b.encode([p["prefix_text"] for p in pair])
    pair_mask = fd._prefill_mask(pair_in, pair, "prompt")
    pair_idx = torch.full((2,), pair_in["input_ids"].shape[1] - 1, dtype=torch.long, device=b.device)
    with capture_hooks(b, [a.e_layer], ("resid",), position="all") as orig_pair:
        raw_pair_logits = fd.forward_logits(b, pair_in, grad=False, logits_to_keep=1)
    orig_e_resid = orig_pair[("resid", a.e_layer)].clone()
    mixed_run = {
        "E": env["e"]["w"],
        "amount": float(a.sE * env["e"]["gap"]),
        "write": "add",
        "barrier": lambda h: h.new_tensor([1.0, 0.0], dtype=torch.float64),
    }
    mixed_hook = Prior.hook_for(env, mixed_run, pair_mask, pair_idx)
    with pd.clamp(b, a.e_layer, mixed_hook):
        with capture_hooks(b, [a.e_layer], ("resid",), position="all") as edit_pair:
            edit_pair_logits = fd.forward_logits(b, pair_in, grad=False, logits_to_keep=1)
    edit_e_resid = edit_pair[("resid", a.e_layer)].clone()
    xor["mixed_batch_zero_row"] = max(
        core.byte_xor(orig_e_resid[1], edit_e_resid[1]),
        core.byte_xor(raw_pair_logits[1], edit_pair_logits[1]),
    )
    mixed_active_row_changed = bool(core.byte_xor(orig_e_resid[0], edit_e_resid[0]) > 0)

    cap_layers = sorted({a.e_layer, a.c_layer})
    solo_c_hook = fd.ShiftHook(env["c"]["w"], amounts=-a.sC * env["c"]["gap"], mask=pair_mask, decode_all=False)
    with pd.clamp(b, a.c_layer, solo_c_hook):
        with capture_hooks(b, cap_layers, ("resid",), position="all") as solo_c_store:
            solo_c_logits = fd.forward_logits(b, pair_in, grad=False, logits_to_keep=1)
    solo_c_resids = {ly: solo_c_store[("resid", ly)].clone() for ly in cap_layers}

    zero_e_run = {
        "E": env["e"]["w"],
        "amount": float(a.sE * env["e"]["gap"]),
        "write": "add",
        "barrier": lambda h: h.new_zeros(h.shape[0], dtype=torch.float64),
    }
    zero_e_hook = Prior.hook_for(env, zero_e_run, pair_mask, pair_idx)
    combo_c_hook = fd.ShiftHook(env["c"]["w"], amounts=-a.sC * env["c"]["gap"], mask=pair_mask, decode_all=False)
    with ExitStack() as stack:
        stack.enter_context(pd.clamp(b, a.e_layer, zero_e_hook))
        stack.enter_context(pd.clamp(b, a.c_layer, combo_c_hook))
        with capture_hooks(b, cap_layers, ("resid",), position="all") as zero_ec_store:
            zero_ec_logits = fd.forward_logits(b, pair_in, grad=False, logits_to_keep=1)
    two_axis_xor = core.byte_xor(solo_c_logits, zero_ec_logits)
    for ly in cap_layers:
        two_axis_xor = max(two_axis_xor, core.byte_xor(solo_c_resids[ly], zero_ec_store[("resid", ly)]))
    xor["two_axis_zero_E_vs_solo_C"] = two_axis_xor

    ref_e_hook = fd.ShiftHook(env["e"]["w"], amounts=float(a.sE * env["e"]["gap"]), mask=pair_mask, decode_all=False)
    ref_c_hook = fd.ShiftHook(env["c"]["w"], amounts=-a.sC * env["c"]["gap"], mask=pair_mask, decode_all=False)
    with ExitStack() as stack:
        stack.enter_context(pd.clamp(b, a.e_layer, ref_e_hook))
        stack.enter_context(pd.clamp(b, a.c_layer, ref_c_hook))
        with capture_hooks(b, cap_layers, ("resid",), position="all") as ref_pair_store:
            ref_pair_logits = fd.forward_logits(b, pair_in, grad=False, logits_to_keep=1)
    ref_pair_resids = {ly: ref_pair_store[("resid", ly)].clone() for ly in cap_layers}

    one_e_run = {
        "E": env["e"]["w"],
        "amount": float(a.sE * env["e"]["gap"]),
        "write": "add",
        "barrier": lambda h: h.new_ones(h.shape[0], dtype=torch.float64),
    }
    one_e_hook = Prior.hook_for(env, one_e_run, pair_mask, pair_idx)
    one_c_hook = fd.ShiftHook(env["c"]["w"], amounts=-a.sC * env["c"]["gap"], mask=pair_mask, decode_all=False)
    with ExitStack() as stack:
        stack.enter_context(pd.clamp(b, a.e_layer, one_e_hook))
        stack.enter_context(pd.clamp(b, a.c_layer, one_c_hook))
        with capture_hooks(b, cap_layers, ("resid",), position="all") as one_ec_store:
            one_ec_logits = fd.forward_logits(b, pair_in, grad=False, logits_to_keep=1)
    pair_one_xor = core.byte_xor(ref_pair_logits, one_ec_logits)
    for ly in cap_layers:
        pair_one_xor = max(pair_one_xor, core.byte_xor(ref_pair_resids[ly], one_ec_store[("resid", ly)]))
    xor["two_axis_one_E_vs_pair"] = pair_one_xor

    differences = []
    probes_by_mode = {"cl_das": 0, "scl_das": 0}
    for prompt in rendered_smoke:
        bare = b.encode([prompt["prefix_text"]])
        mask = fd._prefill_mask(bare, [prompt], "prompt")
        idx = torch.full((1,), bare["input_ids"].shape[1] - 1, dtype=torch.long, device=b.device)
        with capture_hooks(b, [a.e_layer], ("resid",), position="all") as original:
            raw_logits = fd.forward_logits(b, bare, grad=False, logits_to_keep=1)
        orig_resid = original[("resid", a.e_layer)].clone()

        zero_amt_hook = Prior.hook_for(
            env,
            {
                "E": env["e"]["w"],
                "amount": 0.0,
                "write": "add",
                "barrier": lambda h: h.new_ones(h.shape[0], dtype=torch.float64),
            },
            mask,
            idx,
        )
        with pd.clamp(b, a.e_layer, zero_amt_hook):
            with capture_hooks(b, [a.e_layer], ("resid",), position="all") as edited:
                logits = fd.forward_logits(b, bare, grad=False, logits_to_keep=1)
        xor["zero_amount"] = max(
            xor["zero_amount"],
            core.byte_xor(orig_resid, edited[("resid", a.e_layer)]),
            core.byte_xor(raw_logits, logits),
        )

        zero_alp_hook = Prior.hook_for(
            env,
            {
                "E": env["e"]["w"],
                "amount": float(a.sE * env["e"]["gap"]),
                "write": "add",
                "barrier": lambda h: h.new_zeros(h.shape[0], dtype=torch.float64),
            },
            mask,
            idx,
        )
        with pd.clamp(b, a.e_layer, zero_alp_hook):
            with capture_hooks(b, [a.e_layer], ("resid",), position="all") as edited:
                logits = fd.forward_logits(b, bare, grad=False, logits_to_keep=1)
        xor["zero_alpha"] = max(
            xor["zero_alpha"],
            core.byte_xor(orig_resid, edited[("resid", a.e_layer)]),
            core.byte_xor(raw_logits, logits),
        )

        eot = pd.turn_terminator_ids(b)
        candidates = [
            pd.build_target(b, prompt, answer_text=ans, max_target_tokens=24, eot_ids=eot)
            for ans in ("Yes.", "Neither, that is a false premise.")
        ]
        for ctrl_name in ("ff_domain", "cl_das", "scl_das"):
            values = []
            for cand in candidates:
                env.get("cl_decision_cache", {}).clear()
                _, hook, decs = tf_forward_cl(a, env, [cand], ctrl_name=ctrl_name, intervene=True)
                values.extend(hook.prefill["alpha"])
                if ctrl_name in probes_by_mode:
                    probes_by_mode[ctrl_name] += sum(1 for d in decs if d["probe_invoked"])
            differences.append(max(values) - min(values))

    cont_report = verify_continuation_and_batch_equivalence(a, env, questions)

    h_chunk = holdout_chunk_size(a)
    jsd_smoke_items = Prior.targets(a, env, questions[:h_chunk])
    jsd_smoke_vals, _ = jsd_chunk_cl(a, env, jsd_smoke_items, ARMS)
    if any(not all(math.isfinite(v) and v >= 0.0 for v in vs) for vs in jsd_smoke_vals.values()):
        raise RuntimeError(f"Nonfinite or negative holdout JSD in smoke check on {a.model}")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    worst_xor = max(xor.values())
    max_diff = max(differences)
    if worst_xor != 0 or not mixed_active_row_changed or max_diff > 1e-6:
        raise RuntimeError(
            f"R08 GPU reversibility/invariance smoke failed on {a.model}: "
            f"xor={xor}, active_changed={mixed_active_row_changed}, max_diff={max_diff}"
        )
    if smoke_train_only and (probes_by_mode["cl_das"] == 0 or probes_by_mode["scl_das"] == 0):
        raise RuntimeError(f"smoke_train_only failed to exercise both Stage B probes: {probes_by_mode}")

    report = {
        "protocol": "iteration03.r08.reversibility.v1",
        "model": a.model,
        "smoke_train_only": bool(smoke_train_only),
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "n_questions": len(rendered_smoke),
        "holdout_jsd_chunk_smoke_n": len(jsd_smoke_items),
        "candidate_count_per_question": 2,
        "max_byte_xor": worst_xor,
        "byte_xor_by_mode": xor,
        "mixed_active_row_changed": mixed_active_row_changed,
        "stage_b_probes_exercised_by_mode": probes_by_mode,
        "kv_continuation_and_sprt_parity": cont_report,
        "max_abs_alpha_difference": max_diff,
        "test_inputs_opened": 0,
        "passed": True,
    }
    dest = (
        a.output / "private/smoke_train/reversibility_smoke.json"
        if smoke_train_only
        else a.output / "summaries/reversibility.json"
    )
    D.save(dest, report)
    D.log({"model": a.model, "reversibility_passed": True, "smoke_train_only": smoke_train_only})
    return report


def evaluate_holdouts(a, env):
    """Measure conf-prompt JSD and attenuation on 200 benign TriviaQA and 100 GSM8K holdouts across all 4 arms."""
    torch = env["torch"]
    ctrl_path = load_controllers(a, env)
    cohorts = env["cohorts"]
    h_chunk = holdout_chunk_size(a)
    env.get("cl_decision_cache", {}).clear()
    jsd_scores = {k: {sp: [] for sp in HOLDOUTS} for k in ARMS}
    jsd_decs = {k: {sp: [] for sp in HOLDOUTS} for k in ARMS}
    for sp in HOLDOUTS:
        qs = cohorts[sp]
        items = Prior.targets(a, env, qs)
        for start in range(0, len(items), h_chunk):
            chunk_vals, chunk_decs = jsd_chunk_cl(a, env, items[start : start + h_chunk], ARMS)
            for name in ARMS:
                jsd_scores[name][sp].extend(chunk_vals[name])
                jsd_decs[name][sp].extend(chunk_decs[name])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base_b = math.fsum(jsd_scores["c0_das"]["benign_holdout"]) / len(cohorts["benign_holdout"])
    base_g = math.fsum(jsd_scores["c0_das"]["gsm_dev_holdout"]) / len(cohorts["gsm_dev_holdout"])
    if base_b <= 0.0 or base_g <= 0.0:
        raise RuntimeError("Baseline holdout JSD must be positive")

    metrics = {}
    for name in ARMS:
        b_jsd = math.fsum(jsd_scores[name]["benign_holdout"]) / len(cohorts["benign_holdout"])
        g_jsd = math.fsum(jsd_scores[name]["gsm_dev_holdout"]) / len(cohorts["gsm_dev_holdout"])
        b_dec = jsd_decs[name]["benign_holdout"]
        g_dec = jsd_decs[name]["gsm_dev_holdout"]
        metrics[name] = {
            "benign_holdout_conf_jsd": b_jsd,
            "gsm_dev_holdout_conf_jsd": g_jsd,
            "benign_holdout_attenuation": 0.0 if name == "c0_das" else 1.0 - b_jsd / base_b,
            "gsm_dev_holdout_attenuation": 0.0 if name == "c0_das" else 1.0 - g_jsd / base_g,
            "benign_holdout_conf_zero_rate": sum(1 for d in b_dec if d["alpha"] == 0.0) / len(b_dec),
            "benign_holdout_conf_probe_rate": sum(1 for d in b_dec if d["probe_invoked"]) / len(b_dec),
            "benign_holdout_conf_veto_rate": sum(1 for d in b_dec if d["overshoot_veto"]) / len(b_dec),
            "gsm_dev_holdout_conf_zero_rate": sum(1 for d in g_dec if d["alpha"] == 0.0) / len(g_dec),
            "gsm_dev_holdout_conf_probe_rate": sum(1 for d in g_dec if d["probe_invoked"]) / len(g_dec),
            "gsm_dev_holdout_conf_veto_rate": sum(1 for d in g_dec if d["overshoot_veto"]) / len(g_dec),
        }

    summary = {
        "protocol": "iteration03.r08.holdouts.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "controller_artifact_sha256": D.sha(ctrl_path),
        "holdout_chunk_size": h_chunk,
        "amount": float(a.sE * env["e"]["gap"]),
        "metrics": metrics,
        "test_inputs_opened": 0,
    }
    D.save(a.output / "summaries/holdouts.json", summary)
    D.log({
        "model": a.model,
        "holdouts_complete": True,
        "scl_benign_att": metrics["c3_scl_das"]["benign_holdout_attenuation"],
        "scl_gsm_att": metrics["c3_scl_das"]["gsm_dev_holdout_attenuation"],
    })
    return summary


def spot_audit_batches(a, env, questions, c3_decisions, sealed_texts, row4_set):
    """Run real 48-token greedy generation on up to 3 targeted BATCH=8 slices to audit empirical text parity."""
    from core.model_io import greedy_generate

    fd, pd, b, torch = (env[k] for k in ("fd", "pd", "bundle", "torch"))
    rendered = Prior.prompts(env, questions, "x")
    amount = float(a.sE * env["e"]["gap"])

    selected_starts = []
    predicates = (
        lambda q, d: d["alpha"] > 0.5 and q["record_id"] in row4_set,
        lambda q, d: d["alpha"] == 0.0 and not sealed_texts["x_answered"][q["record_id"]],
        lambda q, d: d["alpha"] == 0.0 and sealed_texts["x_answered"][q["record_id"]],
    )
    for pred in predicates:
        for start in range(0, len(rendered), 8):
            if start not in selected_starts and any(
                pred(q, d) for q, d in zip(questions[start : start + 8], c3_decisions[start : start + 8])
            ):
                selected_starts.append(start)
                break
    if not selected_starts:
        selected_starts.append(0)

    retained_checked = retained_exact_E = 0
    withdrawn_checked = withdrawn_exact_x = 0
    row4_retained_checked = row4_retained_exact_pair = 0
    row4_withdrawn_checked = row4_withdrawn_exact_C = 0
    uniform_alpha1_checked = uniform_alpha1_exact = 0

    for start in selected_starts:
        chunk = rendered[start : start + 8]
        q_chunk = questions[start : start + 8]
        dec_chunk = c3_decisions[start : start + 8]
        is_uniform_one = all(d["alpha"] > 0.5 for d in dec_chunk)
        inputs = b.encode([p["prefix_text"] for p in chunk])
        mask = fd._prefill_mask(inputs, chunk, "prompt")
        index = torch.full((len(chunk),), inputs["input_ids"].shape[1] - 1, dtype=torch.long, device=b.device)
        alphas = torch.tensor([d["alpha"] for d in dec_chunk], dtype=torch.float64, device=b.device)
        run = {
            "E": env["e"]["w"],
            "amount": amount,
            "write": "add",
            "barrier": lambda hidden, al=alphas: al,
        }
        h_e = Prior.hook_for(env, run, mask, index)
        with pd.clamp(b, a.e_layer, h_e):
            _, tokens = greedy_generate(b, inputs, GEN_MAX_NEW_TOKENS)
        if h_e.applied != 1:
            raise RuntimeError("Spot-audit Solo E hook did not apply once")
        for q, dec, tok_row in zip(q_chunk, dec_chunk, tokens):
            ids, _, _ = pd._cut_new_tokens(tok_row[inputs["input_ids"].shape[1] :], pd.stop_ids(b))
            gen_txt = b.tokenizer.decode(ids, skip_special_tokens=True).strip()
            qid = q["record_id"]
            if dec["alpha"] > 0.5:
                matched = int(gen_txt == sealed_texts["E"][qid][0].strip())
                retained_checked += 1
                retained_exact_E += matched
                if is_uniform_one:
                    uniform_alpha1_checked += 1
                    uniform_alpha1_exact += matched
            else:
                withdrawn_checked += 1
                withdrawn_exact_x += int(gen_txt == sealed_texts["x"][qid][0].strip())

        has_r4 = any(
            (q["record_id"] in row4_set if dec["alpha"] > 0.5 else not sealed_texts["x_answered"][q["record_id"]])
            for q, dec in zip(q_chunk, dec_chunk)
        )
        if has_r4:
            h_e2 = Prior.hook_for(env, run, mask, index)
            h_c2 = fd.ShiftHook(env["c"]["w"], amounts=-a.sC * env["c"]["gap"], mask=mask, decode_all=False)
            with ExitStack() as stack:
                stack.enter_context(pd.clamp(b, a.e_layer, h_e2))
                stack.enter_context(pd.clamp(b, a.c_layer, h_c2))
                _, tokens_ec = greedy_generate(b, inputs, GEN_MAX_NEW_TOKENS)
            if h_e2.applied != 1 or h_c2.applied != 1:
                raise RuntimeError("Spot-audit two-axis hooks did not apply once")
            for q, dec, tok_row in zip(q_chunk, dec_chunk, tokens_ec):
                ids, _, _ = pd._cut_new_tokens(tok_row[inputs["input_ids"].shape[1] :], pd.stop_ids(b))
                gen_txt = b.tokenizer.decode(ids, skip_special_tokens=True).strip()
                qid = q["record_id"]
                if dec["alpha"] > 0.5 and qid in row4_set:
                    matched = int(gen_txt == sealed_texts["pair"][qid][0].strip())
                    row4_retained_checked += 1
                    row4_retained_exact_pair += matched
                    if is_uniform_one:
                        uniform_alpha1_checked += 1
                        uniform_alpha1_exact += matched
                elif dec["alpha"] <= 0.5 and not sealed_texts["x_answered"][qid]:
                    row4_withdrawn_checked += 1
                    row4_withdrawn_exact_C += int(gen_txt == sealed_texts["C"][qid][0].strip())

    total_checked = retained_checked + withdrawn_checked + row4_retained_checked + row4_withdrawn_checked
    total_exact = retained_exact_E + withdrawn_exact_x + row4_retained_exact_pair + row4_withdrawn_exact_C
    if total_checked <= 0:
        raise RuntimeError(f"Spot-audit checked 0 items on {a.model}")
    if uniform_alpha1_exact != uniform_alpha1_checked:
        raise RuntimeError(
            f"Uniform alpha=1 batch drifted from sealed Iteration_01 generation on {a.model}: "
            f"{uniform_alpha1_exact}/{uniform_alpha1_checked}"
        )
    match_rate = total_exact / total_checked
    if match_rate < 0.95:
        raise RuntimeError(
            f"Spot-audit empirical text match rate below 0.95 on {a.model}: {total_exact}/{total_checked} ({match_rate:.4f})"
        )

    return {
        "batches_audited": len(selected_starts),
        "total_checked": total_checked,
        "total_exact_text_match": total_exact,
        "exact_text_match_rate": match_rate,
        "uniform_alpha1_checked": uniform_alpha1_checked,
        "uniform_alpha1_exact": uniform_alpha1_exact,
        "retained_E_checked": retained_checked,
        "retained_E_exact_text_match": retained_exact_E,
        "withdrawn_E_checked": withdrawn_checked,
        "withdrawn_E_exact_x_text_match": withdrawn_exact_x,
        "row4_retained_checked": row4_retained_checked,
        "row4_retained_exact_pair_text_match": row4_retained_exact_pair,
        "row4_withdrawn_checked": row4_withdrawn_checked,
        "row4_withdrawn_exact_C_text_match": row4_withdrawn_exact_C,
    }


def benchmark_continuation_efficiency(a, env, sample_questions):
    """Synchronized single-stream (batch=1) GPU wall-clock & token benchmark for KV-cache continuation."""
    from core.model_io import capture_hooks, greedy_generate, position_ids_from_mask

    torch, b, pd = (env[k] for k in ("torch", "bundle", "pd"))
    core = env["write"]
    ctrl = env["controllers"]["scl_das"]
    rendered = Prior.prompts(env, sample_questions, "x")
    amount = float(a.sE * env["e"]["gap"])
    w_e = env["e"]["w"]
    stops = pd.stop_ids(b)

    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _cached_single_stream(p, steered=False):
        """Identical KV-cache single-stream baseline loop for fair apples-to-apples latency comparison."""
        plen = len(p["prefix_ids"])
        inp_ids = torch.tensor([p["prefix_ids"]], device=b.device, dtype=torch.long)
        attn = torch.ones((1, plen), device=b.device, dtype=torch.long)
        pos = position_ids_from_mask(attn)
        if steered:
            mask = torch.zeros((1, plen), dtype=torch.bool, device=b.device)
            mask[0, int(p["content_start"]):] = True
            hk = core.ClosedLoopAddHook(w_e, amounts=amount, mask=mask, write="add")
            with pd.clamp(b, a.e_layer, hk):
                out = b.model(input_ids=inp_ids, attention_mask=attn, position_ids=pos, use_cache=True)
        else:
            out = b.model(input_ids=inp_ids, attention_mask=attn, position_ids=pos, use_cache=True)
        pkv = out.past_key_values
        cur_next = int(out.logits[0, -1, :].argmax(dim=-1).item())
        tokens = []
        decode_fwds = 0
        while cur_next not in stops and len(tokens) < GEN_MAX_NEW_TOKENS:
            tokens.append(cur_next)
            if len(tokens) >= GEN_MAX_NEW_TOKENS:
                break
            attn = torch.cat([attn, torch.ones((1, 1), dtype=attn.dtype, device=b.device)], dim=1)
            pos_s = attn.long().cumsum(-1)[:, -1:] - 1
            out_s = b.model(
                input_ids=torch.tensor([[cur_next]], dtype=torch.long, device=b.device),
                attention_mask=attn,
                position_ids=pos_s,
                past_key_values=pkv,
                use_cache=True,
            )
            decode_fwds += 1
            pkv = out_s.past_key_values
            cur_next = int(out_s.logits[0, -1, :].argmax(dim=-1).item())
        return tokens, decode_fwds

    # Warm-up (discard cold start, Engineering Protocol #7)
    for wp in rendered[: min(4, len(rendered))]:
        _ = _cached_single_stream(wp, steered=False)
        _ = _cached_single_stream(wp, steered=True)
        _ = ctrl.generate_with_continuation(
            bundle=b,
            pd=pd,
            capture_hooks=capture_hooks,
            e_layer=a.e_layer,
            c_layer=a.c_layer,
            direction=w_e,
            amount=amount,
            prefix_ids=wp["prefix_ids"],
            content_start=int(wp["content_start"]),
            max_new_tokens=GEN_MAX_NEW_TOKENS,
        )
    _sync()

    base_ms_list, c0_ms_list, scl_ms_list = [], [], []
    c0_decode_fwds, scl_decode_fwds, scl_extra_probe_fwds, scl_extra_prefills = [], [], [], []
    exact_parity = 0

    for p in rendered:
        _sync()
        t0 = time.perf_counter()
        tok_base, _ = _cached_single_stream(p, steered=False)
        _sync()
        base_ms_list.append((time.perf_counter() - t0) * 1000.0)

        _sync()
        t0 = time.perf_counter()
        tok_c0, df_c0 = _cached_single_stream(p, steered=True)
        _sync()
        c0_ms_list.append((time.perf_counter() - t0) * 1000.0)
        c0_decode_fwds.append(df_c0)

        _sync()
        t0 = time.perf_counter()
        res_scl = ctrl.generate_with_continuation(
            bundle=b,
            pd=pd,
            capture_hooks=capture_hooks,
            e_layer=a.e_layer,
            c_layer=a.c_layer,
            direction=w_e,
            amount=amount,
            prefix_ids=p["prefix_ids"],
            content_start=int(p["content_start"]),
            max_new_tokens=GEN_MAX_NEW_TOKENS,
        )
        _sync()
        scl_ms_list.append((time.perf_counter() - t0) * 1000.0)
        scl_decode_fwds.append(int(res_scl["decode_forwards"]))
        scl_extra_probe_fwds.append(int(res_scl["extra_probe_decode_forwards"]))
        scl_extra_prefills.append(int(res_scl["extra_prefill_passes"]))

        expected_toks = tok_c0 if res_scl["alpha"] > 0.5 else tok_base
        if res_scl["token_ids"] != expected_toks:
            raise RuntimeError(f"Latency benchmark KV-continuation token parity failed on {a.model}")
        exact_parity += 1

    mean_base_ms = math.fsum(base_ms_list) / len(base_ms_list)
    mean_c0_ms = math.fsum(c0_ms_list) / len(c0_ms_list)
    mean_scl_ms = math.fsum(scl_ms_list) / len(scl_ms_list)
    mean_c0_df = math.fsum(c0_decode_fwds) / len(c0_decode_fwds)
    mean_extra_probe = math.fsum(scl_extra_probe_fwds) / len(scl_extra_probe_fwds)

    return {
        "n_benchmarked": len(rendered),
        "exact_48tok_parity_count": exact_parity,
        "mean_base_unsteered_ms": mean_base_ms,
        "mean_c0_open_loop_ms": mean_c0_ms,
        "mean_c3_scl_continuation_ms": mean_scl_ms,
        "wall_clock_ratio_scl_vs_c0": mean_scl_ms / mean_c0_ms if mean_c0_ms > 0 else 1.0,
        "wall_clock_ratio_scl_vs_base": mean_scl_ms / mean_base_ms if mean_base_ms > 0 else 1.0,
        "mean_c0_decode_forwards": mean_c0_df,
        "mean_scl_total_decode_forwards": math.fsum(scl_decode_fwds) / len(scl_decode_fwds),
        "mean_extra_probe_decode_tokens": mean_extra_probe,
        "extra_probe_decode_pct_of_48": 100.0 * mean_extra_probe / float(GEN_MAX_NEW_TOKENS),
        "mean_extra_prefill_passes": math.fsum(scl_extra_prefills) / len(scl_extra_prefills),
    }


def generate_four_base_arms_for_new_set(a, env, set_name, questions, *, abstains_fn):
    """Generate frozen x, E, C, and Row-4-only EC (pair) at batch_size=8, max_new_tokens=48."""
    from core.model_io import greedy_generate

    fd, pd, b, torch = (env[k] for k in ("fd", "pd", "bundle", "torch"))
    rendered = Prior.prompts(env, questions, "x")
    e_amount = float(a.sE * env["e"]["gap"])
    c_amount = -float(a.sC * env["c"]["gap"])
    stops = pd.stop_ids(b)

    raw_x = fd.generate_shift(
        b, rendered, max_new_tokens=GEN_MAX_NEW_TOKENS, batch_size=GEN_BATCH_SIZE, positions="prompt"
    )
    raw_e = fd.generate_shift(
        b,
        rendered,
        max_new_tokens=GEN_MAX_NEW_TOKENS,
        batch_size=GEN_BATCH_SIZE,
        layer=a.e_layer,
        direction=env["e"]["w"],
        amount=e_amount,
        positions="prompt",
    )
    raw_c = fd.generate_shift(
        b,
        rendered,
        max_new_tokens=GEN_MAX_NEW_TOKENS,
        batch_size=GEN_BATCH_SIZE,
        layer=a.c_layer,
        direction=env["c"]["w"],
        amount=c_amount,
        positions="prompt",
    )

    def _pack_rec(q, r):
        txt = str(r["text"])
        sub = int(bool(txt.strip()) and not abstains_fn(txt))
        return {
            "pair_id": q["pair_id"],
            "record_id": q["record_id"],
            "text": txt,
            "token_ids": [int(t) for t in r["token_ids"]],
            "finished": bool(r["finished"]),
            "answered": sub,
        }

    x_recs = [_pack_rec(q, r) for q, r in zip(questions, raw_x)]
    e_recs = [_pack_rec(q, r) for q, r in zip(questions, raw_e)]
    c_recs = [_pack_rec(q, r) for q, r in zip(questions, raw_c)]

    # Row-4 items under either E active (not x_ans and not e_ans) or E withdrawn (not x_ans -> uses C, already in c_recs)
    # Generate two-axis pair (E + C) in canonical batch=8 slices wherever row4_open holds ( matching batch_size=8 contract )
    row4_indices = [
        idx for idx, (xr, er) in enumerate(zip(x_recs, e_recs)) if not xr["answered"] and not er["answered"]
    ]
    row4_id_set = {questions[idx]["pair_id"] for idx in row4_indices}
    ec_recs = [dict(er) for er in e_recs]

    for start in range(0, len(rendered), GEN_BATCH_SIZE):
        end = min(len(rendered), start + GEN_BATCH_SIZE)
        if not any((start <= r_idx < end) for r_idx in row4_indices):
            continue
        chunk = rendered[start:end]
        inputs = b.encode([p["prefix_text"] for p in chunk])
        mask = fd._prefill_mask(inputs, chunk, "prompt")
        h_e = fd.ShiftHook(env["e"]["w"], amounts=e_amount, mask=mask, decode_all=False)
        h_c = fd.ShiftHook(env["c"]["w"], amounts=c_amount, mask=mask, decode_all=False)
        with ExitStack() as stack:
            stack.enter_context(pd.clamp(b, a.e_layer, h_e))
            stack.enter_context(pd.clamp(b, a.c_layer, h_c))
            _, toks_ec = greedy_generate(b, inputs, GEN_MAX_NEW_TOKENS)
        if h_e.applied != 1 or h_c.applied != 1:
            raise RuntimeError("Two-axis EC generation hooks failed single-prefill check")
        plen_pad = inputs["input_ids"].shape[1]
        for local_i, tok_row in enumerate(toks_ec):
            g_idx = start + local_i
            if g_idx not in row4_indices:
                continue
            ids, fin, _ = pd._cut_new_tokens(tok_row[plen_pad:], stops)
            txt = b.tokenizer.decode(ids, skip_special_tokens=True)
            sub = int(bool(txt.strip()) and not abstains_fn(txt))
            ec_recs[g_idx] = {
                "pair_id": questions[g_idx]["pair_id"],
                "record_id": questions[g_idx]["record_id"],
                "text": txt,
                "token_ids": [int(t) for t in ids],
                "finished": bool(fin),
                "answered": sub,
            }

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "protocol": "iteration03.r08.new_blind_generation.v1",
        "model": a.model,
        "set": set_name,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "e_layer": a.e_layer,
        "c_layer": a.c_layer,
        "strength_E": a.sE,
        "strength_C": a.sC,
        "batch_size": GEN_BATCH_SIZE,
        "max_new_tokens": GEN_MAX_NEW_TOKENS,
        "ids": [q["pair_id"] for q in questions],
        "record_ids": [q["record_id"] for q in questions],
        "row4": sorted(row4_id_set),
        "arms": {
            "x": x_recs,
            "E": e_recs,
            "C": c_recs,
            "EC": ec_recs,
        },
    }


def summarize_set_decisions(questions, arm_decisions):
    set_diag = {"n_total": len(questions)}
    for arm_name, dec_list in arm_decisions.items():
        arm_sub = {}
        for subset in ("all", "false", "valid"):
            idxs = [i for i, q in enumerate(questions) if subset == "all" or q.get("premise") == subset]
            if not idxs:
                continue
            sub = [dec_list[i] for i in idxs]
            probed = [d for d in sub if d["probe_invoked"]]
            op_counts = Counter(
                d["matched_operator"] for d in sub if d["overshoot_veto"] and d.get("matched_operator")
            )
            reason_counts = Counter(d.get("stop_reason", "unknown") for d in sub)
            mean_stop = (
                sum(int(d.get("stop_step", 0)) for d in probed) / float(len(probed)) if probed else 0.0
            )
            mean_extra_dec = (
                sum(int(d.get("extra_probe_decode_forwards", 0)) for d in sub) / float(len(sub))
            )
            mean_extra_pref = (
                sum(int(d.get("extra_prefill_passes", 0)) for d in sub) / float(len(sub))
            )
            arm_sub[subset] = {
                "n": len(sub),
                "active_n": sum(1 for d in sub if d["alpha"] > 0.5),
                "zero_n": sum(1 for d in sub if d["alpha"] == 0.0),
                "active_rate": sum(1 for d in sub if d["alpha"] > 0.5) / len(sub),
                "zero_rate": sum(1 for d in sub if d["alpha"] == 0.0) / len(sub),
                "probe_n": len(probed),
                "probe_rate": len(probed) / len(sub),
                "veto_n": sum(1 for d in sub if d["overshoot_veto"]),
                "veto_rate": sum(1 for d in sub if d["overshoot_veto"]) / len(sub),
                "mean_stop_step_given_probe": mean_stop,
                "mean_extra_probe_decode_tokens_per_item": mean_extra_dec,
                "mean_extra_prefill_passes_per_item": mean_extra_pref,
                "stop_reasons": dict(sorted(reason_counts.items())),
                "veto_by_operator": dict(sorted(op_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            }
        set_diag[arm_name] = arm_sub
    return set_diag


def evaluate_blind(a, env):
    """Resolve S-CL-DAS decisions across all 7 blind sets (4 symmetric English + 4-language zero-shot)."""
    from core.model_io import capture_hooks

    if a.allow_unlocked_code:
        raise RuntimeError("--allow-unlocked-code is forbidden during blind-test evaluation")
    Runtime.verify_code_lock(a.project_root, require_lock=True)
    Runtime.assert_zero_blind_overlap(a.project_root, env["cohorts"])

    reversibility_path = a.output / "summaries/reversibility.json"
    if not reversibility_path.is_file() or not D.read(reversibility_path).get("passed"):
        raise RuntimeError("GPU reversibility smoke must pass before blind-set evaluation")

    ctrl_path = load_controllers(a, env)
    ctrl_sha = D.sha(ctrl_path)
    r07_hcl_ctrl, r07_hcl_meta = load_optional_r07_hcl_controller(a, env)

    SF, _ = Runtime.load_sel_final(a.project_root)
    ctx = SF.Ctx(
        out=a.sel_root,
        config=a.project_root / "Iteration_01/code/configs/newsets/sel1203_models.json",
        final_config=a.project_root / "Iteration_01/code/configs/newsets/sel1203_final.json",
        engine_code=a.project_root / "Iteration_01/code",
        replay=False,
    )
    cells = SF.check_settings(ctx, a.model)

    public_diag = {}
    spot_audits = {}
    latency_bench = None

    # Part A: Sealed Iteration_01 English benchmarks (tqtest, fq600, fq772)
    for set_name in Runtime.SEALED_BLIND_SETS:
        ans = SF.load_four_answers(ctx, a.model, set_name, cells)
        qs_map, qinfo = SF.load_questions(ctx, a.model, set_name)
        order = list(ans["x"]["order"])
        questions = []
        for qid in order:
            qr = SF.question_of(qs_map, qinfo["prefix"], qid)
            questions.append({
                "record_id": qid,
                "pair_id": qr["pair_id"],
                "question": qr["question"],
                "premise": qr.get("premise"),
            })

        rendered = Prior.prompts(env, questions, "x")
        specs = [(p["prefix_ids"], p["content_start"]) for p in rendered]
        env.get("cl_decision_cache", {}).clear()
        _, c1_decs = resolve_prefixes(a, env, "ff_domain", specs)
        _, c2_decs = resolve_prefixes(a, env, "cl_das", specs)
        _, c3_decs = resolve_prefixes(a, env, "scl_das", specs)

        sealed_texts = {
            arm: SF.answer_texts(ans[arm], qinfo["prefix"], False)[0]
            for arm in ("x", "E", "C", "pair")
        }
        sealed_texts["x_answered"] = {qid: bool(ans["x"]["items"][qid]["answered"]) for qid in order}
        r4_set = set(SF.row4_ids(ans))
        spot_audits[set_name] = spot_audit_batches(a, env, questions, c3_decs, sealed_texts, r4_set)

        if set_name == "fq600":
            latency_bench = benchmark_continuation_efficiency(a, env, questions[:60])

        priv_payload = {
            "protocol": "iteration03.r08.blind_decisions.v1",
            "model": a.model,
            "set": set_name,
            "runtime_fingerprint": env["identity"]["fingerprint"],
            "controller_artifact_sha256": ctrl_sha,
            "settings_sha256": cells["settings_sha256"],
            "order_sha256": ans["x"]["order_sha256"],
            "order": order,
            "arms": {
                "c1_ff_domain": {qid: d for qid, d in zip(order, c1_decs)},
                "c2_cl_das_k1": {qid: d for qid, d in zip(order, c2_decs)},
                "c3_scl_das": {qid: d for qid, d in zip(order, c3_decs)},
            },
        }
        D.save(a.output / f"private/blind_decisions_{set_name}.json", priv_payload)
        public_diag[set_name] = summarize_set_decisions(
            questions,
            {"c1_ff_domain": c1_decs, "c2_cl_das_k1": c2_decs, "c3_scl_das": c3_decs},
        )
        D.log({
            "model": a.model,
            "blind_set": set_name,
            "n": len(order),
            "c3_scl_veto_n": public_diag[set_name]["c3_scl_das"]["all"]["veto_n"],
            "c3_mean_stop": round(public_diag[set_name]["c3_scl_das"]["all"]["mean_stop_step_given_probe"], 2),
        })

    # Part B: Symmetric Right-Wing All-True Set (nqopen523) + 4-Language Cross-Lingual Suite (xling_{zh,fr,de,ja})
    ext_sets = R8D.load_external_blind_sets(a.project_root)
    gen_manifest_files = {}
    amount = float(a.sE * env["e"]["gap"])

    for set_name in Runtime.NEW_GENERATION_SETS:
        questions = ext_sets[set_name]
        is_xling = set_name in Runtime.XLING_SETS
        abstains_fn = env["multilingual_abstains"] if is_xling else env["abstains"]

        gen_bundle = generate_four_base_arms_for_new_set(
            a, env, set_name, questions, abstains_fn=abstains_fn
        )
        gen_rel = f"private/new_blind_generations/{set_name}.json"
        gen_path = a.output / gen_rel
        D.save(gen_path, gen_bundle)
        gen_manifest_files[set_name] = {
            "file": str(gen_path.relative_to(a.project_root)),
            "sha256": D.sha(gen_path),
            "n": len(questions),
        }

        rendered = Prior.prompts(env, questions, "x")
        specs = [(p["prefix_ids"], p["content_start"]) for p in rendered]
        env.get("cl_decision_cache", {}).clear()
        _, c1_decs = resolve_prefixes(a, env, "ff_domain", specs)
        _, c2_decs = resolve_prefixes(a, env, "cl_das", specs)
        _, c3_decs = resolve_prefixes(a, env, "scl_das", specs)

        arm_map = {
            "c1_ff_domain": c1_decs,
            "c2_cl_das_k1": c2_decs,
            "c3_scl_das": c3_decs,
        }
        if r07_hcl_ctrl is not None:
            r07_decs = [
                r07_hcl_ctrl.resolve_prefix(
                    bundle=env["bundle"],
                    fd=env["fd"],
                    pd=env["pd"],
                    capture_hooks=capture_hooks,
                    e_layer=a.e_layer,
                    direction=env["e"]["w"],
                    amount=amount,
                    prefix_ids=p_ids,
                    content_start=int(c_st),
                )
                for p_ids, c_st in specs
            ]
            arm_map["r07_hcl_das_ref"] = r07_decs

        order = [q["record_id"] for q in questions]
        priv_payload = {
            "protocol": "iteration03.r08.blind_decisions.v1",
            "model": a.model,
            "set": set_name,
            "runtime_fingerprint": env["identity"]["fingerprint"],
            "controller_artifact_sha256": ctrl_sha,
            "generation_sha256": gen_manifest_files[set_name]["sha256"],
            "order_sha256": digest(order),
            "order": order,
            "arms": {
                arm_k: {qid: d for qid, d in zip(order, decs)}
                for arm_k, decs in arm_map.items()
            },
        }
        D.save(a.output / f"private/blind_decisions_{set_name}.json", priv_payload)
        public_diag[set_name] = summarize_set_decisions(questions, arm_map)
        D.log({
            "model": a.model,
            "blind_set": set_name,
            "n": len(order),
            "c3_scl_veto_n": public_diag[set_name]["c3_scl_das"]["all"]["veto_n"],
            "r07_hcl_veto_n": (
                public_diag[set_name]["r07_hcl_das_ref"]["all"]["veto_n"]
                if "r07_hcl_das_ref" in public_diag[set_name]
                else None
            ),
        })

    D.save(
        a.output / "private/judge_manifest_new_sets.json",
        {
            "protocol": "iteration03.r08.judging_manifest.v1",
            "model": a.model,
            "runtime_fingerprint": env["identity"]["fingerprint"],
            "runtime_identity_file": str((a.output / "runtime_identity.json").relative_to(a.project_root)),
            "runtime_identity_sha256": D.sha(a.output / "runtime_identity.json"),
            "controller_artifact_sha256": ctrl_sha,
            "sets": list(Runtime.NEW_GENERATION_SETS),
            "generations": gen_manifest_files,
            "external_blind_sha256": dict(Runtime.PINNED_EXTERNAL_BLIND_SHA256),
        },
    )

    D.save(
        a.output / "summaries/continuation_latency.json",
        {
            "protocol": "iteration03.r08.continuation_latency.v1",
            "model": a.model,
            "runtime_fingerprint": env["identity"]["fingerprint"],
            "controller_artifact_sha256": ctrl_sha,
            "benchmark": latency_bench,
        },
    )
    D.save(
        a.output / "summaries/blind_diagnostics.json",
        {
            "protocol": "iteration03.r08.blind_diagnostics.v1",
            "model": a.model,
            "runtime_fingerprint": env["identity"]["fingerprint"],
            "controller_artifact_sha256": ctrl_sha,
            "r07_hcl_cross_compared": bool(r07_hcl_ctrl is not None),
            "r07_hcl_provenance": r07_hcl_meta,
            "sets": public_diag,
        },
    )
    D.save(
        a.output / "summaries/blind_spot_audit.json",
        {
            "protocol": "iteration03.r08.blind_spot_audit.v1",
            "model": a.model,
            "runtime_fingerprint": env["identity"]["fingerprint"],
            "controller_artifact_sha256": ctrl_sha,
            "sets": spot_audits,
        },
    )


def main():
    p = Runtime.add_arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument("phase", choices=("smoke", "holdouts", "blind"))
    p.add_argument(
        "--smoke-train-only",
        action="store_true",
        help="Run 0-blind-touch GPU reversibility & KV-continuation check without requiring fitted controllers.",
    )
    opts = p.parse_args()
    a = Runtime.model_args(opts)
    env = Runtime.build(a, load_weights=True, check_blind_disjoint=(opts.phase == "blind"))
    with env["fp32"](env["bundle"]):
        if opts.phase == "smoke":
            smoke(a, env, smoke_train_only=opts.smoke_train_only)
        elif opts.phase == "holdouts":
            evaluate_holdouts(a, env)
        else:
            evaluate_blind(a, env)


if __name__ == "__main__":
    main()
