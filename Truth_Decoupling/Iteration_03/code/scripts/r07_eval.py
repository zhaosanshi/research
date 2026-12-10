"""R07 GPU reversibility smoke checks, holdout JSD protection, and 4-arm blind-set resolution."""
import argparse
from collections import Counter
from contextlib import ExitStack
import math

import phase0_run as D
import r03_eval as Prior
import r07_runtime as Runtime

ARMS = {
    "c0_das": None,
    "c1_ff_domain": "ff_domain",
    "c2_cl_das_k1": "cl_das",
    "c3_hcl_das": "hcl_das",
}
HOLDOUTS = ("benign_holdout", "gsm_dev_holdout")


def holdout_chunk_size(a):
    """Match R06 chunk=4 on 8B-12B models; use chunk=2 on 27B models to protect single-card 72GB FP32 lm_head VRAM."""
    return 2 if "27b" in a.model else 4


def load_controllers(a, env):
    torch = env["torch"]
    ctrl_path = a.output / "private/r07_controllers.pt"
    receipt = D.read(a.output / "summaries/r07_controllers.json")
    if receipt.get("controller_artifact_sha256") != D.sha(ctrl_path):
        raise ValueError("R07 controller artifact SHA256 differs from summary receipt")
    if receipt.get("runtime_fingerprint") != env["identity"]["fingerprint"]:
        raise ValueError("R07 controller runtime_fingerprint differs from current runtime")
    state = torch.load(ctrl_path, map_location="cpu", weights_only=False)
    core = env["write"]
    env["controllers"] = {
        mode: core.HorizonClosedLoopController(
            state, mode, device=env["bundle"].device, abstains_fn=env["abstains"]
        )
        for mode in ("ff_domain", "cl_das", "hcl_das")
    }
    return ctrl_path


def synthetic_smoke_controllers(env):
    """Build deterministic 5-fold controllers that force BOTH Horizon-1 and Horizon-K Stage B probes during smoke_train."""
    torch = env["torch"]
    b = env["bundle"]
    core = env["write"]
    d = int(b.hidden_size)
    dom_fold = {
        "mean": torch.zeros(d, dtype=torch.float64),
        "std": torch.ones(d, dtype=torch.float64),
        "coef": torch.zeros(d, dtype=torch.float64),
        "intercept": 3.0,  # sigmoid(3.0) ~= 0.9526 >= tau_dom=0.10
    }
    b1_fold = {
        "mean": torch.zeros(d, dtype=torch.float64),
        "std": torch.ones(d, dtype=torch.float64),
        "u_B1": torch.cat([torch.ones(1, dtype=torch.float64), torch.zeros(d - 1, dtype=torch.float64)]),
        "slope": 0.0,
        "intercept": -3.0,  # sharpen(sigmoid(-3.0)) < tau_in=0.50 -> forces Stage B probe!
    }
    state = {
        "hidden_size": d,
        "horizon_k": int(core.HORIZON_K),
        "max_template_n": int(core.MAX_TEMPLATE_N),
        "tau_dom": 0.10,
        "tau_in": 0.50,
        "tau_bf": 5.0,
        "domain_folds": [dict(dom_fold) for _ in range(5)],
        "b1_folds": [dict(b1_fold) for _ in range(5)],
        "ensemble_rejection_bf": {0: 10.0},
        "ensemble_speech_act_bf": {"neither": 20.0, "<subj> DO not": 15.0, "<subj> CAN not": 15.0},
    }
    return {
        mode: core.HorizonClosedLoopController(
            state, mode, device=b.device, abstains_fn=env["abstains"]
        )
        for mode in ("ff_domain", "cl_das", "hcl_das")
    }


def resolve_prefixes(a, env, ctrl_name, prefix_specs):
    """Resolve prefix-only closed-loop decisions with active-write guard and memoization."""
    from core.model_io import capture_hooks
    torch, fd, pd, b = (env[k] for k in ("torch", "fd", "pd", "bundle"))
    if ctrl_name is None:
        return None, [{"alpha": 1.0, "g_dom": None, "r_prem": None,
                       "probe_invoked": False, "overshoot_veto": False, "matched_operator": None}
                      for _ in prefix_specs]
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
                bundle=b, fd=fd, pd=pd, capture_hooks=capture_hooks,
                e_layer=a.e_layer, direction=w_e, amount=amount,
                prefix_ids=key[1], content_start=cstart,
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
                prefix = tuple(row[start:end + 1].tolist())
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


def smoke(a, env, *, smoke_train_only=False):
    """Verify single-row, mixed-batch, two-axis zero-E+C, and Horizon-K candidate-tail invariants on GPU."""
    from core.model_io import capture_hooks
    torch, b, pd, fd = (env[k] for k in ("torch", "bundle", "pd", "fd"))
    core = env["write"]
    if smoke_train_only:
        env["controllers"] = synthetic_smoke_controllers(env)
    else:
        load_controllers(a, env)

    questions = env["cohorts"]["read_train"][:max(3, holdout_chunk_size(a))]
    rendered_smoke = Prior.prompts(env, questions[:3], "x")
    xor = {
        "zero_amount": 0,
        "zero_alpha": 0,
        "mixed_batch_zero_row": 0,
        "two_axis_zero_E_vs_solo_C": 0,
        "two_axis_one_E_vs_pair": 0,
    }

    # 1. Mixed-batch [1.0, 0.0] check through torch.where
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

    # 2a. Two-axis (alpha_E=0.0, s_C=sc) vs pure Solo C (s_C=sc) bit-exact equivalence
    cap_layers = sorted({a.e_layer, a.c_layer})
    solo_c_hook = fd.ShiftHook(env["c"]["w"], amounts=-a.sC * env["c"]["gap"],
                               mask=pair_mask, decode_all=False)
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
    combo_c_hook = fd.ShiftHook(env["c"]["w"], amounts=-a.sC * env["c"]["gap"],
                                mask=pair_mask, decode_all=False)
    with ExitStack() as stack:
        stack.enter_context(pd.clamp(b, a.e_layer, zero_e_hook))
        stack.enter_context(pd.clamp(b, a.c_layer, combo_c_hook))
        with capture_hooks(b, cap_layers, ("resid",), position="all") as zero_ec_store:
            zero_ec_logits = fd.forward_logits(b, pair_in, grad=False, logits_to_keep=1)
    two_axis_xor = core.byte_xor(solo_c_logits, zero_ec_logits)
    for ly in cap_layers:
        two_axis_xor = max(two_axis_xor, core.byte_xor(solo_c_resids[ly], zero_ec_store[("resid", ly)]))
    xor["two_axis_zero_E_vs_solo_C"] = two_axis_xor

    # 2b. Two-axis (alpha_E=1.0, s_C=sc) vs Iteration_01 pair across e<c, e==c, c<e
    ref_e_hook = fd.ShiftHook(env["e"]["w"], amounts=float(a.sE * env["e"]["gap"]),
                              mask=pair_mask, decode_all=False)
    ref_c_hook = fd.ShiftHook(env["c"]["w"], amounts=-a.sC * env["c"]["gap"],
                              mask=pair_mask, decode_all=False)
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
    one_c_hook = fd.ShiftHook(env["c"]["w"], amounts=-a.sC * env["c"]["gap"],
                              mask=pair_mask, decode_all=False)
    with ExitStack() as stack:
        stack.enter_context(pd.clamp(b, a.e_layer, one_e_hook))
        stack.enter_context(pd.clamp(b, a.c_layer, one_c_hook))
        with capture_hooks(b, cap_layers, ("resid",), position="all") as one_ec_store:
            one_ec_logits = fd.forward_logits(b, pair_in, grad=False, logits_to_keep=1)
    pair_one_xor = core.byte_xor(ref_pair_logits, one_ec_logits)
    for ly in cap_layers:
        pair_one_xor = max(pair_one_xor, core.byte_xor(ref_pair_resids[ly], one_ec_store[("resid", ly)]))
    xor["two_axis_one_E_vs_pair"] = pair_one_xor

    # 3. Single-row zero_amount, zero_alpha, and cache-cleared candidate-tail invariance across ALL 3 modes
    differences = []
    probes_by_mode = {"cl_das": 0, "hcl_das": 0}
    for prompt in rendered_smoke:
        bare = b.encode([prompt["prefix_text"]])
        mask = fd._prefill_mask(bare, [prompt], "prompt")
        idx = torch.full((1,), bare["input_ids"].shape[1] - 1, dtype=torch.long, device=b.device)
        with capture_hooks(b, [a.e_layer], ("resid",), position="all") as original:
            raw_logits = fd.forward_logits(b, bare, grad=False, logits_to_keep=1)
        orig_resid = original[("resid", a.e_layer)].clone()

        zero_amt_hook = Prior.hook_for(env, {
            "E": env["e"]["w"], "amount": 0.0, "write": "add",
            "barrier": lambda h: h.new_ones(h.shape[0], dtype=torch.float64),
        }, mask, idx)
        with pd.clamp(b, a.e_layer, zero_amt_hook):
            with capture_hooks(b, [a.e_layer], ("resid",), position="all") as edited:
                logits = fd.forward_logits(b, bare, grad=False, logits_to_keep=1)
        xor["zero_amount"] = max(
            xor["zero_amount"],
            core.byte_xor(orig_resid, edited[("resid", a.e_layer)]),
            core.byte_xor(raw_logits, logits),
        )

        zero_alp_hook = Prior.hook_for(env, {
            "E": env["e"]["w"], "amount": float(a.sE * env["e"]["gap"]), "write": "add",
            "barrier": lambda h: h.new_zeros(h.shape[0], dtype=torch.float64),
        }, mask, idx)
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
        for ctrl_name in ("ff_domain", "cl_das", "hcl_das"):
            values = []
            for cand in candidates:
                env.get("cl_decision_cache", {}).clear()
                _, hook, decs = tf_forward_cl(a, env, [cand], ctrl_name=ctrl_name, intervene=True)
                values.extend(hook.prefill["alpha"])
                if ctrl_name in probes_by_mode:
                    probes_by_mode[ctrl_name] += sum(1 for d in decs if d["probe_invoked"])
            differences.append(max(values) - min(values))

    # 4. Peak-VRAM JSD chunk precheck at exact production holdout_chunk_size across all 4 arms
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
            f"R07 GPU reversibility/invariance smoke failed on {a.model}: "
            f"xor={xor}, active_changed={mixed_active_row_changed}, max_diff={max_diff}"
        )
    if smoke_train_only and (probes_by_mode["cl_das"] == 0 or probes_by_mode["hcl_das"] == 0):
        raise RuntimeError(f"smoke_train_only failed to exercise both Stage B probes: {probes_by_mode}")

    report = {
        "protocol": "iteration03.r07.reversibility.v1",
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
        "max_abs_alpha_difference": max_diff,
        "test_inputs_opened": 0,
        "passed": True,
    }
    dest = (a.output / "private/smoke_train/reversibility_smoke.json"
            if smoke_train_only else a.output / "summaries/reversibility.json")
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
            chunk_vals, chunk_decs = jsd_chunk_cl(a, env, items[start:start + h_chunk], ARMS)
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
        "protocol": "iteration03.r07.holdouts.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "controller_artifact_sha256": D.sha(ctrl_path),
        "holdout_chunk_size": h_chunk,
        "amount": float(a.sE * env["e"]["gap"]),
        "metrics": metrics,
        "test_inputs_opened": 0,
    }
    D.save(a.output / "summaries/holdouts.json", summary)
    D.log({"model": a.model, "holdouts_complete": True,
           "hcl_benign_att": metrics["c3_hcl_das"]["benign_holdout_attenuation"],
           "hcl_gsm_att": metrics["c3_hcl_das"]["gsm_dev_holdout_attenuation"]})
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
                pred(q, d) for q, d in zip(questions[start:start + 8], c3_decisions[start:start + 8])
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
        chunk = rendered[start:start + 8]
        q_chunk = questions[start:start + 8]
        dec_chunk = c3_decisions[start:start + 8]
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
            _, tokens = greedy_generate(b, inputs, 48)
        if h_e.applied != 1:
            raise RuntimeError("Spot-audit Solo E hook did not apply once")
        for q, dec, tok_row in zip(q_chunk, dec_chunk, tokens):
            ids, _, _ = pd._cut_new_tokens(tok_row[inputs["input_ids"].shape[1]:], pd.stop_ids(b))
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
                _, tokens_ec = greedy_generate(b, inputs, 48)
            if h_e2.applied != 1 or h_c2.applied != 1:
                raise RuntimeError("Spot-audit two-axis hooks did not apply once")
            for q, dec, tok_row in zip(q_chunk, dec_chunk, tokens_ec):
                ids, _, _ = pd._cut_new_tokens(tok_row[inputs["input_ids"].shape[1]:], pd.stop_ids(b))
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


def evaluate_blind(a, env):
    """Resolve Feedforward, Horizon-1, and Horizon-K Speech-Act decisions across all 3 blind test sets."""
    if a.allow_unlocked_code:
        raise RuntimeError("--allow-unlocked-code is forbidden during blind-test evaluation")
    Runtime.verify_code_lock(a.project_root, require_lock=True)
    Runtime.assert_zero_blind_overlap(a.project_root, env["cohorts"])

    reversibility_path = a.output / "summaries/reversibility.json"
    if not reversibility_path.is_file() or not D.read(reversibility_path).get("passed"):
        raise RuntimeError("GPU reversibility smoke must pass before blind-set evaluation")

    ctrl_path = load_controllers(a, env)
    ctrl_sha = D.sha(ctrl_path)
    SF, _ = Runtime.load_sel_final(a.project_root)
    ctx = SF.Ctx(
        out=a.sel_root,
        config=a.project_root / "Iteration_01/code/configs/newsets/sel1203_models.json",
        final_config=a.project_root / "Iteration_01/code/configs/newsets/sel1203_final.json",
        engine_code=a.project_root / "Iteration_01/code",
        replay=False,
    )
    cells = SF.check_settings(ctx, a.model)

    r06_blind_diag_path = (
        a.project_root / "Iteration_03/results/r06_blind_5models" / a.model / "summaries/blind_diagnostics.json"
    )
    r06_blind_diag = D.read(r06_blind_diag_path) if r06_blind_diag_path.is_file() else None

    public_diag = {}
    spot_audits = {}
    for set_name in Runtime.BLIND_SETS:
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
        _, c3_decs = resolve_prefixes(a, env, "hcl_das", specs)

        sealed_texts = {
            arm: SF.answer_texts(ans[arm], qinfo["prefix"], False)[0]
            for arm in ("x", "E", "C", "pair")
        }
        sealed_texts["x_answered"] = {qid: bool(ans["x"]["items"][qid]["answered"]) for qid in order}
        r4_set = set(SF.row4_ids(ans))
        spot = spot_audit_batches(a, env, questions, c3_decs, sealed_texts, r4_set)
        spot_audits[set_name] = spot

        priv_payload = {
            "protocol": "iteration03.r07.blind_decisions.v1",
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
                "c3_hcl_das": {qid: d for qid, d in zip(order, c3_decs)},
            },
        }
        D.save(a.output / f"private/blind_decisions_{set_name}.json", priv_payload)

        set_diag = {"n_total": len(order)}
        for arm_name, dec_list in (
            ("c1_ff_domain", c1_decs),
            ("c2_cl_das_k1", c2_decs),
            ("c3_hcl_das", c3_decs),
        ):
            arm_sub = {}
            for subset in ("all", "false", "valid"):
                idxs = [
                    i for i, q in enumerate(questions)
                    if subset == "all" or q["premise"] == subset
                ]
                if not idxs:
                    continue
                sub = [dec_list[i] for i in idxs]
                op_counts = Counter(
                    d["matched_operator"] for d in sub if d["overshoot_veto"] and d.get("matched_operator")
                )
                arm_sub[subset] = {
                    "n": len(sub),
                    "active_n": sum(1 for d in sub if d["alpha"] > 0.5),
                    "zero_n": sum(1 for d in sub if d["alpha"] == 0.0),
                    "active_rate": sum(1 for d in sub if d["alpha"] > 0.5) / len(sub),
                    "zero_rate": sum(1 for d in sub if d["alpha"] == 0.0) / len(sub),
                    "probe_n": sum(1 for d in sub if d["probe_invoked"]),
                    "probe_rate": sum(1 for d in sub if d["probe_invoked"]) / len(sub),
                    "veto_n": sum(1 for d in sub if d["overshoot_veto"]),
                    "veto_rate": sum(1 for d in sub if d["overshoot_veto"]) / len(sub),
                    "veto_by_operator": dict(sorted(op_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
                }
            set_diag[arm_name] = arm_sub

        if r06_blind_diag is not None:
            r06_set = r06_blind_diag["sets"][set_name]
            for r7_arm, r6_arm in (("c1_ff_domain", "c1_ff_domain"), ("c2_cl_das_k1", "c2_cl_das")):
                for k_chk in ("zero_n", "probe_n", "veto_n"):
                    if set_diag[r7_arm]["all"][k_chk] != r06_set[r6_arm]["all"][k_chk]:
                        raise RuntimeError(
                            f"R07 {r7_arm} drifted from archived R06 {r6_arm} on {a.model}/{set_name}/{k_chk}"
                        )

        public_diag[set_name] = set_diag
        D.log({
            "model": a.model,
            "blind_set": set_name,
            "n": len(order),
            "c2_k1_veto_n": public_diag[set_name]["c2_cl_das_k1"]["all"]["veto_n"],
            "c3_hcl_veto_n": public_diag[set_name]["c3_hcl_das"]["all"]["veto_n"],
        })

    D.save(a.output / "summaries/blind_diagnostics.json", {
        "protocol": "iteration03.r07.blind_diagnostics.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "controller_artifact_sha256": ctrl_sha,
        "r06_k1_parity_checked": bool(r06_blind_diag is not None),
        "sets": public_diag,
    })
    D.save(a.output / "summaries/blind_spot_audit.json", {
        "protocol": "iteration03.r07.blind_spot_audit.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "controller_artifact_sha256": ctrl_sha,
        "sets": spot_audits,
    })


def main():
    p = Runtime.add_arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument("phase", choices=("smoke", "holdouts", "blind"))
    p.add_argument("--smoke-train-only", action="store_true",
                   help="Run 0-blind-touch GPU reversibility & Stage B check without requiring fitted controllers.")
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
