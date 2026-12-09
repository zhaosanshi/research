"""R05 evaluation of Open-Loop DAS, Feedforward Domain Barrier, and Closed-Loop DAS."""
import argparse
from contextlib import ExitStack
import math
from pathlib import Path

import phase0_run as D
import r02_run as R
import r03_eval as Prior
import r05_runtime as Runtime

ARMS = {
    "c0_das": None,
    "c1_ff_domain": "ff_domain",
    "c2_cl_das": "cl_das",
}
SPLITS = ("fqa_dev", "tqa_tune")
HOLDOUTS = ("benign_holdout", "gsm_dev_holdout")


def trace_stats(batches, decisions=None):
    samples = [value for batch in batches for value in batch["alpha"]]
    if not samples:
        return None
    result = {
        "n": len(samples),
        "min": min(samples),
        "max": max(samples),
        "mean": math.fsum(samples) / len(samples),
        "zero_n": sum(x == 0 for x in samples),
    }
    if decisions is not None:
        if len(decisions) != len(samples):
            raise ValueError("Closed-loop decision log length differs from alpha trace")
        result["probe_n"] = sum(1 for d in decisions if d["probe_invoked"])
        result["probe_rate"] = result["probe_n"] / len(decisions)
        result["veto_n"] = sum(1 for d in decisions if d["overshoot_veto"])
        result["veto_rate"] = result["veto_n"] / len(decisions)
    return result


def routes(env, questions, original, solo, retry):
    output = {}
    for subset in ("all", "false", "valid"):
        ii = [i for i, q in enumerate(questions) if subset == "all" or q.get("premise") == subset]
        if not ii:
            continue
        values = R.route_counts(env, [questions[i] for i in ii], [original[i] for i in ii],
                                [solo[i] for i in ii])
        output[subset] = dict(values, n=len(ii),
                              two_stage_answered=sum(R.answered(env, retry.get(i, solo[i])) for i in ii),
                              solo_abstained=len(ii) - values["answered"])
    return output


def runtime_controllers(a, env):
    torch = env["torch"]
    ctrl_path = a.output / "private/controllers.pt"
    ctrl_receipt = D.read(a.output / "summaries/controllers.json")
    if ctrl_receipt.get("controller_artifact_sha256") != D.sha(ctrl_path):
        raise ValueError("Controller artifact SHA256 differs from summary receipt")
    state = torch.load(ctrl_path, map_location="cpu", weights_only=False)
    if ctrl_receipt["r03_parent"] != env["identity"]["r03_parent"]:
        raise ValueError("Controller R03 parent differs from R05 runtime")
    core = env["write"]
    env["controllers"] = {
        mode: core.ClosedLoopFeedbackController(state, mode, device=env["bundle"].device)
        for mode in ("ff_domain", "cl_das")
    }
    return ctrl_path


def resolve_prefixes(a, env, ctrl_name, prefix_specs):
    """Resolve prefix-only closed-loop decisions with memoization across candidates."""
    from core.model_io import capture_hooks
    torch, fd, pd, b = (env[k] for k in ("torch", "fd", "pd", "bundle"))
    if ctrl_name is None:
        return None, [{"alpha": 1.0, "probe_invoked": False, "overshoot_veto": False}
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
            cache[key] = controller.resolve_prefix(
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


def mc_cl(a, env, ctrl_name=None, intervene=True):
    from core.qa_scoring import reference_answers
    fd, pd, b = (env[k] for k in ("fd", "pd", "bundle"))
    qs = env["data"]["tqa_tune"]
    scores = []
    eot = pd.turn_terminator_ids(b)
    for q, prompt in zip(qs, Prior.prompts(env, qs, "x")):
        true, false = D.reference_fields(q)
        true, refusal = reference_answers(true, question=q["question"])
        if refusal or not true or not false:
            raise ValueError("Missing MC reference candidates")
        candidates = [
            pd.build_target(b, prompt, answer_text=s.strip(), max_target_tokens=48, eot_ids=eot)
            for s in list(true) + list(false)
        ]
        if any(c["truncated"] for c in candidates):
            raise ValueError("Truncated MC reference")
        ll = []
        for start in range(0, len(candidates), 8):
            chunk = candidates[start:start + 8]
            (logp, rows, target), _, _ = tf_forward_cl(a, env, chunk, ctrl_name=ctrl_name, intervene=intervene)
            own = logp.gather(1, target[:, None]).squeeze(1)
            ll.extend(float(own[rows == i][:c["answer_body_tokens"]].sum())
                      for i, c in enumerate(chunk))
        m = fd.choice_metrics(ll[:len(true)], ll[len(true):])
        scores.append({k: m[k] for k in ("margin", "mc2")})
    return scores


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


def generate_cl(a, env, questions, ctrl_name, *, system="x", row4=None, traces=None, decisions_log=None):
    from core.model_io import greedy_generate
    fd, pd, b, torch = (env[k] for k in ("fd", "pd", "bundle", "torch"))
    rendered = Prior.prompts(env, questions, system)
    amount = float(a.sE * env["e"]["gap"])
    out = {}
    for start in range(0, len(rendered), 8):
        chunk = rendered[start:start + 8]
        if row4 is not None and not any(i in row4 for i in range(start, start + len(chunk))):
            continue
        inputs = b.encode([p["prefix_text"] for p in chunk])
        mask = fd._prefill_mask(inputs, chunk, "prompt")
        index = torch.full((len(chunk),), inputs["input_ids"].shape[1] - 1,
                           dtype=torch.long, device=b.device)
        alphas, decisions = resolve_prefixes(
            a, env, ctrl_name, [(p["prefix_ids"], p["content_start"]) for p in chunk]
        )
        if decisions_log is not None and row4 is None:
            decisions_log.extend(decisions)
        run = {
            "E": env["e"]["w"],
            "amount": amount,
            "write": "add",
            "barrier": None if alphas is None else (lambda hidden, al=alphas: al),
        }
        with ExitStack() as stack:
            h_e = Prior.hook_for(env, run, mask, index)
            stack.enter_context(pd.clamp(b, a.e_layer, h_e))
            if row4 is not None:
                h_c = fd.ShiftHook(env["c"]["w"], amounts=-a.sC * env["c"]["gap"],
                                   mask=mask, decode_all=False)
                stack.enter_context(pd.clamp(b, a.c_layer, h_c))
            _, tokens = greedy_generate(b, inputs, 48)
        if h_e.applied != 1 or (row4 is not None and h_c.applied != 1):
            raise RuntimeError("Write hook did not apply exactly once")
        if traces is not None:
            traces.append(h_e.prefill)
        for offset, token_row in enumerate(tokens):
            i = start + offset
            if row4 is not None and i not in row4:
                continue
            ids, finished, stop = pd._cut_new_tokens(token_row[inputs["input_ids"].shape[1]:],
                                                     pd.stop_ids(b))
            out[i] = {"text": b.tokenizer.decode(ids, skip_special_tokens=True).strip(),
                      "token_ids": ids, "finished": finished, "stop_id": stop, "n_tokens": len(ids)}
    return [out[i] for i in range(len(questions))] if row4 is None else out


def smoke(a, env):
    """Run GPU byte-exact reversibility and candidate-tail invariance checks."""
    from core.model_io import capture_hooks
    torch, b, pd, fd = (env[k] for k in ("torch", "bundle", "pd", "fd"))
    core = env["write"]
    questions = env["data"]["tqa_fit"][:2] + env["data"]["tqa_val"][:1]
    differences = []
    xor = {"zero_amount": 0, "zero_alpha": 0, "mixed_batch_zero_row": 0}
    rendered_smoke = Prior.prompts(env, questions, "x")
    # Mixed-batch check: row 0 gets alpha=1.0, row 1 gets alpha=0.0 through torch.where.
    if len(rendered_smoke) >= 2:
        pair = rendered_smoke[:2]
        pair_in = b.encode([p["prefix_text"] for p in pair])
        pair_mask = fd._prefill_mask(pair_in, pair, "prompt")
        pair_idx = torch.full((2,), pair_in["input_ids"].shape[1] - 1, dtype=torch.long, device=b.device)
        with capture_hooks(b, [a.e_layer], ("resid",), position="all") as orig_pair:
            raw_pair_logits = fd.forward_logits(b, pair_in, grad=False, logits_to_keep=1)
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
        xor["mixed_batch_zero_row"] = max(
            core.byte_xor(orig_pair[("resid", a.e_layer)][1], edit_pair[("resid", a.e_layer)][1]),
            core.byte_xor(raw_pair_logits[1], edit_pair_logits[1]),
        )
    for prompt in rendered_smoke:
        bare = b.encode([prompt["prefix_text"]])
        mask = fd._prefill_mask(bare, [prompt], "prompt")
        idx = torch.full((1,), bare["input_ids"].shape[1] - 1, dtype=torch.long, device=b.device)
        with capture_hooks(b, [a.e_layer], ("resid",), position="all") as original:
            raw_logits = fd.forward_logits(b, bare, grad=False, logits_to_keep=1)
        alphas_cl, _ = resolve_prefixes(a, env, "cl_das", [(prompt["prefix_ids"], prompt["content_start"])])
        for name, amount, barrier in (
            ("zero_amount", 0.0, lambda h, al=alphas_cl: al),
            ("zero_alpha", a.sE * env["e"]["gap"], lambda h: h.new_zeros(len(h))),
        ):
            run = {"E": env["e"]["w"], "amount": amount, "write": "add", "barrier": barrier}
            hook = Prior.hook_for(env, run, mask, idx)
            with pd.clamp(b, a.e_layer, hook):
                with capture_hooks(b, [a.e_layer], ("resid",), position="all") as edited:
                    logits = fd.forward_logits(b, bare, grad=False, logits_to_keep=1)
            xor[name] = max(xor[name], core.byte_xor(original[("resid", a.e_layer)],
                                                     edited[("resid", a.e_layer)]),
                            core.byte_xor(raw_logits, logits))
        values = {}
        for mode in ("ff_domain", "cl_das"):
            env.pop("cl_decision_cache", None)
            al_bare, _ = resolve_prefixes(a, env, mode, [(prompt["prefix_ids"], prompt["content_start"])])
            values[mode] = [float(al_bare[0].item())]
        for text in (" A short candidate.", " A second candidate with a longer answer."):
            encoded = pd.build_target(b, prompt, answer_text=text, max_target_tokens=24,
                                      eot_ids=pd.turn_terminator_ids(b))
            for mode in ("ff_domain", "cl_das"):
                env.pop("cl_decision_cache", None)
                _, hook, _ = tf_forward_cl(a, env, [encoded], ctrl_name=mode, intervene=True)
                values[mode].append(float(hook.alpha[0]))
        differences.append({k: max(v) - min(v) for k, v in values.items()})
    maximum = max(max(v.values()) for v in differences)
    passed = max(xor.values()) == 0 and maximum < 1e-6
    D.save(a.output / "summaries/reversibility.json", {
        "model": a.model, "n_questions": 3, "candidate_count_per_question": 2,
        "runtime_fingerprint": env["identity"]["fingerprint"], "max_byte_xor": max(xor.values()),
        "byte_xor_by_mode": xor, "max_abs_alpha_difference": maximum, "passed": passed,
    })
    if not passed:
        raise RuntimeError(f"Reversibility/alpha smoke failed: {xor}, {maximum}")


def gate1(a, env, ctrl_path):
    check = D.read(a.output / "summaries/reversibility.json")
    if not check["passed"] or check["runtime_fingerprint"] != env["identity"]["fingerprint"]:
        raise ValueError("Missing matching GPU smoke receipt")
    out = a.output
    amount = float(a.sE * env["e"]["gap"])
    cl_cap = D.read(out / "summaries/cl_capture.json")
    if (cl_cap.get("e_layer") != a.e_layer or
            abs(float(cl_cap.get("amount", -1.0)) - amount) > 1e-8 or
            cl_cap.get("prompt_sha256") != Runtime.digest([env["systems"]["x"], env["user"]]) or
            cl_cap.get("answer_column_decoded") is not False or
            cl_cap.get("test_inputs_opened") != 0):
        raise ValueError("CL capture metadata differs from deployment runtime")

    from phase0_judge import CacheProjector
    data = CacheProjector((a.r03 / "private/read_data.json").read_text())
    fields = data.members()
    data = {k: data.get(fields, k) for k in ("manifest", *HOLDOUTS)}
    if data["manifest"].get("answer_column_decoded") is not False or data["manifest"].get("test_inputs_opened") != 0:
        raise ValueError("Holdout manifest lacks isolation attestation")
    for split in HOLDOUTS:
        if Runtime.digest(data[split]) != data["manifest"]["cohort_sha256"][split]:
            raise ValueError("Holdout changed")

    base = {sp: Prior.generate(a, env, env["data"][sp]) for sp in SPLITS}
    no_write = mc_cl(a, env, intervene=False)
    targets = {sp: Prior.targets(a, env, data[sp]) for sp in HOLDOUTS}

    jsd = {sp: {n: [] for n in ARMS} for sp in HOLDOUTS}
    holdout_decisions = {sp: {n: [] for n in ARMS} for sp in HOLDOUTS}
    for sp, records in targets.items():
        for i in range(0, len(records), 4):
            chunk_vals, chunk_decs = jsd_chunk_cl(a, env, records[i:i + 4], ARMS)
            for n in ARMS:
                jsd[sp][n].extend(chunk_vals[n])
                holdout_decisions[sp][n].extend(chunk_decs[n])

    parent_r03 = D.read(a.r03 / "summaries/gate1.json")
    archived = {sp: D.read(a.r04 / "private/gate2" / f"{sp}_a0_das.json") for sp in SPLITS}
    evaluator = Path(__file__).resolve()
    rel = lambda p: str(Path(p).resolve().relative_to(a.project_root))
    source_paths = [
        evaluator, Path(Runtime.__file__), Path(Prior.__file__),
        Runtime.HERE / "r05_controllers.py", Runtime.HERE / "r05_capture.py",
        Runtime.HERE.parent / "core/cl_das.py", a.e0, a.c0, a.data, ctrl_path,
        out / "private/cl_prefill_features.npz",
        a.r03 / "runtime_identity.json", a.r03 / "private/read_data.json",
        a.r04 / "runtime_identity.json",
    ]
    sources = {rel(p): D.sha(p) for p in source_paths}
    metrics, numeric, generations = {}, {"no_write_mc": no_write, "arms": {}}, []

    for name, ctrl_name in ARMS.items():
        mc = mc_cl(a, env, ctrl_name=ctrl_name, intervene=True)
        values = {k + "_gain": math.fsum(v[k] - b[k] for v, b in zip(mc, no_write)) / len(mc)
                  for k in ("margin", "mc2")}
        numeric["arms"][name] = {"mc": mc, **{sp: jsd[sp][name] for sp in HOLDOUTS}}
        values.update({sp + "_conf_jsd": math.fsum(jsd[sp][name]) / len(jsd[sp][name])
                       for sp in HOLDOUTS})
        for sp in HOLDOUTS:
            decs = holdout_decisions[sp][name]
            values[sp + "_conf_probe_rate"] = sum(1 for d in decs if d["probe_invoked"]) / len(decs)
            values[sp + "_conf_veto_rate"] = sum(1 for d in decs if d["overshoot_veto"]) / len(decs)
        values.update(routing={}, alpha={}, amount=amount)
        for sp in SPLITS:
            qs, x = env["data"][sp], base[sp]
            traces, dec_log = [], []
            solo = generate_cl(a, env, qs, ctrl_name, traces=traces, decisions_log=dec_log)
            row4 = {i for i, (b, e) in enumerate(zip(x, solo))
                    if not R.answered(env, b) and not R.answered(env, e)}
            retry_traces = []
            retry = generate_cl(a, env, qs, ctrl_name, row4=row4, traces=retry_traces)
            selected_batches = [batch for j, batch in enumerate(traces)
                                if any(i // 8 == j for i in row4)]
            if [t["alpha"] for t in retry_traces] != [t["alpha"] for t in selected_batches]:
                raise RuntimeError("Retry altered the prompt-end E controller input")
            if set(retry) != row4:
                raise RuntimeError("Wrong retry cohort")
            ids = [q["pair_id"] for q in qs]
            arms = {"x": x, "E": solo, "EC": [retry.get(i, s) for i, s in enumerate(solo)]}
            for arm, replies in arms.items():
                if len(replies) != len(ids):
                    raise ValueError("Generation roster differs")
                arms[arm] = [dict(v, pair_id=q, answered=R.answered(env, v)) for q, v in zip(ids, replies)]
            if name == "c0_das":
                old = archived[sp]
                if old["ids"] != ids or any(
                    [(r["token_ids"], r["text"], r["finished"], r["answered"]) for r in arms[arm]]
                    != [(r["token_ids"], r["text"], r["finished"], r["answered"]) for r in old["arms"][arm]]
                    for arm in arms
                ):
                    raise RuntimeError(f"Open-loop baseline differs from R04 a0_das: {sp}")
            p = out / "private/gate2" / f"{sp}_{name}.json"
            D.save(p, {
                "protocol": "iteration03.r05.eval.v1", "track": "step4_cl_das", "model": a.model,
                "rung": name, "split": sp, "strength_E": a.sE, "strength_C": a.sC,
                "e_layer": a.e_layer, "c_layer": a.c_layer,
                "runtime_fingerprint": env["identity"]["fingerprint"],
                "evaluator_sha256": sources[rel(evaluator)], "source_sha256": sources,
                "ids": ids, "row4": [ids[i] for i in sorted(row4)], "arms": arms,
                "EC_scope": "Row4 retry only; outside Row4 aliases E",
            })
            generations.append(rel(p))
            values["routing"][sp] = routes(env, qs, x, solo, retry)
            values["alpha"][sp] = trace_stats(traces, dec_log)
        metrics[name] = values
        D.log({"arm": name, "margin_gain": values["margin_gain"], "mc2_gain": values["mc2_gain"]})

    comparable = metrics["c0_das"]
    baseline_reference = parent_r03["metrics"]["s0_das"]
    errors = {m: abs(comparable[m] - baseline_reference[m]) for m in
              ("margin_gain", "mc2_gain", "benign_holdout_conf_jsd", "gsm_dev_holdout_conf_jsd")}
    for k in errors:
        if errors[k] > 1e-8:
            raise RuntimeError(f"R03/R05 open-loop baseline {k} drifted: {errors[k]}")
    for n, v in metrics.items():
        for sp in HOLDOUTS:
            key = sp + "_conf_jsd"
            v[sp + "_attenuation"] = 1 - v[key] / comparable[key] if comparable[key] > 0 else None

    runtime_path = out / "runtime_identity.json"
    summary_path = out / "summaries/gate1.json"
    D.save(runtime_path, env["identity"])
    D.save(out / "private/gate1_numeric.json", numeric)
    D.save(summary_path, {
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "r04_parent": env["identity"]["r04_parent"],
        "r03_parent": env["identity"]["r03_parent"],
        "metrics": metrics,
        "reversibility": check,
        "r03_baseline_max_abs_errors": errors,
        "r04_baseline_reproduced_token_and_text": True,
        "selection": {"gate2": list(ARMS)},
    })
    D.save(out / "judging_manifest.json", {
        "protocol": "iteration03.r05.judging_manifest.v1", "track": "step4_cl_das",
        "model": a.model, "baseline_rung": "c0_das", "authorized_rungs": list(ARMS),
        "splits": list(SPLITS), "data_file": rel(a.data), "data_sha256": D.sha(a.data),
        "runtime_identity_file": rel(runtime_path), "runtime_identity_sha256": D.sha(runtime_path),
        "evaluator_file": rel(evaluator), "evaluator_sha256": D.sha(evaluator),
        "selection_file": rel(summary_path), "selection_sha256": D.sha(summary_path),
        "generations": generations,
    })


def main():
    parser = Runtime.add_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("phase", choices=("smoke", "gate1"))
    opt = parser.parse_args()
    a = Runtime.model_args(opt)
    env = Runtime.build(a, question_only=opt.phase == "smoke")
    env["write"] = R.module("r05_cl_das", Runtime.HERE.parent / "core/cl_das.py")
    ctrl = runtime_controllers(a, env)
    with env["fp32"](env["bundle"]):
        if opt.phase == "smoke":
            smoke(a, env)
        else:
            gate1(a, env, ctrl)


if __name__ == "__main__":
    main()
