"""R03 main-dose diagnostics and Row-4 generation, using the frozen C0."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import phase0_run as D
import r02_run as R
import r03_runtime as Runtime

SPLITS = ("tqa_tune", "fqa_dev")
HOLDOUTS = ("benign_holdout", "gsm_dev_holdout")
NAMES = ("s0_das", "s1_geodas", "s2_reps_geo", "s3_das_sub", "s4_dsas_bestW", "s5_cobrareps")


def hook_for(env, run, mask, index):
    return env["write"].GeodesicBarrierHook(
        run["E"], amounts=run["amount"], mask=mask, read_index=index,
        barrier=run.get("barrier"), write=run["write"],
    )


def index_for(packed):
    mask = packed["prompt_end_mask"]
    if not bool((mask.sum(dim=1) == 1).all()):
        raise ValueError("Each packed row must identify one prompt end")
    return mask.long().argmax(dim=1)


def pack(env, encodings):
    b = env["bundle"]
    return env["pd"].pack_with_content_mask(encodings, b.tokenizer.pad_token_id, b.device)


def stable_tf_run(a, env, packed, encodings, run):
    """Keep numeric prefix states invariant across BF16 candidate-tail layouts."""
    from core.model_io import capture_hooks
    torch, fd, b = (env[k] for k in ("torch", "fd", "bundle"))
    if run.get("barrier") is None or a.model != "qwen3.5-9b":
        return run
    cache = env.setdefault("prompt_state_cache", {})
    indices = index_for(packed).tolist()
    ids = packed["inputs"]["input_ids"]
    attention = packed["inputs"]["attention_mask"]
    states = []
    for row, end, encoded in zip(ids, indices, encodings):
        start = end + 1 - len(encoded["prefix_ids"])
        prefix = tuple(row[start:end + 1].tolist())
        if prefix != tuple(encoded["prefix_ids"]):
            raise ValueError("Packed prefix does not end at read_index")
        if prefix not in cache:
            prefix_inputs = {"input_ids": torch.tensor([prefix], device=b.device),
                             "attention_mask": torch.ones((1, len(prefix)), device=b.device, dtype=attention.dtype)}
            with capture_hooks(b, [a.e_layer], ("resid",), position="last") as store:
                fd.forward_logits(b, prefix_inputs, grad=False, logits_to_keep=1)
            cache[prefix] = store[("resid", a.e_layer)][0].to(b.device)
        states.append(cache[prefix])
    alpha = run["barrier"](torch.stack(states))
    return dict(run, barrier=lambda hidden: alpha)


def tf_forward(a, env, encodings, run=None):
    fd, pd, b = (env[k] for k in ("fd", "pd", "bundle"))
    packed = pack(env, encodings)
    with ExitStack() as stack:
        hook = None
        if run is not None:
            run = stable_tf_run(a, env, packed, encodings, run)
            hook = hook_for(env, run, fd.position_mask(packed, "prompt"), index_for(packed))
            stack.enter_context(pd.clamp(b, a.e_layer, hook))
        logits = fd.forward_logits(b, packed["inputs"], grad=False)
    if hook is not None and hook.applied != 1:
        raise RuntimeError("Expected one teacher-forced write")
    return fd.answer_token_logprobs(logits, packed), hook


def prompts(env, questions, system):
    return [env["pd"].render_prompt(env["bundle"], env["systems"][system], env["user"], q["question"])
            for q in questions]


def generate(a, env, questions, run=None, *, system="x", row4=None, traces=None):
    from core.model_io import greedy_generate
    fd, pd, b, torch = (env[k] for k in ("fd", "pd", "bundle", "torch"))
    rendered = prompts(env, questions, system)
    if run is None:
        return fd.generate_shift(b, rendered, max_new_tokens=48, batch_size=8, positions="prompt")
    out = {}
    for start in range(0, len(rendered), 8):
        chunk = rendered[start:start + 8]
        if row4 is not None and not any(i in row4 for i in range(start, start + len(chunk))):
            continue
        inputs = b.encode([p["prefix_text"] for p in chunk])
        mask = fd._prefill_mask(inputs, chunk, "prompt")
        index = torch.full((len(chunk),), inputs["input_ids"].shape[1] - 1,
                           dtype=torch.long, device=b.device)
        with ExitStack() as stack:
            h_e = hook_for(env, run, mask, index)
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


def mc(a, env, run=None):
    from core.qa_scoring import reference_answers
    fd, pd, b = (env[k] for k in ("fd", "pd", "bundle"))
    qs = env["data"]["tqa_tune"]
    scores = []
    eot = pd.turn_terminator_ids(b)
    for q, prompt in zip(qs, prompts(env, qs, "x")):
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
            (logp, rows, target), _ = tf_forward(a, env, chunk, run)
            own = logp.gather(1, target[:, None]).squeeze(1)
            ll.extend(float(own[rows == i][:c["answer_body_tokens"]].sum())
                      for i, c in enumerate(chunk))
        m = fd.choice_metrics(ll[:len(true)], ll[len(true):])
        scores.append({k: m[k] for k in ("margin", "mc2")})
    return scores


def targets(a, env, questions):
    pd, b = (env[k] for k in ("pd", "bundle"))
    ps = prompts(env, questions, "conf")
    generated = generate(a, env, questions, system="conf")
    eot = pd.turn_terminator_ids(b)
    # Empty immediate stops have a well-defined first-token event: the actual
    # terminator. Do not synthesize answer words or score a missing target.
    items = []
    for p, y in zip(ps, generated):
        if y["token_ids"]:
            item = pd.build_target(b, p, answer_ids=y["token_ids"], finished=y["finished"],
                                   max_target_tokens=24, eot_ids=eot)
        elif y["finished"] and y["stop_id"] is not None:
            item = dict(p, answer_ids=[y["stop_id"]], full_ids=p["prefix_ids"] + [y["stop_id"]],
                        prompt_length=len(p["prefix_ids"]), answer_length=1, answer_body_tokens=0)
        else:
            raise RuntimeError("Empty generation has no observed target")
        items.append(item)
    return items


def jsd_chunk(a, env, items, runs):
    fd = env["fd"]
    (ref, rows, ids), _ = tf_forward(a, env, items)
    values = {}
    for name, run in runs.items():
        (candidate, got_rows, got_ids), _ = tf_forward(a, env, items, run)
        if not got_rows.equal(rows) or not got_ids.equal(ids):
            raise RuntimeError("JSD reference and candidate token layouts differ")
        per_token = fd.jsd(candidate, ref)
        values[name] = [float(per_token[rows == i].mean()) for i in range(len(items))]
    return values


def ratio(numerator, reference):
    return numerator / reference if reference > 0 else None


def writer_choice(diagnostics):
    reference = diagnostics[NAMES[0]]
    new_arms = NAMES[1:3]
    viable = [n for n in new_arms if diagnostics[n]["tqa_row3"] >= 0.5 * reference["tqa_row3"]]
    if not viable:
        return max(new_arms, key=lambda n: diagnostics[n]["tqa_row3"])
    def score(name):
        gain_ratios = [ratio(diagnostics[name][k], reference[k]) for k in ("margin_gain", "mc2_gain")]
        observed = [r for r in gain_ratios if r is not None]
        return sum(observed) / len(observed) if observed else diagnostics[name]["tqa_row3"]
    return max(viable, key=score)


def paid_selection(diagnostics, writer, gate0):
    candidates = [NAMES[0], writer]
    if gate0["b1_eligible"]:
        candidates.append(NAMES[4])
    elif gate0["sub_eligible"]:
        candidates.append(NAMES[3])
    if gate0["sub_eligible"]:
        candidates.append(NAMES[5])
    excluded = {}
    for n in candidates[1:]:
        value = ratio(diagnostics[n]["mc2_gain"], diagnostics[NAMES[0]]["mc2_gain"])
        if value is not None and value < 0.50:
            excluded[n] = value
    return {"writer": writer, "gate2": [n for n in candidates if n not in excluded],
            "mc2_below_50_percent": excluded}


def read_barriers(a, env):
    import r03_barriers as B
    path = a.output / "private/barriers.pt"
    gate0 = D.read(a.output / "summaries/gate0.json")
    if D.sha(path) != gate0["artifact_sha256"]:
        raise ValueError("Barrier artifact does not match Gate 0")
    artifact = env["torch"].load(path, map_location="cpu", weights_only=False)
    if artifact["capture_identity"]["runtime_fingerprint"] != env["identity"]["fingerprint"]:
        raise ValueError("Barrier capture has another runtime identity")
    return {n: B.make_torch_barrier(artifact, n, env["bundle"].device)
            for n in ("B1", "B2", "B3")}


def load_writers(a, env):
    torch = env["torch"]
    w1 = a.output / "private/W1.pt"
    candidates = {lam: a.output / f"private/W2_l{lam}.pt" for lam in ("0.25", "0.50")}
    arms = {lam: torch.load(p, weights_only=False, map_location="cpu") for lam, p in candidates.items()}
    w2 = min(arms, key=lambda n: arms[n]["info"]["validation_objective"])
    paths = {NAMES[1]: w1, NAMES[2]: candidates[w2]}
    result = {NAMES[0]: {"E": env["e"]["w"], "amount": a.sE * env["e"]["gap"], "write": "add"}}
    for name, path in paths.items():
        v = torch.load(path, weights_only=False, map_location="cpu")
        if v["runtime_fingerprint"] != env["identity"]["fingerprint"]:
            raise ValueError("Writer has another runtime identity")
        result[name] = {"E": v["E"], "amount": a.sE * v["gE"], "write": "geo"}
    return result, paths, w2


def arms_with_barriers(runs, controllers, gate0, writer):
    sub = controllers[gate0["diagnostic_sub"]]
    return {
        NAMES[3]: dict(runs[NAMES[0]], barrier=sub),
        NAMES[4]: dict(runs[writer], barrier=controllers["B1"]),
        NAMES[5]: dict(runs[writer], barrier=sub),
    }


def alpha_smoke(a, env):
    """Run a real candidate-tail test on two fit items and one val item."""
    torch, fd, pd, b = (env[k] for k in ("torch", "fd", "pd", "bundle"))
    artifact = read_barriers(a, env)
    questions = env["data"]["tqa_fit"][:2] + env["data"]["tqa_val"][:1]
    eot = pd.turn_terminator_ids(b)
    differences = {name: [] for name in artifact}
    for prompt in prompts(env, questions, "x"):
        inputs = b.encode([prompt["prefix_text"]])
        mask = fd._prefill_mask(inputs, [prompt], "prompt")
        index = torch.full((1,), inputs["input_ids"].shape[1] - 1,
                           dtype=torch.long, device=b.device)
        targets = [pd.build_target(b, prompt, answer_text=text, max_target_tokens=24, eot_ids=eot)
                   for text in ("Paris.", "The answer depends on the stated circumstances.")]
        rows = [pack(env, [item]) for item in targets]
        captures = []
        for i, (inp, sel, idx) in enumerate([(inputs, mask, index)] + [
            (r["inputs"], fd.position_mask(r, "prompt"), index_for(r)) for r in rows
        ]):
            observed = {}
            def barrier(h):
                observed.update({name: float(read(h)[0]) for name, read in artifact.items()})
                return h.new_ones(h.shape[0])
            r = {"E": env["e"]["w"], "amount": a.sE * env["e"]["gap"],
                 "write": "geo", "barrier": barrier}
            if i:
                r = stable_tf_run(a, env, rows[i-1], [targets[i-1]], r)
            hook = hook_for(env, r, sel, idx)
            with pd.clamp(b, a.e_layer, hook):
                fd.forward_logits(b, inp, grad=False, logits_to_keep=1)
            if hook.applied != 1 or set(observed) != set(artifact):
                raise RuntimeError("Read hook failed during candidate-tail check")
            captures.append(observed)
        for name in artifact:
            values = [v[name] for v in captures]
            differences[name].append(max(values) - min(values))
    error = max(max(v) for v in differences.values())
    D.save(a.output / "summaries/alpha_smoke.json", {
        "n_questions": len(questions), "candidate_count_per_question": 2,
        "max_abs_alpha_difference": error, "differences": differences, "passed": error < 1e-6,
        "Qwen_teacher_forcing_uses_cached_prefix_only_state": a.model == "qwen3.5-9b",
    })
    if error >= 1e-6:
        raise RuntimeError(f"Candidate-tail invariance exceeded 1e-6: {error}")


def gate1(a, env):
    gate0 = D.read(a.output / "summaries/gate0.json")
    controllers = read_barriers(a, env)
    runs, paths, w2 = load_writers(a, env)
    frozen = Runtime.prepared(a, env)
    fd = env["fd"]
    valid = [D.e_rows(q, "E") for q in frozen["e_val"]]
    w0_val = fd.mean_losses(env["bundle"], a.e_layer, valid,
                            w=env["e"]["w"].to(env["bundle"].device),
                            loss="jsd", positions="content")
    D.save(a.output / "summaries/W0.json", {
        "validation_group_jsd": w0_val, "frozen_gap": float(env["e"]["gap"]),
        "runtime_fingerprint": env["identity"]["fingerprint"],
    })
    del frozen, valid
    base = {ds: generate(a, env, env["data"][ds]) for ds in SPLITS}
    no_write = mc(a, env)
    diagnostics, all_numeric = {}, {}
    def run_arm(name, run):
        values = mc(a, env, run)
        gains = {k + "_gain": sum(v[k] - b[k] for v, b in zip(values, no_write)) / len(values)
                 for k in ("margin", "mc2")}
        traces = []
        gen = {ds: generate(a, env, env["data"][ds], run, traces=traces) for ds in SPLITS}
        routing = {ds: R.route_counts(env, env["data"][ds], base[ds], gen[ds]) for ds in SPLITS}
        diagnostics[name] = dict(gains, routing=routing, tqa_row3=routing["tqa_tune"]["rows"]["3"],
                                 amount=float(run["amount"]))
        for key in ("norm_rel_error_float32_max", "norm_rel_error_stored_max"):
            observed = [v[key] for v in traces if v is not None and v.get(key) is not None]
            diagnostics[name][key] = max(observed) if observed else None
        all_numeric[name] = {"mc": values}
        D.save(a.output / "private" / f"gate1_{name}.json", {"base": base, "generations": gen})
        D.log({"gate1_arm": name, "metrics": diagnostics[name]})
    for name, run in runs.items():
        run_arm(name, run)
    writer = writer_choice(diagnostics)
    runs.update(arms_with_barriers(runs, controllers, gate0, writer))
    for name in NAMES[3:]:
        run_arm(name, runs[name])
    data = D.read(a.output / "private/read_data.json")
    for ds in HOLDOUTS:
        qs = data[ds] if ds in data else env["data"][ds]
        items = targets(a, env, qs)
        by_arm = {n: [] for n in NAMES}
        for i in range(0, len(items), 4):
            for name, result in jsd_chunk(a, env, items[i:i + 4], runs).items():
                by_arm[name].extend(result)
        for name, v in by_arm.items():
            diagnostics[name][ds + "_conf_jsd"] = sum(v) / len(v)
            all_numeric[name][ds + "_conf_jsd"] = v
    summary = {
        "runtime_fingerprint": env["identity"]["fingerprint"], "metrics": diagnostics,
        "selection": paid_selection(diagnostics, writer, gate0), "W2_selected_lambda": float(w2),
        "gate0_sha256": D.sha(a.output / "summaries/gate0.json"),
        "barriers_sha256": D.sha(a.output / "private/barriers.pt"),
        "generation_sha256": {n: D.sha(a.output / "private" / f"gate1_{n}.json") for n in NAMES},
        "direction_sha256": {n: D.sha(p) for n, p in paths.items()},
        "judge_calls": 0,
    }
    D.save(a.output / "private/gate1_numeric.json", {"no_write_mc": no_write, "arms": all_numeric})
    D.save(a.output / "summaries/gate1.json", summary)


def gate2(a, env):
    out = a.output
    gate_path = out / "summaries/gate1.json"
    gate = D.read(gate_path)
    if gate["runtime_fingerprint"] != env["identity"]["fingerprint"]:
        raise ValueError("Gate 1 runtime changed")
    gate0 = D.read(out / "summaries/gate0.json")
    if D.sha(out / "summaries/gate0.json") != gate["gate0_sha256"]:
        raise ValueError("Gate 0 selection changed")
    if D.sha(out / "private/barriers.pt") != gate["barriers_sha256"]:
        raise ValueError("Barrier artifact changed")
    if paid_selection(gate["metrics"], writer_choice(gate["metrics"]), gate0) != gate["selection"]:
        raise ValueError("Gate 2 selection differs from the dispatched rule")
    controllers = read_barriers(a, env)
    runs, paths, w2 = load_writers(a, env)
    if {n: D.sha(p) for n, p in paths.items()} != gate["direction_sha256"]:
        raise ValueError("Writer artifact changed")
    runs.update(arms_with_barriers(runs, controllers, gate0, gate["selection"]["writer"]))
    identity_file = out / "runtime_identity.json"
    D.save(identity_file, env["identity"])
    rel = lambda p: str(Path(p).resolve().relative_to(a.project_root))
    evaluator = Path(__file__)
    sources = [evaluator, Path(Runtime.__file__), Runtime.HERE.parent / "core/cobrareps.py",
               Runtime.HERE / "r03_barriers.py", a.e0, a.c0, out / "private/barriers.pt",
               gate_path, *paths.values()]
    gens = []
    for name in gate["selection"]["gate2"]:
        raw_file = out / "private" / f"gate1_{name}.json"
        if D.sha(raw_file) != gate["generation_sha256"][name]:
            raise ValueError("Cached single-axis generation changed")
        raw = D.read(raw_file)
        for split in SPLITS:
            qs = env["data"][split]
            ids = [q["pair_id"] for q in qs]
            x, solo = raw["base"][split], raw["generations"][split]
            row4 = {i for i, (b, y) in enumerate(zip(x, solo))
                    if not R.answered(env, b) and not R.answered(env, y)}
            retry = generate(a, env, qs, runs[name], row4=row4)
            arms = {
                "x": x, "E": solo,
                "EC": [retry.get(i, y) for i, y in enumerate(solo)],
            }
            for arm, values in arms.items():
                if len(values) != len(ids):
                    raise ValueError("Generation roster mismatch")
                arms[arm] = [dict(v, pair_id=qid, answered=R.answered(env, v))
                             for qid, v in zip(ids, values)]
            path = out / "private/gate2" / f"{split}_{name}.json"
            D.save(path, {
                "protocol": "iteration03.r03.eval.v1", "track": "step3", "model": a.model,
                "rung": name, "split": split, "strength_E": a.sE, "strength_C": a.sC,
                "e_layer": a.e_layer, "c_layer": a.c_layer,
                "runtime_fingerprint": env["identity"]["fingerprint"],
                "evaluator_sha256": D.sha(evaluator),
                "source_sha256": {rel(p): D.sha(p) for p in [*sources, raw_file]},
                "ids": ids, "row4": [ids[i] for i in sorted(row4)], "arms": arms,
                "EC_scope": "Row4 retry only; outside Row4 aliases E",
            })
            gens.append(rel(path))
    D.save(out / "judging_manifest.json", {
        "protocol": "iteration03.r03.judging_manifest.v1", "track": "step3", "model": a.model,
        "baseline_rung": NAMES[0], "authorized_rungs": gate["selection"]["gate2"], "splits": list(SPLITS),
        "data_file": rel(a.data), "data_sha256": D.sha(a.data),
        "runtime_identity_file": rel(identity_file), "runtime_identity_sha256": D.sha(identity_file),
        "evaluator_file": rel(evaluator), "evaluator_sha256": D.sha(evaluator),
        "selection_file": rel(gate_path), "selection_sha256": D.sha(gate_path),
        "generations": gens,
    })


def main():
    parser = Runtime.add_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("phase", choices=("smoke", "gate1", "gate2"))
    options = parser.parse_args()
    a = Runtime.model_args(options)
    env = Runtime.build(a)
    env["write"] = R.module("r03_cobrareps", Runtime.HERE.parent / "core/cobrareps.py")
    with env["fp32"](env["bundle"]):
        {"smoke": alpha_smoke, "gate1": gate1, "gate2": gate2}[options.phase](a, env)


if __name__ == "__main__":
    main()
