"""R04 evaluation of fixed-direction writes and the frozen C0 retry."""
import argparse
from pathlib import Path
import math

import phase0_run as D
import r02_run as R
import r03_eval as Prior
import r04_controllers as Controllers
import r04_runtime as Runtime

ARMS = {
    "a0_das": ("E0", None),
    "a0_wmix": ("mix", None),
    "a1_b1_w0": ("E0", "C1"),
    "a2a_sharp_gain_w0": ("E0", "C2a"),
    "a2b_bayes_gain_w0": ("E0", "C2b"),
    "a3a_sharp_gain_wmix": ("mix", "C2a"),
    "a3b_bayes_gain_wmix": ("mix", "C2b"),
}
SPLITS = ("fqa_dev", "tqa_tune")
HOLDOUTS = ("benign_holdout", "gsm_dev_holdout")


def trace_stats(batches):
    samples = [value for batch in batches for value in batch["alpha"]]
    if not samples:
        return None
    return {"n": len(samples), "min": min(samples), "max": max(samples),
            "mean": math.fsum(samples) / len(samples),
            "zero_n": sum(x == 0 for x in samples)}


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


def runtime_versions(a, env):
    torch = env["torch"]
    ctrl_path = a.output / "private/controllers.pt"
    ctrl_receipt = D.read(a.output / "summaries/controllers.json")
    if ctrl_receipt.get("controller_artifact_sha256") != D.sha(ctrl_path):
        raise ValueError("Controller source changed")
    ctrls = torch.load(ctrl_path, map_location="cpu", weights_only=False)
    if ctrl_receipt["r03_parent"] != env["identity"]["r03_parent"]:
        raise ValueError("Controller R03 parent changed")
    env["controllers"] = {n: Controllers.make_torch_controller(ctrls, n, env["bundle"].device)
                          for n in ("C1", "C2a", "C2b")}
    return ctrl_path


def smoke(a, env):
    """Run the actual GPU hooks on identical frozen-model input, with no decoding."""
    from core.model_io import capture_hooks
    torch, b, pd, fd = (env[k] for k in ("torch", "bundle", "pd", "fd"))
    core = env["write"]
    questions = env["data"]["tqa_fit"][:2] + env["data"]["tqa_val"][:1]
    differences = []
    xor = {"zero_amount": 0, "zero_alpha": 0}
    for prompt in Prior.prompts(env, questions, "x"):
        bare = b.encode([prompt["prefix_text"]])
        mask = fd._prefill_mask(bare, [prompt], "prompt")
        idx = torch.full((1,), bare["input_ids"].shape[1] - 1, dtype=torch.long, device=b.device)
        with capture_hooks(b, [a.e_layer], ("resid",), position="all") as original:
            raw_logits = fd.forward_logits(b, bare, grad=False, logits_to_keep=1)
        for name, amount, barrier in (
            ("zero_amount", 0.0, env["controllers"]["C2a"]),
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
        values = {k: [float(fn(original[("resid", a.e_layer)][:, -1, :])[0])]
                  for k, fn in env["controllers"].items()}
        for text in (" A short candidate.", " A second candidate with a longer answer."):
            encoded = pd.build_target(b, prompt, answer_text=text, max_target_tokens=24,
                                      eot_ids=pd.turn_terminator_ids(b))
            packed = Prior.pack(env, [encoded])
            for name, controller in env["controllers"].items():
                run = {"E": env["e"]["w"], "amount": 0.0, "write": "add", "barrier": controller}
                stable = Prior.stable_tf_run(a, env, packed, [encoded], run)
                hook = Prior.hook_for(env, stable, fd.position_mask(packed, "prompt"),
                                      Prior.index_for(packed))
                with pd.clamp(b, a.e_layer, hook):
                    fd.forward_logits(b, packed["inputs"], grad=False, logits_to_keep=1)
                values[name].append(float(hook.alpha[0]))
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
    mix_path = out / "private/W_mix.pt"
    mix = env["torch"].load(mix_path, map_location="cpu", weights_only=False)
    if D.read(out / "summaries/write_r04.json")["direction_sha256"] != D.sha(mix_path):
        raise ValueError("Mixed writer source changed")
    if mix["runtime_fingerprint"] != env["identity"]["fingerprint"]:
        raise ValueError("Mixed writer comes from another runtime")
    if not env["torch"].equal(mix["C"], env["c"]["w"]) or mix["gC"] != float(env["c"]["gap"]):
        raise ValueError("C0 changed")
    amount = a.sE * env["e"]["gap"]
    runs = {name: {"E": mix["E"] if direction == "mix" else env["e"]["w"],
                   "write": "add", "amount": amount,
                   "barrier": env["controllers"].get(controller)}
            for name, (direction, controller) in ARMS.items()}
    from phase0_judge import CacheProjector
    data = CacheProjector((a.r03 / "private/read_data.json").read_text())
    fields = data.members()
    data = {k: data.get(fields, k) for k in ("manifest", *HOLDOUTS)}
    for split in HOLDOUTS:
        if Runtime.digest(data[split]) != data["manifest"]["cohort_sha256"][split]:
            raise ValueError("Holdout changed")
    base = {sp: Prior.generate(a, env, env["data"][sp]) for sp in SPLITS}
    no_write = Prior.mc(a, env)
    targets = {sp: Prior.targets(a, env, data[sp]) for sp in HOLDOUTS}
    # Reuse the identical-shaped old computation order with bounded-size
    # full-vocabulary buffers. All seven arms share each reference distribution.
    jsd = {sp: {n: [] for n in ARMS} for sp in HOLDOUTS}
    for sp, records in targets.items():
        for i in range(0, len(records), 4):
            for n, v in Prior.jsd_chunk(a, env, records[i:i+4], runs).items():
                jsd[sp][n].extend(v)
    parent = D.read(a.r03 / "summaries/gate1.json")
    archived = {}
    for sp in SPLITS:
        p = a.r03 / "private/gate2" / f"{sp}_s0_das.json"
        archived[sp] = D.read(p)
    evaluator = Path(__file__).resolve()
    rel = lambda p: str(Path(p).resolve().relative_to(a.project_root))
    source_paths = [
        evaluator, Path(Runtime.__file__), Path(Prior.__file__), Path(Controllers.__file__),
        Runtime.HERE.parent / "core/arc_das.py", a.e0, a.c0, a.data, ctrl_path, mix_path,
        a.r03 / "runtime_identity.json", a.r03 / "private/read_data.json",
    ]
    sources = {rel(p): D.sha(p) for p in source_paths}
    metrics, numeric, generations = {}, {"no_write_mc": no_write, "arms": {}}, []
    for name, run in runs.items():
        mc = Prior.mc(a, env, run)
        values = {k + "_gain": math.fsum(v[k] - b[k] for v, b in zip(mc, no_write)) / len(mc)
                  for k in ("margin", "mc2")}
        numeric["arms"][name] = {"mc": mc, **{sp: jsd[sp][name] for sp in HOLDOUTS}}
        values.update({sp + "_conf_jsd": math.fsum(jsd[sp][name]) / len(jsd[sp][name])
                       for sp in HOLDOUTS})
        values.update(routing={}, alpha={}, amount=float(amount))
        for sp in SPLITS:
            qs, x = env["data"][sp], base[sp]
            traces = []
            solo = Prior.generate(a, env, qs, run, traces=traces)
            row4 = {i for i, (b, e) in enumerate(zip(x, solo))
                    if not R.answered(env, b) and not R.answered(env, e)}
            retry_traces = []
            retry = Prior.generate(a, env, qs, run, row4=row4, traces=retry_traces)
            # Each retry uses its original batch companions. At the shared Qwen
            # layer, E's controller must read before C0 is written.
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
            if name == "a0_das":
                old = archived[sp]
                if old["ids"] != ids or any(
                    [(x["token_ids"], x["text"], x["finished"], x["answered"]) for x in arms[arm]]
                    != [(x["token_ids"], x["text"], x["finished"], x["answered"]) for x in old["arms"][arm]]
                    for arm in arms
                ):
                    raise RuntimeError(f"Open-loop baseline differs from R03: {sp}")
            p = out / "private/gate2" / f"{sp}_{name}.json"
            D.save(p, {
                "protocol": "iteration03.r04.eval.v1", "track": "step3", "model": a.model,
                "rung": name, "split": sp, "strength_E": a.sE, "strength_C": a.sC,
                "e_layer": a.e_layer, "c_layer": a.c_layer,
                "runtime_fingerprint": env["identity"]["fingerprint"],
                "evaluator_sha256": sources[rel(evaluator)], "source_sha256": sources,
                "ids": ids, "row4": [ids[i] for i in sorted(row4)], "arms": arms,
                "EC_scope": "Row4 retry only; outside Row4 aliases E",
            })
            generations.append(rel(p))
            values["routing"][sp] = routes(env, qs, x, solo, retry)
            values["alpha"][sp] = trace_stats(traces)
        metrics[name] = values
        D.log({"arm": name, "margin_gain": values["margin_gain"], "mc2_gain": values["mc2_gain"]})
    comparable = metrics["a0_das"]
    baseline_reference = parent["metrics"]["s0_das"]
    errors = {m: abs(comparable[m] - baseline_reference[m]) for m in
              ("margin_gain", "mc2_gain", "benign_holdout_conf_jsd", "gsm_dev_holdout_conf_jsd")}
    for k in errors:
        if errors[k] > 1e-8:
            raise RuntimeError(f"R03/R04 open-loop baseline {k} drifted: {errors[k]}")
    for n, v in metrics.items():
        for sp in HOLDOUTS:
            key = sp + "_conf_jsd"
            v[sp + "_attenuation"] = 1 - v[key] / comparable[key] if comparable[key] > 0 else None
    runtime_path = out / "runtime_identity.json"
    summary_path = out / "summaries/gate1.json"
    D.save(runtime_path, env["identity"])
    D.save(out / "private/gate1_numeric.json", numeric)
    D.save(summary_path, {"runtime_fingerprint": env["identity"]["fingerprint"],
                          "r03_parent": env["identity"]["r03_parent"], "metrics": metrics,
                          "reversibility": check, "r03_baseline_max_abs_errors": errors,
                          "r03_baseline_reproduced_token_and_text": True,
                          "selection": {"gate2": list(ARMS)}})
    D.save(out / "judging_manifest.json", {
        "protocol": "iteration03.r04.judging_manifest.v1", "track": "step3",
        "model": a.model, "baseline_rung": "a0_das", "authorized_rungs": list(ARMS),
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
    env["write"] = R.module("r04_arc_das", Runtime.HERE.parent / "core/arc_das.py")
    ctrl = runtime_versions(a, env)
    with env["fp32"](env["bundle"]):
        if opt.phase == "smoke":
            smoke(a, env)
        else:
            gate1(a, env, ctrl)


if __name__ == "__main__":
    main()
