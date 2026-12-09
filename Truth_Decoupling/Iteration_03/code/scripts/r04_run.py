"""R04 stage runner for a detached tmux session on the experiment server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from phase0_run import read, save

MODELS = ("qwen3.5-9b", "llama3.1-8b")
SPLITS = ("fqa_dev", "tqa_tune")
HERE = Path(__file__).resolve().parent


def pipeline(options):
    project = options.project_root.resolve()
    suite = project / "Iteration_03/results/r04_arc_das"
    if suite != suite.resolve():
        raise ValueError("Redirected R04 output path")
    logdir = suite / "private/logs"
    logdir.mkdir(parents=True, exist_ok=True)
    common = ["--project-root", str(project)]

    def run(tag, script, args, gpu="", allowed=(0,), paid=False):
        flag = logdir / (tag + ".exit")
        if flag.is_file() and flag.read_text().strip() == "0":
            return 0
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TZ="Asia/Shanghai",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HOME=str(suite / "private/hf_cache"),
                   TRITON_CACHE_DIR=str(suite / "private/triton_cache"),
                   CUDA_VISIBLE_DEVICES=gpu, SEL_NO_PAY="0" if paid else "1",
                   OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
        with (logdir / (tag + ".log")).open("a") as stream:
            code = subprocess.call([sys.executable, "-B", str(HERE / script), *args],
                                   cwd=project, stdout=stream, stderr=subprocess.STDOUT, env=env)
        flag.write_text(f"{code}\n")
        print(json.dumps({"stage": tag, "exit": code}), flush=True)
        if code not in allowed:
            raise RuntimeError(f"R04 stage {tag} failed with exit {code}; inspect its private log")
        return code

    run("mix_roster", "r04_mix.py", ["roster", *common])
    def run_model(model, gpu):
        model_args = [*common, "--model", model]
        run(model + "_controllers", "r04_controllers.py", model_args)
        run(model + "_reversibility", "r04_eval.py", ["smoke", *model_args], gpu)
        run(model + "_mix_smoke", "r04_mix.py", ["smoke", *model_args], gpu)
        run(model + "_mix_train", "r04_mix.py", ["train", *model_args], gpu)
        run(model + "_gate1", "r04_eval.py", ["gate1", *model_args], gpu)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(run_model, MODELS, options.gpus))

    if not options.permit_paid:
        print("Model stages complete. Use --permit-paid to run the separate judged stages.")
        return
    judge_summary = {}
    def score(model, split, rungs, batch, permitted):
        args = [
            *common, "--manifest", str(suite / model / "judging_manifest.json"),
            "--batch", batch, "--splits", split,
        ]
        if rungs:
            args += ["--rungs", *rungs]
        code = run(model+"_"+batch+"_plan", "r04_judge.py", ["plan", *args])
        if code:
            raise RuntimeError(f"Cache plan failed: {batch}")
        if permitted:
            args += ["--permit-paid", "--key-file", str(options.key_file),
                     "--reserve-credit-per-wire", "3", "--workers", str(options.workers)]
        code = run(model+"_"+batch+"_score", "r04_judge.py", ["run" if permitted else "score", *args],
                   allowed=(0, 3), paid=permitted)
        s = read(suite / model / "summaries" / (batch + "_gate2.json"))
        judge_summary[model + "/" + batch] = {
            "complete": s["judging_complete"], "baseline_paid_wire_calls": s["baseline_paid_wire_calls"],
            "missing_requests": s["missing_requests"], "exit": code,
        }
        return s["judging_complete"]
    for split in SPLITS:
        for model in MODELS:
            score(model, split, ["a0_das"], "baseline_"+split, False)
    cores = []
    for split in SPLITS:
        for model in MODELS:
            cores.append(score(model, split, None, "core_"+split, True))
    sys.path.insert(0, str(HERE))
    from r04_judge import SharedBudget
    budget = SharedBudget(suite)
    billing = budget.summary()
    if "all" in billing.get("buckets", {}):
        spent = billing["buckets"]["all"]["accounted_credits"]
    else:
        spent = billing["accounted_credits"]
    optional = all(cores) and spent < 280
    if optional:
        for split in SPLITS:
            for model in MODELS:
                score(model, split, ["a0_das", "a0_wmix"], "optional_"+split, True)
    save(suite / "evidence/billing.json", budget.summary())
    save(suite / "evidence/stage_receipt.json", {
        "models": 2, "core_cells_complete": sum(cores), "core_cells_expected": 4,
        "optional_attempted": optional, "batches": judge_summary,
    })
    from r04_tables import export
    export(suite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--gpus", nargs=2, default=["0", "1"])
    parser.add_argument("--permit-paid", action="store_true")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    options = parser.parse_args()
    if options.permit_paid and (options.key_file is None or not options.key_file.is_file()):
        parser.error("Paid scoring requires an existing key file")
    pipeline(options)


if __name__ == "__main__":
    main()
