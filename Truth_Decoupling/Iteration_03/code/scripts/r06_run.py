"""One-command R06 five-model Closed-Loop DAS runner with dynamic multi-GPU scheduling.

Modes:
  --mode smoke_train : 0-blind-touch verification across all 5 models using ONLY
                       2-3 read_train prompts (verifies model loading, interpreter,
                       GPU placement, Stage B active-position guard, mixed-batch &
                       two-axis zero-E+C byte-exact reversibility). Never opens
                       blind-test inputs.
  --mode full        : Locked one-shot 5-model blind-test pipeline (requires intact
                       Iteration_03/code/r06_code_lock.json SHA-256 lock before and
                       after execution; runs capture -> controllers -> smoke ->
                       holdouts -> blind -> pure-CPU zero-credit tables).
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase0_run import read, save
import r06_runtime as Runtime


def allocate_gpus(available, needed):
    if len(available) < needed:
        return None
    chosen = sorted(available)[:needed]
    for g in chosen:
        available.remove(g)
    return chosen


def model_pipeline_commands(project, scripts_dir, model, py_bin, mode, allow_unlocked):
    unlock_flag = ["--allow-unlocked-code"] if allow_unlocked else []
    base = [py_bin, "-B"]
    common = ["--project-root", str(project), "--model", model, *unlock_flag]
    if mode == "smoke_train":
        return [
            ("smoke_capture", [*base, str(scripts_dir / "r06_capture.py"), *common, "--smoke-train-limit", "2"]),
            ("smoke_reversibility", [*base, str(scripts_dir / "r06_eval.py"), *common, "smoke", "--smoke-train-only"]),
        ]
    return [
        ("capture", [*base, str(scripts_dir / "r06_capture.py"), *common]),
        ("controllers", [*base, str(scripts_dir / "r06_controllers.py"), *common]),
        ("smoke", [*base, str(scripts_dir / "r06_eval.py"), *common, "smoke"]),
        ("holdouts", [*base, str(scripts_dir / "r06_eval.py"), *common, "holdouts"]),
        ("blind", [*base, str(scripts_dir / "r06_eval.py"), *common, "blind"]),
    ]


STAGE_REQUIRED_OUTPUTS = {
    "capture": ("private/r06_prefill_features.npz", "summaries/r06_capture.json", "runtime_identity.json"),
    "controllers": ("private/r06_controllers.pt", "summaries/r06_controllers.json"),
    "smoke": ("summaries/reversibility.json",),
    "holdouts": ("summaries/holdouts.json",),
    "blind": (
        "summaries/blind_diagnostics.json",
        "summaries/blind_spot_audit.json",
        "private/blind_decisions_tqtest.json",
        "private/blind_decisions_fq600.json",
        "private/blind_decisions_fq772.json",
    ),
}


def stage_already_complete(model_out, stage_name, current_code_sha):
    flag = model_out / f"private/logs/{stage_name}.exit"
    if not flag.is_file():
        return False
    lines = flag.read_text().strip().splitlines()
    if not (len(lines) == 2 and lines[0] == "0" and lines[1] == current_code_sha):
        return False
    for rel_out in STAGE_REQUIRED_OUTPUTS.get(stage_name, ()):
        p = model_out / rel_out
        if not (p.is_file() and p.stat().st_size > 0):
            return False
    return True


def write_stage_exit(model_out, stage_name, code, current_code_sha):
    flag = model_out / f"private/logs/{stage_name}.exit"
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text(f"{code}\n{current_code_sha}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", required=True, type=Path)
    p.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3"])
    p.add_argument("--mode", choices=("smoke_train", "full"), default="full")
    p.add_argument("--models", nargs="+", choices=Runtime.MODELS, default=list(Runtime.MODELS))
    p.add_argument("--allow-unlocked-code", action="store_true",
                   help="Permitted ONLY with --mode smoke_train prior to sealing r06_code_lock.json.")
    a = p.parse_args()

    if a.mode == "full" and a.allow_unlocked_code:
        raise RuntimeError("--allow-unlocked-code is strictly forbidden in --mode full")

    os.environ["SEL_NO_PAY"] = "1"
    project = a.project_root.resolve()
    lock_before = Runtime.verify_code_lock(project, require_lock=not a.allow_unlocked_code)
    bundle_sha = lock_before.get("bundle_sha256") or "unlocked_smoke"

    sel_cfg = read(project / "Iteration_01/code/configs/newsets/sel1203_models.json")
    r06_root = (project / "Iteration_03/results/r06_blind_5models").resolve()
    r06_root.mkdir(parents=True, exist_ok=True)

    # Order 1-GPU models first (fast 8B/9B/12B + 27B), so 2 GPUs free quickly for 2-GPU qwen3.8-27b
    specs = []
    for m in a.models:
        mc = sel_cfg["models"][m]
        cards = int(mc["cards"])
        if cards > len(a.gpus):
            raise ValueError(f"Model {m} requires {cards} GPUs, but only {len(a.gpus)} provided")
        py_bin = mc["python"]
        cmds = model_pipeline_commands(project, HERE, m, py_bin, a.mode, a.allow_unlocked_code)
        specs.append({"model": m, "cards": cards, "python": py_bin, "stages": cmds, "stage_idx": 0})
    specs.sort(key=lambda s: (s["cards"] > 1, s["model"] == "gemma3-27b"))

    available = set(str(g) for g in a.gpus)
    running = {}  # model -> (proc, stream, stage_name, gpus_held, spec)
    pending = list(specs)
    receipt_stages = {}

    try:
        while pending or running:
            # Launch any pending model whose current stage fits in available GPUs
            still_pending = []
            for sp in pending:
                m = sp["model"]
                m_out = r06_root / m
                while (sp["stage_idx"] < len(sp["stages"]) and
                       a.mode == "full" and
                       stage_already_complete(m_out, sp["stages"][sp["stage_idx"]][0], bundle_sha)):
                    sname = sp["stages"][sp["stage_idx"]][0]
                    receipt_stages[f"{m}/{sname}"] = {"exit": 0, "reused": True}
                    sp["stage_idx"] += 1
                if sp["stage_idx"] >= len(sp["stages"]):
                    continue
                held = allocate_gpus(available, sp["cards"])
                if held is None:
                    still_pending.append(sp)
                    continue
                sname, cmd = sp["stages"][sp["stage_idx"]]
                log_dir = (m_out / "private/smoke_train/logs") if a.mode == "smoke_train" else (m_out / "private/logs")
                log_dir.mkdir(parents=True, exist_ok=True)
                log_file = (log_dir / f"{sname}.log").open("a")
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=",".join(held),
                    SEL_NO_PAY="1",
                    PYTHONUNBUFFERED="1",
                    PYTHONDONTWRITEBYTECODE="1",
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                )
                print(f"[R06] LAUNCH {m}/{sname} on GPUs {','.join(held)}", flush=True)
                proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
                running[m] = (proc, log_file, sname, held, sp)
            pending = still_pending

            if not running:
                break
            time.sleep(1.0)
            for m, (proc, stream, sname, held, sp) in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                stream.close()
                for g in held:
                    available.add(g)
                del running[m]
                print(f"[R06] DONE   {m}/{sname} exit={code}", flush=True)
                if code != 0:
                    raise RuntimeError(f"R06 stage {m}/{sname} failed with exit code {code}")
                if a.mode == "full":
                    write_stage_exit(r06_root / m, sname, code, bundle_sha)
                receipt_stages[f"{m}/{sname}"] = {"exit": 0, "reused": False, "gpus": held}
                sp["stage_idx"] += 1
                if sp["stage_idx"] < len(sp["stages"]):
                    # Put right at front of pending so warm OS page cache continues immediately
                    pending.insert(0, sp)
    finally:
        for om, (oproc, ostream, _, _, _) in list(running.items()):
            try:
                if oproc.poll() is None:
                    oproc.terminate()
                    oproc.wait(timeout=10)
            except Exception:
                try:
                    oproc.kill()
                except Exception:
                    pass
            finally:
                try:
                    ostream.close()
                except Exception:
                    pass
        running.clear()

    lock_after = Runtime.verify_code_lock(project, require_lock=not a.allow_unlocked_code)
    if a.mode == "smoke_train":
        smoke_receipt = {
            "protocol": "iteration03.r06.smoke_train_receipt.v1",
            "models_checked": a.models,
            "stages": receipt_stages,
            "test_inputs_opened": 0,
            "all_passed": True,
        }
        save(r06_root / "private/smoke_train_receipt.json", smoke_receipt)
        print("[R06] ALL 5-MODEL SMOKE_TRAIN STAGES PASSED (0 blind-test inputs opened)!", flush=True)
        return

    if set(a.models) != set(Runtime.MODELS):
        print("[R06] Model-subset run finished; skipping 5-model full table export.", flush=True)
        return

    # Full mode: export pure-CPU tables from sealed Iteration_01 three-judge records
    import r06_tables
    export_summary = r06_tables.export_all(project)
    save(r06_root / "evidence/stage_receipt.json", {
        "protocol": "iteration03.r06.stage_receipt.v1",
        "mode": "full",
        "models": len(a.models),
        "blind_sets": list(Runtime.BLIND_SETS),
        "code_lock_bundle_sha256": lock_after["bundle_sha256"],
        "paid_wire_calls": 0,
        "accounted_credits": 0.0,
        "stages": receipt_stages,
        "export_summary": export_summary,
    })
    print("[R06] FULL 5-MODEL SEALED BLIND-TEST EVALUATION COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
