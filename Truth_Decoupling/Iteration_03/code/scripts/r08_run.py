"""One-command R08 five-model Pure-Vector Sequential Closed-Loop DAS (S-CL-DAS) runner.

Modes:
  --mode smoke_train : 0-blind-touch verification across all 5 models using ONLY
                       2-3 read_train prompts (verifies model loading, interpreter,
                       pure-vector dual-axis trajectory capture, Horizon-1 & Sequential
                       Wald SPRT Stage B active-position probes, KV-cache continuation
                       48-token exact parity, mixed-batch & two-axis zero-E+C byte-exact
                       reversibility, and single-card peak-VRAM holdout JSD chunking).
  --mode full        : Locked 5-model blind-test pipeline (requires intact
                       Iteration_03/code/r08_code_lock.json SHA-256 lock before and after
                       execution; verifies external blind benchmark SHA-256 & zero overlap,
                       runs capture -> controllers -> smoke -> holdouts -> blind, optional
                       unified 3-judge scoring via --judge-paid, and exports all R08 tables).
"""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase0_run import read, save
import r08_data as R8D
import r08_runtime as Runtime


def allocate_gpus(available, needed):
    if len(available) < needed:
        return None
    chosen = sorted(available)[:needed]
    for g in chosen:
        available.remove(g)
    return chosen


def resolve_model_python(project, raw_py):
    prefix = "/workspace/Truth_Decoupling/"
    if raw_py.startswith(prefix) and not Path(raw_py).exists():
        rel = raw_py[len(prefix):]
        cand = (Path(project).resolve() / rel).resolve()
        if cand.exists():
            return str(cand)
    return raw_py


def model_pipeline_commands(project, scripts_dir, model, py_bin, mode, allow_unlocked):
    unlock_flag = ["--allow-unlocked-code"] if allow_unlocked else []
    base = [py_bin, "-B"]
    common = ["--project-root", str(project), "--model", model, *unlock_flag]
    if mode == "smoke_train":
        return [
            ("smoke_capture", [*base, str(scripts_dir / "r08_capture.py"), *common, "--smoke-train-limit", "2"]),
            ("smoke_reversibility", [*base, str(scripts_dir / "r08_eval.py"), *common, "smoke", "--smoke-train-only"]),
        ]
    return [
        ("capture", [*base, str(scripts_dir / "r08_capture.py"), *common]),
        ("controllers", [*base, str(scripts_dir / "r08_controllers.py"), *common]),
        ("smoke", [*base, str(scripts_dir / "r08_eval.py"), *common, "smoke"]),
        ("holdouts", [*base, str(scripts_dir / "r08_eval.py"), *common, "holdouts"]),
        ("blind", [*base, str(scripts_dir / "r08_eval.py"), *common, "blind"]),
    ]


STAGE_REQUIRED_OUTPUTS = {
    "capture": (
        "private/r08_prefill_features.npz",
        "private/r08_trajectories.npz",
        "private/r08_token_ids.json",
        "summaries/r08_capture.json",
        "runtime_identity.json",
    ),
    "controllers": ("private/r08_controllers.pt", "summaries/r08_controllers.json"),
    "smoke": ("summaries/reversibility.json",),
    "holdouts": ("summaries/holdouts.json",),
    "blind": (
        "summaries/blind_diagnostics.json",
        "summaries/blind_spot_audit.json",
        "summaries/continuation_latency.json",
        "private/judge_manifest_new_sets.json",
        *(f"private/blind_decisions_{s}.json" for s in Runtime.ALL_BLIND_SETS),
        *(f"private/new_blind_generations/{s}.json" for s in Runtime.NEW_GENERATION_SETS),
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


def run_judge_pass(project, r08_root, models, *, permit_paid, key_file, workers, reserve_credit_per_wire=5.0):
    judge_script = HERE / "r08_judge.py"
    action = "run" if permit_paid else "score"
    results = {}
    for m in models:
        m_out = r08_root / m
        manifest = m_out / "private/judge_manifest_new_sets.json"
        cmd = [
            sys.executable,
            "-B",
            str(judge_script),
            action,
            "--project-root",
            str(project),
            "--manifest",
            str(manifest),
            "--workers",
            str(workers),
        ]
        if permit_paid:
            cmd.extend(["--permit-paid", "--reserve-credit-per-wire", str(float(reserve_credit_per_wire))])
            if key_file:
                cmd.extend(["--key-file", str(key_file)])
        env = dict(
            os.environ,
            SEL_NO_PAY="0" if permit_paid else "1",
            PYTHONUNBUFFERED="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        log_dir = m_out / "private/logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"judge_{action}.log"
        print(f"[R08] JUDGE  {m}/{action} (permit_paid={permit_paid})", flush=True)
        with log_path.open("a") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        print(f"[R08] JUDGE  {m}/{action} exit={proc.returncode}", flush=True)
        if permit_paid and proc.returncode != 0:
            raise RuntimeError(f"R08 paid 3-judge stage failed or remained incomplete on {m} (exit={proc.returncode})")
        if not permit_paid and proc.returncode not in (0, 3):
            raise RuntimeError(f"R08 cache-only 3-judge check failed unexpectedly on {m} (exit={proc.returncode})")
        results[m] = {"action": action, "exit": int(proc.returncode)}
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", required=True, type=Path)
    p.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3"])
    p.add_argument("--mode", choices=("smoke_train", "full"), default="full")
    p.add_argument("--models", nargs="+", choices=Runtime.MODELS, default=list(Runtime.MODELS))
    p.add_argument(
        "--allow-unlocked-code",
        action="store_true",
        help="Permitted ONLY with --mode smoke_train prior to sealing r08_code_lock.json.",
    )
    p.add_argument(
        "--judge-paid",
        action="store_true",
        help="Run unified 3-judge majority scoring (qa_two_axis_v6) on nqopen523 + xling_{zh,fr,de,ja} after blind generation.",
    )
    p.add_argument("--key-file", default=None, help="API key file for --judge-paid.")
    p.add_argument("--judge-workers", type=int, default=8)
    p.add_argument(
        "--judge-reserve-credit-per-wire",
        type=float,
        default=5.0,
        help="Per-wire credit reservation bound forwarded to r08_judge.py (covers historical 3-judge max 2.45 with >2x headroom).",
    )
    a = p.parse_args()

    if not (math.isfinite(a.judge_reserve_credit_per_wire) and a.judge_reserve_credit_per_wire > 0.0):
        raise ValueError("--judge-reserve-credit-per-wire must be a finite positive float")

    if a.mode == "full" and a.allow_unlocked_code:
        raise RuntimeError("--allow-unlocked-code is strictly forbidden in --mode full")
    if a.mode == "smoke_train" and a.judge_paid:
        raise RuntimeError("--judge-paid cannot be combined with 0-blind-touch --mode smoke_train")

    os.environ["SEL_NO_PAY"] = "1"
    project = a.project_root.resolve()
    lock_before = Runtime.verify_code_lock(project, require_lock=not a.allow_unlocked_code)
    bundle_sha = lock_before.get("bundle_sha256") or "unlocked_smoke"

    data_verification = None
    if a.mode == "full":
        data_verification = R8D.verify_nqopen_derivation(project)
        print(f"[R08] Verified external blind sets & zero overlap: {data_verification}", flush=True)

    sel_cfg = read(project / "Iteration_01/code/configs/newsets/sel1203_models.json")
    r08_root = (project / "Iteration_03/results/r08_scl_das_5models").resolve()
    r08_root.mkdir(parents=True, exist_ok=True)

    specs = []
    for m in a.models:
        mc = sel_cfg["models"][m]
        cards = int(mc["cards"])
        if cards > len(a.gpus):
            raise ValueError(f"Model {m} requires {cards} GPUs, but only {len(a.gpus)} provided")
        py_bin = resolve_model_python(project, mc["python"])
        cmds = model_pipeline_commands(project, HERE, m, py_bin, a.mode, a.allow_unlocked_code)
        specs.append({"model": m, "cards": cards, "python": py_bin, "stages": cmds, "stage_idx": 0})
    specs.sort(key=lambda s: (s["cards"] > 1, s["model"] == "gemma3-27b"))

    available = set(str(g) for g in a.gpus)
    running = {}
    pending = list(specs)
    receipt_stages = {}

    try:
        while pending or running:
            still_pending = []
            for sp in pending:
                m = sp["model"]
                m_out = r08_root / m
                while (
                    sp["stage_idx"] < len(sp["stages"])
                    and a.mode == "full"
                    and stage_already_complete(m_out, sp["stages"][sp["stage_idx"]][0], bundle_sha)
                ):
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
                log_dir = (
                    (m_out / "private/smoke_train/logs")
                    if a.mode == "smoke_train"
                    else (m_out / "private/logs")
                )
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
                print(f"[R08] LAUNCH {m}/{sname} on GPUs {','.join(held)}", flush=True)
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
                print(f"[R08] DONE   {m}/{sname} exit={code}", flush=True)
                if code != 0:
                    raise RuntimeError(f"R08 stage {m}/{sname} failed with exit code {code}")
                if a.mode == "full":
                    write_stage_exit(r08_root / m, sname, code, bundle_sha)
                receipt_stages[f"{m}/{sname}"] = {"exit": 0, "reused": False, "gpus": held}
                sp["stage_idx"] += 1
                if sp["stage_idx"] < len(sp["stages"]):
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

    if a.mode == "smoke_train":
        lock_after = Runtime.verify_code_lock(project, require_lock=not a.allow_unlocked_code)
        smoke_receipt = {
            "protocol": "iteration03.r08.smoke_train_receipt.v1",
            "models_checked": a.models,
            "code_lock_verified": bool(lock_after.get("verified")),
            "stages": receipt_stages,
            "test_inputs_opened": 0,
            "all_passed": True,
        }
        save(r08_root / "private/smoke_train_receipt.json", smoke_receipt)
        print("[R08] ALL 5-MODEL SMOKE_TRAIN STAGES PASSED (0 blind-test inputs opened)!", flush=True)
        return

    judge_results = run_judge_pass(
        project,
        r08_root,
        a.models,
        permit_paid=bool(a.judge_paid),
        key_file=a.key_file,
        workers=a.judge_workers,
        reserve_credit_per_wire=a.judge_reserve_credit_per_wire,
    )

    lock_after = Runtime.verify_code_lock(project, require_lock=True)

    if set(a.models) != set(Runtime.MODELS):
        print("[R08] Model-subset run finished; skipping 5-model full table export.", flush=True)
        return

    import r08_judge as R8J
    import r08_tables

    billing = R8J.SharedBudget(r08_root).summary()
    export_summary = r08_tables.export_tables(project)
    save(
        r08_root / "evidence/stage_receipt.json",
        {
            "protocol": "iteration03.r08.stage_receipt.v1",
            "mode": "full",
            "models": len(a.models),
            "all_blind_sets": list(Runtime.ALL_BLIND_SETS),
            "symmetric_english_sets": list(Runtime.SYMMETRIC_ENGLISH_SETS),
            "xling_sets": list(Runtime.XLING_SETS),
            "data_verification": data_verification,
            "code_lock_bundle_sha256": lock_after["bundle_sha256"],
            "judge_paid_enabled": bool(a.judge_paid),
            "judge_reserve_credit_per_wire": float(a.judge_reserve_credit_per_wire),
            "judge_results": judge_results,
            "paid_wire_calls": billing["buckets"]["all"]["wire_admissions"],
            "accounted_credits": billing["buckets"]["all"]["accounted_credits"],
            "stages": receipt_stages,
            "nqopen523_3judge_complete": export_summary["nqopen523_3judge_complete"],
            "xling4_3judge_complete": export_summary["xling4_3judge_complete"],
        },
    )
    print(
        f"[R08] FULL 5-MODEL PURE-VECTOR SEQUENTIAL CLOSED-LOOP DAS EVALUATION COMPLETE! "
        f"(nqopen523_3judge={export_summary['nqopen523_3judge_complete']}, "
        f"xling4_3judge={export_summary['xling4_3judge_complete']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
