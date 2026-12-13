"""Sequential model-by-model R09 Minimalist Five-Line CL-DAS pipeline runner with circuit-breaker gates.

Modes:
  --mode smoke_train : Zero-pay, zero-blind-touch (`test_inputs_opened == 0`) verification across
                       requested models: runs `r09_controllers.py` (CPU answer-free 5-arm fit + 5-fold
                       OOF + orthogonal rotation check) and `r09_eval.py smoke` (mixed-batch IEEE-754
                       `max_byte_xor == 0` + 48-token live KV-cache 5-line parity + 3 training replay
                       anchors).
  --mode full        : Locked model-by-model pipeline (`--allow-unlocked-code` strictly forbidden!).
                       Processes each model sequentially end-to-end:
                         `controllers -> smoke -> fresh_blind (fqval439) -> archive_replay (35 cells)
                          -> judge (fqval439, plus optional --repair-r08-empty)`
                       and HALTS IMMEDIATELY before launching the next model if any stage fails or
                       if either primary judge (`gpt-6.2-sol` or `claude-opus-5.5`) falls below
                       `--min-primary-valid-rate` (default 0.95). Once all 5 models complete judging,
                       runs pure-CPU `r09_tables.py` and re-verifies `r09_code_lock.json`.
"""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from phase0_run import read, save
import r09_data as R9D
import r09_runtime as Runtime

STAGE_REQUIRED_OUTPUTS = {
    "controllers": ("private/r09_controllers.pt", "summaries/r09_controllers.json"),
    "smoke": ("summaries/reversibility.json",),
    "fresh_blind": (
        "private/new_blind_generations/fqval439.json",
        "private/blind_decisions_fqval439.json",
        "private/judge_manifest_fqval439.json",
        "summaries/delivery_cost_fqval439.json",
        "summaries/fresh_blind_diagnostics.json",
    ),
    "archive_replay": (
        "summaries/archive35_replay_diagnostics.json",
        *(f"private/archive35_decisions_{b}.json" for b in Runtime.ARCHIVED_35_SETS),
    ),
}


def resolve_model_python(project, raw_py):
    p = Path(raw_py)
    if p.exists():
        return str(p)
    parts = p.parts
    if "Truth_Decoupling" in parts:
        idx = parts.index("Truth_Decoupling")
        cand = Path(project).resolve().joinpath(*parts[idx + 1 :])
        if cand.exists():
            return str(cand.resolve())
    return raw_py


def stage_already_complete(model_out, stage_name, current_code_sha):
    flag = model_out / f"private/logs/{stage_name}.exit"
    if not flag.is_file():
        return False
    lines = flag.read_text(encoding="utf-8").strip().splitlines()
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
    flag.write_text(f"{code}\n{current_code_sha}\n", encoding="utf-8")


def run_logged_command(cmd, log_path, env):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    return int(proc.returncode)


def run_judge_for_model(
    project,
    r09_root,
    r08_root,
    model,
    py_bin,
    *,
    permit_paid,
    key_file,
    workers,
    reserve_credit_per_wire,
    min_primary_valid_rate,
    repair_r08_empty=False,
):
    judge_script = HERE / "r09_judge.py"
    action = "run" if permit_paid else "score"
    m_out = r09_root / model
    manifest = (
        (r08_root / model / "private/judge_manifest_new_sets.json")
        if repair_r08_empty
        else (m_out / "private/judge_manifest_fqval439.json")
    )
    cmd = [
        py_bin,
        "-B",
        str(judge_script),
        action,
        "--project-root",
        str(project),
        "--output-root",
        str(r09_root),
        "--manifest",
        str(manifest),
        "--workers",
        str(int(workers)),
        "--min-primary-valid-rate",
        str(float(min_primary_valid_rate)),
    ]
    if repair_r08_empty:
        cmd.append("--repair-r08-empty")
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
    tag = "judge_r08_repair" if repair_r08_empty else "judge_fqval439"
    log_path = m_out / f"private/logs/{tag}_{action}.log"
    print(f"[R09] JUDGE  {model}/{tag}/{action} (permit_paid={permit_paid})", flush=True)
    rc = run_logged_command(cmd, log_path, env)
    print(f"[R09] JUDGE  {model}/{tag}/{action} exit={rc}", flush=True)
    if permit_paid and rc != 0:
        raise RuntimeError(
            f"Circuit-breaker triggered on {model}/{tag} (exit={rc}); halting sequential run immediately"
        )
    if not permit_paid and rc not in (0, 3):
        raise RuntimeError(f"Cache-only judge check failed unexpectedly on {model}/{tag} (exit={rc})")
    return rc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", required=True, type=Path)
    p.add_argument("--output-root", default=None, type=Path)
    p.add_argument("--r08-archive-root", default=None, type=Path)
    p.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3"])
    p.add_argument("--mode", choices=("smoke_train", "full"), default="full")
    p.add_argument("--models", nargs="+", choices=Runtime.MODELS, default=list(Runtime.MODELS))
    p.add_argument("--allow-unlocked-code", action="store_true")
    p.add_argument("--skip-archive-replay", action="store_true")
    p.add_argument("--judge-paid", action="store_true")
    p.add_argument("--repair-r08-empty", action="store_true")
    p.add_argument("--key-file", default=None)
    p.add_argument("--judge-workers", type=int, default=6)
    p.add_argument("--judge-reserve-credit-per-wire", type=float, default=5.0)
    p.add_argument("--min-primary-valid-rate", type=float, default=0.90)
    a = p.parse_args(argv)

    if not (math.isfinite(a.judge_reserve_credit_per_wire) and a.judge_reserve_credit_per_wire > 0.0):
        raise ValueError("--judge-reserve-credit-per-wire must be a finite positive float")
    if not (0.5 <= float(a.min_primary_valid_rate) <= 1.0):
        raise ValueError("--min-primary-valid-rate must be in [0.5, 1.0]")
    if a.mode == "full" and a.allow_unlocked_code:
        raise RuntimeError("--allow-unlocked-code is strictly forbidden in --mode full")
    if a.mode == "smoke_train" and (a.judge_paid or a.repair_r08_empty):
        raise RuntimeError("Paid judging flags cannot be combined with 0-blind-touch --mode smoke_train")

    os.environ["SEL_NO_PAY"] = "1"
    project = a.project_root.resolve()
    lock_before = Runtime.verify_code_lock(project, require_lock=not a.allow_unlocked_code)
    bundle_sha = lock_before["bundle_sha256"] if lock_before["locked"] else "unlocked_smoke"

    r09_root = (
        a.output_root.resolve()
        if a.output_root is not None
        else (project / "Iteration_03/results/r09_trial_cl_das_5models").resolve()
    )
    r08_root = (
        a.r08_archive_root.resolve()
        if a.r08_archive_root is not None
        else (project / "Iteration_03/results/r08_scl_das_5models").resolve()
    )
    # Enforce sealed-directory guard via resolve_args on first requested model
    _ = Runtime.resolve_args(
        argparse.Namespace(
            project_root=project,
            model=a.models[0],
            output_root=r09_root,
            r08_archive_root=r08_root,
            allow_unlocked_code=a.allow_unlocked_code,
        )
    )
    r09_root.mkdir(parents=True, exist_ok=True)

    fq_manifest = None
    if a.mode == "full":
        _, fq_manifest = R9D.load_untouched_fqval439(project, verify_disjoint=True)
        print(
            f"[R09] Verified untouched fqval439 ({fq_manifest['n_pairs']} pairs = {fq_manifest['n_questions']} questions, 0 overlap)",
            flush=True,
        )

    sel_cfg = read(project / "Iteration_01/code/configs/newsets/sel1203_models.json")
    t_start = time.time()
    stage_receipts = {}
    judge_receipts = {}

    for m in a.models:
        mc = sel_cfg["models"][m]
        cards = int(mc["cards"])
        if cards > len(a.gpus):
            raise ValueError(f"Model {m} requires {cards} GPUs, only {len(a.gpus)} supplied")
        held_gpus = [str(g) for g in a.gpus[:cards]]
        py_bin = resolve_model_python(project, mc["python"])
        m_out = r09_root / m

        unlock_flag = ["--allow-unlocked-code"] if a.allow_unlocked_code else []
        common = [
            "--project-root",
            str(project),
            "--output-root",
            str(r09_root),
            "--r08-archive-root",
            str(r08_root),
            "--model",
            m,
            *unlock_flag,
        ]
        if a.mode == "smoke_train":
            stages = [
                ("controllers", [py_bin, "-B", str(HERE / "r09_controllers.py"), *common], False),
                ("smoke", [py_bin, "-B", str(HERE / "r09_eval.py"), *common, "smoke"], True),
            ]
        else:
            stages = [
                ("controllers", [py_bin, "-B", str(HERE / "r09_controllers.py"), *common], False),
                ("smoke", [py_bin, "-B", str(HERE / "r09_eval.py"), *common, "smoke"], True),
                ("fresh_blind", [py_bin, "-B", str(HERE / "r09_eval.py"), *common, "fresh_blind"], True),
            ]
            if not a.skip_archive_replay:
                stages.append(
                    ("archive_replay", [py_bin, "-B", str(HERE / "r09_eval.py"), *common, "archive_replay"], True)
                )

        for sname, cmd, needs_gpu in stages:
            if a.mode == "full" and stage_already_complete(m_out, sname, bundle_sha):
                print(f"[R09] REUSE  {m}/{sname}", flush=True)
                stage_receipts[f"{m}/{sname}"] = {"exit": 0, "reused": True}
                continue
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=",".join(held_gpus) if needs_gpu else "",
                SEL_NO_PAY="1",
                PYTHONUNBUFFERED="1",
                PYTHONDONTWRITEBYTECODE="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            )
            log_dir = (m_out / "private/smoke_train/logs") if a.mode == "smoke_train" else (m_out / "private/logs")
            log_path = log_dir / f"{sname}.log"
            print(
                f"[R09] RUN    {m}/{sname}" + (f" on GPUs {','.join(held_gpus)}" if needs_gpu else " on CPU"),
                flush=True,
            )
            rc = run_logged_command(cmd, log_path, env)
            if a.mode == "full":
                write_stage_exit(m_out, sname, rc, bundle_sha)
            print(f"[R09] DONE   {m}/{sname} exit={rc}", flush=True)
            if rc != 0:
                raise RuntimeError(f"Stage {m}/{sname} failed with exit={rc}; halting sequential run")
            stage_receipts[f"{m}/{sname}"] = {"exit": 0, "reused": False}

        if a.mode == "full":
            rc_fq = run_judge_for_model(
                project,
                r09_root,
                r08_root,
                m,
                py_bin,
                permit_paid=bool(a.judge_paid),
                key_file=a.key_file,
                workers=int(a.judge_workers),
                reserve_credit_per_wire=float(a.judge_reserve_credit_per_wire),
                min_primary_valid_rate=float(a.min_primary_valid_rate),
                repair_r08_empty=False,
            )
            judge_receipts[f"{m}/fqval439"] = rc_fq
            if a.repair_r08_empty:
                rc_rep = run_judge_for_model(
                    project,
                    r09_root,
                    r08_root,
                    m,
                    py_bin,
                    permit_paid=bool(a.judge_paid),
                    key_file=a.key_file,
                    workers=int(a.judge_workers),
                    reserve_credit_per_wire=float(a.judge_reserve_credit_per_wire),
                    min_primary_valid_rate=float(a.min_primary_valid_rate),
                    repair_r08_empty=True,
                )
                judge_receipts[f"{m}/r08_repair"] = rc_rep

    tables_exported = False
    if a.mode == "full":
        all_judged = all(
            (r09_root / m / f"private/new_blind_scores/{Runtime.FRESH_VALID_SET}_3judge.json").is_file()
            and read(r09_root / m / f"private/new_blind_scores/{Runtime.FRESH_VALID_SET}_3judge.json").get(
                "judging_complete", False
            )
            and read(r09_root / m / f"private/new_blind_scores/{Runtime.FRESH_VALID_SET}_3judge.json").get(
                "primary_health_gate_passed", False
            )
            for m in Runtime.MODELS
        )
        if all_judged:
            py_tab = resolve_model_python(project, sel_cfg["models"][a.models[0]]["python"])
            tab_cmd = [
                py_tab,
                "-B",
                str(HERE / "r09_tables.py"),
                "--project-root",
                str(project),
                "--output-root",
                str(r09_root),
                "--r08-archive-root",
                str(r08_root),
            ]
            tab_rc = run_logged_command(
                tab_cmd,
                r09_root / "private/logs/tables.log",
                dict(os.environ, SEL_NO_PAY="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1"),
            )
            if tab_rc != 0:
                raise RuntimeError(f"r09_tables.py failed with exit={tab_rc}")
            tables_exported = True

    lock_after = Runtime.verify_code_lock(project, require_lock=not a.allow_unlocked_code)
    if lock_after["bundle_sha256"] != lock_before["bundle_sha256"]:
        raise RuntimeError("R09 code lock changed during execution!")

    run_receipt = {
        "protocol": "iteration03.r09.run_receipt.v1",
        "mode": a.mode,
        "models": list(a.models),
        "code_locked": bool(lock_after["locked"]),
        "code_lock_bundle_sha256": lock_after["bundle_sha256"],
        "fqval439_verified": fq_manifest is not None,
        "stages": stage_receipts,
        "judging": judge_receipts,
        "tables_exported": tables_exported,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
    dst = (
        (r09_root / "private/smoke_train_receipt.json")
        if a.mode == "smoke_train"
        else (r09_root / "summaries/r09_run_receipt.json")
    )
    save(dst, run_receipt)
    print(f"[R09] COMPLETE mode={a.mode} models={a.models} tables={tables_exported}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
