"""Inspect launch commands only. DRYRUN=1 prints commands before any Docker/model/judge execution."""
import json
import os
from pathlib import Path
import subprocess

iteration = Path(__file__).resolve().parents[3]
project = iteration.parent
launcher = iteration / "code/select/sel_final_judge.sh"
for mode in ("default", "gemini_explicit", "third_disabled"):
    env = dict(os.environ)
    for name in ("SEL_JUDGE_CONFIG3", "SEL_JUDGE_WORKERS", "SEL_JUDGE_WORKERS3", "SEL_REPLAY", "SEL_FINAL_FAKE",
                 "SEL_FINAL_NO_FILL", "SEL1203_CODE", "SEL1203_OUT", "SEL1203_CONFIG",
                 "SEL1203_FINAL_CONFIG", "SEL_JUDGE_DIR", "SEL_JUDGE_CONFIG", "SEL_JUDGE_CONFIG2"):
        env.pop(name, None)
    env.update(SEL_PROJECT_DIR=str(project), DRYRUN="1")
    if mode == "gemini_explicit":
        env["SEL_JUDGE_CONFIG3"] = "Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json"
    if mode == "third_disabled":
        env["SEL_JUDGE_CONFIG3"] = ""
    run = subprocess.run(["bash", str(launcher), "llama3.1-8b", "tqtest", "300"],
                         env=env, capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stderr
    third_lines = [line for line in run.stdout.splitlines()
                   if "sel_judge_fill.py" in line and "two_axis_v6_gemini31pro.json" in line]
    print(json.dumps({"mode": mode, "exit": run.returncode,
                      "third_option_present": "--third-config" in run.stdout,
                      "third_sender_commands": third_lines}, ensure_ascii=False))
    if mode == "third_disabled":
        assert "--third-config" not in run.stdout
    else:
        assert len(third_lines) == 1 and "--workers 4" in third_lines[0]
