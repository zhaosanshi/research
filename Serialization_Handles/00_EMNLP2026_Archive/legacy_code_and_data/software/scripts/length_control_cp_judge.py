"""
length_control_cp_judge.py -- LLM judge CP for length-controlled outputs.

Reads outputs from length_control_outputs.json (generated on GPU workstation),
evaluates field-level CP using the same DeepSeek LLM judge as the main experiment.

Runs on Mac, calls DeepSeek API. Checkpoint-resumable.

Usage:
  DEEPSEEK_API_KEY=sk-xxx python3 scripts/length_control_cp_judge.py
"""

import json
import os
import time
from datetime import datetime
from openai import OpenAI

SCRIPT_DIR = os.path.dirname(__file__)
V12 = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

OUTPUTS_FILE = os.path.join(V12, "results", "length_control_outputs.json")
OUT_PATH = os.path.join(V12, "results", "length_control_cp_judge.json")
CKPT_PATH = OUT_PATH.replace(".json", "_checkpoint.json")

JUDGE_MODEL = "deepseek-v4-pro"
DEEPSEEK_BASE = "https://api.deepseek.com"
SLEEP_BETWEEN = 0.3
MAX_RETRIES = 10
MAX_TOKENS = 1024


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def build_judge_prompt(entity_desc, reference_json, field_path, field_value, output_text):
    return (
        "You are evaluating whether a specific field from a structured JSON output "
        "is preserved in a text.\n\n"
        "Entity description: " + entity_desc + "\n\n"
        "Reference JSON (baseline output):\n" + reference_json + "\n\n"
        "Target field: " + field_path + " = " + field_value + "\n\n"
        "Text to evaluate:\n" + output_text + "\n\n"
        "Question: Does the text above contain information that corresponds to "
        "the field " + field_path + " with a plausible or equivalent value to "
        + field_value + "?\n\n"
        "Rules:\n"
        "- Paraphrasing, rounding, or natural-language equivalents count as preserved.\n"
        "- The value must actually appear in context. Merely mentioning the entity "
        "without this specific field's information = False.\n"
        "- For list/array items, the item counts as preserved if mentioned anywhere.\n\n"
        "Answer with exactly one word: True or False."
    )


def call_judge(client, prompt):
    messages = [
        {"role": "system", "content": "You are a semantic judge. Answer True or False only."},
        {"role": "user", "content": prompt},
    ]
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=messages,
                max_tokens=MAX_TOKENS,
                temperature=0,
            )
            answer = (resp.choices[0].message.content or "").strip().lower()
            if answer.startswith("true"):
                return True, answer
            if answer.startswith("false"):
                return False, answer
            log(f"    unparseable answer: [{answer}], attempt {attempt+1}/{MAX_RETRIES}")
        except Exception as exc:
            log(f"    API error: {exc}, attempt {attempt+1}/{MAX_RETRIES}")
        time.sleep(min(2 ** attempt, 120))
    raise RuntimeError(
        f"Judge failed after {MAX_RETRIES} attempts. "
        f"Check API key, model name, or network."
    )


def load_checkpoint():
    if not os.path.exists(CKPT_PATH):
        return {}
    with open(CKPT_PATH) as f:
        return json.load(f).get("results", {})


def save_checkpoint(cp_results):
    tmp = CKPT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"results": cp_results}, f, ensure_ascii=False)
    os.replace(tmp, CKPT_PATH)


def main():
    log("=" * 60)
    log("Length-Control CP Judge (LLM-based)")
    log(f"  Outputs: {OUTPUTS_FILE}")
    log(f"  Judge: {JUDGE_MODEL}")
    log("=" * 60)

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: DEEPSEEK_API_KEY not set")
    client = OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE)

    if not os.path.exists(OUTPUTS_FILE):
        raise SystemExit(f"ERROR: {OUTPUTS_FILE} not found. Run length_control_generate.py on GPU workstation first.")

    with open(OUTPUTS_FILE) as f:
        data = json.load(f)

    cp_results = load_checkpoint()
    new_api_calls = 0

    for cap_key, cap_data in data["caps"].items():
        log(f"\n--- cap={cap_key} ---")
        evals = cap_data.get("evaluations", [])
        cap_results = cp_results.get(cap_key, [])
        start_idx = len(cap_results)

        if start_idx >= len(evals):
            log(f"  Already done ({start_idx}/{len(evals)})")
            if cap_key not in cp_results:
                cp_results[cap_key] = cap_results
            continue

        for i in range(start_idx, len(evals)):
            ev = evals[i]
            baseline_json = ev.get("baseline_output", "")
            das_output = ev.get("das_output", "")
            desc = ev.get("desc", "")

            fields = ev.get("baseline_fields", {})
            n_total = len(fields)
            if n_total == 0:
                raise RuntimeError(
                    f"cap={cap_key} idx={ev.get('idx')}: baseline_fields is empty. "
                    f"Baseline output may not be valid JSON. Cannot compute CP."
                )

            n_preserved = 0
            field_results = []

            for field_path, field_value in fields.items():
                prompt = build_judge_prompt(desc, baseline_json, field_path, field_value, das_output)
                label, raw = call_judge(client, prompt)
                new_api_calls += 1
                time.sleep(SLEEP_BETWEEN)

                if label is True:
                    n_preserved += 1
                field_results.append({
                    "field": field_path,
                    "value": field_value,
                    "preserved": label,
                    "raw_answer": raw,
                })

            cap_results.append({
                "idx": ev["idx"],
                "cap": int(cap_key),
                "category": ev.get("category", ""),
                "desc": desc,
                "baseline_output": baseline_json,
                "das_output": das_output,
                "baseline_tokens": ev.get("baseline_tokens"),
                "das_tokens": ev.get("das_tokens"),
                "n_fields": n_total,
                "n_preserved": n_preserved,
                "cp": n_preserved / n_total,
                "fields": field_results,
            })

            if (i + 1) % 10 == 0 or i + 1 == len(evals):
                running_f = sum(r["n_fields"] for r in cap_results)
                running_p = sum(r["n_preserved"] for r in cap_results)
                running_cp = running_p / running_f if running_f else 0
                log(f"  [{i+1}/{len(evals)}] running_CP={running_cp:.3f} calls={new_api_calls}")

            if (i + 1) % 5 == 0:
                cp_results[cap_key] = cap_results
                save_checkpoint(cp_results)

        cp_results[cap_key] = cap_results
        save_checkpoint(cp_results)

        n_fields = sum(r["n_fields"] for r in cap_results)
        n_pres = sum(r["n_preserved"] for r in cap_results)
        log(f"--- cap={cap_key} DONE: CP={n_pres}/{n_fields}={n_pres/n_fields:.3f} ---")

    # Final output
    summary = {}
    for cap_key, cap_res in cp_results.items():
        n_f = sum(r["n_fields"] for r in cap_res)
        n_p = sum(r["n_preserved"] for r in cap_res)
        b_json = sum(1 for e in data["caps"][cap_key]["evaluations"] if e.get("das_json_ok"))
        mean_das_toks = sum(e.get("das_tokens", 0) for e in data["caps"][cap_key]["evaluations"]) / len(data["caps"][cap_key]["evaluations"])
        summary[cap_key] = {
            "n_samples": len(cap_res),
            "n_total_fields": n_f,
            "n_completed_fields": n_f,
            "n_preserved": n_p,
            "cp": round(n_p / n_f, 4) if n_f else None,
            "B_json_rate": b_json / len(cap_res) if cap_res else None,
            "mean_das_tokens": round(mean_das_toks, 1),
        }

    final = {
        "judge_model": JUDGE_MODEL,
        "outputs_file": os.path.basename(OUTPUTS_FILE),
        "new_api_calls": new_api_calls,
        "summary": summary,
        "results": cp_results,
        "completed": ts(),
    }
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    os.replace(tmp, OUT_PATH)
    log(f"\nSAVED: {OUT_PATH}")

    log("=" * 60)
    log("SUMMARY")
    for cap_key, s in summary.items():
        log(f"  cap={cap_key}: CP={s['n_preserved']}/{s['n_total_fields']}={s['cp']:.3f} "
            f"B_json={s['B_json_rate']:.1%} mean_das_toks={s['mean_das_tokens']}")
    log(f"  New API calls: {new_api_calls}")
    log("=" * 60)
    log("ALL DONE")


if __name__ == "__main__":
    main()
