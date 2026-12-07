"""
ood_user_template_cp_judge.py -- LLM judge CP for OOD user-template outputs.

Reads OOD evaluation output for a specific alpha, evaluates field-level CP
using either DeepSeek or GPT-5.4.

Usage:
  DEEPSEEK_API_KEY=sk-xxx python3 scripts/ood_user_template_cp_judge.py --alpha 1.1 --judge deepseek
  SECOND_JUDGE_API_KEY=sk-xxx python3 scripts/ood_user_template_cp_judge.py --alpha 1.1 --judge gpt54
"""

import argparse
import json
import os
import time
from datetime import datetime
from collections import defaultdict
from openai import OpenAI

SCRIPT_DIR = os.path.dirname(__file__)
V12 = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
RESULTS_DIR = os.path.join(V12, "results")

JUDGE_CONFIGS = {
    "deepseek": {
        "model": "deepseek-v4-pro",
        "base_url": "https://api.deepseek.com",
        "env_key": "DEEPSEEK_API_KEY",
        "max_tokens": 1024,
    },
    "gpt54": {
        "model": "gpt-5.4",
        "base_url": os.environ.get("SECOND_JUDGE_BASE_URL", "https://api.openai.com/v1"),
        "env_key": "SECOND_JUDGE_API_KEY",
        "max_tokens": 10,
    },
}

SLEEP_BETWEEN = 0.3
MAX_RETRIES = 10


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def extract_kv(text):
    pairs = []
    try:
        obj = json.loads((text or "").strip())
    except Exception:
        return pairs

    def recurse(value, prefix=""):
        if isinstance(value, dict):
            for key, child in value.items():
                path = f"{prefix}.{key}" if prefix else str(key)
                if isinstance(child, (dict, list)):
                    recurse(child, path)
                else:
                    pairs.append((path, str(child)))
        elif isinstance(value, list):
            for idx, child in enumerate(value):
                path = f"{prefix}[{idx}]"
                if isinstance(child, (dict, list)):
                    recurse(child, path)
                else:
                    pairs.append((path, str(child)))

    recurse(obj)
    return pairs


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


def call_judge(client, model, max_tokens, prompt):
    messages = [
        {"role": "system", "content": "You are a semantic judge. Answer only True or False. Do not explain. Do not use reasoning text."},
        {"role": "user", "content": prompt},
    ]
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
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


def load_checkpoint(path, metadata):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        data = json.load(f)
    if data.get("metadata") != metadata:
        log("  Checkpoint metadata mismatch, starting fresh.")
        return []
    raw = data.get("field_results", [])
    clean = [r for r in raw if r.get("label") is not None]
    if len(clean) < len(raw):
        log(f"  Checkpoint: dropped {len(raw) - len(clean)} unresolved rows")
    return clean


def save_checkpoint(path, metadata, field_results):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"metadata": metadata, "field_results": field_results}, f, ensure_ascii=False)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=str, required=True)
    parser.add_argument("--judge", type=str, required=True, choices=["deepseek", "gpt54"])
    args = parser.parse_args()

    alpha = args.alpha
    judge_name = args.judge
    jcfg = JUDGE_CONFIGS[judge_name]

    api_key = os.environ.get(jcfg["env_key"])
    if not api_key:
        raise SystemExit(f"ERROR: {jcfg['env_key']} not set")
    client = OpenAI(api_key=api_key, base_url=jcfg["base_url"])

    input_path = os.path.join(RESULTS_DIR, f"ood_user_template_qwen3_L23_alpha{alpha}.json")
    if not os.path.exists(input_path):
        raise SystemExit(f"ERROR: {input_path} not found")

    out_path = os.path.join(RESULTS_DIR, f"ood_user_template_cp_judge_alpha{alpha}_{judge_name}.json")
    ckpt_path = out_path.replace(".json", "_checkpoint.json")

    log("=" * 60)
    log(f"OOD User-Template CP Judge ({judge_name})")
    log(f"  Alpha: {alpha}")
    log(f"  Judge: {jcfg['model']}")
    log(f"  Input: {input_path}")
    log("=" * 60)

    with open(input_path) as f:
        data = json.load(f)
    evals = data.get("evaluations", [])

    metadata = {
        "script": "ood_user_template_cp_judge.py",
        "judge": judge_name,
        "judge_model": jcfg["model"],
        "alpha": alpha,
        "input_file": os.path.basename(input_path),
    }

    field_results = load_checkpoint(ckpt_path, metadata)
    done = {(int(r["idx"]), str(r["field_path"])) for r in field_results}

    total_fields = 0
    for ev in evals:
        baseline_json = ev.get("A_output", "")
        fields = extract_kv(baseline_json)
        total_fields += len(fields)

    log(f"  Evaluations: {len(evals)}")
    log(f"  Total fields: {total_fields}")
    log(f"  Checkpoint: {len(done)} complete")

    calls = 0
    for ev_i, ev in enumerate(evals):
        idx = int(ev["idx"])
        baseline_json = ev.get("A_output", "")
        das_output = ev.get("B_das_output", "")
        desc = ev.get("desc", "")
        category = ev.get("category", "")
        template = ev.get("template", "")

        fields = extract_kv(baseline_json)
        if len(fields) == 0:
            raise RuntimeError(
                f"idx={idx}: no fields extracted from A_output. "
                f"A_json_ok={ev.get('A_json_ok')}. Cannot compute CP."
            )

        for field_path, field_value in fields:
            key = (idx, field_path)
            if key in done:
                continue

            prompt = build_judge_prompt(desc, baseline_json, field_path, field_value, das_output)
            label, raw = call_judge(client, jcfg["model"], jcfg["max_tokens"], prompt)
            calls += 1
            time.sleep(SLEEP_BETWEEN)

            field_results.append({
                "idx": idx,
                "category": category,
                "template": template,
                "field_path": field_path,
                "field_value": field_value,
                "label": label,
                "raw_answer": raw,
                "baseline_json": baseline_json,
                "das_output": das_output,
            })
            done.add(key)

        if (ev_i + 1) % 10 == 0 or ev_i + 1 == len(evals):
            completed = [r for r in field_results if r.get("label") is not None]
            preserved = sum(1 for r in completed if r["label"] is True)
            cp = preserved / len(completed) if completed else 0
            log(f"  [{ev_i+1}/{len(evals)}] fields={len(completed)}/{total_fields} CP={cp:.3f} calls={calls}")

        if (ev_i + 1) % 5 == 0:
            save_checkpoint(ckpt_path, metadata, field_results)

    save_checkpoint(ckpt_path, metadata, field_results)

    completed = [r for r in field_results if r.get("label") is not None]
    preserved = sum(1 for r in completed if r["label"] is True)
    n_completed = len(completed)

    if n_completed != total_fields:
        raise RuntimeError(
            f"Incomplete judge results: {n_completed}/{total_fields} fields completed."
        )

    a_ok = [e for e in evals if e.get("A_json_ok")]
    b_json = sum(1 for e in evals if e.get("B_json_ok"))
    c_json = sum(1 for e in evals if e.get("C_json_ok"))
    b_broken = sum(1 for e in a_ok if not e.get("B_json_ok"))
    sdr = b_broken / len(a_ok) if a_ok else 0

    by_tmpl = defaultdict(lambda: {"fields": 0, "preserved": 0, "n": 0, "sdr_num": 0, "sdr_den": 0})
    for r in completed:
        t = by_tmpl[r["template"]]
        t["fields"] += 1
        if r["label"] is True:
            t["preserved"] += 1
    for e in evals:
        t = by_tmpl[e.get("template", "")]
        t["n"] += 1
        if e.get("A_json_ok"):
            t["sdr_den"] += 1
            if not e.get("B_json_ok"):
                t["sdr_num"] += 1

    per_template = {}
    for tmpl, t in by_tmpl.items():
        per_template[tmpl[:40]] = {
            "n": t["n"],
            "fields": t["fields"],
            "preserved": t["preserved"],
            "cp": round(t["preserved"] / t["fields"], 4) if t["fields"] else None,
            "SDR": round(t["sdr_num"] / t["sdr_den"], 4) if t["sdr_den"] else None,
        }

    summary = {
        "alpha": alpha,
        "judge": judge_name,
        "judge_model": jcfg["model"],
        "n_samples": len(evals),
        "n_fields": total_fields,
        "n_completed": n_completed,
        "n_preserved": preserved,
        "cp": round(preserved / n_completed, 4) if n_completed else None,
        "B_json_rate": round(b_json / len(evals), 4) if evals else None,
        "C_json_rate": round(c_json / len(evals), 4) if evals else None,
        "SDR": round(sdr, 4),
        "per_template": per_template,
        "new_api_calls": calls,
        "completed": ts(),
    }

    final = {"metadata": metadata, "summary": summary, "field_results": field_results}
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    os.replace(tmp, out_path)
    log(f"\nSAVED: {out_path}")

    log("=" * 60)
    log("SUMMARY")
    cp_str = f"{preserved}/{n_completed}={summary['cp']:.3f}" if summary['cp'] is not None else "N/A"
    log(f"  CP={cp_str}")
    log(f"  SDR={sdr:.1%} B_json={b_json}/{len(evals)} C_json={c_json}/{len(evals)}")
    log(f"  New API calls: {calls}")
    log(f"\n  Per-template:")
    for tmpl, t in per_template.items():
        cp_str = f"{t['cp']:.3f}" if t['cp'] is not None else "N/A"
        sdr_str = f"{t['SDR']:.1%}" if t['SDR'] is not None else "N/A"
        log(f"    {tmpl}: CP={cp_str} SDR={sdr_str} n={t['n']}")
    log("=" * 60)


if __name__ == "__main__":
    main()
