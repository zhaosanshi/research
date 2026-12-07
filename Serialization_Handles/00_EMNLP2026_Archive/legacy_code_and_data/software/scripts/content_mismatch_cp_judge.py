"""
content_mismatch_cp_judge.py

LLM-judge CP for the content-mismatch control.

The content-mismatch generation scripts report a cheap string-containment
screening metric. This script computes formal field-level CP with the same
LLM-judge protocol used in the main paired-DAS experiment.

Checkpoint-resumable: on restart, completed fields (label != None) are kept
and only unresolved fields are retried.

Usage:
  DEEPSEEK_API_KEY=sk-xxx python3 scripts/content_mismatch_cp_judge.py --alphas 0.85 0.9 0.95
"""

import argparse
import json
import os
import time
from datetime import datetime
from openai import OpenAI

SCRIPT_DIR = os.path.dirname(__file__)
V12 = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
RESULTS_DIR = os.path.join(V12, "results")

JUDGE_MODEL = "deepseek-v4-pro"
DEEPSEEK_BASE = "https://api.deepseek.com"
SLEEP_BETWEEN = 0.3
MAX_RETRIES = 10
MAX_TOKENS = 1024


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def alpha_token(alpha):
    s = str(alpha)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def alpha_filename(alpha):
    return os.path.join(
        RESULTS_DIR,
        f"content_mismatch_qwen3_L23_alpha{alpha_token(alpha)}_n96.json",
    )


def extract_kv_pairs(text):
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


def get_baseline_json(ev):
    return (
        ev.get("A_output")
        or ev.get("A_baseline_output")
        or ev.get("baseline_output")
        or ""
    )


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
            response = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=messages,
                max_tokens=MAX_TOKENS,
                temperature=0,
            )
            answer = (response.choices[0].message.content or "").strip().lower()
            if answer.startswith("true"):
                return True, answer
            if answer.startswith("false"):
                return False, answer
            log(f"    unparseable answer: [{answer}], attempt {attempt+1}/{MAX_RETRIES}")
        except Exception as exc:
            log(f"    API error: {exc}, attempt {attempt+1}/{MAX_RETRIES}")
        time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(
        f"Judge failed after {MAX_RETRIES} attempts. Last response not True/False. "
        f"Check API key, model name, or network."
    )


def load_checkpoint(path, metadata):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        data = json.load(f)
    if data.get("metadata") != metadata:
        log("  Checkpoint metadata differs from current run. Ignoring checkpoint.")
        return []
    raw = data.get("field_results", [])
    clean = [r for r in raw if r.get("label") is not None]
    if len(clean) < len(raw):
        log(f"  Checkpoint: dropped {len(raw) - len(clean)} unresolved rows")
    return clean


def save_checkpoint(path, metadata, field_results):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(
            {"metadata": metadata, "field_results": field_results},
            f,
            ensure_ascii=False,
        )
    os.replace(tmp, path)


def evaluate_alpha(client, alpha, input_path, output_path):
    with open(input_path) as f:
        data = json.load(f)
    evaluations = data.get("evaluations", [])

    metadata = {
        "script": "content_mismatch_cp_judge.py",
        "judge_model": JUDGE_MODEL,
        "input_file": os.path.basename(input_path),
        "alpha": float(alpha),
        "prompt_version": "cp_judge_v2_full_output",
    }
    checkpoint_path = output_path.replace(".json", "_checkpoint.json")
    field_results = load_checkpoint(checkpoint_path, metadata)
    done = {
        (int(r["idx"]), str(r["field_path"]))
        for r in field_results
    }

    total_fields = sum(len(extract_kv_pairs(get_baseline_json(ev))) for ev in evaluations)
    if evaluations and total_fields == 0:
        raise RuntimeError(
            f"No baseline JSON fields found in {input_path}."
        )
    log(f"  Fields to judge: {total_fields}")
    log(f"  Resuming complete fields: {len(done)}")

    calls = 0
    for ev_i, ev in enumerate(evaluations):
        idx = int(ev["idx"])
        baseline_json = get_baseline_json(ev)
        das_output = ev.get("B_das_output", "")
        desc = ev.get("base_desc", "")
        category = ev.get("base_category") or ev.get("category", "")
        for field_path, field_value in extract_kv_pairs(baseline_json):
            key = (idx, field_path)
            if key in done:
                continue

            prompt = build_judge_prompt(
                desc, baseline_json, field_path, field_value, das_output,
            )
            label, raw = call_judge(client, prompt)
            calls += 1
            time.sleep(SLEEP_BETWEEN)

            field_results.append({
                "alpha": float(alpha),
                "idx": idx,
                "category": category,
                "base_desc": desc,
                "source_desc": ev.get("source_desc", ""),
                "field_path": field_path,
                "field_value": field_value,
                "label": label,
                "raw_answer": raw,
                "baseline_json": baseline_json,
                "das_output": das_output,
                "B_json_ok": ev.get("B_json_ok"),
                "C_json_ok": ev.get("C_json_ok"),
            })
            if label is not None:
                done.add(key)

        if (ev_i + 1) % 5 == 0 or ev_i + 1 == len(evaluations):
            complete = [r for r in field_results if r.get("label") is not None]
            preserved = sum(1 for r in complete if r["label"] is True)
            cp = preserved / len(complete) if complete else 0.0
            log(
                f"  [{ev_i+1}/{len(evaluations)}] "
                f"fields={len(complete)}/{total_fields} llm_CP={cp:.3f} calls={calls}"
            )
            save_checkpoint(checkpoint_path, metadata, field_results)

    complete = [r for r in field_results if r.get("label") is not None]
    unresolved = [r for r in field_results if r.get("label") is None]
    preserved = sum(1 for r in complete if r["label"] is True)
    n_complete = len(complete)
    b_json = sum(1 for ev in evaluations if ev.get("B_json_ok"))
    c_json = sum(1 for ev in evaluations if ev.get("C_json_ok"))
    n = len(evaluations)

    summary = {
        "alpha": float(alpha),
        "n": n,
        "B_json_rate": b_json / n if n else None,
        "C_json_rate": c_json / n if n else None,
        "llm_cp": preserved / n_complete if n_complete else None,
        "fields_preserved": preserved,
        "fields_completed": n_complete,
        "fields_total": total_fields,
        "unresolved_fields": len(unresolved),
        "judge_calls_this_run": calls,
        "source_contamination_heuristic": (
            data.get("summary", {}).get("source_field_contamination")
            if data.get("summary", {}).get("source_field_contamination") is not None
            else data.get("summary", {}).get("source_contamination")
        ),
        "heuristic_base_containment": data.get("summary", {}).get("base_field_cp"),
        "completed": ts(),
    }
    final = {
        "metadata": metadata,
        "summary": summary,
        "field_results": field_results,
    }
    with open(output_path, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    cp_str = f"{summary['llm_cp']:.3f}" if summary['llm_cp'] is not None else "N/A"
    log(
        f"--- alpha={alpha} DONE: "
        f"B_json={b_json}/{n} C_json={c_json}/{n} "
        f"LLM_CP={preserved}/{n_complete}={cp_str} "
        f"unresolved={len(unresolved)} ---"
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alphas", nargs="+", default=["0.9", "0.95"])
    parser.add_argument("--input-dir", default=RESULTS_DIR)
    parser.add_argument("--output-dir", default=RESULTS_DIR)
    args = parser.parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: DEEPSEEK_API_KEY not set")
    client = OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE)

    log("=" * 60)
    log("Content-Mismatch CP Judge (LLM-based)")
    log(f"  Judge: {JUDGE_MODEL}")
    log(f"  Alphas: {', '.join(args.alphas)}")
    log("=" * 60)

    summaries = {}
    for alpha in args.alphas:
        input_path = os.path.join(
            args.input_dir,
            os.path.basename(alpha_filename(alpha)),
        )
        if not os.path.exists(input_path):
            log(f"SKIP alpha={alpha}: missing {input_path}")
            continue
        output_path = os.path.join(
            args.output_dir,
            f"content_mismatch_cp_judge_alpha{alpha_token(alpha)}_n96.json",
        )
        log(f"\n--- alpha={alpha} ---")
        summaries[str(alpha)] = evaluate_alpha(client, alpha, input_path, output_path)

    combined_path = os.path.join(args.output_dir, "content_mismatch_cp_judge_summary.json")
    with open(combined_path, "w") as f:
        json.dump(
            {
                "judge_model": JUDGE_MODEL,
                "alphas": args.alphas,
                "summaries": summaries,
                "completed": ts(),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    log(f"\nSAVED summary: {combined_path}")
    log("=" * 60)
    log("SUMMARY")
    for alpha, summary in summaries.items():
        cp_str = f"{summary['llm_cp']:.3f}" if summary['llm_cp'] is not None else "N/A"
        heur_str = f"{summary['heuristic_base_containment']:.3f}" if summary.get('heuristic_base_containment') is not None else "N/A"
        log(
            f"  alpha={alpha}: B_json={summary['B_json_rate']:.1%} "
            f"C_json={summary['C_json_rate']:.1%} "
            f"LLM_CP={cp_str} "
            f"unresolved={summary['unresolved_fields']} "
            f"heur_contain={heur_str}"
        )
    log("=" * 60)


if __name__ == "__main__":
    main()
