"""
length_control_second_judge.py -- GPT-5.4 second judge for length-control CP.

Reads DeepSeek judge output from length_control_cp_judge.json,
runs GPT-5.4 on specified caps, computes agreement + kappa.

Usage:
  SECOND_JUDGE_API_KEY=sk-xxx python3 scripts/length_control_second_judge.py --caps 128
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime
from openai import OpenAI

SCRIPT_DIR = os.path.dirname(__file__)
V12 = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
RESULTS_DIR = os.path.join(V12, "results")

DS_INPUT = os.path.join(RESULTS_DIR, "length_control_cp_judge.json")
OUT_PATH = os.path.join(RESULTS_DIR, "length_control_second_judge.json")
CKPT_PATH = OUT_PATH.replace(".json", "_checkpoint.json")

SECOND_JUDGE_MODEL = "gpt-5.4"
SECOND_JUDGE_BASE = os.environ.get("SECOND_JUDGE_BASE_URL", "https://api.openai.com/v1")
SLEEP_BETWEEN = 0.5
MAX_RETRIES = 10
MAX_TOKENS = 10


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
        "- Paraphrasing, rounding, or natural-language equivalents count as preserved "
        "(e.g., 125000000 becomes approximately 125 million = preserved).\n"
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
                model=SECOND_JUDGE_MODEL,
                messages=messages,
                max_tokens=MAX_TOKENS,
                temperature=0,
            )
            raw = (resp.choices[0].message.content or "").strip().lower()
            if raw.startswith("true"):
                return True, raw
            if raw.startswith("false"):
                return False, raw
            log(f"    unparseable answer: [{raw}], attempt {attempt+1}/{MAX_RETRIES}")
        except Exception as exc:
            log(f"    API error: {exc}, attempt {attempt+1}/{MAX_RETRIES}")
        time.sleep(min(2 ** attempt, 120))
    raise RuntimeError(
        f"Judge failed after {MAX_RETRIES} attempts. "
        f"Check API key, model name, or network."
    )


def cohens_kappa(labels1, labels2):
    n = len(labels1)
    if n == 0:
        return None
    agree = sum(1 for a, b in zip(labels1, labels2) if a == b)
    p_o = agree / n
    cats = set(labels1) | set(labels2)
    p_e = sum((labels1.count(c) / n) * (labels2.count(c) / n) for c in cats)
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def load_checkpoint(metadata):
    if not os.path.exists(CKPT_PATH):
        return {}
    with open(CKPT_PATH) as f:
        data = json.load(f)
    if data.get("metadata") != metadata:
        log("  Checkpoint metadata mismatch, starting fresh.")
        return {}
    raw = data.get("results", {})
    for cap in raw:
        raw[cap] = [r for r in raw[cap] if r.get("gpt54_label") is not None]
    return raw


def save_checkpoint(metadata, results):
    tmp = CKPT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"metadata": metadata, "results": results}, f, ensure_ascii=False)
    os.replace(tmp, CKPT_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--caps", type=str, default="128")
    args = parser.parse_args()
    caps_to_judge = [c.strip() for c in args.caps.split(",")]

    api_key = os.environ.get("SECOND_JUDGE_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: SECOND_JUDGE_API_KEY not set")
    client = OpenAI(api_key=api_key, base_url=SECOND_JUDGE_BASE)

    if not os.path.exists(DS_INPUT):
        raise SystemExit(f"ERROR: {DS_INPUT} not found. Run length_control_cp_judge.py first.")

    with open(DS_INPUT) as f:
        ds_data = json.load(f)

    log("=" * 60)
    log("Length-Control Second Judge (GPT-5.4)")
    log(f"  Caps: {caps_to_judge}")
    log("=" * 60)

    metadata = {
        "script": "length_control_second_judge.py",
        "second_judge": SECOND_JUDGE_MODEL,
        "caps": caps_to_judge,
        "input_file": os.path.basename(DS_INPUT),
    }
    all_results = load_checkpoint(metadata)
    new_calls = 0
    all_summaries = {}

    for cap_key in caps_to_judge:
        log(f"\n--- cap={cap_key} ---")
        ds_cap = ds_data["results"].get(cap_key, [])
        if not ds_cap:
            log(f"  SKIP: no DeepSeek results for cap={cap_key}")
            continue

        cap_results = all_results.get(cap_key, [])
        done = {(r["idx"], r["field"]) for r in cap_results}
        log(f"  DeepSeek samples: {len(ds_cap)}, checkpoint: {len(done)} fields done")

        for sample in ds_cap:
            idx = sample["idx"]
            desc = sample.get("desc", "")
            baseline_json = sample.get("baseline_output", "")
            das_output = sample.get("das_output", "")

            for field_r in sample.get("fields", []):
                field_path = field_r["field"]
                field_value = field_r["value"]
                ds_label = field_r["preserved"]
                key = (idx, field_path)
                if key in done:
                    continue

                prompt = build_judge_prompt(desc, baseline_json, field_path, field_value, das_output)
                label, raw = call_judge(client, prompt)
                new_calls += 1
                time.sleep(SLEEP_BETWEEN)

                cap_results.append({
                    "idx": idx,
                    "cap": int(cap_key),
                    "field": field_path,
                    "value": field_value,
                    "deepseek_label": ds_label,
                    "gpt54_label": label,
                    "gpt54_raw": raw,
                })
                done.add(key)

            if len(cap_results) % 20 == 0:
                all_results[cap_key] = cap_results
                save_checkpoint(metadata, all_results)

        all_results[cap_key] = cap_results
        save_checkpoint(metadata, all_results)

        both = [r for r in cap_results if r.get("deepseek_label") is not None and r.get("gpt54_label") is not None]
        n = len(both)
        agree = sum(1 for r in both if r["deepseek_label"] == r["gpt54_label"])
        ds_preserved = sum(1 for r in both if r["deepseek_label"] is True)
        gpt_preserved = sum(1 for r in both if r["gpt54_label"] is True)
        ds_list = [r["deepseek_label"] for r in both]
        gpt_list = [r["gpt54_label"] for r in both]
        kappa = cohens_kappa(ds_list, gpt_list)

        summary = {
            "cap": int(cap_key),
            "n_fields": n,
            "deepseek_cp": round(ds_preserved / n, 4) if n else None,
            "gpt54_cp": round(gpt_preserved / n, 4) if n else None,
            "agreement": round(agree / n, 4) if n else None,
            "cohens_kappa": round(kappa, 4) if kappa is not None else None,
            "n_disagreements": n - agree,
        }
        all_summaries[cap_key] = summary

        kappa_str = f"{kappa:.3f}" if kappa is not None else "N/A"
        log(f"--- cap={cap_key} DONE: DS_CP={ds_preserved}/{n} GPT54_CP={gpt_preserved}/{n} "
            f"agree={agree}/{n} kappa={kappa_str} ---")

    final = {
        "metadata": metadata,
        "summary": all_summaries,
        "new_api_calls": new_calls,
        "results": all_results,
        "completed": ts(),
    }
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    os.replace(tmp, OUT_PATH)
    log(f"\nSAVED: {OUT_PATH}")

    log("=" * 60)
    log("SUMMARY")
    for cap_key, s in all_summaries.items():
        kappa_str = f"{s['cohens_kappa']:.3f}" if s['cohens_kappa'] is not None else "N/A"
        log(f"  cap={cap_key}: DS_CP={s['deepseek_cp']} GPT54_CP={s['gpt54_cp']} "
            f"agree={s['agreement']:.1%} kappa={kappa_str} disagree={s['n_disagreements']}")
    log("=" * 60)


if __name__ == "__main__":
    main()
