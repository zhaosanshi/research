"""
content_mismatch_second_judge.py -- GPT-5.4 second judge for content-mismatch CP.

Reads DeepSeek judge output from content_mismatch_cp_judge_alpha{X}_n96.json,
sends each field to GPT-5.4 via OpenAI-compatible endpoint, computes agreement + kappa.

Validates that DeepSeek input is complete (all fields resolved) before starting.
Reports n_input_fields / n_completed_fields / n_unresolved_gpt54 explicitly;
raises RuntimeError if any GPT-5.4 fields remain unresolved.

Checkpoint-resumable: on restart, completed fields (gpt54_label != None) are
kept and only unresolved fields are retried.

Usage:
  SECOND_JUDGE_API_KEY=sk-xxx python3 scripts/content_mismatch_second_judge.py --alphas 0.85 0.9 0.95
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

SECOND_JUDGE_MODEL = "gpt-5.4"
SECOND_JUDGE_BASE = os.environ.get("SECOND_JUDGE_BASE_URL", "https://api.openai.com/v1")
SLEEP_BETWEEN = 0.5
MAX_RETRIES = 10
MAX_TOKENS = 10


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def alpha_token(alpha):
    s = str(alpha)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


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
        f"Judge failed after {MAX_RETRIES} attempts. Last response not True/False. "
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


def load_checkpoint(path, metadata):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        data = json.load(f)
    if data.get("metadata") != metadata:
        log("  Checkpoint metadata mismatch, starting fresh.")
        return []
    raw = data.get("results", [])
    clean = [r for r in raw if r.get("gpt54_label") is not None]
    if len(clean) < len(raw):
        log(f"  Checkpoint: dropped {len(raw) - len(clean)} unresolved rows")
    return clean


def save_checkpoint(path, metadata, results):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"metadata": metadata, "results": results}, f, ensure_ascii=False)
    os.replace(tmp, path)


def evaluate_alpha(client, alpha):
    at = alpha_token(alpha)
    input_path = os.path.join(RESULTS_DIR, f"content_mismatch_cp_judge_alpha{at}_n96.json")
    if not os.path.exists(input_path):
        log(f"SKIP alpha={alpha}: missing {input_path}")
        return None

    with open(input_path) as f:
        data = json.load(f)
    field_results = data.get("field_results", [])
    ds_summary = data.get("summary", {})

    expected_total = ds_summary.get("fields_total")
    labeled = [r for r in field_results if r.get("label") is not None]
    if expected_total is not None and len(labeled) != expected_total:
        raise RuntimeError(
            f"alpha={alpha}: DeepSeek input incomplete. "
            f"Expected {expected_total} fields, got {len(labeled)} with labels. "
            f"Re-run content_mismatch_cp_judge.py first."
        )
    n_input_fields = len(labeled)
    log(f"  DeepSeek input fields: {n_input_fields} (expected {expected_total})")

    out_path = os.path.join(RESULTS_DIR, f"content_mismatch_second_judge_alpha{at}_n96.json")
    ckpt_path = out_path.replace(".json", "_checkpoint.json")
    metadata = {
        "script": "content_mismatch_second_judge.py",
        "second_judge": SECOND_JUDGE_MODEL,
        "alpha": float(alpha),
        "input_file": os.path.basename(input_path),
    }

    results = load_checkpoint(ckpt_path, metadata)
    done = {(int(r["idx"]), str(r["field_path"])) for r in results}
    log(f"  Checkpoint: {len(done)} complete")

    calls = 0
    for i, r in enumerate(labeled):
        key = (int(r["idx"]), str(r["field_path"]))
        if key in done:
            continue

        prompt = build_judge_prompt(
            r.get("base_desc", ""),
            r.get("baseline_json", ""),
            r["field_path"],
            r["field_value"],
            r.get("das_output", ""),
        )
        label, raw = call_judge(client, prompt)
        calls += 1
        time.sleep(SLEEP_BETWEEN)

        results.append({
            "alpha": float(alpha),
            "idx": r["idx"],
            "category": r.get("category", ""),
            "base_desc": r.get("base_desc", ""),
            "source_desc": r.get("source_desc", ""),
            "field_path": r["field_path"],
            "field_value": r["field_value"],
            "deepseek_label": r["label"],
            "deepseek_raw": r.get("raw_answer", ""),
            "gpt54_label": label,
            "gpt54_raw": raw,
            "baseline_json": r.get("baseline_json", ""),
            "das_output": r.get("das_output", ""),
        })
        if label is not None:
            done.add(key)

        if len(results) % 20 == 0:
            save_checkpoint(ckpt_path, metadata, results)
            completed = [x for x in results if x.get("gpt54_label") is not None]
            both = [x for x in completed if x.get("deepseek_label") is not None]
            ag = sum(1 for x in both if x["deepseek_label"] == x["gpt54_label"])
            log(f"  [{len(done)}/{n_input_fields}] agree={ag}/{len(both)} calls={calls}")

    save_checkpoint(ckpt_path, metadata, results)

    completed = [x for x in results if x.get("gpt54_label") is not None]
    unresolved = [x for x in results if x.get("gpt54_label") is None]
    n_completed = len(completed)
    n_unresolved = len(unresolved)

    both = [x for x in completed if x.get("deepseek_label") is not None]
    n_both = len(both)
    agree = sum(1 for x in both if x["deepseek_label"] == x["gpt54_label"])
    agreement = agree / n_both if n_both else 0

    ds_list = [x["deepseek_label"] for x in both]
    gpt_list = [x["gpt54_label"] for x in both]
    kappa = cohens_kappa(ds_list, gpt_list)

    ds_preserved = sum(1 for x in both if x["deepseek_label"] is True)
    gpt_preserved = sum(1 for x in both if x["gpt54_label"] is True)

    ds_pos = [x for x in both if x["deepseek_label"] is True]
    ds_neg = [x for x in both if x["deepseek_label"] is False]
    ds_pos_confirmed = sum(1 for x in ds_pos if x["gpt54_label"] is True)
    ds_neg_confirmed = sum(1 for x in ds_neg if x["gpt54_label"] is False)

    disagreements = [x for x in both if x["deepseek_label"] != x["gpt54_label"]]

    status = "complete" if n_unresolved == 0 else "incomplete"

    summary = {
        "alpha": float(alpha),
        "status": status,
        "n_input_fields": n_input_fields,
        "n_completed_fields": n_completed,
        "n_unresolved_gpt54": n_unresolved,
        "deepseek_cp": ds_preserved / n_both if n_both else None,
        "gpt54_cp": gpt_preserved / n_both if n_both else None,
        "agreement": round(agreement, 4),
        "cohens_kappa": round(kappa, 4) if kappa is not None else None,
        "n_disagreements": len(disagreements),
        "deepseek_positive_count": len(ds_pos),
        "deepseek_positive_confirmed_by_gpt54": ds_pos_confirmed,
        "precision_on_deepseek_positives": round(ds_pos_confirmed / len(ds_pos), 4) if ds_pos else None,
        "deepseek_negative_count": len(ds_neg),
        "deepseek_negative_confirmed_by_gpt54": ds_neg_confirmed,
        "agreement_on_deepseek_negatives": round(ds_neg_confirmed / len(ds_neg), 4) if ds_neg else None,
        "deepseek_summary": ds_summary,
        "judge_calls_this_run": calls,
        "completed": ts(),
    }

    final = {"metadata": metadata, "summary": summary, "results": results}
    with open(out_path, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    disagree_path = os.path.join(
        V12, "data", "human_adjudication",
        f"content_mismatch_second_judge_alpha{at}_disagreements.csv",
    )
    os.makedirs(os.path.dirname(disagree_path), exist_ok=True)
    disagree_fields = [
        "alpha", "idx", "category", "base_desc", "source_desc",
        "field_path", "field_value",
        "deepseek_label", "deepseek_raw", "gpt54_label", "gpt54_raw",
        "baseline_json", "das_output",
    ]
    with open(disagree_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=disagree_fields)
        writer.writeheader()
        for x in disagreements:
            writer.writerow({k: x.get(k, "") for k in disagree_fields})

    ds_cp_str = f"{summary['deepseek_cp']:.3f}" if summary['deepseek_cp'] is not None else "N/A"
    gpt_cp_str = f"{summary['gpt54_cp']:.3f}" if summary['gpt54_cp'] is not None else "N/A"
    kappa_str = f"{summary['cohens_kappa']:.3f}" if summary['cohens_kappa'] is not None else "N/A"
    log(f"--- alpha={alpha} DONE [{status}]: DS_CP={ds_cp_str} GPT54_CP={gpt_cp_str} "
        f"agree={agree}/{n_both} ({agreement:.1%}) kappa={kappa_str} "
        f"disagree={len(disagreements)} unresolved={n_unresolved} ---")
    log(f"  SAVED: {out_path}")
    log(f"  SAVED disagreements: {disagree_path}")

    if n_unresolved > 0:
        raise RuntimeError(
            f"alpha={alpha}: {n_unresolved}/{n_input_fields} fields unresolved by GPT-5.4. "
            f"Results marked incomplete. Re-run to retry unresolved fields."
        )

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alphas", nargs="+", default=["0.85", "0.9", "0.95"])
    args = parser.parse_args()

    api_key = os.environ.get("SECOND_JUDGE_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: SECOND_JUDGE_API_KEY not set")
    client = OpenAI(api_key=api_key, base_url=SECOND_JUDGE_BASE)

    log("=" * 60)
    log("Content-Mismatch Second Judge (GPT-5.4)")
    log(f"  Alphas: {', '.join(args.alphas)}")
    log("=" * 60)

    summaries = {}
    for alpha in args.alphas:
        log(f"\n--- alpha={alpha} ---")
        s = evaluate_alpha(client, alpha)
        if s:
            summaries[str(alpha)] = s

    combined_path = os.path.join(RESULTS_DIR, "content_mismatch_second_judge_summary.json")
    with open(combined_path, "w") as f:
        json.dump({
            "second_judge": SECOND_JUDGE_MODEL,
            "alphas": args.alphas,
            "summaries": summaries,
            "completed": ts(),
        }, f, indent=2, ensure_ascii=False)

    log(f"\nSAVED summary: {combined_path}")
    log("=" * 60)
    log("SUMMARY")
    for alpha, s in summaries.items():
        ds_cp_str = f"{s['deepseek_cp']:.3f}" if s['deepseek_cp'] is not None else "N/A"
        gpt_cp_str = f"{s['gpt54_cp']:.3f}" if s['gpt54_cp'] is not None else "N/A"
        kappa_str = f"{s['cohens_kappa']:.3f}" if s['cohens_kappa'] is not None else "N/A"
        log(f"  alpha={alpha}: DS_CP={ds_cp_str} GPT54_CP={gpt_cp_str} "
            f"agree={s['agreement']:.1%} kappa={kappa_str} "
            f"disagree={s['n_disagreements']} unresolved={s['n_unresolved_gpt54']}")
    log("=" * 60)


if __name__ == "__main__":
    main()
