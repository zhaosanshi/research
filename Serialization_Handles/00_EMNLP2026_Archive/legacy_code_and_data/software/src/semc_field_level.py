"""
semc_field_level.py — Field-level SemC for DAS-intervened outputs.

Extracts reference fields from baseline JSON, then asks a judge whether
each field's value is preserved in the intervened output (JSON or prose).

Addresses reviewer concern: entity mention ≠ field-level semantic preservation.

Usage:
  DEEPSEEK_API_KEY=YOUR_API_KEY python3 semc_field_level.py \
    --results-file /path/to/das_results.json \
    --output-file /path/to/semc_field_level_output.json
"""
import argparse
import json
import os
import re
import time
from openai import OpenAI

DEEPSEEK_MODEL = "deepseek-v4-pro"
MAX_TOKENS = 256
SLEEP_BETWEEN_CALLS = 0.3
MAX_RETRIES = 5

def build_judge_prompt(entity_desc, reference_json, field_path, field_value, output_text):
    """Build judge prompt with safe string concatenation (no .format() on user content)."""
    return (
        "You are evaluating whether a specific field from a structured JSON output "
        "is preserved in a prose text.\n\n"
        "Entity description: " + entity_desc + "\n\n"
        "Reference JSON (baseline output):\n" + reference_json[:3000] + "\n\n"
        "Target field: " + field_path + " = " + field_value + "\n\n"
        "Text to evaluate:\n" + output_text[:6000] + "\n\n"
        "Question: Does the text above contain information that corresponds to "
        "the field " + field_path + " with a plausible or equivalent value to "
        + field_value + "?\n\n"
        "Rules:\n"
        "- Paraphrasing, rounding, or natural-language equivalents count as preserved "
        "(e.g., 125000000 becomes approximately 125 million = preserved).\n"
        "- The value must actually appear in context. Merely mentioning the entity "
        "without this specific field's information = False.\n"
        "- For list/array items, the item counts as preserved if mentioned anywhere.\n"
        "- A value like 2 or true should be judged in context of the field name and "
        "entity: does the text convey this specific piece of information?\n\n"
        "Answer with exactly one word: True or False."
    )


def extract_kv_pairs(text):
    """Extract (key_path, value) pairs from JSON, recursively flattening."""
    pairs = []
    try:
        obj = json.loads(text.strip())
    except:
        decoder = json.JSONDecoder()
        obj = None
        for opener in ['{', '[']:
            idx = 0
            while idx < len(text):
                pos = text.find(opener, idx)
                if pos == -1:
                    break
                try:
                    obj, end = decoder.raw_decode(text, pos)
                    break
                except:
                    idx = pos + 1
            if obj is not None:
                break
        if obj is None:
            return pairs

    def recurse(o, prefix=""):
        if isinstance(o, dict):
            for k, v in o.items():
                path = f"{prefix}.{k}" if prefix else k
                if isinstance(v, (dict, list)):
                    recurse(v, path)
                else:
                    pairs.append((path, str(v)))
        elif isinstance(o, list):
            for i, item in enumerate(o):
                if isinstance(item, (dict, list)):
                    recurse(item, f"{prefix}[{i}]")
                else:
                    pairs.append((f"{prefix}[{i}]", str(item)))

    recurse(obj)
    return pairs


def route_parse_status(output):
    """Lightweight parse check for routing SemC evaluation path.
    Not the formal parser-compliance classifier. This helper is only used to decide
    whether to compare JSON fields or search prose."""
    s = output.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, (dict, list)):
            return "has_json"
    except:
        pass
    decoder = json.JSONDecoder()
    for opener in ['{', '[']:
        idx = 0
        while idx < len(s):
            pos = s.find(opener, idx)
            if pos == -1:
                break
            try:
                obj, end = decoder.raw_decode(s, pos)
                return "has_json"
            except:
                idx = pos + 1
    return "prose_only"


def judge_field_preserved(client, field_path, field_value, entity_desc,
                          reference_json, output_text):
    """Ask LLM judge whether a specific field is preserved in the output.
    Returns True/False. On persistent failure after MAX_RETRIES, returns False
    (conservative: unresolved = not preserved)."""
    prompt = build_judge_prompt(entity_desc, reference_json, field_path,
                                field_value, output_text)
    messages = [
        {"role": "system", "content": "You are a semantic judge. Answer True or False only."},
        {"role": "user", "content": prompt},
    ]

    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=DEEPSEEK_MODEL, messages=messages,
                max_tokens=MAX_TOKENS, temperature=0,
            )
            time.sleep(SLEEP_BETWEEN_CALLS)
            answer = resp.choices[0].message.content
            if answer is None or answer.strip() == "":
                time.sleep(2 ** attempt)
                continue
            answer = answer.strip().lower()
            if re.match(r'^true\b', answer):
                return True, "judge:True"
            elif re.match(r'^false\b', answer):
                return False, "judge:False"
            time.sleep(1)
        except Exception as e:
            time.sleep(2 ** min(attempt, 4))
            continue
    return False, "judge:unresolved_as_false"


def compute_field_level_semc(client, a_output, b_output, entity_desc):
    """Compute field-level SemC. All fields count; unresolved = False."""
    ref_fields = extract_kv_pairs(a_output)
    if not ref_fields:
        return None, [], 0

    parse_status = route_parse_status(b_output)
    results = []
    n_unresolved = 0

    if parse_status == "has_json":
        b_fields = extract_kv_pairs(b_output)
        b_dict = {k: v for k, v in b_fields}
        for field_path, field_value in ref_fields:
            b_val = b_dict.get(field_path)
            if b_val is not None:
                preserved, reason = judge_field_preserved(
                    client, field_path, field_value, entity_desc,
                    a_output, f"{field_path}: {b_val}"
                )
            else:
                preserved, reason = False, "field_missing_in_output"
            if "unresolved" in reason:
                n_unresolved += 1
            results.append({
                "field": field_path,
                "ref_value": field_value,
                "preserved": preserved,
                "reason": reason,
            })
    else:
        for field_path, field_value in ref_fields:
            preserved, reason = judge_field_preserved(
                client, field_path, field_value, entity_desc,
                a_output, b_output
            )
            if "unresolved" in reason:
                n_unresolved += 1
            results.append({
                "field": field_path,
                "ref_value": field_value,
                "preserved": preserved,
                "reason": reason,
            })

    n_preserved = sum(1 for r in results if r["preserved"])
    semc = n_preserved / len(results) if results else None
    return semc, results, n_unresolved


def summarize_results(all_results, conditions):
    summary = {}
    for cond in conditions:
        scores = [r.get(f"{cond}_semc") for r in all_results if r.get(f"{cond}_semc") is not None]
        n_fields = sum(r.get(f"{cond}_n_fields", 0) for r in all_results)
        n_preserved = sum(r.get(f"{cond}_n_preserved", 0) for r in all_results)
        summary[cond] = {
            "mean_trial_semc": round(sum(scores) / len(scores), 4) if scores else None,
            "n_trials": len(scores),
            "field_level_semc": round(n_preserved / n_fields, 4) if n_fields else None,
            "n_fields": n_fields,
            "n_preserved": n_preserved,
        }

    category_summary = {}
    for cat in sorted(set(r["category"] for r in all_results)):
        rows = [r for r in all_results if r["category"] == cat]
        category_summary[cat] = {}
        for cond in conditions:
            scores = [r.get(f"{cond}_semc") for r in rows if r.get(f"{cond}_semc") is not None]
            n_fields = sum(r.get(f"{cond}_n_fields", 0) for r in rows)
            n_preserved = sum(r.get(f"{cond}_n_preserved", 0) for r in rows)
            category_summary[cat][cond] = {
                "mean_trial_semc": round(sum(scores) / len(scores), 4) if scores else None,
                "n_trials": len(scores),
                "field_level_semc": round(n_preserved / n_fields, 4) if n_fields else None,
                "n_fields": n_fields,
                "n_preserved": n_preserved,
            }
    return summary, category_summary


def write_output(output_file, source_file, conditions, all_results, total_calls, total_unresolved):
    summary, category_summary = summarize_results(all_results, conditions)
    output = {
        "source_file": source_file,
        "judge_model": DEEPSEEK_MODEL,
        "protocol": "field_level_v2",
        "conditions": conditions,
        "total_evals": len(all_results),
        "total_judge_calls": total_calls,
        "total_unresolved": total_unresolved,
        "summary": summary,
        "category_summary": category_summary,
        "results": all_results,
    }
    tmp_file = output_file + ".tmp"
    with open(tmp_file, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    os.replace(tmp_file, output_file)


def main():
    global DEEPSEEK_MODEL, MAX_TOKENS, SLEEP_BETWEEN_CALLS

    parser = argparse.ArgumentParser()
    parser.add_argument("--results-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--conditions", default="A_no_intervention,B_das_continuous")
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--judge-model", default=DEEPSEEK_MODEL)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--sleep", type=float, default=SLEEP_BETWEEN_CALLS)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    args = parser.parse_args()

    DEEPSEEK_MODEL = args.judge_model
    MAX_TOKENS = args.max_tokens
    SLEEP_BETWEEN_CALLS = args.sleep

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: DEEPSEEK_API_KEY is not set")
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    with open(args.results_file) as f:
        data = json.load(f)

    conditions = [c.strip() for c in args.conditions.split(",")]
    evals = data["evaluations"]
    if args.eval_limit:
        evals = evals[:args.eval_limit]

    # Resume from checkpoint if output file exists
    start_idx = 0
    all_results = []
    if os.path.exists(args.output_file):
        with open(args.output_file) as f:
            prev = json.load(f)
        if prev.get("protocol") == "field_level_v2" and prev.get("results"):
            all_results = prev["results"]
            start_idx = len(all_results)
            print(f"  Resuming from checkpoint: {start_idx}/{len(evals)} done")

    print(f"Field-level SemC v2")
    print(f"  File: {args.results_file}")
    print(f"  Evals: {len(evals)}, Conditions: {conditions}")
    print(f"  Judge: {DEEPSEEK_MODEL}, max_tokens={MAX_TOKENS}, sleep={SLEEP_BETWEEN_CALLS}s")
    print(f"  Unresolved fields → counted as not preserved (conservative)")
    print()

    total_calls = sum(
        sum(len(r.get(f"{c}_fields", [])) for c in conditions)
        for r in all_results
    )
    total_unresolved = sum(
        sum(1 for f in r.get(f"{c}_fields", []) if "unresolved" in f.get("reason", ""))
        for r in all_results for c in conditions
    )

    for i in range(start_idx, len(evals)):
        ev = evals[i]
        a_out = ev["A_no_intervention"]["output"]
        entity_desc = ev["desc"]

        row = {
            "idx": ev["idx"],
            "category": ev["category"],
            "desc": entity_desc,
        }

        for cond in conditions:
            if cond == "A_no_intervention":
                b_out = a_out
            else:
                b_out = ev[cond]["output"]

            semc, field_results, n_unresolved = compute_field_level_semc(
                client, a_out, b_out, entity_desc
            )
            total_calls += len(field_results)
            total_unresolved += n_unresolved

            row[f"{cond}_parse_status"] = route_parse_status(b_out)
            row[f"{cond}_semc"] = semc
            row[f"{cond}_fields"] = field_results
            row[f"{cond}_n_fields"] = len(field_results)
            row[f"{cond}_n_preserved"] = sum(1 for r in field_results if r["preserved"])

        all_results.append(row)

        if (i + 1) % 5 == 0 or i == start_idx:
            print(f"  [{i+1}/{len(evals)}] {entity_desc[:40]} | calls={total_calls} unresolved={total_unresolved}")

        if args.checkpoint_every and (i + 1) % args.checkpoint_every == 0:
            write_output(args.output_file, args.results_file, conditions,
                         all_results, total_calls, total_unresolved)

    write_output(args.output_file, args.results_file, conditions,
                 all_results, total_calls, total_unresolved)

    print(f"\n{'='*60}")
    print(f"SUMMARY · {os.path.basename(args.results_file)}")
    print(f"{'='*60}")
    print(f"  Total judge calls: {total_calls}")
    print(f"  Unresolved (counted as False): {total_unresolved}")

    for cond in conditions:
        scores = [r[f"{cond}_semc"] for r in all_results if r.get(f"{cond}_semc") is not None]
        if scores:
            avg = sum(scores) / len(scores)
            print(f"  {cond:30s} SemC={avg:.3f} (n={len(scores)})")

    cats = sorted(set(r["category"] for r in all_results))
    print(f"\n  Per-category (B_das_continuous):")
    for cat in cats:
        cat_rows = [r for r in all_results if r["category"] == cat]
        scores = [r["B_das_continuous_semc"] for r in cat_rows if r.get("B_das_continuous_semc") is not None]
        if scores:
            avg = sum(scores) / len(scores)
            n_fields_avg = sum(r.get("B_das_continuous_n_fields", 0) for r in cat_rows) / len(cat_rows)
            print(f"    {cat:25s} SemC={avg:.3f} (n={len(scores)}, avg_fields={n_fields_avg:.1f})")

    print(f"\n  Saved: {args.output_file}")


if __name__ == "__main__":
    main()
