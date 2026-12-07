"""
round_trip_extraction.py — Round-trip field recovery from intervened prose outputs.

Takes α=1.0 full-break prose outputs, asks DeepSeek to extract back to JSON
using the original schema, then checks:
  1. json.loads success rate
  2. Field-level recovery rate (exact or semantic match)

This directly counters the "structure is also content" attack:
if prose can be mechanically re-extracted back to JSON with ≥95% field recovery,
then the content is demonstrably preserved despite format destruction.

Runs locally (Mac) — calls DeepSeek API.

Usage:
  DEEPSEEK_API_KEY=<API_KEY> python3 scripts/round_trip_extraction.py
"""

import json
import os
import sys
import time
import re
from datetime import datetime
from openai import OpenAI

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
# α=1.0 full DAS results — all 96 are full breaks (A=JSON, B=prose)
EVAL_FILE = os.path.join(RESULTS_DIR, "v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_evalonly_results.json")
OUTPUT_FILE = os.path.join(RESULTS_DIR, "round_trip_extraction_qwen3-8b_L23.json")
CKPT_FILE = OUTPUT_FILE + ".ckpt"

DEEPSEEK_MODEL = "deepseek-v4-pro"
SLEEP_BETWEEN = 0.3


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def skeletonize(obj):
    """Replace all values with type placeholders — no answer leakage."""
    if isinstance(obj, dict):
        return {k: skeletonize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [skeletonize(obj[0])] if obj else []
    if isinstance(obj, bool):
        return "<boolean>"
    if isinstance(obj, (int, float)):
        return "<number>"
    return "<string>"


def extract_json_from_response(text):
    """Try to extract JSON from DeepSeek response (may have markdown fences)."""
    text = text.strip()
    # Try raw parse first
    try:
        obj = json.loads(text)
        if isinstance(obj, (dict, list)):
            return obj
    except:
        pass
    # Try stripping markdown fences
    fence_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(1).strip())
            if isinstance(obj, (dict, list)):
                return obj
        except:
            pass
    # Try finding first { or [
    for opener, closer in [('{', '}'), ('[', ']')]:
        start = text.find(opener)
        if start >= 0:
            # Find matching close from end
            end = text.rfind(closer)
            if end > start:
                try:
                    obj = json.loads(text[start:end+1])
                    if isinstance(obj, (dict, list)):
                        return obj
                except:
                    pass
    return None


def flatten_kv(obj, prefix=""):
    """Flatten JSON to key-value pairs."""
    pairs = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else k
            if isinstance(v, (dict, list)):
                pairs.update(flatten_kv(v, path))
            else:
                pairs[path] = str(v)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            path = f"{prefix}[{i}]"
            if isinstance(item, (dict, list)):
                pairs.update(flatten_kv(item, path))
            else:
                pairs[path] = str(item)
    return pairs


def field_match_strict(ref_value, extracted_value):
    """Strict match: exact string or numeric equivalence."""
    if ref_value is None or extracted_value is None:
        return ref_value == extracted_value
    r = str(ref_value).strip().lower()
    e = str(extracted_value).strip().lower()
    if r == e:
        return True
    try:
        if abs(float(r) - float(e)) < 0.01:
            return True
    except:
        pass
    return False


def field_match_loose(ref_value, extracted_value):
    """Loose match: strict OR substring containment OR normalized numeric."""
    if field_match_strict(ref_value, extracted_value):
        return True
    if ref_value is None or extracted_value is None:
        return False
    r = str(ref_value).strip().lower()
    e = str(extracted_value).strip().lower()
    # Substring containment
    if len(r) > 3 and (r in e or e in r):
        return True
    # Numeric with tolerance
    try:
        rv = float(r)
        ev = float(e)
        if rv != 0 and abs(rv - ev) / abs(rv) < 0.05:
            return True
    except:
        pass
    return False


def load_checkpoint():
    if os.path.exists(CKPT_FILE):
        with open(CKPT_FILE) as f:
            return json.load(f)
    return None


def save_checkpoint(results):
    tmp = CKPT_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, ensure_ascii=False)
    os.replace(tmp, CKPT_FILE)


def main():
    log("=" * 60)
    log("Round-Trip Extraction: prose → JSON field recovery")
    log(f"  Source: {EVAL_FILE}")
    log(f"  Model: {DEEPSEEK_MODEL}")
    log("=" * 60)

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: DEEPSEEK_API_KEY not set")
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    with open(EVAL_FILE) as f:
        data = json.load(f)

    evals = data["evaluations"]
    log(f"  Total evals: {len(evals)}")

    # Get items where A is JSON and B is full break (prose)
    items = []
    for ev in evals:
        a_out = ev["A_no_intervention"]["output"]
        b_out = ev.get("B_das_continuous", {}).get("output", "")

        # Check A is valid JSON
        try:
            a_obj = json.loads(a_out.strip())
            if not isinstance(a_obj, (dict, list)):
                continue
        except:
            continue

        # Check B is NOT valid JSON (full break)
        try:
            json.loads(b_out.strip())
            continue  # still JSON, skip
        except:
            pass

        if not b_out.strip():
            continue

        items.append({
            "idx": ev["idx"],
            "category": ev["category"],
            "desc": ev["desc"],
            "baseline_json": a_out.strip(),
            "prose_output": b_out.strip(),
            "baseline_obj": a_obj,
        })

    log(f"  Full-break items (A=JSON, B=prose): {len(items)}")

    if not items:
        log("ERROR: No full-break items found!")
        return

    # Load checkpoint
    ckpt = load_checkpoint()
    results = ckpt if ckpt else []
    start_idx = len(results)
    log(f"  Resuming from item {start_idx}/{len(items)}")

    total_parse_ok = sum(1 for r in results if r.get("parse_ok"))
    total_fields = sum(r.get("n_ref_fields", 0) for r in results)
    total_recovered = sum(r.get("n_strict", 0) for r in results)

    for i in range(start_idx, len(items)):
        item = items[i]
        ref_fields = flatten_kv(item["baseline_obj"])

        # Build extraction prompt — skeleton only, no real values (prevent answer leakage)
        skeleton = skeletonize(item["baseline_obj"])
        schema_hint = json.dumps(skeleton, indent=2)

        extraction_prompt = (
            "Extract information from the text below into a JSON object "
            "matching this schema structure.\n\n"
            "Target schema (keys only, placeholder values are NOT answers):\n"
            f"```json\n{schema_hint}\n```\n\n"
            "Text to extract from:\n"
            f"{item['prose_output']}\n\n"
            "Extract values ONLY from the text above. If a value is absent in the text, use null. "
            "Do not infer values from the schema placeholders. "
            "Return ONLY the JSON object, no explanation."
        )

        messages = [
            {"role": "system", "content": "You are a precise JSON extractor. Return only valid JSON matching the given schema."},
            {"role": "user", "content": extraction_prompt},
        ]

        # Call DeepSeek
        extracted_obj = None
        raw_response = ""
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=DEEPSEEK_MODEL, messages=messages,
                    max_tokens=1024, temperature=0,
                )
                raw_response = resp.choices[0].message.content or ""
                extracted_obj = extract_json_from_response(raw_response)
                break
            except Exception as e:
                time.sleep(2 ** attempt)
                continue
        time.sleep(SLEEP_BETWEEN)

        parse_ok = extracted_obj is not None
        total_parse_ok += int(parse_ok)

        # Field recovery — strict and loose
        n_ref = len(ref_fields)
        n_strict = 0
        n_loose = 0
        field_details = []

        if extracted_obj is not None:
            ext_fields = flatten_kv(extracted_obj)
            for field_path, ref_value in ref_fields.items():
                ext_value = ext_fields.get(field_path)
                strict = field_match_strict(ref_value, ext_value)
                loose = field_match_loose(ref_value, ext_value)
                n_strict += int(strict)
                n_loose += int(loose)
                field_details.append({
                    "field": field_path,
                    "ref": ref_value,
                    "extracted": ext_value,
                    "strict": strict,
                    "loose": loose,
                })
        else:
            for field_path, ref_value in ref_fields.items():
                field_details.append({
                    "field": field_path,
                    "ref": ref_value,
                    "extracted": None,
                    "strict": False,
                    "loose": False,
                })

        total_fields += n_ref
        total_recovered += n_strict

        results.append({
            "idx": item["idx"],
            "category": item["category"],
            "desc": item["desc"],
            "parse_ok": parse_ok,
            "n_ref_fields": n_ref,
            "n_strict": n_strict,
            "n_loose": n_loose,
            "strict_recovery": n_strict / n_ref if n_ref else 0,
            "loose_recovery": n_loose / n_ref if n_ref else 0,
            "raw_response": raw_response[:500],
            "fields": field_details,
        })

        if (i + 1) % 10 == 0 or i + 1 == len(items):
            running_parse = total_parse_ok / (i + 1)
            running_strict = total_recovered / total_fields if total_fields else 0
            log(f"  [{i+1}/{len(items)}] parse={running_parse:.1%} strict_recovery={running_strict:.3f}")

        if (i + 1) % 10 == 0:
            save_checkpoint(results)

    save_checkpoint(results)

    # Final summary
    n = len(results)
    parse_ok_count = sum(1 for r in results if r["parse_ok"])
    total_f = sum(r["n_ref_fields"] for r in results)
    total_strict = sum(r["n_strict"] for r in results)
    total_loose = sum(r["n_loose"] for r in results)

    log("")
    log("=" * 60)
    log("ROUND-TRIP EXTRACTION SUMMARY")
    log(f"  Items: {n}")
    log(f"  JSON parse success: {parse_ok_count}/{n} ({parse_ok_count/n:.1%})")
    log(f"  Strict field recovery: {total_strict}/{total_f} ({total_strict/total_f:.3f})")
    log(f"  Loose field recovery: {total_loose}/{total_f} ({total_loose/total_f:.3f})")
    log("")

    # Per-category
    from collections import defaultdict
    cats = defaultdict(lambda: {"n": 0, "parse": 0, "fields": 0, "strict": 0, "loose": 0})
    for r in results:
        c = cats[r["category"]]
        c["n"] += 1
        c["parse"] += int(r["parse_ok"])
        c["fields"] += r["n_ref_fields"]
        c["strict"] += r["n_strict"]
        c["loose"] += r["n_loose"]

    log(f"{'Category':<20} {'Parse%':<8} {'Strict':<10} {'Loose':<10}")
    log("-" * 48)
    for cat in sorted(cats.keys()):
        c = cats[cat]
        parse_pct = c["parse"] / c["n"] if c["n"] else 0
        strict_r = c["strict"] / c["fields"] if c["fields"] else 0
        loose_r = c["loose"] / c["fields"] if c["fields"] else 0
        log(f"{cat:<20} {parse_pct:.0%}      {strict_r:.3f}     {loose_r:.3f}")

    log("=" * 60)

    # Save final
    final = {
        "source_file": EVAL_FILE,
        "extractor_model": DEEPSEEK_MODEL,
        "n_items": n,
        "parse_success": parse_ok_count,
        "parse_rate": round(parse_ok_count / n, 4),
        "total_fields": total_f,
        "strict_recovered": total_strict,
        "strict_recovery_rate": round(total_strict / total_f, 4),
        "loose_recovered": total_loose,
        "loose_recovery_rate": round(total_loose / total_f, 4),
        "completed": ts(),
        "results": results,
    }
    tmp = OUTPUT_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    os.replace(tmp, OUTPUT_FILE)
    log(f"SAVED: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
