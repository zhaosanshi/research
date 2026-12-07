"""
roundtrip_second_extractor.py — Round-trip extraction using a second model family.

Re-extracts JSON from 96 full-break prose outputs using GPT-5.5 instead of DeepSeek,
to verify that recoverability is not judge-specific.

Usage:
  SECOND_JUDGE_API_KEY=sk-xxx python3 scripts/roundtrip_second_extractor.py
"""

import json
import os
import sys
import re
import time
from datetime import datetime
from openai import OpenAI

SCRIPT_DIR = os.path.dirname(__file__)
V12 = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

EVAL_FILE = os.path.join(V12, "results", "v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_evalonly_results.json")
OUT_PATH = os.path.join(V12, "results", "roundtrip_second_extractor.json")
CKPT_PATH = OUT_PATH.replace(".json", "_checkpoint.json")

EXTRACTOR_MODEL = "gpt-5.4"
SECOND_JUDGE_BASE = os.environ.get("SECOND_JUDGE_BASE_URL", "https://api.openai.com/v1")
SLEEP_BETWEEN = 0.5


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def skeletonize(obj):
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
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, (dict, list)):
            return obj
    except:
        pass
    fence = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if fence:
        try:
            obj = json.loads(fence.group(1).strip())
            if isinstance(obj, (dict, list)):
                return obj
        except:
            pass
    for opener, closer in [('{', '}'), ('[', ']')]:
        start = text.find(opener)
        if start >= 0:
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


def field_match_strict(ref, ext):
    if ref is None or ext is None:
        return ref == ext
    r = str(ref).strip().lower()
    e = str(ext).strip().lower()
    if r == e:
        return True
    try:
        if abs(float(r) - float(e)) < 0.01:
            return True
    except:
        pass
    return False


def normalize_value(s):
    import unicodedata
    s = str(s).strip()
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    s = re.sub(r'[\$€£¥,]', '', s)
    s = re.sub(r'^(the|a|an)\s+', '', s)
    s = s.strip(' ."\'`')
    return s


def extract_number(s):
    m = re.search(r'[\d]+\.?[\d]*', str(s).replace(',', ''))
    return float(m.group()) if m else None


def field_match_loose(ref, ext):
    if field_match_strict(ref, ext):
        return True
    if ref is None or ext is None:
        return False
    r = normalize_value(ref)
    e = normalize_value(ext)
    if not r or not e:
        return False
    if r == e:
        return True
    if len(r) > 2 and r in e:
        return True
    if len(e) > 2 and e in r:
        return True
    rn = extract_number(ref)
    en = extract_number(ext)
    if rn is not None and en is not None and rn == en:
        return True
    try:
        rv = float(r)
        ev = float(e)
        if rv != 0 and abs(rv - ev) / abs(rv) < 0.05:
            return True
    except:
        pass
    return False


def load_checkpoint():
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            return json.load(f)
    return None


def save_checkpoint(results):
    tmp = CKPT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, ensure_ascii=False)
    os.replace(tmp, CKPT_PATH)


def main():
    log("=" * 60)
    log("Round-Trip Second Extractor")
    log(f"  Extractor: {EXTRACTOR_MODEL}")
    log("=" * 60)

    api_key = os.environ.get("SECOND_JUDGE_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: SECOND_JUDGE_API_KEY not set")
    client = OpenAI(api_key=api_key, base_url=SECOND_JUDGE_BASE)

    with open(EVAL_FILE) as f:
        data = json.load(f)

    items = []
    for ev in data["evaluations"]:
        a = ev["A_no_intervention"]["output"]
        b = ev["B_das_continuous"]["output"]
        try:
            a_obj = json.loads(a.strip())
            if not isinstance(a_obj, (dict, list)):
                continue
        except:
            continue
        try:
            json.loads(b.strip())
            continue
        except:
            pass
        if not b.strip():
            continue
        items.append({
            "idx": ev["idx"],
            "category": ev["category"],
            "desc": ev["desc"],
            "baseline_json": a.strip(),
            "baseline_obj": a_obj,
            "prose_output": b.strip(),
        })

    log(f"  Full-break items: {len(items)}")

    ckpt = load_checkpoint()
    results = ckpt if ckpt else []
    start_idx = len(results)
    log(f"  Resuming from {start_idx}")

    for i in range(start_idx, len(items)):
        item = items[i]
        ref_fields = flatten_kv(item["baseline_obj"])
        skeleton = skeletonize(item["baseline_obj"])
        schema_hint = json.dumps(skeleton, indent=2)

        prompt = (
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
            {"role": "user", "content": prompt},
        ]

        extracted_obj = None
        raw_response = ""
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=EXTRACTOR_MODEL, messages=messages,
                    max_tokens=1024, temperature=0,
                )
                if isinstance(resp, str):
                    raw_response = resp
                else:
                    raw_response = resp.choices[0].message.content or ""
                extracted_obj = extract_json_from_response(raw_response)
                break
            except Exception as e:
                time.sleep(2 ** attempt)
        time.sleep(SLEEP_BETWEEN)

        parse_ok = extracted_obj is not None
        n_ref = len(ref_fields)
        n_strict = 0
        n_loose = 0

        field_details = []
        if extracted_obj is not None:
            ext_fields = flatten_kv(extracted_obj)
            for fp, rv in ref_fields.items():
                ev = ext_fields.get(fp)
                s_ok = field_match_strict(rv, ev)
                l_ok = field_match_loose(rv, ev)
                n_strict += int(s_ok)
                n_loose += int(l_ok)
                field_details.append({
                    "field_path": fp,
                    "ref_value": rv,
                    "extracted_value": ev,
                    "strict_ok": s_ok,
                    "loose_ok": l_ok,
                })
        else:
            for fp, rv in ref_fields.items():
                field_details.append({
                    "field_path": fp,
                    "ref_value": rv,
                    "extracted_value": None,
                    "strict_ok": False,
                    "loose_ok": False,
                })

        results.append({
            "idx": item["idx"],
            "category": item["category"],
            "desc": item["desc"],
            "baseline_json": item["baseline_json"],
            "prose_output": item["prose_output"],
            "parse_ok": parse_ok,
            "n_ref_fields": n_ref,
            "n_strict": n_strict,
            "n_loose": n_loose,
            "raw_response": raw_response,
            "extracted_json": json.dumps(extracted_obj, ensure_ascii=False) if extracted_obj else None,
            "fields": field_details,
        })

        if (i + 1) % 10 == 0:
            save_checkpoint(results)
            running_parse = sum(1 for r in results if r["parse_ok"]) / len(results)
            running_strict = sum(r["n_strict"] for r in results) / sum(r["n_ref_fields"] for r in results) if results else 0
            log(f"  [{i+1}/{len(items)}] parse={running_parse:.0%} strict={running_strict:.3f}")

    save_checkpoint(results)

    # Summary
    n = len(results)
    parse_ok = sum(1 for r in results if r["parse_ok"])
    total_f = sum(r["n_ref_fields"] for r in results)
    total_s = sum(r["n_strict"] for r in results)
    total_l = sum(r["n_loose"] for r in results)

    log("")
    log("=" * 60)
    log("SUMMARY")
    log(f"  Items: {n}")
    log(f"  Parse success: {parse_ok}/{n} ({parse_ok/n:.0%})")
    log(f"  Strict recovery: {total_s}/{total_f} ({total_s/total_f:.3f})" if total_f else "  Strict recovery: 0/0")
    log(f"  Loose recovery: {total_l}/{total_f} ({total_l/total_f:.3f})" if total_f else "  Loose recovery: 0/0")
    log("=" * 60)

    final = {
        "extractor_model": EXTRACTOR_MODEL,
        "n_items": n,
        "parse_success": parse_ok,
        "parse_rate": round(parse_ok / n, 4),
        "strict_recovered": total_s,
        "strict_rate": round(total_s / total_f, 4) if total_f else 0,
        "loose_recovered": total_l,
        "loose_rate": round(total_l / total_f, 4) if total_f else 0,
        "total_fields": total_f,
        "completed": ts(),
        "results": results,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    log(f"SAVED: {OUT_PATH}")

    # Save field-level failure CSV
    import csv
    fail_path = os.path.join(V12, "data", "human_adjudication", "roundtrip_second_extractor_failures.csv")
    os.makedirs(os.path.dirname(fail_path), exist_ok=True)
    fail_rows = []
    for r in results:
        for fd in r.get("fields", []):
            if not fd["loose_ok"]:
                fail_rows.append({
                    "idx": r["idx"],
                    "category": r["category"],
                    "desc": r["desc"],
                    "field_path": fd["field_path"],
                    "ref_value": fd["ref_value"],
                    "extracted_value": fd["extracted_value"],
                    "strict_ok": fd["strict_ok"],
                    "loose_ok": fd["loose_ok"],
                    "prose_output": r.get("prose_output", ""),
                    "raw_response": r.get("raw_response", ""),
                    "extracted_json": r.get("extracted_json", ""),
                })
    fieldnames = [
        "idx", "category", "desc", "field_path", "ref_value", "extracted_value",
        "strict_ok", "loose_ok", "prose_output", "raw_response", "extracted_json"
    ]
    with open(fail_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(fail_rows)
    log(f"SAVED field-level failures: {fail_path} ({len(fail_rows)} rows)")


if __name__ == "__main__":
    main()
