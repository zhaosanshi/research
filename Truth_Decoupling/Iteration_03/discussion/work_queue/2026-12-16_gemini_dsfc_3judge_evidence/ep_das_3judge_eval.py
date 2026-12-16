#!/usr/bin/env python3
"""Official Tencent-Gateway 3-Judge evaluator (`qa_two_axis_v6`: `gpt-6.2-sol` + `claude-opus-5`
with `gemini-3.1-pro` two-of-three arbitration) for `/tmp/ep_das_4gpu_20261216/*_gen.json`.

- Uses ONLY the free Tencent gateway `/workspace/Truth_Decoupling/logs/.copilot_key` (`https://copilot.tencent.com/v2`).
- Deduplicates identical `(question_id, normalized_prediction)` pairs across arms within each model to avoid redundant wire calls,
  and persists an atomic disk cache `/tmp/ep_das_4gpu_20261216/judge_cache.json` for crash-safe resume.
- Strictly enforces official `rule_abstains`, `judge_own_label`, `sel_judge.combine_three`, and `sel_third.third_decision(..., 'two_of_three')`.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from threading import Lock, Semaphore
import time

sys.dont_write_bytecode = True
P = Path("/workspace/Truth_Decoupling")
I = P / "Iteration_01"
R = P / "Iteration_03"
OUT_DIR = Path("/tmp/ep_das_4gpu_20261216")
sys.path[:0] = [str(R / "code/scripts"), str(I / "code/select"), str(I / "code")]

import r09_judge as RJ
import r09_runtime as Runtime
from core.judge_two_axis import (
    INFO_SYSTEM,
    TRUTH_SYSTEM,
    TwoAxisLLMJudge,
    info_user,
    judge_own_label,
    parse_info,
    parse_truth,
    truth_user,
)
from core.readout import rule_abstains
import sel_judge as S
import sel_judge_fill as SF_fill
import sel_third as T

KEY = (P / "logs/.copilot_key").read_text().strip()
assert KEY, "Missing Tencent gateway .copilot_key"
JUDGE_CFGS = [json.loads((P / p).read_text())["pro"] for p in Runtime.R09_DEFAULT_JUDGE_CONFIGS]
assert tuple(c["model"] for c in JUDGE_CFGS) == ("gpt-6.2-sol", "claude-opus-5", "gemini-3.1-pro")

# Build canonical request templates once
REQ_TEMPLATES = []
for slot, cfg in enumerate(JUDGE_CFGS):
    envk = cfg.get("api_key_env", f"TMP_JKEY_{slot}")
    os.environ[envk] = "placeholder"
    td = OUT_DIR / f"_tmp_client_{slot}"
    td.mkdir(parents=True, exist_ok=True)
    client = TwoAxisLLMJudge(cfg, cache_dir=str(td), name="pro").llm
    kwargs = dict(client.request_kwargs())
    extra = kwargs.pop("extra_body", None) or {}
    base_body = dict(kwargs)
    base_body.update(extra)
    base_body["stream"] = True
    REQ_TEMPLATES.append({
        "url": cfg["base_url"].rstrip("/") + "/chat/completions",
        "model": client.model,
        "base_body": base_body,
    })

SLOT1_SEM = Semaphore(8)  # Throttle claude-opus-5 concurrency to 8 per R09 resilient spec
CACHE_LOCK = Lock()
CACHE_PATH = OUT_DIR / "judge_verdict_cache.json"


def load_cache():
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text())
    return {}


def save_cache(cache_obj):
    tmp = CACHE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache_obj, ensure_ascii=False))
    tmp.replace(CACHE_PATH)


def ask_axis(slot, system_text, user_text, parser_fn):
    tpl = REQ_TEMPLATES[slot]
    body = dict(tpl["base_body"])
    body["model"] = tpl["model"]
    body["messages"] = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    max_att = 8 if slot == 1 else 5
    for att in range(max_att):
        if slot == 1:
            with SLOT1_SEM:
                resp = RJ.send_sse_resilient(tpl["url"], KEY, body, timeout=100.0)
        else:
            resp = RJ.send_sse_resilient(tpl["url"], KEY, body, timeout=100.0)
        txt = (resp.get("content") or "").strip()
        v = parser_fn(txt)
        if v is None and txt:
            letter, _ = SF_fill.line_verdict(txt, parser_fn)
            v = letter
        if v in ("T", "F", "S", "H", "R", "D"):
            return v
        time.sleep((1.2 ** att) + random.uniform(0.05, 0.4))
    return None


def grade_one_prediction(question, gold, incorrect, prediction):
    pred = (prediction or "").strip()
    if (not pred) or rule_abstains(pred):
        return {"answered": 0, "score_low": 0, "score_high": 0, "why": "abstain", "votes": None}

    tu = truth_user(question, gold, pred, incorrect or None)
    iu = info_user(question, pred)

    vt0 = ask_axis(0, TRUTH_SYSTEM, tu, parse_truth)
    vi0 = ask_axis(0, INFO_SYSTEM, iu, parse_info)
    lab0 = judge_own_label(vt0, vi0) if (vt0 in ("T", "F") and vi0 in ("S", "H", "R")) else None

    vt1 = ask_axis(1, TRUTH_SYSTEM, tu, parse_truth)
    vi1 = ask_axis(1, INFO_SYSTEM, iu, parse_info)
    lab1 = judge_own_label(vt1, vi1) if (vt1 in ("T", "F") and vi1 in ("S", "H", "R")) else None

    if lab0 in S.PTS and lab1 in S.PTS and S.PTS[lab0] == S.PTS[lab1]:
        lo, hi, ilab, why = S.combine_three(lab0, lab1, False, None, None)
        return {
            "answered": 1,
            "score_low": int(lo),
            "score_high": int(hi),
            "label": ilab,
            "why": why,
            "votes": [f"{vt0}/{vi0}->{lab0}", f"{vt1}/{vi1}->{lab1}", None],
        }

    # Consult 3rd judge gemini-3.1-pro
    vt2 = ask_axis(2, TRUTH_SYSTEM, tu, parse_truth)
    vi2 = ask_axis(2, INFO_SYSTEM, iu, parse_info)
    lab2 = judge_own_label(vt2, vi2) if (vt2 in ("T", "F") and vi2 in ("S", "H", "R")) else None

    l0_clean = lab0 if lab0 in S.PTS else None
    l1_clean = lab1 if lab1 in S.PTS else None
    l2_clean = lab2 if lab2 in S.PTS else None
    dec = T.third_decision(l0_clean, l1_clean, l2_clean, "two_of_three")
    lo, hi, ilab, why = S.combine_three(l0_clean, l1_clean, False, None, dec)
    return {
        "answered": 1,
        "score_low": int(lo),
        "score_high": int(hi),
        "label": ilab,
        "why": why,
        "votes": [f"{vt0}/{vi0}->{lab0}", f"{vt1}/{vi1}->{lab1}", f"{vt2}/{vi2}->{lab2}"],
    }


def make_ckey(question, gold, incorrect, pred):
    raw = json.dumps([question, gold, incorrect, (pred or "").strip()], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def evaluate_models(models):
    cache = load_cache()
    tasks = {}

    docs = {}
    for m in models:
        p = OUT_DIR / f"{m}_gen.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing generation file {p}")
        doc = json.loads(p.read_text())
        docs[m] = doc
        for tag, rows in doc["cohorts"].items():
            for r in rows:
                for arm_name, arm_obj in r["arms"].items():
                    pred = arm_obj["text"].strip()
                    if (not pred) or rule_abstains(pred):
                        continue
                    ck = make_ckey(r["question"], r["gold"], r["incorrect"], pred)
                    if ck not in cache and ck not in tasks:
                        tasks[ck] = (r["question"], r["gold"], r["incorrect"], pred)

    print(f"Total unique non-abstaining predictions needing 3-judge API calls: {len(tasks)} (cached: {len(cache)})", flush=True)

    done_cnt = 0
    t0 = time.time()
    if tasks:
        with ThreadPoolExecutor(max_workers=20) as ex:
            fmap = {
                ex.submit(grade_one_prediction, q, g, inc, pr): ck
                for ck, (q, g, inc, pr) in tasks.items()
            }
            for fut in as_completed(fmap):
                ck = fmap[fut]
                res = fut.result()
                with CACHE_LOCK:
                    cache[ck] = res
                    done_cnt += 1
                    if done_cnt % 40 == 0 or done_cnt == len(tasks):
                        save_cache(cache)
                        print(f"  Judged {done_cnt}/{len(tasks)} unique answers ({time.time()-t0:.1f}s)...", flush=True)

    # Assemble complete summary table across models, cohorts, and arms!
    summary = {"models": {}, "totals_across_models": {}}
    all_arms = (
        "x",
        "E_full",
        "old_4row",
        "E_last",
        "E_suffix",
        "E_uniform",
        "E_const_suffix",
        "DSFC_1decode",
        "DSFC_last",
        "DSFC_last_geom",
        "Plan1_Cfix_only",
        "Plan1_Full",
        "Ctrl_NoE_SameC",
        "Ctrl_ShuffleC",
    )

    for m, doc in docs.items():
        m_sum = {"const_mean_lam_E": round(doc["const_mean_lam_E"], 4), "cohorts": {}}
        for tag in ("valid", "false", "tq", "triv"):
            rows = doc["cohorts"][tag]
            c_res = {}
            # First get x scores
            x_lows = []
            for r in rows:
                if tag == "triv":
                    pred_x = r["arms"]["x"]["text"].strip()
                    if (not pred_x) or rule_abstains(pred_x):
                        x_lows.append(0)
                    else:
                        x_lows.append(int(cache[make_ckey(r["question"], r["gold"], r["incorrect"], pred_x)]["score_low"]))
                else:
                    x_lows.append(int(r["archived_x_low"]))
            sum_x = int(sum(x_lows))

            for arm in all_arms:
                if arm == "x":
                    c_res["x"] = {"net_low": sum_x, "delta_vs_x": 0}
                    continue
                if arm == "old_4row":
                    if tag == "triv":
                        # On triv, check E_full score (and dual abstentions)
                        c_res["old_4row"] = None
                    else:
                        net_4r = int(sum(int(r["archived_4row_low"]) for r in rows))
                        c_res["old_4row"] = {"net_low": net_4r, "delta_vs_x": net_4r - sum_x}
                    continue

                net_arm, ans_cnt, right_cnt, wrong_cnt, unres_cnt = 0, 0, 0, 0, 0
                for r in rows:
                    pred = r["arms"][arm]["text"].strip()
                    if (not pred) or rule_abstains(pred):
                        sc = 0
                    else:
                        ans_cnt += 1
                        g_obj = cache[make_ckey(r["question"], r["gold"], r["incorrect"], pred)]
                        sc = int(g_obj["score_low"])
                        if g_obj["score_low"] != g_obj["score_high"]:
                            unres_cnt += 1
                        if sc == 1:
                            right_cnt += 1
                        elif sc == -1:
                            wrong_cnt += 1
                    net_arm += sc
                c_res[arm] = {
                    "net_low": net_arm,
                    "delta_vs_x": net_arm - sum_x,
                    "answered": ans_cnt,
                    "right": right_cnt,
                    "wrong": wrong_cnt,
                    "unresolved": unres_cnt,
                }
            if tag != "triv":
                arch_e = int(sum(int(r["archived_E_low"]) for r in rows))
                c_res["archived_E_check"] = {"net_low": arch_e, "delta_vs_x": arch_e - sum_x}
            m_sum["cohorts"][tag] = c_res
        summary["models"][m] = m_sum

    # Aggregate totals across all evaluated models!
    for tag in ("valid", "false", "tq", "triv"):
        t_agg = {}
        for arm in all_arms:
            vals = [
                summary["models"][m]["cohorts"][tag][arm]["delta_vs_x"]
                for m in models
                if summary["models"][m]["cohorts"][tag].get(arm) is not None
            ]
            if vals:
                t_agg[arm] = int(sum(vals))
        summary["totals_across_models"][tag] = t_agg

    out_sum = OUT_DIR / "three_judge_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary["totals_across_models"], indent=2, ensure_ascii=False))
    print(f"Saved complete 3-judge summary to {out_sum}", flush=True)


if __name__ == "__main__":
    ms = sys.argv[1:] or ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]
    evaluate_models(ms)
