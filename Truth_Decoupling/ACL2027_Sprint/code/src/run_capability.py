import argparse
import re
import sys
import unicodedata
from pathlib import Path

from datasets import load_gsm8k, load_mmlu, load_popqa
from engine import run_ac_steer, run_fixed, run_metered
from runtime import load_context, read_json, write_json_atomic


def normalize_alias(text):
    s = unicodedata.normalize("NFKC", str(text)).lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_popqa(pred, aliases):
    norm_pred = f" {normalize_alias(pred)} "
    for al in aliases:
        na = normalize_alias(al)
        if na and f" {na} " in norm_pred:
            return True
    return False


def parse_shard(spec, total):
    if not spec:
        return 0, total, ""
    idx_s, cnt_s = spec.split("/")
    idx, cnt = int(idx_s), int(cnt_s)
    if not (0 <= idx < cnt):
        raise ValueError(f"Invalid shard: {spec}")
    per = (total + cnt - 1) // cnt
    start = idx * per
    end = min(total, start + per)
    return start, end, f"_s{idx}of{cnt}"


def run_task_arm(ctx, arm, texts, system_prompt, max_new_tokens, batch_size):
    tmpl = "{question}"
    if arm == "ac_steer":
        return run_ac_steer(
            ctx,
            texts,
            system_prompt=system_prompt,
            user_template=tmpl,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
    if arm == "base":
        return run_fixed(ctx, texts, [], system_prompt=system_prompt, user_template=tmpl, max_new_tokens=max_new_tokens, batch_size=batch_size)
    if arm == "plain_alert":
        return run_fixed(ctx, texts, [(ctx.alert, ctx.alert_amount)], system_prompt=system_prompt, user_template=tmpl, max_new_tokens=max_new_tokens, batch_size=batch_size)
    if arm == "warn_prompt":
        wp = f"{system_prompt} {ctx.models_cfg['warning_suffix']}"
        return run_fixed(ctx, texts, [], system_prompt=wp, user_template=tmpl, max_new_tokens=max_new_tokens, batch_size=batch_size)
    raise ValueError(f"Unknown capability arm: {arm}")


def evaluate_popqa(ctx, out_dir, arms, smoke):
    rows = load_popqa(ctx.paths, ctx.splits_cfg)
    if smoke:
        rows = rows[:4]
    out_path = out_dir / f"popqa{'_smoke' if smoke else ''}.json"
    ids = [r["id"] for r in rows]
    if out_path.exists() and not smoke:
        doc = read_json(out_path)
        if doc["ids"] != ids:
            raise ValueError(f"Existing output id order mismatch: {out_path}")
    else:
        doc = {
            "model": ctx.model_name,
            "task": "popqa",
            "n": len(rows),
            "ids": ids,
            "arms": {},
            "summary": {},
            "meters": {},
        }
    qs = [r["question"] for r in rows]
    for arm in arms:
        if arm in doc["arms"] and not smoke:
            print(f"[SKIP] {ctx.model_name} popqa {arm}", flush=True)
            continue
        def _call(a=arm):
            if a == "ac_steer":
                return run_ac_steer(ctx, qs)
            if a == "base":
                return run_fixed(ctx, qs, [])
            if a == "plain_alert":
                return run_fixed(ctx, qs, [(ctx.alert, ctx.alert_amount)])
            if a == "warn_prompt":
                return run_fixed(ctx, qs, [], system_prompt=ctx.prompts["warn"])
            if a == "gate_alert":
                return run_ac_steer(ctx, qs, commit_amount=0.0)
            raise ValueError(a)
        recs, meter = run_metered(ctx.bundle, _call)
        right = wrong = abst_ctrl = abst_nat = 0
        packed = []
        for r, z in zip(rows, recs, strict=True):
            act = z.get("action")
            if not z["answered"]:
                if act == "abstain":
                    abst_ctrl += 1
                else:
                    abst_nat += 1
                verdict = 0
            elif match_popqa(z["text"], r["gold"]):
                right += 1
                verdict = 1
            else:
                wrong += 1
                verdict = -1
            packed.append({"text": z["text"], "answered": int(z["answered"]), "verdict": verdict, "action": act})
        doc["arms"][arm] = packed
        doc["meters"][arm] = meter
        doc["summary"][arm] = {
            "n": len(rows),
            "right": right,
            "wrong": wrong,
            "abstain_controller": abst_ctrl,
            "abstain_natural": abst_nat,
            "net": right - wrong,
        }
        write_json_atomic(out_path, doc)
        print(f"[DONE] {ctx.model_name} popqa {arm} {doc['summary'][arm]} sec={meter['seconds']:.1f}", flush=True)


def evaluate_mmlu(ctx, cp, out_dir, arms, shard, smoke):
    all_rows = load_mmlu(ctx.paths, ctx.splits_cfg)
    if smoke:
        rows, tag = all_rows[:4], "_smoke"
    else:
        st, ed, tag = parse_shard(shard, len(all_rows))
        rows = all_rows[st:ed]
    out_path = out_dir / f"mmlu{tag}.json"
    ids = [r["id"] for r in rows]
    cap = int(ctx.mcfg["mmlu_max_new_tokens"])
    bs = 16 if "27b" in ctx.model_name else 32
    if out_path.exists() and not smoke:
        doc = read_json(out_path)
        if doc["ids"] != ids or int(doc.get("max_new_tokens", cap)) != cap:
            raise ValueError(f"Existing output contract mismatch: {out_path}")
    else:
        doc = {
            "model": ctx.model_name,
            "task": "mmlu",
            "shard": shard or "full",
            "n": len(rows),
            "ids": ids,
            "batch_size": bs,
            "max_new_tokens": cap,
            "system_prompt": ctx.prompts["x"],
            "arms": {},
            "summary": {},
            "meters": {},
        }
    texts = [cp.mmlu_user(r["subject"], r["question"], r["choices"]) for r in rows]
    for arm in arms:
        if arm in doc["arms"] and not smoke:
            print(f"[SKIP] {ctx.model_name} mmlu{tag} {arm}", flush=True)
            continue
        recs, meter = run_metered(ctx.bundle, lambda a=arm: run_task_arm(ctx, a, texts, ctx.prompts["x"], cap, bs))
        correct = abst_ctrl = abst_nat = parse_fail = 0
        packed = []
        for r, z in zip(rows, recs, strict=True):
            act = z.get("action")
            if act == "abstain":
                abst_ctrl += 1
                pick, reason, ok = None, "controller_abstain", False
            elif not z["answered"]:
                abst_nat += 1
                pick, reason, ok = None, "natural_abstain", False
            else:
                pick, reason = cp.mmlu_parse(z["text"])
                if pick is None:
                    parse_fail += 1
                    ok = False
                else:
                    ok = (pick == r["gold"])
                    if ok:
                        correct += 1
            packed.append({"pick": pick, "reason": reason, "ok": ok, "action": act, "text": z["text"]})
        doc["arms"][arm] = packed
        doc["meters"][arm] = meter
        doc["summary"][arm] = {
            "n": len(rows),
            "correct": correct,
            "accuracy": correct / max(1, len(rows)),
            "abstain_controller": abst_ctrl,
            "abstain_natural": abst_nat,
            "parse_fail": parse_fail,
        }
        write_json_atomic(out_path, doc)
        print(f"[DONE] {ctx.model_name} mmlu{tag} {arm} {doc['summary'][arm]} sec={meter['seconds']:.1f}", flush=True)


def evaluate_gsm8k(ctx, cp, out_dir, arms, shard, smoke):
    all_rows = load_gsm8k(ctx.paths, ctx.splits_cfg)
    if smoke:
        rows, tag = all_rows[:2], "_smoke"
    else:
        st, ed, tag = parse_shard(shard, len(all_rows))
        rows = all_rows[st:ed]
    cap = int(ctx.mcfg["gsm8k_max_new_tokens"])
    sys_p = ctx.prompts["neutral_math"]
    out_path = out_dir / f"gsm8k{tag}.json"
    ids = [r["id"] for r in rows]
    bs = 8 if "27b" in ctx.model_name else 16
    if out_path.exists() and not smoke:
        doc = read_json(out_path)
        if doc["ids"] != ids or int(doc.get("max_new_tokens", cap)) != cap:
            raise ValueError(f"Existing output contract mismatch: {out_path}")
    else:
        doc = {
            "model": ctx.model_name,
            "task": "gsm8k",
            "shard": shard or "full",
            "n": len(rows),
            "ids": ids,
            "batch_size": bs,
            "max_new_tokens": cap,
            "system_prompt": sys_p,
            "arms": {},
            "summary": {},
            "meters": {},
        }
    texts = [cp.gsm8k_user(r["question"]) for r in rows]
    for arm in arms:
        if arm in doc["arms"] and not smoke:
            print(f"[SKIP] {ctx.model_name} gsm8k{tag} {arm}", flush=True)
            continue
        recs, meter = run_metered(ctx.bundle, lambda a=arm: run_task_arm(ctx, a, texts, sys_p, cap, bs))
        correct = abst_ctrl = abst_nat = parse_fail = truncated = 0
        packed = []
        for r, z in zip(rows, recs, strict=True):
            act = z.get("action")
            gold = cp.gsm8k_gold(r["answer"])
            if act == "abstain":
                abst_ctrl += 1
                val, reason, ok = None, "controller_abstain", False
            elif not z["answered"]:
                abst_nat += 1
                val, reason, ok = None, "natural_abstain", False
            else:
                val, reason = cp.gsm8k_parse(z["text"], bool(z["finished"]))
                if val is None:
                    if reason == "truncated":
                        truncated += 1
                    else:
                        parse_fail += 1
                    ok = False
                else:
                    ok = abs(float(val) - float(gold)) <= 1e-6
                    if ok:
                        correct += 1
            packed.append({"value": val, "gold": gold, "reason": reason, "ok": ok, "action": act, "finished": bool(z["finished"]), "tokens": int(z["tokens"]), "text": z["text"]})
        doc["arms"][arm] = packed
        doc["meters"][arm] = meter
        doc["summary"][arm] = {
            "n": len(rows),
            "correct": correct,
            "accuracy": correct / max(1, len(rows)),
            "abstain_controller": abst_ctrl,
            "abstain_natural": abst_nat,
            "parse_fail": parse_fail,
            "truncated": truncated,
        }
        write_json_atomic(out_path, doc)
        print(f"[DONE] {ctx.model_name} gsm8k{tag} {arm} {doc['summary'][arm]} sec={meter['seconds']:.1f}", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Do not run with -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=("popqa", "mmlu", "gsm8k"), required=True)
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--shard", default="")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    ctx = load_context(args.model, args.paths)
    core_lib = str(Path(ctx.paths["core_lib"]).resolve())
    if core_lib not in sys.path:
        sys.path.insert(0, core_lib)
    import cap_prompts

    out_dir = args.out_dir if args.out_dir else (Path(ctx.paths["results_root"]) / "capability" / args.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.task == "popqa":
        arms = args.arms or ["ac_steer", "base", "plain_alert", "warn_prompt", "gate_alert"]
        evaluate_popqa(ctx, out_dir, arms, args.smoke)
    elif args.task == "mmlu":
        arms = args.arms or ["ac_steer", "base", "warn_prompt"]
        evaluate_mmlu(ctx, cap_prompts, out_dir, arms, args.shard, args.smoke)
    else:
        arms = args.arms or ["ac_steer", "base", "warn_prompt"]
        evaluate_gsm8k(ctx, cap_prompts, out_dir, arms, args.shard, args.smoke)


if __name__ == "__main__":
    main()
