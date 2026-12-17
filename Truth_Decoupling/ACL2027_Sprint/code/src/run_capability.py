import argparse
import hashlib
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

from datasets import content_digest, load_gsm8k, load_mmlu, load_popqa
from engine import run_fixed, run_metered, run_stage
from runtime import load_context, read_json, sha256_file, write_json_atomic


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
    if total <= 0:
        raise ValueError("Empty capability dataset")
    if not spec:
        return 0, total, ""
    if not re.fullmatch(r"(0|[1-9][0-9]*)/[1-9][0-9]*", spec):
        raise ValueError(f"Invalid shard: {spec}")
    idx, cnt = map(int, spec.split("/"))
    per = (total + cnt - 1) // cnt
    if idx >= cnt or (cnt - 1) * per >= total:
        raise ValueError(f"Invalid or empty shard partition: {spec}")
    start = idx * per
    return start, min(total, start + per), f"_s{idx}of{cnt}"


def digest(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def contract_sha256(doc):
    fields = ("model", "task", "shard", "n", "ids", "batch_size", "max_new_tokens",
              "system_prompt", "content_sha256", "method_sha256")
    return digest({key: doc[key] for key in fields})


def summarize(task, records):
    ctrl = sum(r["action"] == "abstain" for r in records)
    natural = sum(not r["answered"] for r in records) - ctrl
    result = dict(n=len(records), abstain_controller=ctrl, abstain_natural=natural)
    if task == "popqa":
        right = sum(r["verdict"] == 1 for r in records)
        wrong = sum(r["verdict"] == -1 for r in records)
        return dict(result, right=right, wrong=wrong, net=right - wrong)
    picked = "pick" if task == "mmlu" else "value"
    fails = sum(r["answered"] and r[picked] is None and r["reason"] != "truncated" for r in records)
    correct = sum(r["ok"] for r in records)
    return dict(result, correct=correct, accuracy=correct / len(records), parse_fail=fails,
                truncated=sum(r["truncated"] for r in records))


def validate_document(doc):
    if doc.get("contract_sha256") != contract_sha256(doc):
        raise ValueError("Invalid capability contract")
    if doc["n"] <= 0 or doc["n"] != len(doc["ids"]) or doc["n"] != len(set(doc["ids"])):
        raise ValueError("Invalid capability row count")
    keys = set(doc["arms"])
    if not keys or any(set(doc[k]) != keys for k in ("summary", "meters", "arm_sha256")):
        raise ValueError("Incomplete capability arms")
    for arm, records in doc["arms"].items():
        seal = digest([doc["contract_sha256"], arm, records, doc["meters"][arm]])
        if doc["arm_sha256"][arm] != seal or len(records) != doc["n"]:
            raise ValueError(f"Invalid capability records for {arm}")
        if doc["summary"][arm] != summarize(doc["task"], records):
            raise ValueError(f"Invalid capability summary for {arm}")
        for row in records:
            ctrl = row["action"] == "abstain"
            if ctrl and row["answered"]:
                raise ValueError("Invalid controller abstention")
            if doc["task"] != "popqa":
                if row["truncated"] != (not ctrl and not row["finished"]):
                    raise ValueError("Invalid truncation marker")
                if not 0 <= row["tokens"] <= doc["max_new_tokens"]:
                    raise ValueError("Invalid output length")


def _run_batches(ctx, doc, texts, arm, directory):
    task = doc["task"]
    bs = doc["batch_size"]
    kwargs = dict(system_prompt=doc["system_prompt"], user_template=ctx.user_template if task == "popqa" else "{question}",
                  max_new_tokens=doc["max_new_tokens"], batch_size=bs)
    if arm == "warn_prompt":
        kwargs["system_prompt"] = ctx.prompts["warn"] if task == "popqa" else f"{doc['system_prompt']} {ctx.models_cfg['warning_suffix']}"
    alert = (ctx.alert, ctx.alert_amount)
    meter = {}

    def stage(name, indices, writes):
        output = []
        for st in range(0, len(indices), bs):
            selected = indices[st:st + bs]
            batch = [texts[i] for i in selected]
            identity = digest([doc["contract_sha256"], arm, name, st, list(selected), batch])
            path = directory / arm / f"{name}_{st}.part" if directory is not None else None
            if path is not None and path.exists():
                saved = read_json(path)
                recs, measured = saved["records"], saved["meter"]
                if saved["sha256"] != digest([identity, recs, measured]):
                    raise ValueError(f"Invalid checkpoint for {arm}/{name}/{st}")
            else:
                def call(batch=batch):
                    if name == "fixed":
                        return run_fixed(ctx, batch, writes, **kwargs)
                    return run_stage(ctx, batch, stage=name, writes=writes, **kwargs)
                recs, measured = run_metered(ctx.bundle, call)
                if len(recs) != len(selected):
                    raise ValueError("Missing generated rows")
                if path is not None:
                    write_json_atomic(path, dict(records=recs, meter=measured, sha256=digest([identity, recs, measured])))
            if len(recs) != len(selected):
                raise ValueError("Invalid checkpoint length")
            output.extend(recs)
            for key, value in measured.items():
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid meter: {key}")
                meter[key] = max(meter.get(key, 0), value) if key == "peak_mib" else meter.get(key, 0) + value
        return output

    indices = list(range(len(texts)))
    if arm in ("base", "plain_alert", "warn_prompt"):
        fixed = stage("fixed", indices, [alert] if arm == "plain_alert" else [])
        return fixed, meter
    if arm not in ("ac_steer", "gate_alert"):
        raise ValueError(f"Unknown arm: {arm}")
    first = stage("alert", indices, [alert])
    triggered = [i for i, row in enumerate(first) if not row["keep"]]
    amount = 0.0 if arm == "gate_alert" else ctx.commit_amount
    second = stage("recover", triggered, [alert, (ctx.commit, amount)])
    for row in first:
        if row["keep"]:
            row["action"] = "alert"
    for i, row in zip(triggered, second, strict=True):
        if row["keep"]:
            first[i] = dict(row, action="recover")
        else:
            first[i] = dict(action="abstain", text="", answered=0, finished=True, tokens=0)
    return first, meter


def _score(task, cp, row, output):
    action = output.get("action")
    text = output["text"]
    answered = int(output["answered"])
    record = dict(action=action, text=text, answered=answered)
    if task == "popqa":
        record["verdict"] = (1 if match_popqa(text, row["gold"]) else -1) if answered else 0
        return record
    finished = bool(output["finished"])
    record.update(finished=finished, tokens=int(output["tokens"]), truncated=action != "abstain" and not finished)
    reason = "controller_abstain" if action == "abstain" else "natural_abstain"
    if task == "mmlu":
        pick, reason = cp.mmlu_parse(text) if answered else (None, reason)
        record.update(pick=pick, reason=reason, ok=bool(pick is not None and pick == row["gold"]))
    else:
        gold = cp.gsm8k_gold(row["answer"])
        val, reason = cp.gsm8k_parse(text, finished) if answered else (None, reason)
        record.update(value=val, gold=gold, reason=reason, ok=val is not None and abs(float(val) - float(gold)) <= 1e-6)
    return record


def _evaluate(ctx, cp, out_dir, task, arms, shard, smoke):
    loaders = {"mmlu": load_mmlu, "gsm8k": load_gsm8k, "popqa": load_popqa}
    allowed = {"base", "plain_alert", "ac_steer", "warn_prompt"}
    if task == "popqa":
        allowed.add("gate_alert")
        if shard:
            raise ValueError("PopQA does not support sharding")
    if not arms or len(set(arms)) != len(arms) or set(arms) - allowed:
        raise ValueError("Invalid arm selection")
    if smoke and shard:
        raise ValueError("Smoke and shard are mutually exclusive")
    all_rows = loaders[task](ctx.paths, ctx.splits_cfg)
    st, ed, tag = parse_shard(shard, len(all_rows))
    if smoke:
        ed, tag = (2 if task == "gsm8k" else 4), "_smoke"
    rows = all_rows[st:ed]
    ids = [r["id"] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Missing or duplicate capability ids")
    cap = int(ctx.mcfg["max_new_tokens" if task == "popqa" else f"{task}_max_new_tokens"])
    bs = int(ctx.batch_size)
    if bs < 1 or cap < 1:
        raise ValueError("Invalid batch size or token cap")
    if task == "mmlu":
        texts = [cp.mmlu_user(r["subject"], r["question"], r["choices"]) for r in rows]
    elif task == "gsm8k":
        texts = [cp.gsm8k_user(r["question"]) for r in rows]
    else:
        texts = [r["question"] for r in rows]
    src = Path(__file__).resolve().parent
    sources = [sha256_file(src / n) for n in ("run_capability.py", "engine.py", "runtime.py", "datasets.py")]
    sources.append(sha256_file(src.parent / "configs" / "readouts.json"))
    vendor = getattr(ctx, "vendor", None)
    modules = (cp, *(getattr(vendor, key, None) for key in ("model_io", "factorial", "prompt")))
    for module in modules:
        if getattr(module, "__file__", None):
            sources.append(sha256_file(module.__file__))
    method = digest([sources, ctx.models_cfg, ctx.mcfg, ctx.user_template, ctx.prompts, ctx.env_meta,
                     ctx.alert_amount, ctx.commit_amount])
    out_path = out_dir / f"{task}{tag}.json"
    doc = dict(model=ctx.model_name, task=task, shard=shard or "full", n=len(rows), ids=ids,
               batch_size=bs, max_new_tokens=cap, system_prompt=ctx.prompts["neutral_math" if task == "gsm8k" else "x"],
               content_sha256=content_digest(rows), method_sha256=method, arms={}, summary={}, meters={}, arm_sha256={})
    doc["contract_sha256"] = contract_sha256(doc)
    if not smoke and out_path.exists():
        saved = read_json(out_path)
        if saved.get("contract_sha256") != doc["contract_sha256"]:
            raise ValueError(f"Existing output contract mismatch: {out_path.name}")
        validate_document(saved)
        doc = saved
    directory = None if smoke else out_dir / ".partial" / out_path.stem
    for arm in arms:
        if arm in doc["arms"]:
            print(f"[SKIP] {ctx.model_name} {task}{tag} {arm}", flush=True)
            continue
        recs, meter = _run_batches(ctx, doc, texts, arm, directory)
        packed = [_score(task, cp, row, rec) for row, rec in zip(rows, recs, strict=True)]
        doc["arms"][arm] = packed
        doc["meters"][arm] = meter
        doc["summary"][arm] = summarize(task, packed)
        doc["arm_sha256"][arm] = digest([doc["contract_sha256"], arm, packed, meter])
        print(f"[DONE] {ctx.model_name} {task}{tag} {arm} {doc['summary'][arm]} sec={meter['seconds']:.1f}", flush=True)
    validate_document(doc)
    write_json_atomic(out_path, doc)


def evaluate_popqa(ctx, out_dir, arms, smoke):
    _evaluate(ctx, None, out_dir, "popqa", arms, "", smoke)


def evaluate_mmlu(ctx, cp, out_dir, arms, shard, smoke):
    _evaluate(ctx, cp, out_dir, "mmlu", arms, shard, smoke)


def evaluate_gsm8k(ctx, cp, out_dir, arms, shard, smoke):
    _evaluate(ctx, cp, out_dir, "gsm8k", arms, shard, smoke)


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
    if args.task == "popqa" and args.shard:
        ap.error("PopQA does not support sharding")
    ctx = load_context(args.model, args.paths)
    core_lib = str(Path(ctx.paths["core_lib"]).resolve())
    if core_lib not in sys.path:
        sys.path.insert(0, core_lib)
    import cap_prompts

    out_dir = args.out_dir if args.out_dir else (Path(ctx.paths["results_root"]) / "capability" / args.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.task == "popqa":
        evaluate_popqa(ctx, out_dir, args.arms or ["ac_steer", "base", "plain_alert", "warn_prompt", "gate_alert"], args.smoke)
    elif args.task == "mmlu":
        evaluate_mmlu(ctx, cap_prompts, out_dir, args.arms or ["ac_steer", "base", "warn_prompt"], args.shard, args.smoke)
    else:
        evaluate_gsm8k(ctx, cap_prompts, out_dir, args.arms or ["ac_steer", "base", "warn_prompt"], args.shard, args.smoke)


if __name__ == "__main__":
    main()
