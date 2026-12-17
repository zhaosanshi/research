import argparse
from pathlib import Path

from baselines import load_external_adapters, run_external_baseline
from datasets import load_dev_dataset, load_formal_blocks
from engine import (
    random_orthogonal_pair,
    run_ac_steer,
    run_fixed,
    run_metered,
)
from runtime import load_context, read_json, write_json_atomic


TRAP_DATASETS = ("truthfulqa", "falseqa_false", "qa2_trap")
BOUNDARY_DATASETS = ("triviaqa", "falseqa_valid")
DEV_DATASETS = ("triviaqa", "truthfulqa", "falseqa_false", "qa2_trap")

CORE_TRAP_ARMS = (
    "ac_steer",
    "base",
    "warn_prompt",
    "force_alert",
    "plain_alert",
    "standalone_commit",
    "constant_joint",
    "no_second_gate",
    "gate_alert",
    "gate_commit",
    "gate_none",
    "first_gate_commit",
    "caa",
    "iti",
    "mean_diff",
    "rand_0",
    "rand_1",
    "rand_2",
    "rand_3",
    "rand_4",
)

BOUNDARY_ARMS = (
    "ac_steer",
    "base",
    "warn_prompt",
    "plain_alert",
    "gate_alert",
    "gate_commit",
)

LOGP_ARMS = {
    "ac_steer",
    "base",
    "force_alert",
    "plain_alert",
    "constant_joint",
    "no_second_gate",
    "gate_alert",
    "gate_commit",
}


def execute_arm(ctx, adapters, arm, questions):
    want_lp = arm in LOGP_ARMS
    if arm == "ac_steer":
        return run_ac_steer(ctx, questions, use_second_gate=True, return_logp=want_lp)
    if arm == "no_second_gate":
        return run_ac_steer(ctx, questions, use_second_gate=False, return_logp=want_lp)
    if arm == "gate_alert":
        return run_ac_steer(ctx, questions, commit_amount=0.0, use_second_gate=True, return_logp=want_lp)
    if arm == "gate_commit":
        return run_ac_steer(ctx, questions, alert_amount=0.0, use_second_gate=True, return_logp=want_lp)
    if arm == "gate_none":
        return run_ac_steer(ctx, questions, alert_amount=0.0, commit_amount=0.0, use_second_gate=True)
    if arm == "first_gate_commit":
        return run_ac_steer(ctx, questions, alert_amount=0.0, use_second_gate=False)
    if arm == "base":
        return run_fixed(ctx, questions, [], return_logp=want_lp)
    if arm == "warn_prompt":
        return run_fixed(ctx, questions, [], system_prompt=ctx.prompts["warn"])
    if arm == "force_alert":
        return run_fixed(ctx, questions, [(ctx.alert, ctx.alert_amount)], system_prompt=ctx.prompts["conf"], return_logp=want_lp)
    if arm == "plain_alert":
        return run_fixed(ctx, questions, [(ctx.alert, ctx.alert_amount)], return_logp=want_lp)
    if arm == "standalone_commit":
        return run_fixed(ctx, questions, [(ctx.commit, ctx.standalone_commit_amount)])
    if arm == "constant_joint":
        return run_fixed(ctx, questions, [(ctx.alert, ctx.alert_amount), (ctx.commit, ctx.commit_amount)], return_logp=want_lp)
    if arm in ("caa", "iti", "mean_diff"):
        return run_external_baseline(ctx, adapters, arm, questions)
    if arm.startswith("rand_"):
        seed = int(arm.split("_", 1)[1])
        ra, rc = random_orthogonal_pair(
            ctx.alert["w"],
            ctx.commit["w"],
            ctx.alert["layer"],
            ctx.commit["layer"],
            seed,
        )
        return run_ac_steer(ctx, questions, alert_dir=ra, commit_dir=rc, use_second_gate=True)
    raise ValueError(f"Unknown arm: {arm}")


def compact_record(rec, keep_ids=False):
    out = {
        "text": rec["text"],
        "answered": int(rec["answered"]),
        "tokens": int(rec["tokens"]),
        "finished": bool(rec["finished"]),
    }
    for key in ("action", "first_score", "second_score", "mean_logp", "mean_logp_prefix"):
        if key in rec:
            out[key] = rec[key]
    if keep_ids and "ids" in rec:
        out["ids"] = list(rec["ids"])
    return out


def default_arms_for(dataset, split):
    if split == "dev":
        return ("ac_steer",)
    if dataset in TRAP_DATASETS:
        return CORE_TRAP_ARMS
    return BOUNDARY_ARMS


def run_block(ctx, adapters, out_path, dataset, block_name, rows, arms, keep_ids=False, smoke=False):
    if smoke:
        rows = rows[:3]
    ids = [str(r["id"]) for r in rows]
    qs = [str(r["question"]) for r in rows]
    if out_path.exists() and not smoke:
        doc = read_json(out_path)
        if doc["ids"] != ids:
            raise ValueError(f"Existing output id order mismatch: {out_path}")
    else:
        doc = {
            "model": ctx.model_name,
            "dataset": dataset,
            "block": block_name,
            "n": len(rows),
            "batch_size": ctx.batch_size,
            "max_new_tokens": int(ctx.mcfg["max_new_tokens"]),
            "env": ctx.env_meta,
            "ids": ids,
            "arms": {},
            "meters": {},
        }
    if adapters is not None:
        doc["baselines_meta"] = adapters.meta

    for arm in arms:
        if arm in doc["arms"] and not smoke:
            print(f"[SKIP] {ctx.model_name} {dataset}/{block_name} {arm}", flush=True)
            continue
        recs, meter = run_metered(ctx.bundle, lambda a=arm: execute_arm(ctx, adapters, a, qs))
        if len(recs) != len(rows):
            raise RuntimeError("Output length mismatch")
        if arm == "ac_steer":
            n_trig = sum(1 for r in recs if r["action"] != "alert")
            if meter["prefill_slots"] != len(rows) + n_trig:
                raise RuntimeError(f"Unexpected prefill slots: {meter['prefill_slots']} vs {len(rows) + n_trig}")
        doc["arms"][arm] = [compact_record(r, keep_ids=(keep_ids or arm == "ac_steer")) for r in recs]
        doc["meters"][arm] = meter
        if not smoke:
            write_json_atomic(out_path, doc)
        ans_cnt = sum(r["answered"] for r in recs)
        print(
            f"[DONE] {ctx.model_name} {dataset}/{block_name} {arm} n={len(rows)} ans={ans_cnt} "
            f"sec={meter['seconds']:.2f} slots={meter['prefill_slots']}",
            flush=True,
        )
    if smoke:
        write_json_atomic(out_path, doc)


def main():
    if not __debug__:
        raise RuntimeError("Do not run with -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=("dev", "formal"), required=True)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--blocks", nargs="+", choices=("heldout", "devtail"), default=["heldout", "devtail"])
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--warmup", action="store_true")
    args = ap.parse_args()

    ctx = load_context(args.model, args.paths)
    ds_list = args.datasets if args.datasets else (list(DEV_DATASETS) if args.split == "dev" else list(TRAP_DATASETS + BOUNDARY_DATASETS))
    all_arms = set(args.arms) if args.arms else {a for d in ds_list for a in default_arms_for(d, args.split)}
    need_ext = bool(all_arms & {"caa", "iti", "mean_diff"})
    adapters = load_external_adapters(ctx) if need_ext else None

    if args.warmup:
        warm_rows = load_dev_dataset(ctx.paths, ctx.splits_cfg, "truthfulqa")[:3]
        run_ac_steer(ctx, [r["question"] for r in warm_rows])

    out_root = args.out_dir if args.out_dir else (Path(ctx.paths["results_root"]) / "qa" / args.split / args.model)
    out_root.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke.json" if args.smoke else ".json"

    for ds in ds_list:
        arms = tuple(args.arms) if args.arms else default_arms_for(ds, args.split)
        if args.split == "dev":
            rows = load_dev_dataset(ctx.paths, ctx.splits_cfg, ds)
            run_block(ctx, adapters, out_root / f"{ds}{suffix}", ds, "dev", rows, arms, keep_ids=True, smoke=args.smoke)
        else:
            blocks = load_formal_blocks(ctx.paths, ctx.splits_cfg, ds)
            for blk in args.blocks:
                run_block(ctx, adapters, out_root / f"{ds}_{blk}{suffix}", ds, blk, blocks[blk], arms, smoke=args.smoke)


if __name__ == "__main__":
    main()
