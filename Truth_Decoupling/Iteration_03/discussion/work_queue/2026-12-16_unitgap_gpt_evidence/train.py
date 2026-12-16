"""Single-layer Step B replay, started from the Truth_Decoupling project root.

Use the same interpreter and GPU layout as the original E run. --inspect checks
the original encoded targets without loading the base LM. --smoke exercises
three training questions and one held-out question and never writes a checkpoint.
"""

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.update(HF_HUB_OFFLINE="1", SEL_NO_PAY="1")
sys.dont_write_bytecode = True
ROOT = Path.cwd()
CODE = ROOT / "Iteration_01/code"
SEALED = ROOT / "Iteration_01/results/sel_1203"
sys.path[:0] = [str(CODE / "scripts"), str(CODE)]

import e44_factorial_das as driver
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.model_io import ModelBundle, load_model, register_extra_special_tokens
from core.qa_precision import fp32_output_projection
from transformers import AutoTokenizer

PROTOCOL = "unitgap_e44_caut_v1"
EXTRA = [("caut", "caut_E2", "caut_E2"), ("caut_E2", "caut", "caut")]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def log(rec):
    print(
        json.dumps(rec, allow_nan=False) if isinstance(rec, dict) else rec, flush=True
    )


def load_sources(model):
    cfg = driver.read(SEALED / "final" / model / "settings.json")
    layer = int(cfg["e_layer"])
    item = driver.read(SEALED / "directions.json")["models"][model]["E"][str(layer)]
    path = ROOT / item["path"]
    require(driver.file_sha(path) == item["sha256"], "Source E digest mismatch")
    old = torch.load(path, weights_only=False, map_location="cpu")
    driver.validate_direction(old, "E", layer, old["identity_sha256"], False)
    frozen = driver.validate_direction_sources(old, path.parent.parent)
    source = path.parent.parent / old["frozen_source"]
    tc = old["training_contract"]
    ident = old["identity"]
    expected = {
        "family": "E",
        "e_on": "E2",
        "e_off": None,
        "seed": 42,
        "split_seed": 42,
        "epochs": 10,
        "init": "random",
        "loss": "jsd",
        "positions": "content",
        "val_n": 16,
        "lr": 0.001,
        "clip": 1.0,
    }
    require(
        all(tc[k] == v for k, v in expected.items()),
        "Unexpected baseline training settings",
    )
    require(
        ident["output_projection"] == "float32"
        and ident["batch_size"] == 8
        and ident["max_target_tokens"] == 24,
        "Unexpected baseline precision, batch or cap",
    )
    require(
        ident["model_config"]["path"] == ident["model_path"]
        and ident["model_config"]["name"] == old["model"],
        "Model identity drift",
    )
    require(
        frozen["completed"]
        and frozen["execution_complete"]
        and not frozen["pilot"]
        and frozen["prompt_systems"] == ident["prompt_systems"]
        and frozen["eot_ids"] == ident["eot_ids"],
        "Invalid training freeze",
    )
    for file in (
        "core/qa_factorial_das.py",
        "core/qa_prompt_das.py",
        "scripts/e44_factorial_das.py",
    ):
        require(
            driver.file_sha(CODE / file) == ident["implementation"]["files"][file],
            f"Original training source changed: {file}",
        )
    gen = torch.Generator(device="cpu").manual_seed(tc["seed"] * 1000 + layer)
    init = pd.unit(torch.randn(old["w"].numel(), generator=gen))
    require(
        pd.fingerprint(init.tolist()) == old["training"]["init_sha256"],
        "Initialization mismatch",
    )
    return old, frozen, source, path, item["sha256"]


def tokenizer_only(cfg):
    tok = AutoTokenizer.from_pretrained(
        cfg["path"],
        local_files_only=True,
        trust_remote_code=cfg.get("trust_remote_code", True),
    )
    register_extra_special_tokens(tok, cfg)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    b = object.__new__(ModelBundle)
    b.cfg, b.tokenizer = cfg, tok
    return b


def prepare(b, old, frozen, path):
    tc, ident = old["training_contract"], old["identity"]
    orig = driver.family_spec("E", "E2")
    spec = copy.deepcopy(orig)
    spec["cause"].extend(EXTRA)
    questions = frozen["questions"]
    require(
        len(questions) == 96
        and [q["pair_id"] for q in questions] == frozen["question_ids"],
        "Unexpected frozen question order or count",
    )
    tr, va = driver.split_train_val(questions, tc["val_n"], tc["split_seed"])
    for group, key in [(tr, "train"), (va, "val")]:
        require(
            [q["pair_id"] for q in group]
            == tc[key + "_ids"]
            == old["planned_" + key + "_ids"],
            "Frozen split drift",
        )
    built, skipped = driver.build_questions(
        b,
        spec,
        questions,
        frozen,
        ident["prompt_systems"],
        ident["user_template"],
        ident["max_target_tokens"],
    )
    require(not skipped and len(built) == 96, "Some Step B rows were skipped")
    train_ids = set(tc["train_ids"])
    fit = [q for q in built if q["pair_id"] in train_ids]
    val = [q for q in built if q["pair_id"] not in train_ids]
    require(
        len(fit) == 80 and len(val) == 16,
        "Step B requires 80 fit and 16 held-out questions",
    )
    args = SimpleNamespace(**tc, n_check=0, pair_ids=None)

    # Strip just the two added rows to reconstruct the complete original target hash.
    def strip_added(q):
        rows = q["rows"]
        require(
            len(rows) == 8
            and [r["kind"] for r in rows] == ["cause"] * 4 + ["isolate"] * 4,
            "Unexpected factorial layout",
        )
        return dict(q, rows=rows[:2] + rows[4:])

    baseline = driver.training_contract(
        args,
        orig,
        tc["layer"],
        list(map(strip_added, fit)),
        list(map(strip_added, val)),
        frozen,
        path,
    )
    require(
        baseline == tc, "Old training targets, IDs or configuration did not reproduce"
    )
    contract = driver.training_contract(args, spec, tc["layer"], fit, val, frozen, path)
    require(
        {k for k in tc if tc[k] != contract[k]} == {"rows", "targets_sha256"},
        "Unexpected contract changes",
    )
    require(
        contract["rows"]
        == dict(tc["rows"], cause=tc["rows"]["cause"] + [list(r) for r in EXTRA]),
        "Unexpected isolate or dosage reference changes",
    )
    return spec, built, fit, val, contract


def heldout(bundle, layer, items, w, kw):
    groups = {"conf": [], "caut": [], "isolate": []}
    for q in items:
        losses, _ = fd.rows_loss(
            bundle, layer, q["rows"], w=w.to(bundle.device), grad=False, **kw
        )
        for k, rows in zip(groups, [losses[:2], losses[2:4], losses[4:]], strict=True):
            groups[k].append(float(rows.mean()))
    return {k: sum(v) / len(v) for k, v in groups.items()}


def train(bundle, old, prepared, smoke):
    spec, built, fit, val, contract = prepared
    if smoke:
        fit, val = fit[:3], val[:1]
        built = fit + val
    layer = old["layer"]
    refs = {}
    bs = old["identity"]["batch_size"]
    for name in spec["prompts"]:
        parts = fd.reference_logprobs(bundle, [q["refs"][name] for q in built], bs)
        refs.update(
            {(q["pair_id"], name): p for q, p in zip(built, parts, strict=True)}
        )
    states = driver.attach_layer(bundle, built, spec, layer, bs, refs)
    fit_ids = {q["pair_id"] for q in fit}
    ix = [i for i, q in enumerate(built) if q["pair_id"] in fit_ids]
    require(len(ix) == len(fit), "Incorrect fit size for dosage")
    plus, minus = states["conf_E2"][ix], states["conf"][ix]
    kw = {k: contract[k] for k in ("positions", "loss")}
    epochs = 1 if smoke else contract["epochs"]
    w, info = fd.train_direction(
        bundle,
        layer,
        fit,
        epochs=epochs,
        lr=contract["lr"],
        clip=contract["clip"],
        seed=contract["seed"],
        init=None,
        val_questions=val,
        log=log,
        **kw,
    )
    require(
        info["init_sha256"] == old["training"]["init_sha256"]
        and len(info["history"]) == epochs
        and info["n_questions"] == len(fit)
        and info["n_val_questions"] == len(val),
        "Unexpected optimization configuration",
    )
    # The sign and unit use the original conf pair only, now projected on the new axis.
    raw_gap = fd.difference_stats(plus, minus, w)["mean"]
    if raw_gap < 0:
        w = -w
    gap = abs(raw_gap)
    require(
        math.isfinite(gap) and gap > 0 and abs(float(w.norm()) - 1) < 1.0e-5,
        "Invalid E estimate",
    )
    metrics = {
        "train_questions": len(fit),
        "heldout_questions": len(val),
        "steps": epochs * len(fit),
        "cause_rows_per_question": 4,
        "isolate_rows_per_question": 4,
        "train_seconds": info["seconds"],
        "old_gap": float(old["gap"]),
        "gap": gap,
        "replayed_old_gap": fd.difference_stats(plus, minus, old["w"])["mean"],
        "gap_caut": fd.difference_stats(states["caut_E2"][ix], states["caut"][ix], w)[
            "mean"
        ],
        "cos_old_new": float(old["w"] @ w),
        "init_sha256": info["init_sha256"],
        "val_old": heldout(bundle, layer, val, old["w"], kw),
        "val_new": heldout(bundle, layer, val, w, kw),
        "history": info["history"],
    }
    json.dumps(metrics, allow_nan=False)
    return w, gap, metrics


def restore(dst, model, old_sha, contract):
    saved = torch.load(dst, weights_only=True, map_location="cpu")
    require(
        saved["protocol"] == PROTOCOL
        and saved["model"] == model
        and saved["parent_sha256"] == old_sha
        and saved["training_contract"] == contract
        and saved["layer"] == contract["layer"]
        and saved["metrics"]["steps"] == 800
        and saved["gap"] == saved["metrics"]["gap"],
        "Mismatched or incomplete existing checkpoint",
    )
    w = saved["w"]
    require(
        w.ndim == 1
        and abs(float(w.norm()) - 1) < 1.0e-5
        and saved["gap"] > 0
        and pd.fingerprint(w.tolist()) == saved["w_sha256"],
        "Bad checkpoint",
    )
    summary = dict(
        saved["metrics"],
        model=model,
        layer=saved["layer"],
        protocol=PROTOCOL,
        parent_sha256=old_sha,
        checkpoint_sha256=driver.file_sha(dst),
        targets_sha256=contract["targets_sha256"],
        steps_per_epoch=len(contract["train_ids"]),
    )
    out = dst.with_name("train_summary.json")
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)
    log(
        {
            "model": model,
            "layer": saved["layer"],
            "steps": summary["steps"],
            "gap": saved["gap"],
            "checkpoint_sha256": summary["checkpoint_sha256"],
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--inspect", action="store_true")
    group.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    old, frozen, source, parent, old_sha = load_sources(args.model)
    cfg = old["identity"]["model_config"]
    torch.manual_seed(old["training_contract"]["seed"])
    dst = args.out.resolve() / args.model / "E_retrained.pt"
    if args.inspect or (dst.exists() and not args.smoke):
        *_, contract = prepare(tokenizer_only(cfg), old, frozen, source)
        if args.inspect:
            log(
                {
                    "model": args.model,
                    "layer": old["layer"],
                    "train": 80,
                    "heldout": 16,
                    "steps": 800,
                    "init_sha256": old["training"]["init_sha256"],
                    "old_targets_sha256": old["training_contract"]["targets_sha256"],
                    "targets_sha256": contract["targets_sha256"],
                    "added": EXTRA,
                }
            )
            return
        restore(dst, args.model, old_sha, contract)
        return
    bundle = load_model(cfg)
    require(
        bundle.hidden_size == old["w"].numel()
        and bundle.num_layers == cfg["num_layers"]
        and pd.turn_terminator_ids(bundle) == old["identity"]["eot_ids"],
        "Loaded model differs from source",
    )
    prepared = prepare(bundle, old, frozen, source)
    contract = prepared[-1]
    with fp32_output_projection(bundle, enabled=True):
        w, gap, metrics = train(bundle, old, prepared, args.smoke)
    if args.smoke:
        log({"smoke": True, "model": args.model, "metrics": metrics})
        return
    require(
        driver.file_sha(source) == contract["frozen_file_sha256"]
        and driver.file_sha(parent) == old_sha,
        "Input archive changed",
    )
    dst.parent.mkdir(exist_ok=True, parents=True)
    tmp = dst.with_suffix(".pt.tmp")
    payload = {
        "protocol": PROTOCOL,
        "model": args.model,
        "family": "E",
        "e_on": "E2",
        "layer": old["layer"],
        "w": w,
        "gap": gap,
        "w_sha256": pd.fingerprint(w.tolist()),
        "parent_sha256": old_sha,
        "training_contract": contract,
        "metrics": metrics,
    }
    torch.save(payload, tmp)
    tmp.replace(dst)
    restore(dst, args.model, old_sha, contract)


if __name__ == "__main__":
    main()
