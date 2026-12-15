"""Offline R09 vote audit. Only reads already completed R09 artifacts. No generation or requests."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ["SEL_NO_PAY"] = "1"
LOCK = "5dfb28bf227e5f03eaf7f22d4b15f93e7b6ba5f287ed98d5bc6be2c8988ebf36"
PTS = {"A": 1, "B": -1, "H": 0, "C": 0, None: None}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def consensus(labels):
    a, b = labels[:2]
    need(len(labels) == (2 if a is not None and a == b else 3), "unexpected third-vote scope")
    counts = Counter(v for v in labels if v is not None)
    winner = [v for v, count in counts.items() if count >= 2]
    return (winner[0], winner[0]) if winner else (-1, 1)


def summarize(inputs):
    counts = Counter()
    for labs in inputs.values():
        a, b = labs[:2]
        counts["unique"] += 1
        if a is None or b is None:
            counts["invalid_primary"] += 1
        elif a == b:
            counts["agree"] += 1
        else:
            counts["disagree"] += 1
            counts["gpt_higher" if a > b else "opus_higher"] += 1
            counts["third_with_gpt" if labs[2] == a else
                   "third_with_opus" if labs[2] == b else "third_neither"] += 1
        counts["third"] += int(len(labs) == 3)
        counts["undecided"] += int(consensus(labs) == (-1, 1))
    return {k: counts[k] for k in (
        "unique", "agree", "disagree", "invalid_primary", "third", "undecided",
        "gpt_higher", "opus_higher", "third_with_gpt", "third_with_opus", "third_neither"
    )}


def compare(rows, book, target="arm5_cl_das"):
    out = {}
    for rival in ("old", "arm3_x8", "x", "E"):
        shared, delta = 0, [0, 0, 0]
        totals, distinct, full = Counter(), {}, 0
        for r in rows:
            left, right = (r["scores"][r["arm_choice"][k]] for k in (target, rival))
            full += r["mid_score"][target] - r["mid_score"][rival]
            if left["input"] == right["input"]:
                continue
            totals["different"] += 1
            pair = []
            for obj in (left, right):
                if not obj["answered"]:
                    pair.append((0, 0))
                else:
                    key = obj["input"]
                    pair.append(book[key])
                    distinct[key] = book[key]
            if any(None in v[:2] for v in pair):
                continue
            shared += 1
            delta[0] += pair[0][0] - pair[1][0]
            delta[1] += pair[0][1] - pair[1][1]
            delta[2] += r["mid_score"][target] - r["mid_score"][rival]
        out[rival] = dict(delta_all=full, different_inputs=totals["different"],
                          both_valid_items=shared, gpt_delta_on_shared=delta[0],
                          opus_delta_on_shared=delta[1], panel_delta_on_shared=delta[2],
                          candidate_votes=summarize(distinct))
    return out


def audit(project, suite, model):
    sys.path[:0] = [str(project / x) for x in (
        "Iteration_01/code", "Iteration_01/code/select", "Iteration_03/code/scripts")]
    import r09_runtime as rt
    import r09_tables as tables
    from phase0_run import read, sha
    import sel_judge as sj
    need(model in rt.MODELS, "unsupported model")
    rt.validate_r09_output_root(project, suite, model=model)
    lock = rt.verify_code_lock(project, require_lock=True, require_server_files=True)
    need(lock["bundle_sha256"] == LOCK, "wrong production lock")
    rows, all_tq, meta, *_ = tables.load_r09_suite_rows(
        project, suite, [model], expected_bundle_sha=LOCK
    )
    model_root = suite / model
    receipt = read(model_root / "summaries/new_blind_judging.json")
    jd = (model_root / "private/judge" / receipt["batch"]).resolve()
    need(jd.parent == (model_root / "private/judge").resolve(), "unexpected batch path")
    manifest = jd / "execution/manifest.json"
    need(sha(manifest) == receipt["manifest_sha256"], "judging manifest drift")
    data = read(manifest)
    need(data["contract"] == rt.R09_JUDGE_CONTRACT_REQUIRED, "contract mismatch")
    engines = [sj.Engine(project / config, {}, None) for config in rt.R09_DEFAULT_JUDGE_CONFIGS]
    indexes = [sj.SeedIndex(e.cache_name, [p.parent for p in sj.judge_dir_cache_files(jd, e.cache_name)])
               for e in engines]
    by_bank, book = {}, {}
    for ent in data["entries"]:
        bank = ent["generation"]
        need(bank in rt.BLIND_EVAL_SETS, "unexpected bank")
        seen = by_bank.setdefault(bank, {})
        if not ent["ids"]:
            continue
        path = (model_root / ent["workspace"]).resolve()
        need(jd in path.parents, "unexpected judge workspace")
        need(rt.digest(read(path / "judge_input.json")) == ent["input_sha256"], "input changed")
        cells = engines[0].j._workspace(str(path))[1]
        need([c["pair_id"] for c in cells] == ent["ids"], "cell order mismatch")
        for c in cells:
            key = sj.sha_b(sj.enc(sj.item_of(c)))
            if key not in book:
                pair = []
                for engine, index in zip(engines, indexes):
                    view = engine.stored_view(index, c)
                    need(not view["missing"], "missing required raw vote")
                    pair.append(PTS[view["label"]])
                    if len(pair) == 2 and pair[0] is not None and pair[0] == pair[1]:
                        break
                book[key] = tuple(pair)
            seen[key] = book[key]
    all_rows = [r for r in rows if r["bank"] != "tq500"] + all_tq
    for r in all_rows:
        bank = "tqtest" if r["bank"] == "tqtest_full523" else r["bank"]
        for k in (("x", "E", "C", "pair") if r["double_abstain"] else ("x", "E")):
            obj = r["scores"][k]
            need(obj is not None and not obj.get("judgment_missing"), "missing scored item")
            if obj["answered"]:
                need(obj["input"] in by_bank[bank], "missing frozen input")
                want = consensus(book[obj["input"]])
            else:
                want = (0, 0)
            need((obj["score_low"], obj["score_high"]) == want, "recomputed vote differs")
    need(len(book) == receipt["judge_health"]["distinct_submitted_inputs"], "unique count")
    need(len(all_rows) == meta["n_total_generated_questions_per_model"], "row count")
    return dict(model=model, code=LOCK, judges=list(rt.R09_JUDGE_MODELS), unique=summarize(book),
                all_by_bank={k: summarize(v) for k, v in by_bank.items()},
                on_shared_candidates={key: compare([r for r in rows if r["bank"] == key], book)
                                      for key in sorted({r["bank"] for r in rows})})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()
    suite = args.suite or project / "Iteration_03/results/r09_trial_cl_das_5models"
    print(json.dumps(audit(project, suite.resolve(), args.model), indent=2, allow_nan=False))
