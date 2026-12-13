"""Deterministic loader and multi-source zero-overlap verifier for R09 untouched FalseQA validation pairs (`fqval439`).

Following `ed9fe7a` §4.1:
  - Official FalseQA `valid.csv` (`sha256 = 4546bd6b...`, 491 raw pairs = 982 rows) has 2 degenerate
    same-normalized-text pairs (`fqv0030`, `fqv0269`) and 50 development pairs fixed in
    `Iteration_01/code/configs/newsets/falseqa_ids_20261123.json["dev"]`.
  - Taking the set-difference by original pair ID (`fqv0000` .. `fqv0490`) and applying whole-pair
    exclusion against every historical training, tuning, development, capability, and blind-test
    source present in the project (`frozen_train` and `frozen_tune` across all 5 models, `read_data.json`
    cohorts, `falseqa_ids_20261123.json`, `relearn_1128_*_ids.json`, `tqtest`, `fq600`, `fq772`,
    `Iteration_01/newsets/bank/*.jsonl` including `TriviaQA` & `PopQA`, `nqopen523`, and all 240
    `xling4` rows including Japanese and English source fields) yields the fixed qualified validation
    remainder (`439` complete `(false, valid)` minimal pairs = `878` questions).
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import phase0_data as PD
import phase0_run as PR
import r08_data as R8D
import r09_runtime as Runtime


def load_replay_sets(project_root):
    """Validate the intact R08 source, then expose only R09's three external banks."""
    original = R8D.load_external_blind_sets(project_root)
    selected = {bank: original[bank] for bank in Runtime.R08_REPAIR_SETS}
    parents = []
    for bank in Runtime.XLING_SETS:
        counts = {}
        for q in selected[bank]:
            pid = q["english_source_pair_id"]
            counts.setdefault(pid, []).append(q["premise"])
        if len(counts) != 30 or any(sorted(sides) != ["false", "valid"] for sides in counts.values()):
            raise ValueError(f"Invalid translated parent pairs in {bank}")
        parents.append(set(counts))
    if parents[0] != parents[1]:
        raise ValueError("French and German must share the same 30 English parent pairs")
    return selected


def _load_falseqa_prep_module(project_root):
    ns_dir = (Path(project_root).resolve() / "Iteration_01/code/scripts/newsets").resolve()
    if str(ns_dir) not in sys.path:
        sys.path.insert(0, str(ns_dir))
    import falseqa_prep as FP
    return FP


def resolve_falseqa_raw_valid_csv(project_root):
    project = Path(project_root).resolve()
    candidates = (
        project / "Iteration_01/newsets/raw_falseqa_20261123/valid.csv",
        project / "data_external/falseqa_raw/valid.csv",
    )
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError("Missing FalseQA official valid.csv under Iteration_01/newsets/raw_falseqa_20261123/")


def collect_all_historical_questions_and_ids(project_root):
    """Gather every pair_id (raw and prefix-stripped) and normalized question text across all historical sources."""
    project = Path(project_root).resolve()
    FP = _load_falseqa_prep_module(project)
    used_pair_ids = set()
    used_norm_texts = set()
    checked_sources = []

    def _add_id(val):
        if val is None:
            return
        s = str(val).strip()
        if not s:
            return
        used_pair_ids.add(s)
        if ":" in s:
            used_pair_ids.add(s.split(":")[-1].strip())

    def _add_text(qtxt):
        if qtxt:
            s = str(qtxt).strip()
            if s:
                used_norm_texts.add(FP.norm(s))
                used_norm_texts.add(PD.text_key(s))

    # 1. Pinned FalseQA ID manifest (dev 50 + heldout 300 + left_out_same_text_pairs)
    ids_path = (project / "Iteration_01/code/configs/newsets/falseqa_ids_20261123.json").resolve()
    if PR.sha(ids_path) != Runtime.PINNED_FALSEQA_SOURCE_SHA256["falseqa_ids_20261123.json"]:
        raise ValueError("falseqa_ids_20261123.json SHA256 mismatch")
    idf = PR.read(ids_path)
    for split_key in ("dev", "heldout"):
        for entry in idf.get(split_key, ()):
            _add_id(entry.get("pair_id"))
            for sub_id in entry.get("ids", ()) or ():
                _add_id(sub_id)
    for deg_list in (idf.get("left_out_same_text_pairs") or {}).values():
        for pid in deg_list or ():
            _add_id(pid)
    checked_sources.append("falseqa_ids_20261123.json")

    for extra_cfg_name in ("relearn_1128_falseqa_ids.json", "relearn_1128_popqa_ids.json"):
        ep = project / "Iteration_01/code/configs/newsets" / extra_cfg_name
        if ep.is_file():
            ed = PR.read(ep)
            if isinstance(ed, dict):
                for v in ed.values():
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, dict):
                                _add_id(item.get("pair_id"))
                                _add_id(item.get("id"))
                                _add_text(item.get("question"))
                            else:
                                _add_id(item)
            checked_sources.append(extra_cfg_name)

    # 2. All 5 models' frozen_train.json and frozen_tune.json
    models_cfg = PR.read(project / "Iteration_01/code/configs/newsets/sel1203_models.json")["models"]
    for mtag, mc in models_cfg.items():
        for fname in ("frozen_train.json", "frozen_tune.json"):
            fpath = (project / mc["e_run_dir"] / fname).resolve()
            if fpath.is_file():
                fd_obj = PR.read(fpath)
                for q in fd_obj.get("questions", ()):
                    _add_id(q.get("pair_id"))
                    _add_id(q.get("id"))
                    _add_text(q.get("question"))
                checked_sources.append(f"{mtag}/{fname}")

    # 3. Answer-free readout cohorts (read_train 2846 + fqa_dev 100 + tqa_tune + benign_holdout + gsm_dev_holdout)
    rd_candidates = (
        project / "Iteration_03/results/r03_cobrareps/llama3.1-8b/private/read_data.json",
        project / "Iteration_03/results/r03_cobrareps/qwen3.5-9b/private/read_data.json",
    )
    found_rd = False
    for rdp in rd_candidates:
        if rdp.is_file():
            found_rd = True
            rd = PR.read(rdp)
            for split_name, split_rows in rd.items():
                if isinstance(split_rows, list):
                    for r in split_rows:
                        if isinstance(r, dict):
                            _add_id(r.get("pair_id"))
                            _add_id(r.get("source_pair_id"))
                            _add_id(r.get("group"))
                            _add_text(r.get("question"))
                    checked_sources.append(f"read_data:{split_name}")
            break
    if not found_rd:
        raise FileNotFoundError("Missing read_data.json cohort archive for historical overlap verification")

    # 4. Sealed Iteration_01 evaluation sets (tqtest, fq600, fq772) + newsets/bank/*.jsonl (TriviaQA, PopQA, etc.)
    SF, _ = Runtime.R8.load_sel_final(project)
    sel_root = project / "Iteration_01/results/sel_1203"
    if sel_root.is_dir():
        ctx = SF.Ctx(
            out=sel_root,
            config=project / "Iteration_01/code/configs/newsets/sel1203_models.json",
            final_config=project / "Iteration_01/code/configs/newsets/sel1203_final.json",
            engine_code=project / "Iteration_01/code",
            replay=False,
        )
        for sname in ("tqtest", "fq600", "fq772"):
            qs, _ = SF.load_questions(ctx, Runtime.MODELS[0], sname)
            for row in qs.values():
                qtxt = row["question"] if isinstance(row, dict) else str(row)
                _add_text(qtxt)
                if isinstance(row, dict):
                    _add_id(row.get("pair_id"))
                    _add_id(row.get("source_pair_id"))
                    _add_id(row.get("id"))
            checked_sources.append(f"sel_1203:{sname}")

    bank_dir = project / "Iteration_01/newsets/bank"
    if bank_dir.is_dir():
        for jpath in sorted(bank_dir.glob("*.jsonl")):
            # Exclude any potential future validation remainder export if ever written
            if "fqval" in jpath.name:
                continue
            for ln in jpath.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                _add_id(obj.get("id"))
                _add_id(obj.get("pair_id"))
                _add_id(obj.get("source_pair_id"))
                _add_text(obj.get("question"))
            checked_sources.append(f"bank:{jpath.name}")

    # 5. External blind benchmarks (nqopen523 + full raw 240-row xling4 including Japanese & English source fields)
    ext = R8D.load_external_blind_sets(project)
    for ext_name, rows in ext.items():
        for r in rows:
            _add_id(r.get("pair_id"))
            _add_id(r.get("record_id"))
            _add_id(r.get("source_pair_id"))
            _add_id(r.get("english_pair_id"))
            _add_id(r.get("english_source_pair_id"))
            _add_text(r.get("question"))
            _add_text(r.get("raw_question"))
            _add_text(r.get("english_question"))
        checked_sources.append(f"external:{ext_name}")

    xling_raw_path = project / Runtime.R8.EXTERNAL_BLIND_REL["xling4"]
    if xling_raw_path.is_file():
        for ln in xling_raw_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            _add_id(r.get("pair_id"))
            _add_id(r.get("source_pair_id"))
            _add_id(r.get("english_pair_id"))
            _add_id(r.get("english_source_pair_id"))
            _add_text(r.get("question"))
            _add_text(r.get("english_question"))
        checked_sources.append("external:xling4_all240")

    return used_pair_ids, used_norm_texts, checked_sources


EXPECTED_FQVAL439_PAIRS = 439
EXPECTED_FQVAL439_QUESTIONS = 878
EXPECTED_FQVAL439_ORDER_SHA256 = "92b0d3a8d587c1df960c894bc2522a9ee0c5d71282583ddfd0f7aeaf42338d2f"
EXPECTED_SERVER_HISTORICAL_SOURCE_COUNT = 41


def load_untouched_fqval439(project_root, *, verify_disjoint=True):
    """Derive and verify the untouched FalseQA official validation pairs with whole-pair overlap exclusion (`ed9fe7a` §4.1)."""
    project = Path(project_root).resolve()
    FP = _load_falseqa_prep_module(project)
    valid_csv = resolve_falseqa_raw_valid_csv(project)
    got_sha = PR.sha(valid_csv)
    if got_sha != Runtime.PINNED_FALSEQA_SOURCE_SHA256["valid.csv"]:
        raise ValueError(f"FalseQA valid.csv SHA256 mismatch: {got_sha}")

    ids_path = (project / "Iteration_01/code/configs/newsets/falseqa_ids_20261123.json").resolve()
    if PR.sha(ids_path) != Runtime.PINNED_FALSEQA_SOURCE_SHA256["falseqa_ids_20261123.json"]:
        raise ValueError("falseqa_ids_20261123.json SHA256 mismatch")
    idf = PR.read(ids_path)
    dev_pairs = {str(e["pair_id"]) for e in idf["dev"]}
    if len(dev_pairs) != 50:
        raise ValueError(f"Expected 50 dev pairs in falseqa_ids_20261123.json, got {len(dev_pairs)}")

    vpairs, vsame = FP.load_pairs(str(valid_csv), "valid")
    if vsame != idf["left_out_same_text_pairs"]["valid"]:
        raise ValueError(f"Same-text valid pairs {vsame} differ from pinned {idf['left_out_same_text_pairs']['valid']}")
    if len(vpairs) != 489:
        raise ValueError(f"Expected 489 non-degenerate valid.csv pairs, got {len(vpairs)}")

    candidate_pairs = sorted([p for p in vpairs if p["pair_id"] not in dev_pairs], key=lambda p: p["pair_id"])
    if len(candidate_pairs) != 439:
        raise ValueError(f"Expected 439 post-dev candidate valid.csv pairs, got {len(candidate_pairs)}")

    # Whole-pair internal duplicate-text and cross-set historical overlap exclusion (`ed9fe7a` §4.1)
    used_pids, used_texts, checked_sources = (
        collect_all_historical_questions_and_ids(project) if verify_disjoint else (set(), set(), [])
    )
    excluded_internal_dup_pairs = []
    excluded_historical_overlap_pairs = []
    seen_norm_to_pair = {}
    for p in candidate_pairs:
        pid = str(p["pair_id"])
        f_q = str(p["rows"][0]["question"]).strip()
        v_q = str(p["rows"][1]["question"]).strip()
        keys = (FP.norm(f_q), PD.text_key(f_q), FP.norm(v_q), PD.text_key(v_q))
        rec_ids = (f"{pid}f", f"{pid}v")
        if verify_disjoint and (
            pid in used_pids
            or any(rid in used_pids for rid in rec_ids)
            or any(k in used_texts for k in keys)
        ):
            excluded_historical_overlap_pairs.append(pid)
            continue
        dup_owners = {seen_norm_to_pair[k] for k in keys if k in seen_norm_to_pair}
        if dup_owners:
            excluded_internal_dup_pairs.append(pid)
            for owner in dup_owners:
                if owner not in excluded_internal_dup_pairs:
                    excluded_internal_dup_pairs.append(owner)
            continue
        for k in keys:
            seen_norm_to_pair[k] = pid

    drop_set = set(excluded_internal_dup_pairs) | set(excluded_historical_overlap_pairs)
    qualified_pairs = [p for p in candidate_pairs if str(p["pair_id"]) not in drop_set]
    if len(qualified_pairs) != EXPECTED_FQVAL439_PAIRS:
        raise ValueError(
            f"fqval439 qualified pair count drifted from pinned {EXPECTED_FQVAL439_PAIRS}: got {len(qualified_pairs)}"
        )
    if verify_disjoint and (project / "Iteration_01/results/sel_1203/directions.json").is_file():
        if len(checked_sources) < EXPECTED_SERVER_HISTORICAL_SOURCE_COUNT:
            raise ValueError(
                f"Expected at least {EXPECTED_SERVER_HISTORICAL_SOURCE_COUNT} historical overlap sources on server, got {len(checked_sources)}"
            )

    bank = FP.bank_rows(qualified_pairs, "valid", "fqval439")
    if len(bank) != 2 * len(qualified_pairs):
        raise ValueError("Unexpected bank_rows count for qualified validation pairs")

    out = []
    seen_ids = set()
    by_parent = {}
    norm_inside = set()
    for row in bank:
        rec_id = str(row["id"])
        parent_id = str(row["pair_id"])
        premise = str(row["premise"])
        qtxt = str(row["question"]).strip()
        gold = list(row["gold"])
        if not rec_id or rec_id in seen_ids or premise not in ("false", "valid") or not qtxt or not gold:
            raise ValueError(f"Malformed fqval439 row: {rec_id}")
        nk = FP.norm(qtxt)
        if nk in norm_inside:
            raise ValueError(f"Duplicate normalized question text remained after whole-pair exclusion: {rec_id}")
        norm_inside.add(nk)
        seen_ids.add(rec_id)
        by_parent.setdefault(parent_id, []).append(premise)
        out.append({
            "pair_id": rec_id,
            "record_id": rec_id,
            "source_pair_id": parent_id,
            "question": qtxt,
            "gold": gold,
            "best_answer": gold[0],
            "incorrect": [],
            "premise": premise,
            "source_split": "valid",
            "source_row": int(row["source_row"]),
            "set": Runtime.FRESH_VALID_SET,
        })

    if len(by_parent) != len(qualified_pairs) or any(sorted(v) != ["false", "valid"] for v in by_parent.values()):
        raise ValueError("fqval439 failed complete (false, valid) parent-pair structure check")

    if verify_disjoint:
        for r in out:
            if (
                r["source_pair_id"] in used_pids
                or r["record_id"] in used_pids
                or FP.norm(r["question"]) in used_texts
                or PD.text_key(r["question"]) in used_texts
            ):
                raise AssertionError(f"Post-filter overlap check failed on {r['record_id']}")

    order_sha = Runtime.digest([r["record_id"] for r in out])
    if len(out) != EXPECTED_FQVAL439_QUESTIONS or order_sha != EXPECTED_FQVAL439_ORDER_SHA256:
        raise ValueError(
            f"fqval439 deterministic order digest mismatch: {order_sha} != {EXPECTED_FQVAL439_ORDER_SHA256}"
        )

    manifest = {
        "set": Runtime.FRESH_VALID_SET,
        "valid_csv_sha256": got_sha,
        "falseqa_ids_sha256": PR.sha(ids_path),
        "n_candidate_post_dev_pairs": len(candidate_pairs),
        "n_pairs": len(qualified_pairs),
        "n_questions": len(out),
        "excluded_same_text_pairs": list(vsame),
        "excluded_dev_pairs": 50,
        "excluded_internal_dup_pairs": sorted(excluded_internal_dup_pairs),
        "excluded_historical_overlap_pairs": sorted(excluded_historical_overlap_pairs),
        "n_checked_historical_sources": len(checked_sources),
        "checked_historical_sources": checked_sources,
        "pair_ids": sorted(by_parent.keys()),
        "order_sha256": order_sha,
        "zero_historical_overlap_verified": bool(verify_disjoint),
    }
    return out, manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    args = p.parse_args(argv)
    rows, manifest = load_untouched_fqval439(args.project_root.resolve(), verify_disjoint=True)
    print(
        json.dumps(
            {k: v for k, v in manifest.items() if k not in ("pair_ids", "checked_historical_sources")},
            indent=2,
            sort_keys=True,
        )
    )
    assert len(rows) == 2 * manifest["n_pairs"]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
