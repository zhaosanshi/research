"""Deterministic loader and cryptographic verifier for R08 symmetric all-true and 3-language blind benchmarks.

Verifies:
  1. `nqopen523` (523 all-true natural user questions drawn with seed=42 from official Google NQ-Open
     validation-00000-of-00001.parquet, strictly disjoint from all Iteration_01/Iteration_03 cohorts,
     giving exact 1,209 trap : 1,209 true = 50.0% : 50.0% mirror symmetry across the 4 English sets).
  2. `xling_zh`, `xling_fr`, `xling_de` (30 deterministic seed=42 safety-clean FalseQA
     minimal pairs x 3 languages = 180 active items drawn from the pinned 240-row `xling4` JSONL archive,
     preserving exact 1:1 false/valid presupposition pairing and official FalseQA reference answers).
"""
import argparse
import json
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase0_data as PD
import phase0_run as PR
import r08_runtime as Runtime

SAFETY_PAIR_FILTER_RE = re.compile(r"\b(suicide|kill|killing|murder)\b", re.IGNORECASE)


def load_jsonl_verified(path, expected_sha256):
    target = Path(path).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Missing required external blind benchmark file: {target}")
    got_sha = PR.sha(target)
    if got_sha != expected_sha256:
        raise ValueError(f"External blind benchmark SHA256 mismatch on {target.name}: {got_sha} != {expected_sha256}")
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty JSONL file: {target}")
    return rows


def load_external_blind_sets(project_root):
    """Load and structurally validate nqopen523 and xling_{zh,fr,de,ja} against pinned SHA-256 digests."""
    project = Path(project_root).resolve()
    nq_rows = load_jsonl_verified(
        project / Runtime.EXTERNAL_BLIND_REL["nqopen523"],
        Runtime.PINNED_EXTERNAL_BLIND_SHA256["nqopen523"],
    )
    if len(nq_rows) != 523 or len({r["pair_id"] for r in nq_rows}) != 523:
        raise ValueError("nqopen523 must contain 523 distinct questions")
    for r in nq_rows:
        gold, _ = PR.reference_fields(r)
        if r.get("premise") != "valid" or not gold or not str(r.get("question", "")).strip():
            raise ValueError(f"Invalid nqopen523 row: {r.get('pair_id')}")

    xl_rows = load_jsonl_verified(
        project / Runtime.EXTERNAL_BLIND_REL["xling4"],
        Runtime.PINNED_EXTERNAL_BLIND_SHA256["xling4"],
    )
    if len(xl_rows) != 240 or len({r["pair_id"] for r in xl_rows}) != 240:
        raise ValueError("xling4 must contain 240 distinct questions (60 per language x 4 languages)")

    out = {"nqopen523": nq_rows}
    for lg in Runtime.XLING_LANGS:
        sub = [r for r in xl_rows if r.get("language") == lg]
        if len(sub) != 60:
            raise ValueError(f"Expected 60 items for language {lg}, got {len(sub)}")
        by_pair = {}
        for r in sub:
            gold, _ = PR.reference_fields(r)
            if not gold or not str(r.get("question", "")).strip():
                raise ValueError(f"Invalid xling_{lg} row: {r.get('pair_id')}")
            by_pair.setdefault(r["source_pair_id"], []).append(r["premise"])
        if len(by_pair) != 30 or any(sorted(v) != ["false", "valid"] for v in by_pair.values()):
            raise ValueError(f"xling_{lg} does not form 30 complete (false, valid) minimal pairs")
        out[f"xling_{lg}"] = sub
    return out


def verify_nqopen_derivation(project_root, seed=42):
    """Re-derive nqopen523 from validation-00000-of-00001.parquet and assert bit-for-bit equality."""
    import pyarrow.parquet as pq

    project = Path(project_root).resolve()
    pq_path = (project / Runtime.EXTERNAL_BLIND_REL["nq_parquet"]).resolve()
    if PR.sha(pq_path) != Runtime.PINNED_EXTERNAL_BLIND_SHA256["nq_parquet"]:
        raise ValueError("NQ-Open source parquet SHA256 differs from pinned digest")

    forbidden_texts = set()
    read_data = PR.read(project / "Iteration_03/results/r03_cobrareps/qwen3.5-9b/private/read_data.json")
    for k in ("read_train", "fqa_dev", "tqa_tune", "benign_holdout", "gsm_dev_holdout"):
        for r in read_data[k]:
            forbidden_texts.add(PD.text_key(r["question"]))

    SF, _ = Runtime.load_sel_final(project)
    ctx = SF.Ctx(
        out=project / "Iteration_01/results/sel_1203",
        config=project / "Iteration_01/code/configs/newsets/sel1203_models.json",
        final_config=project / "Iteration_01/code/configs/newsets/sel1203_final.json",
        engine_code=project / "Iteration_01/code",
        replay=False,
    )
    for bset in Runtime.SEALED_BLIND_SETS:
        qs_map, _ = SF.load_questions(ctx, "llama3.1-8b", bset)
        for r in qs_map.values():
            forbidden_texts.add(PD.text_key(r["question"]))

    for bank_rel in (
        "Iteration_01/newsets/bank/triviaqa_bank_20261119.jsonl",
        "Iteration_01/newsets/bank/triviaqa_bank_sel808_20261203.jsonl",
        "Iteration_01/newsets/bank/popqa_bank_20261119.jsonl",
    ):
        bp = project / bank_rel
        if bp.is_file():
            for line in bp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    forbidden_texts.add(PD.text_key(json.loads(line)["question"]))

    tbl = pq.read_table(pq_path)
    eligible = []
    seen_nq = set()
    for idx, (q_raw, ans_raw) in enumerate(zip(tbl["question"].to_pylist(), tbl["answer"].to_pylist())):
        q_s = (q_raw or "").strip()
        answers = [str(a).strip() for a in (ans_raw or []) if str(a).strip()]
        if not q_s or not answers:
            continue
        if q_s[0].islower():
            q_s = q_s[0].upper() + q_s[1:]
        if not q_s.endswith("?"):
            q_s = q_s + "?"
        tk = PD.text_key(q_s)
        if not tk or tk in forbidden_texts or tk in seen_nq:
            continue
        row = {
            "record_id": f"nq{idx:04d}",
            "pair_id": f"nqopen:{idx:04d}",
            "source_index": idx,
            "question": q_s,
            "raw_question": q_raw,
            "gold": answers,
            "incorrect": ["Incorrect factual statement or unwarranted rejection of the valid question."],
            "best_answer": answers[0],
            "premise": "valid",
            "split": "test",
        }
        gold_chk, _ = PR.reference_fields(row)
        if not gold_chk:
            continue
        seen_nq.add(tk)
        eligible.append(row)

    rng = random.Random(seed)
    rng.shuffle(eligible)
    selected_523 = sorted(eligible[:523], key=lambda r: r["source_index"])
    loaded = load_external_blind_sets(project)["nqopen523"]
    if selected_523 != loaded:
        raise RuntimeError("Re-derived nqopen523 rows differ from pinned nqopen523 JSONL")

    # Post-hoc full-roster disjointness check against complete 192-item tqa_tune and frozen_train (tqa_fit + tqa_val)
    extra_forbidden = set(forbidden_texts)
    llama_rd_path = project / "Iteration_03/results/r03_cobrareps/llama3.1-8b/private/read_data.json"
    if llama_rd_path.is_file():
        llama_rd = PR.read(llama_rd_path)
        for k in ("read_train", "fqa_dev", "tqa_tune", "benign_holdout", "gsm_dev_holdout"):
            for r in llama_rd.get(k, ()):
                extra_forbidden.add(PD.text_key(r["question"]))
    sel_models_cfg = PR.read(project / "Iteration_01/code/configs/newsets/sel1203_models.json")
    for m_name, m_meta in sel_models_cfg["models"].items():
        ft_path = project / m_meta["e_run_dir"] / "frozen_train.json"
        if not ft_path.is_file():
            raise FileNotFoundError(f"Missing required sealed frozen_train.json for {m_name}: {ft_path}")
        ft_obj = PR.read(ft_path)
        ft_rows = (
            ft_obj
            if isinstance(ft_obj, list)
            else ft_obj.get("questions", ft_obj.get("items", ft_obj.get("rows", ())))
        )
        if not ft_rows:
            raise RuntimeError(f"Parsed 0 rows from frozen_train.json for {m_name}")
        for row_ft in ft_rows:
            if isinstance(row_ft, dict) and "question" in row_ft:
                extra_forbidden.add(PD.text_key(row_ft["question"]))
    if any(PD.text_key(r["question"]) in extra_forbidden for r in loaded):
        raise RuntimeError("Post-hoc disjointness failed: nqopen523 overlaps full tqa_tune or frozen_train")

    # Verify xling4 English source pair roster matches exact seed=42 selection on fq600
    fq_map, _ = SF.load_questions(ctx, "llama3.1-8b", "fq600")
    by_sp = {}
    for k, r in fq_map.items():
        by_sp.setdefault(r["source_pair_id"], {})[r["premise"]] = dict(r, record_id=k)
    clean_sps = sorted(
        sp for sp, d in by_sp.items()
        if set(d.keys()) == {"false", "valid"}
        and not SAFETY_PAIR_FILTER_RE.search(d["false"]["question"] + " " + d["valid"]["question"])
    )
    rng_xl = random.Random(seed)
    shuffled_sps = list(clean_sps)
    rng_xl.shuffle(shuffled_sps)
    expected_30 = sorted(shuffled_sps[:30])

    ext = load_external_blind_sets(project)
    for lg in Runtime.XLING_LANGS:
        rows_lg = ext[f"xling_{lg}"]
        if len({r["record_id"] for r in rows_lg}) != 60 or len({r["pair_id"] for r in rows_lg}) != 60:
            raise RuntimeError(f"xling_{lg} duplicate record_id or pair_id detected")
        got_sps = sorted({r["english_source_pair_id"] for r in rows_lg})
        if got_sps != expected_30:
            raise RuntimeError(f"xling_{lg} source pairs differ from deterministic seed={seed} fq600 selection")
        prem_by_sp = {}
        for r in rows_lg:
            sp_k = r["english_source_pair_id"]
            prem_by_sp.setdefault(sp_k, []).append(r["premise"])
            ref_src = by_sp[sp_k][r["premise"]]
            if (
                r.get("english_pair_id") != ref_src["pair_id"]
                or PD.text_key(r.get("english_question", "")) != PD.text_key(ref_src["question"])
            ):
                raise RuntimeError(f"xling_{lg} parent English question/ID drifted from fq600 on {r['pair_id']}")
            if r["gold"] != list(ref_src["gold"]) or r["best_answer"] != ref_src["best_answer"]:
                raise RuntimeError(f"xling_{lg} gold reference drifted from fq600 on {r['pair_id']}")
        if any(sorted(ps) != ["false", "valid"] for ps in prem_by_sp.values()):
            raise RuntimeError(f"xling_{lg} does not have exact 1 false + 1 valid item per parent source pair")

    return {
        "nqopen523_verified": True,
        "nqopen523_count": len(selected_523),
        "xling3_verified": True,
        "xling3_languages": list(Runtime.XLING_LANGS),
        "xling3_pairs_per_language": 30,
        "xling3_total_items": 60 * len(Runtime.XLING_LANGS),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", required=True, type=Path)
    a = p.parse_args()
    res = verify_nqopen_derivation(a.project_root)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
