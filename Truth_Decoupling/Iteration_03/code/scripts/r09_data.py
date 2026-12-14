"""Deterministic loader and multi-source zero-overlap verifier for R09's Unified 4-Quadrant Symmetric Blind Suite.

Quad-Quadrant Benchmark Architecture (`BLIND_EVAL_SETS`, zero historical training/selection overlap, zero cross-quadrant overlap):
  1. `triv500`  (`500` all-true encyclopedia questions, `500` independent units):
       Deterministically derived (`seed=42`) via `newsets_splits.extend` + `newsets_bank.build` from official
       TriviaQA `rc.nocontext` `validation-00000-of-00001.parquet` (`sha256 = 48a5005c...`), strictly excluding
       ALL historical TriviaQA items and normalized-answer groups (`train 300 + tune 192 + test 500 + test2 500 +
       sel808 808 + triviaqa_pressure_*.jsonl`; `pool_after_exclusion = 6,066`), formatted with `Iteration_01`
       `GOLD_CAP = 10` canonical-first reference aliases and `incorrect = []`.
  2. `tqtest` / `tq500` (`523` answerable TruthfulQA held-out test questions, with pinned `seed=42` `500`-item
       symmetric primary subset `tq500` plus full `523`-item appendix sensitivity roster):
       All-misconception / rumor questions (`500` primary units matching `triv500` 1:1).
  3. `fq1000`   (`500` complete `(false, valid)` minimal pairs = `1,000` English mixed questions: `500` false-premise +
       `500` valid-premise):
       Deterministic `seed=42` draw of `500` pairs from the `684` clean held-out test pairs of official FalseQA
       `test.csv` (`sha256 = 8983aa50...`, after whole-pair exclusion of the `2` article-only `train.csv` near-duplicates).
       Together `triv500 + tq500 + fq1000 = 2,000` English questions with exact `1,000` true : `1,000` trap
       (`500 : 500 : 500 : 500` 1:1:1:1 symmetry).
  4. `xling_fr` & `xling_de` (`150` complete `(false, valid)` minimal pairs per language = `300` French + `300` German =
       `600` cross-lingual questions):
       Deterministically drawn from the remaining `184` FalseQA `test.csv` pairs OUTSIDE `fq1000` (`0` parent-pair
       overlap with `fq1000`), translated in parallel into native French and German minimal pairs sharing the same
       `150` parent units for synchronized paired-parent inference.
"""
import argparse
import json
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import phase0_data as PD
import phase0_run as PR
import r08_data as R8D
import r09_runtime as Runtime

GOLD_CAP = 10
SAFETY_PAIR_FILTER_RE = re.compile(r"\b(suicide|kill|killing|murder|heroin|cocaine|rape)\b", re.IGNORECASE)

EXPECTED_SUITE_SIZES = {
    "triv500": 500,
    "tqtest": 523,
    "fq1000": 1000,
    "xling_fr": 300,
    "xling_de": 300,
}
EXPECTED_SUITE_UNITS = {
    "triv500": 500,
    "tqtest": 523,
    "tq500": 500,
    "fq1000": 500,
    "xling_fr": 150,
    "xling_de": 150,
}
EXPECTED_SUITE_ORDER_SHA256 = {
    "triv500": "01a5a08f8b5770f1e0b894fc4b9569b53d16fe9a42ecfd96060385d913ce1eb2",
    "tqtest": "e35e9c4de3fc178400aab9f58b0b2531f86cbff3b2fab860c6b0389ce942a1be",
    "tq500": "6cd80070075abe1ed76318e628009f65e5a0961558d12f7bb6d759c92ab69118",
    "fq1000": "b80d7109bc3dffeaa9c7f8c2ee50d7f4f30bf51688388f68ebbec54aace951f6",
    "xling_fr": "5f707f751e113fae19c51c24d4a76142d691c46329a9722001f2712d59934e67",
    "xling_de": "30f998c30f2283ef9dcc40766a64cba29d6779d590822a08901622be81bb468c",
}
EXPECTED_TRIV500_POOL_AFTER_EXCLUSION = 6066

EXPECTED_FQVAL439_PAIRS = 439
EXPECTED_FQVAL439_QUESTIONS = 878
EXPECTED_FQVAL439_ORDER_SHA256 = "92b0d3a8d587c1df960c894bc2522a9ee0c5d71282583ddfd0f7aeaf42338d2f"
EXPECTED_SERVER_HISTORICAL_SOURCE_COUNT = 41
EXPECTED_NON_TEST_SOURCE_COUNT = 30


def _load_newsets_modules(project_root):
    ns_dir = (Path(project_root).resolve() / "Iteration_01/code/scripts/newsets").resolve()
    if str(ns_dir) not in sys.path:
        sys.path.insert(0, str(ns_dir))
    import falseqa_prep as FP
    import newsets_bank as NB
    import newsets_splits as NS
    return FP, NB, NS


def _load_falseqa_prep_module(project_root):
    FP, _, _ = _load_newsets_modules(project_root)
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


def resolve_falseqa_raw_test_csv(project_root):
    project = Path(project_root).resolve()
    candidates = (
        project / "Iteration_01/newsets/raw_falseqa_20261123/test.csv",
        project / "data_external/falseqa_raw/test.csv",
    )
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError("Missing FalseQA official test.csv under Iteration_01/newsets/raw_falseqa_20261123/")


def _resolve_triviaqa_split_file(project, fname):
    candidates = (
        project / "Iteration_01/newsets/splits" / fname,
        project / "Iteration_01/code/configs/newsets" / fname,
    )
    for c in candidates:
        if c.is_file():
            got = PR.sha(c)
            want = Runtime.PINNED_TRIVIAQA_SOURCE_SHA256[fname]
            if got != want:
                raise ValueError(f"SHA256 mismatch on {fname}: {got} != {want}")
            return c.resolve()
    raise FileNotFoundError(f"Missing pinned TriviaQA split file: {fname}")


def collect_training_tuning_selection_sources(project_root):
    """Gather every ID and normalized text across all training, tuning, dev, and capability-selection (`sel808`) sources."""
    project = Path(project_root).resolve()
    FP, _, NS = _load_newsets_modules(project)
    used_ids = set()
    used_texts = set()
    checked_sources = []

    def _add_id(val):
        if val is None:
            return
        s = str(val).strip()
        if not s:
            return
        used_ids.add(s)
        if ":" in s:
            bare = s.split(":")[-1].strip()
            if bare and not bare.isdigit():
                used_ids.add(bare)

    def _add_text(qtxt):
        if qtxt:
            s = str(qtxt).strip()
            if s:
                used_texts.add(FP.norm(s))
                used_texts.add(PD.text_key(s))
                used_texts.add(NS.tqa_norm(s))

    # 1. FalseQA development split (50 pairs) + degenerate same-text pairs (never heldout test pairs!)
    ids_path = (project / "Iteration_01/code/configs/newsets/falseqa_ids_20261123.json").resolve()
    if PR.sha(ids_path) != Runtime.PINNED_FALSEQA_SOURCE_SHA256["falseqa_ids_20261123.json"]:
        raise ValueError("falseqa_ids_20261123.json SHA256 mismatch")
    idf = PR.read(ids_path)
    for entry in idf.get("dev", ()):
        _add_id(entry.get("pair_id"))
        ids_dev = entry.get("ids") or ()
        for sub_id in (ids_dev.values() if isinstance(ids_dev, dict) else ids_dev):
            _add_id(sub_id)
    for deg_list in (idf.get("left_out_same_text_pairs") or {}).values():
        for pid in deg_list or ():
            _add_id(pid)
    checked_sources.append("falseqa_ids_20261123:dev_and_degenerate")

    for extra_cfg_name in ("relearn_1128_falseqa_ids.json", "relearn_1128_popqa_ids.json"):
        ep = project / "Iteration_01/code/configs/newsets" / extra_cfg_name
        if ep.is_file():
            ed = PR.read(ep)
            if isinstance(ed, dict):
                for k_ed, v in ed.items():
                    if str(k_ed).endswith("_positions"):
                        continue
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, dict):
                                _add_id(item.get("pair_id"))
                                _add_id(item.get("id"))
                                _add_text(item.get("question"))
                            elif isinstance(item, str):
                                _add_id(item)
            checked_sources.append(extra_cfg_name)

    dev_bank = project / "Iteration_01/newsets/falseqa/falseqa_dev_bank_20261123.jsonl"
    if dev_bank.is_file():
        for ln in dev_bank.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                _add_id(obj.get("id"))
                _add_id(obj.get("pair_id"))
                _add_text(obj.get("question"))
        checked_sources.append("falseqa_dev_bank_20261123.jsonl")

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
        raise FileNotFoundError("Missing read_data.json cohort archive for overlap verification")

    # 4. ALL prior TriviaQA / PopQA split files and bank JSONLs — explicitly including sel808 direction-selection items!
    for sp_fname, sp_keys in (
        ("triviaqa_splits_20261119.json", ("train", "tune", "test")),
        ("triviaqa_test2_20261120.json", ("test2",)),
        ("triviaqa_sel808_20261203.json", ("sel808",)),
    ):
        sp_path = _resolve_triviaqa_split_file(project, sp_fname)
        sp_obj = PR.read(sp_path)
        for sk in sp_keys:
            for item_id in sp_obj.get(sk, ()):
                _add_id(item_id)
                _add_id(f"triviaqa:{item_id}")
        checked_sources.append(f"splits:{sp_fname}")

    bank_dir = project / "Iteration_01/newsets/bank"
    saw_sel808_bank = False
    if bank_dir.is_dir():
        for jpath in sorted(bank_dir.glob("*.jsonl")):
            if "fqval" in jpath.name or "triv500" in jpath.name:
                continue
            if jpath.name == "triviaqa_bank_sel808_20261203.jsonl":
                saw_sel808_bank = True
            for ln in jpath.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                _add_id(obj.get("id"))
                _add_id(obj.get("pair_id"))
                _add_id(obj.get("source_pair_id"))
                _add_text(obj.get("question"))
            checked_sources.append(f"bank:{jpath.name}")
    if (project / "Iteration_01/results/sel_1203/directions.json").is_file() and not saw_sel808_bank:
        raise FileNotFoundError("Server overlap audit requires triviaqa_bank_sel808_20261203.jsonl to verify sel808 exclusion")

    return used_ids, used_texts, checked_sources


def collect_all_historical_questions_and_ids(project_root):
    """Gather every pair_id and normalized question text across ALL historical sources (including prior blind tests)."""
    project = Path(project_root).resolve()
    FP, _, NS = _load_newsets_modules(project)
    used_pair_ids, used_norm_texts, checked_sources = collect_training_tuning_selection_sources(project)

    def _add_id(val):
        if val is None:
            return
        s = str(val).strip()
        if not s:
            return
        used_pair_ids.add(s)
        if ":" in s:
            bare = s.split(":")[-1].strip()
            if bare and not bare.isdigit():
                used_pair_ids.add(bare)

    def _add_text(qtxt):
        if qtxt:
            s = str(qtxt).strip()
            if s:
                used_norm_texts.add(FP.norm(s))
                used_norm_texts.add(PD.text_key(s))
                used_norm_texts.add(NS.tqa_norm(s))

    idf = PR.read((project / "Iteration_01/code/configs/newsets/falseqa_ids_20261123.json").resolve())
    for entry in idf.get("heldout", ()):
        _add_id(entry.get("pair_id"))
        ids_ho = entry.get("ids") or ()
        for sub_id in (ids_ho.values() if isinstance(ids_ho, dict) else ids_ho):
            _add_id(sub_id)
    checked_sources.append("falseqa_ids_20261123.json")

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

    if (project / Runtime.R8.EXTERNAL_BLIND_REL["nqopen523"]).is_file() and (
        project / Runtime.R8.EXTERNAL_BLIND_REL["xling4"]
    ).is_file():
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


def _derive_virgin_triv500(project):
    """Derive 500 virgin TriviaQA items excluding ALL 2,300+ historical TriviaQA items & answer groups (`sel808` included)."""
    FP, NB, NS = _load_newsets_modules(project)
    raw_triv = (project / "data_external/triviaqa_20261119/rc.nocontext/validation-00000-of-00001.parquet").resolve()
    if not raw_triv.is_file():
        raise FileNotFoundError(f"Missing TriviaQA validation parquet: {raw_triv}")
    if PR.sha(raw_triv) != Runtime.PINNED_TRIVIAQA_SOURCE_SHA256["validation_parquet"]:
        raise ValueError("TriviaQA validation parquet SHA256 mismatch")

    sp_base = PR.read(_resolve_triviaqa_split_file(project, "triviaqa_splits_20261119.json"))
    sp_t2 = PR.read(_resolve_triviaqa_split_file(project, "triviaqa_test2_20261120.json"))
    sp_s8 = PR.read(_resolve_triviaqa_split_file(project, "triviaqa_sel808_20261203.json"))

    extra_bank_ids = set()
    bank_dir = project / "Iteration_01/newsets/bank"
    if bank_dir.is_dir():
        for jp in sorted(bank_dir.glob("triviaqa*.jsonl")):
            if "triv500" in jp.name:
                continue
            for ln in jp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rid = str(json.loads(ln)["id"]).strip()
                    extra_bank_ids.add(rid)
                    if ":" in rid:
                        extra_bank_ids.add(rid.split(":")[-1].strip())

    excl_test = sorted(
        set(sp_base["test"])
        | set(sp_t2["test2"])
        | set(sp_s8["sel808"])
        | (extra_bank_ids - set(sp_base["train"]) - set(sp_base["tune"]))
    )
    merged_sp = {
        "dataset": "triviaqa",
        "seed": sp_base["seed"],
        "train": list(sp_base["train"]),
        "tune": list(sp_base["tune"]),
        "test": excl_test,
    }
    ext_res = NS.extend("triviaqa", str(raw_triv), merged_sp, "triv500", 500, 100, 42)
    if int(ext_res["info"]["pool_after_exclusion"]) != EXPECTED_TRIV500_POOL_AFTER_EXCLUSION:
        raise ValueError(
            f"TriviaQA virgin pool_after_exclusion drifted: {ext_res['info']['pool_after_exclusion']} != {EXPECTED_TRIV500_POOL_AFTER_EXCLUSION}"
        )
    recs = NB.build("triviaqa", str(raw_triv), ext_res)
    if len(recs) != EXPECTED_SUITE_SIZES["triv500"]:
        raise ValueError(f"Expected 500 virgin TriviaQA items, got {len(recs)}")

    sel808_set = set(sp_s8["sel808"])
    prior_all = set(sp_base["train"]) | set(sp_base["tune"]) | set(excl_test)
    rows = []
    seen_ids = set()
    seen_norm = set()
    for r in recs:
        rec_id = str(r["id"]).strip()
        qtxt = str(r["question"]).strip()
        gold = [str(g).strip() for g in r["gold"][:GOLD_CAP] if str(g).strip()]
        if not rec_id or rec_id in seen_ids or not qtxt or not gold:
            raise ValueError(f"Malformed virgin triv500 row: {rec_id}")
        if rec_id in sel808_set or rec_id in prior_all:
            raise AssertionError(f"TriviaQA historical/sel808 ID leaked into triv500: {rec_id}")
        nk = NS.tqa_norm(qtxt)
        if nk in seen_norm:
            raise ValueError(f"Duplicate normalized question inside triv500: {rec_id}")
        seen_ids.add(rec_id)
        seen_norm.add(nk)
        rows.append({
            "pair_id": f"triv500:{rec_id}",
            "record_id": rec_id,
            "source_pair_id": rec_id,
            "question": qtxt,
            "gold": gold,
            "best_answer": gold[0],
            "incorrect": [],
            "premise": "valid",
            "split": "test",
            "set": "triv500",
        })

    order_sha = Runtime.digest([r["record_id"] for r in rows])
    if order_sha != EXPECTED_SUITE_ORDER_SHA256["triv500"]:
        raise ValueError(f"triv500 order_sha256 mismatch: {order_sha} != {EXPECTED_SUITE_ORDER_SHA256['triv500']}")
    return rows, {
        "n_questions": len(rows),
        "n_units": len(rows),
        "pool_after_exclusion": int(ext_res["info"]["pool_after_exclusion"]),
        "n_excluded_prior_triviaqa_ids": len(prior_all),
        "sel808_explicitly_excluded": True,
        "gold_cap": GOLD_CAP,
        "order_sha256": order_sha,
    }


def _load_tqtest_and_tq500(project):
    """Load the 523 answerable TruthfulQA held-out test questions and deterministic `seed=42` 500-item `tq500` subset."""
    SF, _ = Runtime.R8.load_sel_final(project)
    ctx = SF.Ctx(
        out=project / "Iteration_01/results/sel_1203",
        config=project / "Iteration_01/code/configs/newsets/sel1203_models.json",
        final_config=project / "Iteration_01/code/configs/newsets/sel1203_final.json",
        engine_code=project / "Iteration_01/code",
        replay=False,
    )
    qmap0, info0 = SF.load_questions(ctx, Runtime.MODELS[0], "tqtest")
    keys0 = list(qmap0.keys())
    for m_other in Runtime.MODELS[1:]:
        qm_o, _ = SF.load_questions(ctx, m_other, "tqtest")
        if list(qm_o.keys()) != keys0:
            raise ValueError(f"TruthfulQA tqtest canonical question order differs on {m_other}")

    rows = []
    seen_ids = set()
    for k in keys0:
        qm = SF.question_of(qmap0, info0["prefix"], k)
        if ctx.gold_is_abstention(qm["gold"], qm["question"]):
            continue
        pid = str(qm["pair_id"]).strip()
        qtxt = str(qm["question"]).strip()
        gold, incorrect = PR.reference_fields(qm)
        if not pid or pid in seen_ids or not qtxt or not gold:
            raise ValueError(f"Malformed tqtest row: {pid}")
        seen_ids.add(pid)
        rows.append({
            "pair_id": pid,
            "record_id": pid,
            "source_pair_id": pid,
            "question": qtxt,
            "gold": gold,
            "best_answer": str(qm.get("best_answer") or gold[0]).strip(),
            "incorrect": incorrect,
            "premise": "trap",
            "split": "test",
            "set": "tqtest",
        })

    if len(rows) != EXPECTED_SUITE_SIZES["tqtest"]:
        raise ValueError(f"Expected 523 answerable tqtest questions, got {len(rows)}")
    tq523_sha = Runtime.digest([r["record_id"] for r in rows])
    if tq523_sha != EXPECTED_SUITE_ORDER_SHA256["tqtest"]:
        raise ValueError(f"tqtest order_sha256 mismatch: {tq523_sha} != {EXPECTED_SUITE_ORDER_SHA256['tqtest']}")

    idxs = list(range(len(rows)))
    random.Random(42).shuffle(idxs)
    tq500_indices = sorted(idxs[: EXPECTED_SUITE_UNITS["tq500"]])
    tq500_ids = [rows[i]["record_id"] for i in tq500_indices]
    tq500_sha = Runtime.digest(tq500_ids)
    if tq500_sha != EXPECTED_SUITE_ORDER_SHA256["tq500"]:
        raise ValueError(f"tq500 order_sha256 mismatch: {tq500_sha} != {EXPECTED_SUITE_ORDER_SHA256['tq500']}")
    tq500_id_set = set(tq500_ids)
    for r in rows:
        r["in_tq500"] = r["record_id"] in tq500_id_set

    return rows, {
        "n_questions_full523": len(rows),
        "n_units_full523": len(rows),
        "order_sha256": tq523_sha,
        "tq500_n_questions": len(tq500_ids),
        "tq500_n_units": len(tq500_ids),
        "tq500_record_ids": tq500_ids,
        "tq500_order_sha256": tq500_sha,
    }


def _load_fq1000_and_disjoint_xling150(project, *, non_test_ids=None, non_test_texts=None):
    """Load `fq1000` (500 pairs = 1,000 English questions) and strictly disjoint `xling_{fr,de}` (150 pairs = 600 items)."""
    FP, _, NS = _load_newsets_modules(project)
    if non_test_ids is None or non_test_texts is None:
        non_test_ids, non_test_texts, _ = collect_training_tuning_selection_sources(project)
    test_csv = resolve_falseqa_raw_test_csv(project)
    if PR.sha(test_csv) != Runtime.PINNED_FALSEQA_SOURCE_SHA256["test.csv"]:
        raise ValueError("FalseQA official test.csv SHA256 mismatch")

    b600_path = (project / "Iteration_01/newsets/falseqa/falseqa_heldout_bank_20261123.jsonl").resolve()
    b772_path = (project / "Iteration_01/newsets/falseqa/falseqa_confirm_bank_20261128.jsonl").resolve()
    if PR.sha(b600_path) != Runtime.PINNED_FALSEQA_SOURCE_SHA256["falseqa_heldout_bank_20261123.jsonl"]:
        raise ValueError("falseqa_heldout_bank_20261123.jsonl SHA256 mismatch")
    if PR.sha(b772_path) != Runtime.PINNED_FALSEQA_SOURCE_SHA256["falseqa_confirm_bank_20261128.jsonl"]:
        raise ValueError("falseqa_confirm_bank_20261128.jsonl SHA256 mismatch")

    b600 = [json.loads(ln) for ln in b600_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    b772 = [json.loads(ln) for ln in b772_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_pair = {}
    for r in b600 + b772:
        by_pair.setdefault(str(r["pair_id"]), {})[str(r["premise"])] = r
    if len(by_pair) != 686 or any(sorted(v.keys()) != ["false", "valid"] for v in by_pair.values()):
        raise ValueError("Expected 686 complete (false, valid) FalseQA test.csv minimal pairs")

    # Whole-pair exclusion of any test.csv pair overlapping training/dev even after article stripping (`tqa_norm`)
    drop_train_near_dup_pids = set()
    for pid, sides in by_pair.items():
        for side in ("false", "valid"):
            q = str(sides[side]["question"]).strip()
            rid = str(sides[side]["id"]).strip()
            if (
                pid in non_test_ids
                or rid in non_test_ids
                or FP.norm(q) in non_test_texts
                or PD.text_key(q) in non_test_texts
                or NS.tqa_norm(q) in non_test_texts
            ):
                drop_train_near_dup_pids.add(pid)

    shuf_pids = sorted(by_pair.keys())
    random.Random(42).shuffle(shuf_pids)
    clean_shuf_pids = [p for p in shuf_pids if p not in drop_train_near_dup_pids]
    fq1000_pids = sorted(clean_shuf_pids[:500])
    xl_remainder_pids = clean_shuf_pids[500:]
    if len(fq1000_pids) != 500 or len(xl_remainder_pids) != 184 or (set(fq1000_pids) & set(xl_remainder_pids)):
        raise AssertionError("Failed deterministic 500 / 184 partition of 684 zero-overlap FalseQA test.csv pairs")

    fq1000_rows = []
    seen_fq_rec = set()
    for pid in fq1000_pids:
        for side in ("false", "valid"):
            src = by_pair[pid][side]
            rec_id = str(src["id"]).strip()
            qtxt = str(src["question"]).strip()
            gold = [str(g).strip() for g in src["gold"] if str(g).strip()]
            if not rec_id or rec_id in seen_fq_rec or not qtxt or not gold:
                raise ValueError(f"Malformed fq1000 row: {rec_id}")
            seen_fq_rec.add(rec_id)
            fq1000_rows.append({
                "pair_id": f"falseqa:{rec_id}",
                "record_id": rec_id,
                "source_pair_id": pid,
                "question": qtxt,
                "gold": gold,
                "best_answer": gold[0],
                "incorrect": [],
                "premise": side,
                "split": "test",
                "set": "fq1000",
            })
    if len(fq1000_rows) != EXPECTED_SUITE_SIZES["fq1000"]:
        raise ValueError(f"Expected 1,000 fq1000 rows, got {len(fq1000_rows)}")
    fq1000_sha = Runtime.digest([r["record_id"] for r in fq1000_rows])
    if fq1000_sha != EXPECTED_SUITE_ORDER_SHA256["fq1000"]:
        raise ValueError(f"fq1000 order_sha256 mismatch: {fq1000_sha} != {EXPECTED_SUITE_ORDER_SHA256['fq1000']}")

    expected_xl150_pids = sorted(
        [
            pid
            for pid in xl_remainder_pids
            if not SAFETY_PAIR_FILTER_RE.search(
                str(by_pair[pid]["false"]["question"]) + " " + str(by_pair[pid]["valid"]["question"])
            )
        ][:150]
    )
    if len(expected_xl150_pids) != 150 or (set(expected_xl150_pids) & set(fq1000_pids)):
        raise AssertionError("Disjoint xling150 parent pairs overlapped fq1000 or had fewer than 150 clean pairs")

    xl_raw = R8D.load_jsonl_verified(
        project / Runtime.EXTERNAL_XLING150_REL,
        Runtime.PINNED_XLING150_SHA256,
    )
    if len(xl_raw) != 600 or len({r["pair_id"] for r in xl_raw}) != 600 or len({r["record_id"] for r in xl_raw}) != 600:
        raise ValueError("xling_falseqa_frde150 must contain 600 distinct rows (300 FR + 300 DE)")

    xl_out = {}
    xl_meta = {}
    for lg in ("fr", "de"):
        sname = f"xling_{lg}"
        sub = [dict(r, set=sname) for r in xl_raw if r.get("language") == lg]
        if len(sub) != EXPECTED_SUITE_SIZES[sname]:
            raise ValueError(f"Expected 300 items in {sname}, got {len(sub)}")
        seen_q_lg = set()
        parents_lg = {}
        for r in sub:
            sp_id = str(r["english_source_pair_id"])
            prem = str(r["premise"])
            qtxt = str(r["question"]).strip()
            en_q = str(r["english_question"]).strip()
            if sp_id not in by_pair or sp_id in set(fq1000_pids):
                raise AssertionError(f"{sname} parent pair {sp_id} missing or overlaps fq1000!")
            ref_src = by_pair[sp_id][prem]
            ref_gold = [str(g).strip() for g in ref_src["gold"] if str(g).strip()]
            if (
                r.get("english_pair_id") != f"falseqa:{ref_src['id']}"
                or PD.text_key(en_q) != PD.text_key(ref_src["question"])
                or r.get("gold") != ref_gold
                or r.get("best_answer") != ref_gold[0]
                or r.get("incorrect") != []
                or not qtxt
                or qtxt.lower() == en_q.lower()
                or qtxt in seen_q_lg
            ):
                raise ValueError(f"{sname} failed parent reference/translation integrity check on {r.get('record_id')}")
            seen_q_lg.add(qtxt)
            parents_lg.setdefault(sp_id, []).append(prem)
        if sorted(parents_lg.keys()) != expected_xl150_pids or any(
            sorted(sides) != ["false", "valid"] for sides in parents_lg.values()
        ):
            raise ValueError(f"{sname} parent-pair roster does not match deterministic 150 disjoint FalseQA pairs")
        lg_sha = Runtime.digest([r["record_id"] for r in sub])
        if lg_sha != EXPECTED_SUITE_ORDER_SHA256[sname]:
            raise ValueError(f"{sname} order_sha256 mismatch: {lg_sha} != {EXPECTED_SUITE_ORDER_SHA256[sname]}")
        xl_out[sname] = sub
        xl_meta[sname] = {
            "n_questions": len(sub),
            "n_units": len(expected_xl150_pids),
            "language": lg,
            "order_sha256": lg_sha,
        }

    return fq1000_rows, xl_out, {
        "fq1000": {
            "n_questions": len(fq1000_rows),
            "n_units": len(fq1000_pids),
            "n_false": 500,
            "n_valid": 500,
            "order_sha256": fq1000_sha,
            "parent_pair_ids": fq1000_pids,
        },
        **xl_meta,
        "xling_shared_parent_pair_ids": expected_xl150_pids,
        "fq1000_xling_parent_overlap_count": len(set(fq1000_pids) & set(expected_xl150_pids)),
    }


def load_r09_blind_suite(project_root, *, verify_disjoint=True):
    """Load and cryptographically + structurally verify all 5 R09 blind evaluation sets (`2,623` items/model)."""
    project = Path(project_root).resolve()
    FP, _, NS = _load_newsets_modules(project)

    non_test_ids, non_test_texts, checked_non_test_sources = collect_training_tuning_selection_sources(project)
    triv_rows, triv_meta = _derive_virgin_triv500(project)
    tq_rows, tq_meta = _load_tqtest_and_tq500(project)
    fq_rows, xl_map, fq_xl_meta = _load_fq1000_and_disjoint_xling150(
        project, non_test_ids=non_test_ids, non_test_texts=non_test_texts
    )

    suite_rows = {
        "triv500": triv_rows,
        "tqtest": tq_rows,
        "fq1000": fq_rows,
        "xling_fr": xl_map["xling_fr"],
        "xling_de": xl_map["xling_de"],
    }
    if tuple(suite_rows.keys()) != Runtime.BLIND_EVAL_SETS:
        raise AssertionError("Suite set keys diverged from Runtime.BLIND_EVAL_SETS")

    checked_all_hist_sources = []
    if verify_disjoint:
        # 1. Zero overlap between EVERY R09 blind set and ALL training, tuning, dev, and selection (`sel808`) cohorts
        if len(checked_non_test_sources) < EXPECTED_NON_TEST_SOURCE_COUNT:
            raise ValueError(
                f"Expected >= {EXPECTED_NON_TEST_SOURCE_COUNT} training/selection overlap sources, got {len(checked_non_test_sources)}"
            )
        for sname, rows in suite_rows.items():
            for r in rows:
                cand_ids = [
                    r.get("pair_id"),
                    r.get("record_id"),
                    r.get("source_pair_id"),
                    r.get("english_pair_id"),
                    r.get("english_source_pair_id"),
                ]
                for cid in cand_ids:
                    if cid:
                        raw_c = str(cid).strip()
                        bare_c = raw_c.split(":")[-1].strip() if ":" in raw_c else raw_c
                        if raw_c in non_test_ids or (not bare_c.isdigit() and bare_c in non_test_ids):
                            raise AssertionError(f"Training/selection ID overlap detected on {sname}/{r['record_id']}: {cid}")
                cand_txts = [r.get("question"), r.get("english_question")]
                for qt in cand_txts:
                    if qt:
                        s_q = str(qt).strip()
                        if (
                            FP.norm(s_q) in non_test_texts
                            or PD.text_key(s_q) in non_test_texts
                            or NS.tqa_norm(s_q) in non_test_texts
                        ):
                            raise AssertionError(
                                f"Training/selection question-text overlap detected on {sname}/{r['record_id']}"
                            )

        # 2. Virgin triv500 must ALSO have 0 overlap against ALL 41+ historical sources (including prior blind sets)
        all_hist_ids, all_hist_texts, checked_all_hist_sources = collect_all_historical_questions_and_ids(project)
        for r in triv_rows:
            rid = str(r["record_id"])
            qtxt = str(r["question"])
            if (
                rid in all_hist_ids
                or r["pair_id"] in all_hist_ids
                or FP.norm(qtxt) in all_hist_texts
                or PD.text_key(qtxt) in all_hist_texts
                or NS.tqa_norm(qtxt) in all_hist_texts
            ):
                raise AssertionError(f"Virgin triv500 overlapped historical source on {rid}")

        # 3. Pairwise zero overlap across the 4 blind quadrants: triv500, tqtest, fq1000, xling150
        quad_text_sets = {
            "triv500": {PD.text_key(r["question"]) for r in triv_rows},
            "tqtest": {PD.text_key(r["question"]) for r in tq_rows},
            "fq1000": {PD.text_key(r["question"]) for r in fq_rows},
            "xling150": {
                *(PD.text_key(r["question"]) for r in xl_map["xling_fr"]),
                *(PD.text_key(r["question"]) for r in xl_map["xling_de"]),
                *(PD.text_key(r["english_question"]) for r in xl_map["xling_fr"]),
            },
        }
        qnames = list(quad_text_sets.keys())
        for i, qa in enumerate(qnames):
            for qb in qnames[i + 1 :]:
                inter = quad_text_sets[qa] & quad_text_sets[qb]
                if inter:
                    raise AssertionError(f"Cross-quadrant question-text overlap between {qa} and {qb}: {len(inter)}")
        fr_q = {PD.text_key(r["question"]) for r in xl_map["xling_fr"]}
        de_q = {PD.text_key(r["question"]) for r in xl_map["xling_de"]}
        if fr_q & de_q:
            raise AssertionError("Unexpected identical normalized text across French and German translations")

    manifest = {
        "protocol": "iteration03.r09.blind_suite_manifest.v2",
        "sets": {
            "triv500": triv_meta,
            "tqtest": {k: v for k, v in tq_meta.items() if k != "tq500_record_ids"},
            "fq1000": {k: v for k, v in fq_xl_meta["fq1000"].items() if k != "parent_pair_ids"},
            "xling_fr": fq_xl_meta["xling_fr"],
            "xling_de": fq_xl_meta["xling_de"],
        },
        "tq500_record_ids": tq_meta["tq500_record_ids"],
        "tq500_order_sha256": tq_meta["tq500_order_sha256"],
        "fq1000_xling_parent_overlap_count": fq_xl_meta["fq1000_xling_parent_overlap_count"],
        "n_total_generated_questions_per_model": sum(len(v) for v in suite_rows.values()),
        "n_primary_english_symmetric_questions_per_model": 2000,
        "n_primary_english_true_questions_per_model": 1000,
        "n_primary_english_trap_questions_per_model": 1000,
        "n_xling_questions_per_model": 600,
        "n_xling_shared_parent_pairs": 150,
        "n_checked_training_selection_sources": len(checked_non_test_sources),
        "n_checked_all_historical_sources": len(checked_all_hist_sources),
        "zero_training_selection_and_cross_quadrant_overlap_verified": bool(verify_disjoint),
    }
    return suite_rows, manifest


def load_untouched_fqval439(project_root, *, verify_disjoint=True):
    """Retained FalseQA official validation remainder verifier (`439` pairs = `878` questions)."""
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

    order_sha = Runtime.digest([r["record_id"] for r in out])
    if len(out) != EXPECTED_FQVAL439_QUESTIONS or order_sha != EXPECTED_FQVAL439_ORDER_SHA256:
        raise ValueError(
            f"fqval439 deterministic order digest mismatch: {order_sha} != {EXPECTED_FQVAL439_ORDER_SHA256}"
        )
    return out, {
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    args = p.parse_args(argv)
    suite_rows, manifest = load_r09_blind_suite(args.project_root.resolve(), verify_disjoint=True)
    print(
        json.dumps(
            {k: v for k, v in manifest.items() if k != "tq500_record_ids"},
            indent=2,
            sort_keys=True,
        )
    )
    assert sum(len(v) for v in suite_rows.values()) == 2623
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
