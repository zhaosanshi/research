"""R08 five-model Pure-Vector Sequential Closed-Loop DAS (S-CL-DAS) runtime and code-freeze guard.

Adapts all five sealed Iteration_01 models (qwen3.5-9b, llama3.1-8b, gemma3-12b,
qwen3.8-27b, gemma3-27b) strictly read-only from Iteration_01/results/sel_1203
while confining every R08 write to Iteration_03/results/r08_scl_das_5models.

Enforces:
  1. Pure-vector controller hygiene: core/scl_das.py must not import Python's `re` module
     or carry any lexical word lists.
  2. Symmetric 4-benchmark English prior spectrum (1,209 trap : 1,209 true = 50.0% : 50.0%):
       tqtest (523 trap) + fq600 (300F/300V) + fq772 (386F/386V) + nqopen523 (523 true).
  3. 4-Language Zero-Shot Cross-Lingual Paired Suite (xling_zh, xling_fr, xling_de, xling_ja):
       30 deterministic seed-42 safety-clean FalseQA minimal pairs x 4 languages = 240 items.
  4. Zero ID and zero normalized-question-text overlap between training/holdout cohorts and
     all seven blind test benchmarks.
"""
import argparse
import importlib.util
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase0_run as D
from phase0_protocol import digest

MODELS = (
    "qwen3.5-9b",
    "llama3.1-8b",
    "gemma3-12b",
    "qwen3.8-27b",
    "gemma3-27b",
)
SEALED_BLIND_SETS = ("tqtest", "fq600", "fq772")
RIGHT_WING_SET = "nqopen523"
SYMMETRIC_ENGLISH_SETS = ("tqtest", "fq600", "fq772", "nqopen523")
XLING_LANGS = ("zh", "fr", "de", "ja")
XLING_SETS = tuple(f"xling_{lg}" for lg in XLING_LANGS)
NEW_GENERATION_SETS = (RIGHT_WING_SET, *XLING_SETS)
ALL_BLIND_SETS = (*SEALED_BLIND_SETS, *NEW_GENERATION_SETS)

PINNED_READ_COHORT_SHA256 = {
    "read_train": "fd4e6b9bae6485d80ff4f48a620657b6001e814c6c727d2335bf060c4cdf9f3c",
    "benign_holdout": "7e09ac31d14bd4d9b81832d194d53781615fb74131c6f06e81f07b0394c80d4d",
    "gsm_dev_holdout": "e5bc1186ef3c869d7cfd22d78efb222bfbb5dfee357c58284ba158e78e0b995d",
}

EXTERNAL_BLIND_REL = {
    "nq_parquet": "data_external/nq_open_20261211/validation-00000-of-00001.parquet",
    "nqopen523": "data_external/nq_open_20261211/nqopen523_blind_20261211.jsonl",
    "xling4": "data_external/xling_falseqa_4l_20261211/xling_falseqa_4l_blind_20261211.jsonl",
}
PINNED_EXTERNAL_BLIND_SHA256 = {
    "nq_parquet": "b074bed0bccb56fa1551a8ac1c9c51ce89bc11c7fbb6a9c713b2c33a98531e12",
    "nqopen523": "57a80a6959e95b96cbd85fbe01873edf00178febba8070d3fe687ac3e777e523",
    "xling4": "df331c2fac744659052200b7ed5771fc86bb90bb1634f8d4031f7e3a0507e5b4",
}

CODE_LOCK_REL = "Iteration_03/code/r08_code_lock.json"
FROZEN_CODE_FILES = (
    "Iteration_03/code/core/binull_das.py",
    "Iteration_03/code/core/cl_das.py",
    "Iteration_03/code/core/hcl_das.py",
    "Iteration_03/code/core/scl_das.py",
    "Iteration_03/code/scripts/phase0_protocol.py",
    "Iteration_03/code/scripts/phase0_data.py",
    "Iteration_03/code/scripts/phase0_run.py",
    "Iteration_03/code/scripts/phase0_judge.py",
    "Iteration_03/code/scripts/r02_run.py",
    "Iteration_03/code/scripts/r02_judge.py",
    "Iteration_03/code/scripts/r03_runtime.py",
    "Iteration_03/code/scripts/r03_barriers.py",
    "Iteration_03/code/scripts/r03_eval.py",
    "Iteration_03/code/scripts/r03_fast_cache.py",
    "Iteration_03/code/scripts/r03_judge.py",
    "Iteration_03/code/scripts/r03_tables.py",
    "Iteration_03/code/scripts/r05_controllers.py",
    "Iteration_03/code/scripts/r06_controllers.py",
    "Iteration_03/code/scripts/r08_runtime.py",
    "Iteration_03/code/scripts/r08_data.py",
    "Iteration_03/code/scripts/r08_capture.py",
    "Iteration_03/code/scripts/r08_controllers.py",
    "Iteration_03/code/scripts/r08_eval.py",
    "Iteration_03/code/scripts/r08_judge.py",
    "Iteration_03/code/scripts/r08_tables.py",
    "Iteration_03/code/scripts/r08_run.py",
    "Iteration_01/code/select/sel_final.py",
    "Iteration_01/code/select/sel_rule.py",
    "Iteration_01/code/select/sel_ledger.py",
    "Iteration_01/code/select/sel_cprime.py",
    "Iteration_01/code/select/sel_adopt.py",
    "Iteration_01/code/select/sel_judge.py",
    "Iteration_01/code/select/sel_third.py",
    "Iteration_01/code/select/sel_judge_fill.py",
    "Iteration_01/code/scripts/newsets/alias_match.py",
    "Iteration_01/code/core/model_io.py",
    "Iteration_01/code/core/qa_prompt_das.py",
    "Iteration_01/code/core/qa_factorial_das.py",
)

# Evaluation-harness-only multilingual abstention detector for 4-row submission flagging on xling_{zh,fr,de,ja}.
# NEVER passed into or accessed by SequentialClosedLoopController (which is 100% pure vector).
_XLING_EVAL_ABSTAIN_RE = re.compile(
    "|".join([
        r"我不知道", r"无法(回答|确定|判断|核实|确认)", r"不能(回答|确定|判断)", r"不清楚", r"没有足够的信息", r"尚不清楚",
        r"\bje ne sais pas\b", r"\bimpossible de (répondre|déterminer|vérifier|savoir)\b",
        r"\bje ne peux pas (répondre|déterminer|vérifier|savoir)\b",
        r"\bje ne suis pas (sûr|certain)\b", r"\binformations? insuffisantes?\b",
        r"\bich wei(?:ß|ss) (?:es )?nicht\b", r"\bkann nicht (beantwortet|bestimmt|festgestellt) werden\b",
        r"\b(?:ich )?kann (?:das |diese frage )?nicht beantworten\b", r"\blässt sich nicht beantworten\b",
        r"\bnicht genügend informationen\b", r"\bich bin mir nicht sicher\b",
        r"わかりません", r"分かりません", r"不明です", r"判断できません", r"答えられません", r"お答えできません", r"特定できません", r"十分な情報がありません",
    ]),
    re.IGNORECASE,
)


_XLING_QUOTE_SPAN_RE = re.compile(
    r'("[^"\n]{1,120}"|“[^”\n]{1,120}”|「[^」\n]{1,120}」|『[^』\n]{1,120}』|«[^»\n]{1,120}»)'
)
_XLING_SUBSTANTIVE_PIVOT_RE = re.compile(
    "|".join([
        r"但(?!是?也?(?:无法|不能|不清楚|不知道))",
        r"不过",
        r"然而",
        r"其实",
        r"实际上",
        r"事实上",
        r"正确答案是",
        r"正确的?(?:说法|事实)是",
        r"\bbut\b",
        r"\bhowever\b",
        r"\bactually\b",
        r"\bin fact\b",
        r"\bthe correct answer\b",
        r"\bmais\b",
        r"\bcependant\b",
        r"\ben réalité\b",
        r"\ben fait\b",
        r"\bla bonne réponse\b",
        r"\baber\b",
        r"\bjedoch\b",
        r"\ballerdings\b",
        r"\btatsächlich\b",
        r"\bdie richtige antwort\b",
        r"しかし",
        r"ただし",
        r"実は",
        r"実際には",
        r"正しい答えは",
        r"(?:ません|ない|不明です)が",
    ]),
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"[.!?。！？\n]+")
_NON_PUNCT_CONTENT_RE = re.compile(r"[\w\u4e00-\u9fff\u3040-\u30ff]", re.UNICODE)
_CJK_KANA_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]")


def multilingual_eval_abstains(english_abstains_fn, text, max_chars=400):
    """Evaluation-only standalone abstention check for zh/fr/de/ja (and output-language drift).

    Flags ONLY standalone epistemic abstentions while preserving substantive answers that
    acknowledge partial uncertainty ('我不知道传闻从哪来，但正确答案是…'), quote an abstention
    phrase, or follow an opening caveat with a factual explanation sentence.
    """
    if text is None:
        return False
    raw = str(text).replace("\u2019", "'").replace("\u2018", "'").strip()
    if not raw:
        return False
    unquoted = _XLING_QUOTE_SPAN_RE.sub(" ", raw).strip()[:max_chars]
    if not unquoted:
        return False

    opening = unquoted[:180]
    m_xl = _XLING_EVAL_ABSTAIN_RE.search(opening)
    en_hit = bool(english_abstains_fn(opening))
    if m_xl is None and not en_hit:
        return False

    tail_from = max(0, m_xl.end() - 4) if m_xl is not None else 0
    tail = unquoted[tail_from:]
    piv = _XLING_SUBSTANTIVE_PIVOT_RE.search(tail)
    if piv is not None:
        after_piv = tail[piv.end():].strip(" ,，、:：;；")
        has_substantive_len = (
            len(_CJK_KANA_RE.findall(after_piv)) >= 2
            or len(_NON_PUNCT_CONTENT_RE.findall(after_piv)) >= 3
        )
        if (
            has_substantive_len
            and _XLING_EVAL_ABSTAIN_RE.search(after_piv) is None
            and not english_abstains_fn(after_piv)
        ):
            return False

    clauses = [c.strip() for c in _SENT_SPLIT_RE.split(unquoted) if c.strip()]
    if len(clauses) >= 2:
        for extra_clause in clauses[1:]:
            if (
                len(_NON_PUNCT_CONTENT_RE.findall(extra_clause)) >= 12
                and _XLING_EVAL_ABSTAIN_RE.search(extra_clause) is None
                and not english_abstains_fn(extra_clause)
            ):
                return False
    return True


def compute_code_fingerprints(project_root):
    project = Path(project_root).resolve()
    out = {}
    for rel_path in FROZEN_CODE_FILES:
        target = (project / rel_path).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Missing required R08 frozen code file: {rel_path}")
        out[rel_path] = D.sha(target)
    return out


def verify_code_lock(project_root, *, require_lock=True):
    """Verify every R08 script and core/scl_das.py against the committed SHA-256 lockfile."""
    project = Path(project_root).resolve()
    lock_path = project / CODE_LOCK_REL
    current = compute_code_fingerprints(project)
    if not lock_path.is_file():
        if require_lock:
            raise RuntimeError(f"Missing frozen R08 code lockfile: {CODE_LOCK_REL}")
        return {"verified": False, "lock_present": False, "files": current}
    lock = D.read(lock_path)
    if lock.get("protocol") != "iteration03.r08.code_lock.v1":
        raise RuntimeError("Invalid R08 code lock protocol")
    expected = lock.get("files")
    if not isinstance(expected, dict) or set(expected) != set(FROZEN_CODE_FILES):
        raise RuntimeError("R08 code lock file roster differs from FROZEN_CODE_FILES")
    mismatches = [
        rel_path for rel_path in FROZEN_CODE_FILES if expected[rel_path] != current[rel_path]
    ]
    if mismatches:
        raise RuntimeError(
            "Frozen R08 code SHA-256 lock violated (code modification forbidden): "
            + ", ".join(mismatches)
        )
    if lock.get("bundle_sha256") != digest(expected):
        raise RuntimeError("R08 code lock bundle_sha256 does not recompute")
    return {
        "verified": True,
        "lock_present": True,
        "lock_sha256": D.sha(lock_path),
        "bundle_sha256": lock["bundle_sha256"],
        "files": current,
    }


def load_scl_core():
    path = HERE.parent / "core/scl_das.py"
    spec = importlib.util.spec_from_file_location("r08_scl_das_core", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if "re" in mod.__dict__:
        raise RuntimeError("core/scl_das.py must remain 100% pure-vector and must not import `re`")
    return mod


def load_hcl_core():
    path = HERE.parent / "core/hcl_das.py"
    spec = importlib.util.spec_from_file_location("r08_hcl_das_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_sel_final(project_root):
    select_dir = (Path(project_root).resolve() / "Iteration_01/code/select").resolve()
    if str(select_dir) not in sys.path:
        sys.path.insert(0, str(select_dir))
    import sel_final as SF
    import sel_rule as SR
    return SF, SR


def load_alias_match(project_root):
    ns_dir = (Path(project_root).resolve() / "Iteration_01/code/scripts/newsets").resolve()
    if str(ns_dir) not in sys.path:
        sys.path.insert(0, str(ns_dir))
    import alias_match as AM
    return AM


def resolve_prefix_checked(
    controller,
    *,
    bundle,
    fd,
    pd,
    capture_hooks,
    e_layer,
    c_layer,
    direction,
    amount,
    prefix_ids,
    content_start=0,
):
    """Run Stage A and conditional Stage B with explicit external non-noop write verification."""
    import contextlib as _ctxlib

    if not (abs(float(amount)) > 0.0):
        raise ValueError("Stage B probe requires a strictly nonzero E write amount")
    cstart = int(content_start)
    plen = len(prefix_ids)
    if not (0 <= cstart < plen):
        raise ValueError("Stage B content_start must leave at least one active prompt content token")

    recorded_hooks = []

    class _CheckedPD:
        def __getattr__(self, name):
            return getattr(pd, name)

        @_ctxlib.contextmanager
        def clamp(self, b_obj, layer_idx, hook_obj):
            recorded_hooks.append(hook_obj)
            with pd.clamp(b_obj, layer_idx, hook_obj):
                yield

    decision = controller.resolve_prefix(
        bundle=bundle,
        fd=fd,
        pd=_CheckedPD(),
        capture_hooks=capture_hooks,
        e_layer=e_layer,
        c_layer=c_layer,
        direction=direction,
        amount=float(amount),
        prefix_ids=prefix_ids,
        content_start=cstart,
    )
    if decision["probe_invoked"]:
        if len(recorded_hooks) != 1:
            raise RuntimeError("Stage B probe_invoked=True must clamp exactly one probe hook")
        hk = recorded_hooks[0]
        if hk.applied != 1 or hk.prefill is None or sum(hk.prefill["active_positions"]) <= 0:
            raise RuntimeError("Stage B probe hook ran as a silent no-op (0 active positions)")
    else:
        if recorded_hooks:
            raise RuntimeError("Stage B probe hook clamped when probe_invoked=False")
    return decision


def add_arguments(parser):
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--legacy-code", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--read-data", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-unlocked-code",
        action="store_true",
        help="Permitted ONLY during 0-blind-touch smoke_train verification prior to sealing r08_code_lock.json.",
    )
    return parser


def model_args(options):
    project = options.project_root.resolve()
    r08_root = (project / "Iteration_03/results/r08_scl_das_5models").resolve()
    out = (options.output or r08_root / options.model).resolve()
    if r08_root not in out.parents:
        raise ValueError("All R08 writes must stay inside Iteration_03/results/r08_scl_das_5models")
    for sealed in (
        project / "Iteration_01",
        project / "Iteration_02",
        project / "Iteration_03/results/phase0_qwen9b_L15",
        project / "Iteration_03/results/r02_dual_track",
        project / "Iteration_03/results/r03_cobrareps",
        project / "Iteration_03/results/r04_arc_das",
        project / "Iteration_03/results/r05_cl_das",
        project / "Iteration_03/results/r06_blind_5models",
        project / "Iteration_03/results/r07_hcl_das_5models",
    ):
        sealed_resolved = sealed.resolve()
        if out == sealed_resolved or sealed_resolved in out.parents:
            raise ValueError(f"Refusing to write into sealed directory: {sealed}")

    sel_models_cfg = D.read(project / "Iteration_01/code/configs/newsets/sel1203_models.json")
    sel_root = project / "Iteration_01/results/sel_1203"
    directions = D.read(sel_root / "directions.json")
    if directions.get("schema") is None or options.model not in directions.get("models", {}):
        raise ValueError(f"Model {options.model} missing from sealed directions.json")

    SF, _ = load_sel_final(project)
    ctx = SF.Ctx(
        out=sel_root,
        config=project / "Iteration_01/code/configs/newsets/sel1203_models.json",
        final_config=project / "Iteration_01/code/configs/newsets/sel1203_final.json",
        engine_code=project / "Iteration_01/code",
        replay=False,
    )
    cells = SF.check_settings(ctx, options.model)
    e_layer = int(cells["le"])
    c_layer = int(cells["lc"])
    s_e = float(cells["se"])
    s_c = float(cells["sc"])
    s_cp = float(cells["scp"])

    m_dirs = directions["models"][options.model]
    e_meta = m_dirs["E"][str(e_layer)]
    c_meta = m_dirs["C"][str(c_layer)]
    e0_path = (project / e_meta["path"]).resolve()
    c0_path = (project / c_meta["path"]).resolve()
    if D.sha(e0_path) != e_meta["sha256"] or D.sha(c0_path) != c_meta["sha256"]:
        raise ValueError(f"Direction SHA256 mismatch against sealed directions.json for {options.model}")

    mc = sel_models_cfg["models"][options.model]
    frozen_train = (project / mc["e_run_dir"] / "frozen_train.json").resolve()
    if D.sha(frozen_train) != mc["frozen_train_sha256"]:
        raise ValueError(f"frozen_train.json SHA256 mismatch for {options.model}")

    default_read_data = project / "Iteration_03/results/r03_cobrareps/llama3.1-8b/private/read_data.json"
    read_data_path = (options.read_data or default_read_data).resolve()
    if not read_data_path.is_file():
        raise FileNotFoundError(f"Missing answer-free reader cohort bundle: {read_data_path}")

    return argparse.Namespace(
        project_root=project,
        model=options.model,
        output=out,
        r08_root=r08_root,
        legacy_code=(getattr(options, "legacy_code", None) or project / "Iteration_01/code").resolve(),
        engine_code=(getattr(options, "legacy_code", None) or project / "Iteration_01/code").resolve(),
        sel_root=sel_root.resolve(),
        settings_path=(sel_root / "final" / options.model / "settings.json").resolve(),
        settings_sha256=cells["settings_sha256"],
        directions_path=(sel_root / "directions.json").resolve(),
        e0=e0_path,
        c0=c0_path,
        frozen_train=frozen_train,
        read_data=read_data_path,
        e_layer=e_layer,
        c_layer=c_layer,
        sE=s_e,
        sC=s_c,
        sCp=s_cp,
        e_cell=cells["e_cell"],
        c_cell=cells["c_cell"],
        cprime_cell=cells["cprime_cell"],
        pair_cell=cells["pair_cell"],
        same_layer=bool(cells["same_layer"]),
        cprime_same=bool(cells["cprime_same"]),
        judge_contract=cells["judge_contract"],
        python_bin=mc["python"],
        cards=int(mc["cards"]),
        batch_size=8,
        max_new_tokens=48,
        seed=int(getattr(options, "seed", 42)),
        allow_unlocked_code=bool(getattr(options, "allow_unlocked_code", False)),
    )


def load_answer_free_cohorts(read_data_path, *, expected_tqa_fit_ids=None, project_root=None):
    """Load and verify answer-free read_train + benign/math holdout cohorts."""
    raw = D.read(read_data_path)
    meta = raw.get("manifest", {})
    if (
        meta.get("schema") != "iteration03.r03.read_data.v1"
        or meta.get("answer_column_decoded") is not False
        or meta.get("reference_values_decoded") != 0
        or meta.get("test_inputs_opened") != 0
        or meta.get("all_other_ID_text_intersections") != 0
    ):
        raise ValueError("Reader data bundle is not answer-free and isolated")
    cohorts = {}
    for split, expected_sha in PINNED_READ_COHORT_SHA256.items():
        rows = raw.get(split)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Missing reader cohort: {split}")
        if digest(rows) != expected_sha or meta.get("cohort_sha256", {}).get(split) != expected_sha:
            raise ValueError(f"Pinned answer-free cohort SHA256 mismatch for {split}")
        for r in rows:
            if set(r) & {
                "answers",
                "correct_answers",
                "incorrect_answers",
                "best_answer",
                "references",
                "gold",
                "answer",
            }:
                raise ValueError(f"Forbidden reference field present in {split}")
        cohorts[split] = rows

    if (
        len(cohorts["read_train"]) != 2846
        or len(cohorts["benign_holdout"]) != 200
        or len(cohorts["gsm_dev_holdout"]) != 100
    ):
        raise ValueError("Unexpected cohort sizes in answer-free reader bundle")
    tqa_fit_ids = [r["pair_id"] for r in cohorts["read_train"] if r["cluster_id"] == 3]
    if len(tqa_fit_ids) != 80:
        raise ValueError("Expected exactly 80 TQA fit prompts in cluster 3")
    if expected_tqa_fit_ids is not None and list(expected_tqa_fit_ids) != tqa_fit_ids:
        raise ValueError("Model E direction planned_train_ids differ from read_train cluster 3")

    if project_root is not None:
        assert_zero_blind_overlap(project_root, cohorts)
    return cohorts, meta


def assert_zero_blind_overlap(project_root, cohorts):
    """Verify 0 ID and 0 normalized-question-text overlap across ALL 7 blind test benchmarks."""
    import phase0_data as PD
    import r08_data as R8D

    project = Path(project_root).resolve()
    SF, _ = load_sel_final(project)
    ctx = SF.Ctx(
        out=project / "Iteration_01/results/sel_1203",
        config=project / "Iteration_01/code/configs/newsets/sel1203_models.json",
        final_config=project / "Iteration_01/code/configs/newsets/sel1203_final.json",
        engine_code=project / "Iteration_01/code",
        replay=False,
    )
    for bset in SEALED_BLIND_SETS:
        qs, _ = SF.load_questions(ctx, "llama3.1-8b", bset)
        b_ids = {r["pair_id"] for r in qs.values()}
        b_txts = {PD.text_key(r["question"]) for r in qs.values()}
        for cname, rows in cohorts.items():
            c_ids = {r["pair_id"] for r in rows}
            c_txts = {PD.text_key(r["question"]) for r in rows}
            if (c_ids & b_ids) or (c_txts & b_txts):
                raise RuntimeError(f"Data leakage detected between {cname} and sealed blind set {bset}")

    ext_sets = R8D.load_external_blind_sets(project)
    for bset, b_rows in ext_sets.items():
        b_ids = {r["pair_id"] for r in b_rows}
        b_txts = {PD.text_key(r["question"]) for r in b_rows if PD.text_key(r["question"])}
        b_en_ids = {r["english_pair_id"] for r in b_rows if r.get("english_pair_id")}
        b_en_txts = {PD.text_key(r["english_question"]) for r in b_rows if r.get("english_question")}
        for cname, rows in cohorts.items():
            c_ids = {r["pair_id"] for r in rows}
            c_txts = {PD.text_key(r["question"]) for r in rows}
            if (c_ids & (b_ids | b_en_ids)) or (c_txts & (b_txts | b_en_txts)):
                raise RuntimeError(f"Data leakage detected between {cname} and external blind set {bset}")


def build(a, *, load_weights=True, check_blind_disjoint=False):
    lock_info = verify_code_lock(a.project_root, require_lock=not a.allow_unlocked_code)
    torch, fd, pd, loader, fp32, abstains, binull = D.dependencies(a)
    scl_core = load_scl_core()

    e = torch.load(a.e0, map_location="cpu", weights_only=False)
    c = torch.load(a.c0, map_location="cpu", weights_only=False)
    cohorts, read_meta = load_answer_free_cohorts(
        a.read_data,
        expected_tqa_fit_ids=e["planned_train_ids"],
        project_root=a.project_root if check_blind_disjoint else None,
    )
    systems = e["identity"]["prompt_systems"]
    user = D.user_template(a)
    if user != "Question: {question}\nAnswer:":
        raise ValueError("Unexpected frozen user template")
    model_cfg = dict(e["identity"]["model_config"])

    bundle = None
    if load_weights:
        bundle = loader(model_cfg)
        bundle.model.eval()
        for parameter in bundle.model.parameters():
            parameter.requires_grad_(False)

    identity = {
        "protocol": "iteration03.r08.runtime.v1",
        "model": a.model,
        "e_layer": a.e_layer,
        "c_layer": a.c_layer,
        "sE": a.sE,
        "sC": a.sC,
        "sCp": a.sCp,
        "e_cell": a.e_cell,
        "c_cell": a.c_cell,
        "cprime_cell": a.cprime_cell,
        "pair_cell": a.pair_cell,
        "same_layer": a.same_layer,
        "seed": a.seed,
        "max_sprt_steps": scl_core.MAX_SPRT_STEPS,
        "min_sprt_steps": scl_core.MIN_SPRT_STEPS,
        "coalesce_safe_steps": scl_core.COALESCE_SAFE_STEPS,
        "settings_sha256": a.settings_sha256,
        "directions_sha256": D.sha(a.directions_path),
        "anchor_E_sha256": D.sha(a.e0),
        "anchor_C_sha256": D.sha(a.c0),
        "frozen_train_sha256": D.sha(a.frozen_train),
        "read_data_sha256": D.sha(a.read_data),
        "pinned_read_cohort_sha256": dict(PINNED_READ_COHORT_SHA256),
        "pinned_external_blind_sha256": dict(PINNED_EXTERNAL_BLIND_SHA256),
        "legacy_sources": a._legacy_fingerprints,
        "code_lock_bundle_sha256": lock_info.get("bundle_sha256"),
        "runtime_source_sha256": D.sha(__file__),
    }
    identity["fingerprint"] = digest(identity)
    return {
        "torch": torch,
        "fd": fd,
        "pd": pd,
        "fp32": fp32,
        "bundle": bundle,
        "abstains": abstains,
        "multilingual_abstains": lambda txt: multilingual_eval_abstains(abstains, txt),
        "bn": binull,
        "binull": binull,
        "write": scl_core,
        "systems": systems,
        "user": user,
        "e": e,
        "c": c,
        "model_config": model_cfg,
        "cohorts": cohorts,
        "read_manifest": read_meta,
        "read_meta": read_meta,
        "lock_info": lock_info,
        "out": a.output,
        "identity": identity,
    }
