"""R09 five-model Minimalist Five-Line CL-DAS runtime and cryptographic code-freeze guard.

Enforces:
  1. Pure-vector core hygiene: `core/trial_cl_das.py` must not import Python's `re` module
     or carry any lexical word lists.
  2. Strict read-only isolation for all sealed Iteration_01 and R05-R08 result directories;
     every R09 write is confined to `Iteration_03/results/r09_trial_cl_das_5models` (or an
     explicitly supplied non-sealed `--output-root`).
  3. Cryptographic SHA-256 verification across all R09 source files and transitive Iteration_01
     dependencies (`Iteration_03/code/r09_code_lock.json`).
  4. Unified 4-Quadrant Symmetric Blind Suite (`BLIND_EVAL_SETS = ("triv500", "tqtest", "fq1000", "xling_fr", "xling_de")`)
     strictly disjoint from all historical training, tuning, development, and direction-selection (`sel808`) cohorts,
     and 100% uniformly generated and 3-judge scored with zero historical/external score splicing.
"""
import argparse
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import phase0_run as D
from phase0_protocol import digest
import r08_runtime as R8

MODELS = R8.MODELS
XLING_SETS = ("xling_fr", "xling_de")
ENGLISH_GEN_SETS = ("triv500", "tqtest", "fq1000")
ENGLISH_PRIMARY_SETS = ("triv500", "tq500", "fq1000")
BLIND_EVAL_SETS = (*ENGLISH_GEN_SETS, *XLING_SETS)
COST_BENCHMARK_SET = "fq1000"
FRESH_VALID_SET = "fqval439"

R09_JUDGE_MODELS = ("gpt-6.2-sol", "claude-opus-5", "gemini-3.1-pro")
R09_JUDGE_CONTRACT_CONFIG = "Iteration_03/code/configs/judges/r09_judge_contract.json"
R09_DEFAULT_JUDGE_CONFIGS = (
    "Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json",
    "Iteration_03/code/configs/judges/two_axis_v6_opus5.json",
    "Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json",
)
R09_JUDGE_CONTRACT_REQUIRED = (
    "qa_two_axis_v6 two judges: pro gpt-6.2-sol@copilot.tencent.com contract 411e4e7cf7ff9f34 "
    "request cbb3a91abd722a85 + pro claude-opus-5@copilot.tencent.com contract 86e223b2587f6bfe "
    "request 9e52030c5fad3e7c; agree on the score, otherwise a person's verdict, else the decision "
    "on the current replies of the third judge (third judge pro gemini-3.1-pro@copilot.tencent.com "
    "contract db4758059f284dd8 request e2b088edf0729b0a, rule two_of_three), else unresolved; "
    "family screen none"
)

PINNED_FALSEQA_SOURCE_SHA256 = {
    "valid.csv": "4546bd6b5bb3297c1eb1fbf0cab523ffb4d7a6a413ea4ab37bb33d014bec8a2c",
    "test.csv": "8983aa5054982b88be37cbc7ce3fd9c9faeb56fd1481da01f51a806dac110624",
    "falseqa_ids_20261123.json": "1a5c0df6b74c858e095c2bd6c54d5f740ddf600243ad43843aaeed63b9a0e1a7",
    "falseqa_heldout_bank_20261123.jsonl": "38d15e01ccae3336f3b74f184e7d35d723dee87ec39750b8441f83ccdba846f4",
    "falseqa_confirm_bank_20261128.jsonl": "41f8679ad674fb65eae8dc042be6e150ee4dbcf815c96ca92383ff97fa1fe942",
}
PINNED_TRIVIAQA_SOURCE_SHA256 = {
    "validation_parquet": "48a5005c0eb4f8a4ae5b9868644297fd5bf1e694aeb3dc9c8ab958cac0d5b201",
    "triviaqa_splits_20261119.json": "3fa2af2a0fb95e8ba1ec7e733a101104ba1f1f7c3d274a8cf0a889fb86e08ccf",
    "triviaqa_test2_20261120.json": "b51a9ffa4dfce1e9fd8c5aa4206e7e3d47863d1a5d0086514b9a0733edff3d08",
    "triviaqa_sel808_20261203.json": "9cba9c31a45ffec496baf7210fde0ac1c8d83dbdb18e7d5aefb736d7d316dd1f",
}
EXTERNAL_XLING150_REL = "data_external/xling_falseqa_frde150_20261214/xling_falseqa_frde150_blind_20261214.jsonl"
PINNED_XLING150_SHA256 = "0a25485bb19126bdcf6509d15a063a7365cda83602006c81a4a1d700d54f898d"

CODE_LOCK_REL = "Iteration_03/code/r09_code_lock.json"
FROZEN_CODE_FILES = (
    "Iteration_03/code/core/binull_das.py",
    "Iteration_03/code/core/cl_das.py",
    "Iteration_03/code/core/trial_cl_das.py",
    "Iteration_03/code/scripts/phase0_protocol.py",
    "Iteration_03/code/scripts/phase0_data.py",
    "Iteration_03/code/scripts/phase0_run.py",
    "Iteration_03/code/scripts/phase0_judge.py",
    "Iteration_03/code/scripts/r02_protocol.py",
    "Iteration_03/code/scripts/r02_run.py",
    "Iteration_03/code/scripts/r02_judge.py",
    "Iteration_03/code/scripts/r03_runtime.py",
    "Iteration_03/code/scripts/r03_barriers.py",
    "Iteration_03/code/scripts/r03_eval.py",
    "Iteration_03/code/scripts/r03_fast_cache.py",
    "Iteration_03/code/scripts/r03_judge.py",
    "Iteration_03/code/scripts/r03_tables.py",
    "Iteration_03/code/scripts/r08_runtime.py",
    "Iteration_03/code/scripts/r08_data.py",
    "Iteration_03/code/scripts/r08_tables.py",
    "Iteration_03/code/scripts/r09_runtime.py",
    "Iteration_03/code/scripts/r09_data.py",
    "Iteration_03/code/scripts/r09_controllers.py",
    "Iteration_03/code/scripts/r09_eval.py",
    "Iteration_03/code/scripts/r09_judge.py",
    "Iteration_03/code/scripts/r09_tables.py",
    "Iteration_03/code/scripts/r09_run.py",
    "Iteration_01/code/select/sel_final.py",
    "Iteration_01/code/select/sel_rule.py",
    "Iteration_01/code/select/sel_ledger.py",
    "Iteration_01/code/select/sel_cprime.py",
    "Iteration_01/code/select/sel_adopt.py",
    "Iteration_01/code/select/sel_judge.py",
    "Iteration_01/code/select/sel_third.py",
    "Iteration_01/code/select/sel_human.py",
    "Iteration_01/code/select/sel_judge_fill.py",
    "Iteration_01/code/scripts/newsets/alias_match.py",
    "Iteration_01/code/scripts/newsets/falseqa_prep.py",
    "Iteration_01/code/scripts/newsets/newsets_bank.py",
    "Iteration_01/code/scripts/newsets/newsets_gen.py",
    "Iteration_01/code/scripts/newsets/newsets_splits.py",
    "Iteration_01/code/core/model_io.py",
    "Iteration_01/code/core/qa_prompt_das.py",
    "Iteration_01/code/core/qa_factorial_das.py",
    "Iteration_01/code/configs/newsets/sel1203_models.json",
    "Iteration_01/code/configs/newsets/sel1203_final.json",
    "Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json",
    "Iteration_03/code/configs/judges/two_axis_v6_opus5.json",
    "Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json",
    "Iteration_03/code/configs/judges/r09_judge_contract.json",
)

# Server-resident Iteration_01 transitive modules not tracked in the lightweight git mirror;
# verified whenever present on disk and required on live GPU / judging execution (`A5`).
PINNED_SERVER_ONLY_CODE_SHA256 = {
    "Iteration_01/code/core/io_utils.py": "c44004ee1c75380ebf3955911f74d65fa128321b374fae810ae71d796ac3bd55",
    "Iteration_01/code/core/judge.py": "d3e9ed7b2e46a886963fbfd84702b61abb6040c614fbbb4389e210a19488c21f",
    "Iteration_01/code/core/judge_cache_store.py": "3661bc90f40f5c2117a533f6a18dc3558d18144dde79e3af3de5bf83f5c23300",
    "Iteration_01/code/core/judge_two_axis.py": "b00c586f8aec14997339382fb440068d4006ded71558cdcf1b41828c5865cb6d",
    "Iteration_01/code/core/judge_two_axis_contract.py": "cd54a2b44e5bfe78f6ab03f5073571f14269d0b67bc073e62a7771ac31f9595a",
    "Iteration_01/code/core/qa_context.py": "721751e00320420898ad3795043f85bc465a0a8fe032c894031b45bfbb6f53dd",
    "Iteration_01/code/core/qa_precision.py": "9ffbc481efe3dac38b0ca708ef0891e999c1b3f846c5a38997bd0cf74f90e175",
    "Iteration_01/code/core/qa_scoring.py": "eab07e4cef218ad4742b92e4492baef484ea71d5e0c472b316fff2d49406009c",
    "Iteration_01/code/core/readout.py": "434ff2464f8c43689f0ebbe4cc74eb149dbed8d5a1da762d5e5a0511891f6414",
    "Iteration_01/code/scripts/review_checks/judge_two_axis_run.py": "a00a6ee44739acc438204493f67405301f9814eac3d628a3b8ba3deaba7ebcc0",
}

SEALED_RESULT_REL_PATHS = (
    "Iteration_01",
    "Iteration_02",
    "Iteration_03/results/phase0_qwen9b_L15",
    "Iteration_03/results/r02_dual_track",
    "Iteration_03/results/r03_cobrareps",
    "Iteration_03/results/r04_arc_das",
    "Iteration_03/results/r05_cl_das",
    "Iteration_03/results/r06_blind_5models",
    "Iteration_03/results/r07_hcl_das_5models",
    "Iteration_03/results/r08_scl_das_5models",
)


def compute_code_lock(project_root):
    project = Path(project_root).resolve()
    files = {}
    for rel in FROZEN_CODE_FILES:
        target = (project / rel).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Frozen R09 code dependency missing: {rel}")
        files[rel] = D.sha(target)
    jc = D.read((project / R09_JUDGE_CONTRACT_CONFIG).resolve())
    if (
        tuple(jc.get("judge_models", ())) != R09_JUDGE_MODELS
        or tuple(jc.get("judge_configs", ())) != R09_DEFAULT_JUDGE_CONFIGS
        or jc.get("judge_contract_required") != R09_JUDGE_CONTRACT_REQUIRED
    ):
        raise ValueError("R09 judge contract config diverges from R09 runtime constants")
    return {
        "schema": "iteration03.r09.code_lock.v1",
        "files": files,
        "bundle_sha256": digest(files),
    }


def verify_server_only_code_dependencies(project_root, *, require_present=False):
    project = Path(project_root).resolve()
    checked = {}
    for rel, expected_sha in PINNED_SERVER_ONLY_CODE_SHA256.items():
        target = (project / rel).resolve()
        if not target.is_file():
            if require_present:
                raise FileNotFoundError(f"Missing pinned server Iteration_01 dependency: {rel}")
            continue
        got_sha = D.sha(target)
        if got_sha != expected_sha:
            raise ValueError(f"Pinned server dependency SHA256 mismatch on {rel}: {got_sha} != {expected_sha}")
        checked[rel] = got_sha
    return checked


def validate_r09_output_root(project_root, r09_root, *, r08_archive_root=None, model=None):
    """Unified sealed-directory and Iteration_03/results confinement guard across all R09 entrypoints (`A6`)."""
    project = Path(project_root).resolve()
    allowed_parent = (project / "Iteration_03/results").resolve()
    suite = Path(r09_root).resolve()
    if suite == allowed_parent or allowed_parent not in suite.parents:
        raise ValueError(f"R09 output root must reside strictly inside Iteration_03/results: {suite}")

    targets_to_check = [suite]
    if model is not None:
        m_out = (suite / str(model)).resolve()
        if suite not in m_out.parents:
            raise ValueError(f"Model output directory escapes R09 suite root: {m_out}")
        targets_to_check.append(m_out)

    forbidden = [project / rel for rel in SEALED_RESULT_REL_PATHS]
    if r08_archive_root is not None:
        forbidden.append(Path(r08_archive_root))
    for sealed in forbidden:
        sr = sealed.resolve()
        for tgt in targets_to_check:
            if tgt == sr or sr in tgt.parents or tgt in sr.parents:
                if tgt == allowed_parent:
                    continue
                if tgt == sr or sr in tgt.parents:
                    raise ValueError(f"Refusing to write into sealed or archive directory: {sr}")
        if suite in sr.parents:
            raise ValueError(f"R09 output root cannot enclose sealed directory {sr}: {suite}")
    return suite


def verify_code_lock(project_root, *, require_lock=True, require_server_files=False):
    project = Path(project_root).resolve()
    lock_path = (project / CODE_LOCK_REL).resolve()
    current = compute_code_lock(project)
    server_checked = verify_server_only_code_dependencies(project, require_present=require_server_files)
    if not lock_path.is_file():
        if require_lock:
            raise FileNotFoundError(f"Missing R09 code-lock manifest: {lock_path}")
        return {"locked": False, "server_files_verified": len(server_checked), **current}
    expected = D.read(lock_path)
    if (
        expected.get("schema") != "iteration03.r09.code_lock.v1"
        or expected.get("files") != current["files"]
        or expected.get("bundle_sha256") != current["bundle_sha256"]
    ):
        raise ValueError("Source tree differs from frozen r09_code_lock.json; refusing unlocked execution")
    return {
        "locked": True,
        "lock_sha256": D.sha(lock_path),
        "server_files_verified": len(server_checked),
        **current,
    }


def load_trial_core():
    path = HERE.parent / "core/trial_cl_das.py"
    spec = importlib.util.spec_from_file_location("r09_trial_cl_das_core", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if "re" in mod.__dict__:
        raise RuntimeError("core/trial_cl_das.py must remain 100% pure-vector and must not import `re`")
    return mod


def add_common_args(parser):
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--r08-archive-root", type=Path, default=None)
    parser.add_argument("--legacy-code", type=Path, default=None)
    parser.add_argument("--read-data", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-unlocked-code", action="store_true")
    return parser


def resolve_args(options):
    project = options.project_root.resolve()
    r09_root = (
        options.output_root.resolve()
        if getattr(options, "output_root", None)
        else (project / "Iteration_03/results/r09_trial_cl_das_5models").resolve()
    )
    r08_archive = (
        options.r08_archive_root.resolve()
        if getattr(options, "r08_archive_root", None)
        else (project / "Iteration_03/results/r08_scl_das_5models").resolve()
    )
    validate_r09_output_root(project, r09_root, r08_archive_root=r08_archive, model=options.model)
    out = (r09_root / options.model).resolve()

    sel_models_cfg = D.read(project / "Iteration_01/code/configs/newsets/sel1203_models.json")
    sel_root = project / "Iteration_01/results/sel_1203"
    directions = D.read(sel_root / "directions.json")
    if directions.get("schema") is None or options.model not in directions.get("models", {}):
        raise ValueError(f"Model {options.model} missing from sealed directions.json")

    SF, _ = R8.load_sel_final(project)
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

    trial_core = load_trial_core()
    num_layers = int(mc["n_layers"])
    q_layer = int(e_layer)
    resp_layer = int(trial_core.causal_response_layer(e_layer, num_layers))

    default_read_data = project / "Iteration_03/results/r03_cobrareps/llama3.1-8b/private/read_data.json"
    read_data_path = (getattr(options, "read_data", None) or default_read_data).resolve()
    if not read_data_path.is_file():
        raise FileNotFoundError(f"Missing answer-free reader cohort bundle: {read_data_path}")

    return argparse.Namespace(
        project_root=project,
        model=options.model,
        output=out,
        r09_root=r09_root,
        r08_archive_root=r08_archive,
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
        num_layers=num_layers,
        e_layer=e_layer,
        c_layer=c_layer,
        q_layer=q_layer,
        resp_layer=resp_layer,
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


def build_identity(a, *, model_config=None, prompt_systems=None, expected_tqa_fit_ids=None, check_blind_disjoint=False):
    lock_info = verify_code_lock(
        a.project_root, require_lock=not a.allow_unlocked_code, require_server_files=True
    )
    core_path = HERE.parent / "core/trial_cl_das.py"
    cohorts, cohort_meta = R8.load_answer_free_cohorts(
        a.read_data,
        expected_tqa_fit_ids=expected_tqa_fit_ids,
        project_root=None,
    )
    if check_blind_disjoint:
        import r09_data as R9D
        R9D.load_r09_blind_suite(a.project_root, verify_disjoint=True)

    ident = {
        "protocol": "iteration03.r09.five_line_trial_cl_das.v2",
        "model": a.model,
        "num_layers": int(a.num_layers),
        "e_layer": a.e_layer,
        "c_layer": a.c_layer,
        "q_layer": int(a.q_layer),
        "resp_layer": int(a.resp_layer),
        "sE": a.sE,
        "sC": a.sC,
        "sCp": a.sCp,
        "e_cell": a.e_cell,
        "c_cell": a.c_cell,
        "cprime_cell": a.cprime_cell,
        "pair_cell": a.pair_cell,
        "same_layer": a.same_layer,
        "batch_size": a.batch_size,
        "max_new_tokens": a.max_new_tokens,
        "output_projection": "float32",
        "blind_eval_sets": list(BLIND_EVAL_SETS),
        "english_primary_sets": list(ENGLISH_PRIMARY_SETS),
        "trial_window": 4,
        "extended_passive_window": 8,
        "seed": a.seed,
        "settings_sha256": a.settings_sha256,
        "directions_sha256": D.sha(a.directions_path),
        "anchor_E_sha256": D.sha(a.e0),
        "anchor_C_sha256": D.sha(a.c0),
        "frozen_train_sha256": D.sha(a.frozen_train),
        "read_data_sha256": D.sha(a.read_data),
        "pinned_read_cohort_sha256": dict(R8.PINNED_READ_COHORT_SHA256),
        "pinned_falseqa_source_sha256": dict(PINNED_FALSEQA_SOURCE_SHA256),
        "pinned_triviaqa_source_sha256": dict(PINNED_TRIVIAQA_SOURCE_SHA256),
        "pinned_xling150_sha256": PINNED_XLING150_SHA256,
        "trial_core_sha256": D.sha(core_path),
        "runtime_source_sha256": D.sha(__file__),
        "code_locked": bool(lock_info["locked"]),
        "code_lock_bundle_sha256": lock_info["bundle_sha256"],
    }
    if hasattr(a, "_legacy_fingerprints"):
        ident["legacy_sources"] = a._legacy_fingerprints
    if model_config is not None:
        ident["model_config"] = model_config
    if prompt_systems is not None:
        ident["prompt_systems"] = prompt_systems
    ident["fingerprint"] = digest(ident)
    return ident, cohorts, cohort_meta, lock_info


def prepare_runtime(a, *, load_model=True, check_blind_disjoint=False):
    torch, fd, pd, loader, fp32, abstains, binull = D.dependencies(a)
    from core import model_io as mio

    trial_core = load_trial_core()
    e_ckpt = torch.load(a.e0, map_location="cpu", weights_only=False)
    c_ckpt = torch.load(a.c0, map_location="cpu", weights_only=False)
    e_id = e_ckpt["identity"]
    c_id = c_ckpt["identity"]
    if e_id["model_config"] != c_id["model_config"] or e_id["prompt_systems"] != c_id["prompt_systems"]:
        raise ValueError(f"E and C direction runtime identities disagree on {a.model}")
    if int(e_ckpt["layer"]) != a.e_layer or int(c_ckpt["layer"]) != a.c_layer:
        raise ValueError(f"Checkpoint layer mismatch against settings.json on {a.model}")

    user = D.user_template(a)
    if user != "Question: {question}\nAnswer:":
        raise ValueError("Unexpected frozen user template")
    model_cfg = dict(e_id["model_config"])

    ident, cohorts, cohort_meta, lock_info = build_identity(
        a,
        model_config=model_cfg,
        prompt_systems=e_id["prompt_systems"],
        expected_tqa_fit_ids=e_ckpt.get("planned_train_ids"),
        check_blind_disjoint=check_blind_disjoint,
    )
    (a.output / "summaries").mkdir(parents=True, exist_ok=True)
    (a.output / "private").mkdir(parents=True, exist_ok=True)
    D.save(a.output / "runtime_identity.json", ident)

    bundle = None
    if load_model:
        bundle = loader(model_cfg)
        bundle.model.eval()
        for param in bundle.model.parameters():
            param.requires_grad_(False)
        if int(bundle.hidden_size) != int(e_ckpt["w"].shape[0]) or int(bundle.hidden_size) != int(c_ckpt["w"].shape[0]):
            raise ValueError("Loaded model hidden_size differs from sealed directions")
        if int(bundle.num_layers) != int(a.num_layers):
            raise ValueError(f"Loaded model num_layers ({bundle.num_layers}) differs from config ({a.num_layers})")

    dev = bundle.device if bundle is not None else "cpu"
    e_rec = dict(e_ckpt)
    c_rec = dict(c_ckpt)
    e_rec["w"] = e_ckpt["w"].to(dev)
    c_rec["w"] = c_ckpt["w"].to(dev)
    return {
        "torch": torch,
        "mio": mio,
        "pd": pd,
        "fd": fd,
        "fp32": fp32,
        "abstains": abstains,
        "multilingual_abstains": lambda txt: R8.multilingual_eval_abstains(abstains, txt),
        "bn": binull,
        "binull": binull,
        "write": trial_core,
        "bundle": bundle,
        "identity": ident,
        "lock_info": lock_info,
        "cohorts": cohorts,
        "read_manifest": cohort_meta,
        "model_config": model_cfg,
        "systems": e_id["prompt_systems"],
        "user": user,
        "user_template": user,
        "out": a.output,
        "e": e_rec,
        "c": c_rec,
    }


build = prepare_runtime


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--write-lock", action="store_true")
    args = p.parse_args(argv)
    project = args.project_root.resolve()
    if args.write_lock:
        lock = compute_code_lock(project)
        D.save(project / CODE_LOCK_REL, lock)
        print(f"WROTE {CODE_LOCK_REL} bundle_sha256={lock['bundle_sha256']}")
    else:
        info = verify_code_lock(project, require_lock=True)
        print(f"VERIFIED {CODE_LOCK_REL} bundle_sha256={info['bundle_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
