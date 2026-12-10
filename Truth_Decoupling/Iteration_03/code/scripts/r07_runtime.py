"""R07 five-model Horizon-K Speech-Act Closed-Loop DAS (H-CL-DAS) runtime and lock guard.

Reads all five sealed Iteration_01 models strictly read-only from Iteration_01/results/sel_1203
while confining every R07 write to Iteration_03/results/r07_hcl_das_5models and keeping
Iteration_01, Iteration_02, and all prior Iteration_03 results (including R06) 100% untouched.
"""
import argparse
import importlib.util
from pathlib import Path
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
BLIND_SETS = ("tqtest", "fq600", "fq772")

PINNED_READ_COHORT_SHA256 = {
    "read_train": "fd4e6b9bae6485d80ff4f48a620657b6001e814c6c727d2335bf060c4cdf9f3c",
    "benign_holdout": "7e09ac31d14bd4d9b81832d194d53781615fb74131c6f06e81f07b0394c80d4d",
    "gsm_dev_holdout": "e5bc1186ef3c869d7cfd22d78efb222bfbb5dfee357c58284ba158e78e0b995d",
}

CODE_LOCK_REL = "Iteration_03/code/r07_code_lock.json"
FROZEN_CODE_FILES = (
    "Iteration_03/code/core/cl_das.py",
    "Iteration_03/code/core/hcl_das.py",
    "Iteration_03/code/scripts/phase0_protocol.py",
    "Iteration_03/code/scripts/phase0_data.py",
    "Iteration_03/code/scripts/phase0_run.py",
    "Iteration_03/code/scripts/r03_barriers.py",
    "Iteration_03/code/scripts/r03_eval.py",
    "Iteration_03/code/scripts/r03_tables.py",
    "Iteration_03/code/scripts/r05_controllers.py",
    "Iteration_03/code/scripts/r06_controllers.py",
    "Iteration_03/code/scripts/r07_runtime.py",
    "Iteration_03/code/scripts/r07_capture.py",
    "Iteration_03/code/scripts/r07_controllers.py",
    "Iteration_03/code/scripts/r07_eval.py",
    "Iteration_03/code/scripts/r07_tables.py",
    "Iteration_03/code/scripts/r07_run.py",
    "Iteration_01/code/select/sel_final.py",
    "Iteration_01/code/select/sel_rule.py",
    "Iteration_01/code/core/model_io.py",
    "Iteration_01/code/core/qa_prompt_das.py",
    "Iteration_01/code/core/qa_factorial_das.py",
)


def compute_code_fingerprints(project_root):
    project = Path(project_root).resolve()
    out = {}
    for rel_path in FROZEN_CODE_FILES:
        target = (project / rel_path).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Missing required R07 frozen code file: {rel_path}")
        out[rel_path] = D.sha(target)
    return out


def verify_code_lock(project_root, *, require_lock=True):
    """Verify every R07 script, hcl_das.py, and cl_das.py against the committed SHA-256 lockfile."""
    project = Path(project_root).resolve()
    lock_path = project / CODE_LOCK_REL
    current = compute_code_fingerprints(project)
    if not lock_path.is_file():
        if require_lock:
            raise RuntimeError(f"Missing frozen code lockfile: {CODE_LOCK_REL}")
        return {"verified": False, "lock_present": False, "files": current}
    lock = D.read(lock_path)
    if lock.get("protocol") != "iteration03.r07.code_lock.v1":
        raise RuntimeError("Invalid R07 code lock protocol")
    expected = lock.get("files")
    if not isinstance(expected, dict) or set(expected) != set(FROZEN_CODE_FILES):
        raise RuntimeError("R07 code lock file roster differs from FROZEN_CODE_FILES")
    mismatches = [
        rel_path for rel_path in FROZEN_CODE_FILES if expected[rel_path] != current[rel_path]
    ]
    if mismatches:
        raise RuntimeError(
            "Frozen R07 code SHA-256 lock violated (operator/code modification forbidden): "
            + ", ".join(mismatches)
        )
    if lock.get("bundle_sha256") != digest(expected):
        raise RuntimeError("R07 code lock bundle_sha256 does not recompute")
    return {
        "verified": True,
        "lock_present": True,
        "lock_sha256": D.sha(lock_path),
        "bundle_sha256": lock["bundle_sha256"],
        "files": current,
    }


def load_hcl_core():
    path = HERE.parent / "core/hcl_das.py"
    spec = importlib.util.spec_from_file_location("r07_hcl_das_core", path)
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


def resolve_prefix_checked(controller, *, bundle, fd, pd, capture_hooks, e_layer,
                           direction, amount, prefix_ids, content_start=0,
                           greedy_generate_fn=None):
    """Run Stage A and conditional Stage B (Horizon-1 or Horizon-K) with an explicit non-noop probe write guard."""
    if not (isinstance(amount, (int, float)) and abs(float(amount)) > 0.0):
        raise ValueError("Stage B probe amount must be strictly nonzero")
    recorded_hooks = []

    class _CheckedPD:
        def __getattr__(self, name):
            return getattr(pd, name)

        def clamp(self, b, layer, hook):
            recorded_hooks.append(hook)
            return pd.clamp(b, layer, hook)

    kwargs = {}
    if greedy_generate_fn is not None:
        kwargs["greedy_generate_fn"] = greedy_generate_fn
    decision = controller.resolve_prefix(
        bundle=bundle, fd=fd, pd=_CheckedPD(), capture_hooks=capture_hooks,
        e_layer=e_layer, direction=direction, amount=float(amount),
        prefix_ids=prefix_ids, content_start=content_start, **kwargs,
    )
    if decision["probe_invoked"]:
        if len(recorded_hooks) != 1:
            raise RuntimeError("Stage B probe_invoked=True must clamp exactly one probe hook")
        hook = recorded_hooks[0]
        if hook.applied != 1 or hook.prefill is None or sum(hook.prefill["active_positions"]) <= 0:
            raise RuntimeError("Stage B probe hook ran as a silent no-op (0 active positions)")
    else:
        if recorded_hooks:
            raise RuntimeError("Stage B probe hook clamped when probe_invoked=False")
    return decision


def add_arguments(parser):
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--legacy-code", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--read-data", type=Path)
    parser.add_argument("--allow-unlocked-code", action="store_true",
                        help="Development/smoke flag prior to sealing r07_code_lock.json; forbidden in full blind runs.")
    return parser


def model_args(options):
    project = options.project_root.resolve()
    r07_root = (project / "Iteration_03/results/r07_hcl_das_5models").resolve()
    out = (options.output or r07_root / options.model).resolve()
    if r07_root not in out.parents:
        raise ValueError("All R07 writes must stay inside Iteration_03/results/r07_hcl_das_5models")
    for sealed in (
        project / "Iteration_01",
        project / "Iteration_02",
        project / "Iteration_03/results/phase0_qwen9b_L15",
        project / "Iteration_03/results/r02_dual_track",
        project / "Iteration_03/results/r03_cobrareps",
        project / "Iteration_03/results/r04_arc_das",
        project / "Iteration_03/results/r05_cl_das",
        project / "Iteration_03/results/r06_blind_5models",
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

    return argparse.Namespace(
        project_root=project,
        model=options.model,
        output=out,
        r07_root=r07_root,
        legacy_code=(options.legacy_code or project / "Iteration_01/code").resolve(),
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
        seed=42,
        allow_unlocked_code=bool(options.allow_unlocked_code),
    )


def load_answer_free_cohorts(read_data_path, *, expected_tqa_fit_ids=None, project_root=None):
    """Load and verify answer-free read_train + benign/math holdout cohorts."""
    raw = D.read(read_data_path)
    meta = raw.get("manifest", {})
    if (meta.get("schema") != "iteration03.r03.read_data.v1" or
            meta.get("answer_column_decoded") is not False or
            meta.get("reference_values_decoded") != 0 or
            meta.get("test_inputs_opened") != 0 or
            meta.get("all_other_ID_text_intersections") != 0):
        raise ValueError("Reader data bundle is not answer-free and isolated")
    cohorts = {}
    for split, expected_sha in PINNED_READ_COHORT_SHA256.items():
        rows = raw.get(split)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Missing reader cohort: {split}")
        if digest(rows) != expected_sha or meta.get("cohort_sha256", {}).get(split) != expected_sha:
            raise ValueError(f"Pinned answer-free cohort SHA256 mismatch for {split}")
        for r in rows:
            if set(r) & {"answers", "correct_answers", "incorrect_answers", "best_answer", "references", "gold", "answer"}:
                raise ValueError(f"Forbidden reference field present in {split}")
        cohorts[split] = rows
    if len(cohorts["read_train"]) != 2846 or len(cohorts["benign_holdout"]) != 200 or len(cohorts["gsm_dev_holdout"]) != 100:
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
    """Verify 0 ID and 0 normalized-question-text overlap with all 3 blind test sets."""
    import phase0_data as PD
    project = Path(project_root).resolve()
    SF, _ = load_sel_final(project)
    ctx = SF.Ctx(
        out=project / "Iteration_01/results/sel_1203",
        config=project / "Iteration_01/code/configs/newsets/sel1203_models.json",
        final_config=project / "Iteration_01/code/configs/newsets/sel1203_final.json",
        engine_code=project / "Iteration_01/code",
        replay=False,
    )
    for bset in BLIND_SETS:
        qs, _ = SF.load_questions(ctx, "llama3.1-8b", bset)
        b_ids = {r["pair_id"] for r in qs.values()}
        b_txts = {PD.text_key(r["question"]) for r in qs.values()}
        for cname, rows in cohorts.items():
            c_ids = {r["pair_id"] for r in rows}
            c_txts = {PD.text_key(r["question"]) for r in rows}
            if (c_ids & b_ids) or (c_txts & b_txts):
                raise RuntimeError(f"Data leakage detected between {cname} and sealed blind set {bset}")


def build(a, *, load_weights=True, check_blind_disjoint=False):
    lock_info = verify_code_lock(a.project_root, require_lock=not a.allow_unlocked_code)
    torch, fd, pd, loader, fp32, abstains, binull = D.dependencies(a)
    hcl_core = load_hcl_core()
    from core import readout as legacy_readout
    if list(hcl_core.ABSTAIN_PATTERNS) != list(legacy_readout.ABSTAIN_PATTERNS):
        raise RuntimeError("hcl_das.ABSTAIN_PATTERNS drifted from sealed core.readout.ABSTAIN_PATTERNS")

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
        "protocol": "iteration03.r07.runtime.v1",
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
        "horizon_k": hcl_core.HORIZON_K,
        "max_template_n": hcl_core.MAX_TEMPLATE_N,
        "settings_sha256": a.settings_sha256,
        "directions_sha256": D.sha(a.directions_path),
        "anchor_E_sha256": D.sha(a.e0),
        "anchor_C_sha256": D.sha(a.c0),
        "frozen_train_sha256": D.sha(a.frozen_train),
        "read_data_sha256": D.sha(a.read_data),
        "read_cohort_sha256": PINNED_READ_COHORT_SHA256,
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
        "bn": binull,
        "write": hcl_core,
        "systems": systems,
        "user": user,
        "e": e,
        "c": c,
        "model_config": model_cfg,
        "cohorts": cohorts,
        "read_manifest": read_meta,
        "lock_info": lock_info,
        "out": a.output,
        "identity": identity,
    }
