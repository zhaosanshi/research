"""R05 runtime isolated from the archived R02, R03, and R04 inputs."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase0_run as D
from phase0_protocol import digest
from phase0_judge import CacheProjector

MODELS = {
    "qwen3.5-9b": (15, 15, 2.0, 2.0, 191),
    "llama3.1-8b": (16, 17, 3.0, 1.75, 192),
}


def add_arguments(parser):
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--legacy-code", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--r02-root", type=Path)
    return parser


def model_args(options):
    project = options.project_root.resolve()
    results = project / "Iteration_03/results"
    source = (options.r02_root or results / "r02_dual_track" / options.model).resolve()
    r03_root = results / "r03_cobrareps"
    r04_root = results / "r04_arc_das"
    r05_root = results / "r05_cl_das"
    out = (options.output or r05_root / options.model).resolve()
    if r05_root != r05_root.resolve() or r05_root not in out.parents:
        raise ValueError("R05 writes must stay in the R05 result tree")
    for prior in (source, r03_root / options.model, r04_root / options.model):
        if out == prior or prior in out.parents:
            raise ValueError("Refusing to write into an archived input run")
    e_layer, c_layer, s_e, s_c, count = MODELS[options.model]
    anchor = project / "Iteration_01/results/relayer_1128" / options.model / "run_E2"
    return argparse.Namespace(
        project_root=project, model=options.model, output=out, source=source,
        r03=r03_root / options.model, r04=r04_root / options.model,
        legacy_code=options.legacy_code or project / "Iteration_01/code",
        data=source / "private/data.json",
        model_config=source / "private/model_config.json",
        e0=anchor / "dirs" / f"E_L{e_layer}.pt", c0=anchor / "dirs" / f"C_L{c_layer}.pt",
        frozen_train=anchor / "frozen_train.json",
        e_layer=e_layer, c_layer=c_layer, sE=s_e, sC=s_c,
        tune_n=count, batch_size=8, max_new_tokens=48, seed=42,
    )


def build(a, question_only=False):
    torch, fd, pd, loader, fp32, abstains, binull = D.dependencies(a)
    if question_only:
        from r03_data import project_prior
        data, _ = project_prior(a.data)
    else:
        source = CacheProjector(a.data.read_text())
        fields = source.members()
        wanted = ("manifest", "tqa_fit", "tqa_val", "tqa_tune", "fqa_dev", "benign_holdout")
        data = {k: source.get(fields, k) for k in wanted}
    r03_parent = D.read(a.r03 / "runtime_identity.json")
    if digest({k: v for k, v in r03_parent.items() if k != "fingerprint"}) != r03_parent["fingerprint"]:
        raise ValueError("R03 parent identity differs")
    r04_parent = D.read(a.r04 / "runtime_identity.json")
    if digest({k: v for k, v in r04_parent.items() if k != "fingerprint"}) != r04_parent["fingerprint"]:
        raise ValueError("R04 parent identity differs")
    if r04_parent.get("r03_parent") != r03_parent["fingerprint"]:
        raise ValueError("R04 parent does not descend from R03 parent")
    gate0 = D.read(a.r03 / "summaries/gate0.json")
    if gate0["capture_identity"]["runtime_fingerprint"] != r03_parent["fingerprint"]:
        raise ValueError("R03 reader belongs to another parent")
    if any(r03_parent[k] != v for k, v in {
        "model": a.model, "e_layer": a.e_layer, "c_layer": a.c_layer,
        "sE": a.sE, "sC": a.sC, "data_sha256": D.sha(a.data),
        "anchor_E_sha256": D.sha(a.e0), "anchor_C_sha256": D.sha(a.c0),
    }.items()):
        raise ValueError("Frozen R03 anchor differs")
    setup = D.read(a.source / "summaries/setup.json")
    old = D.read(a.source / "runtime_identity.json")
    if not setup["passed"] or setup["fingerprint"] != old["fingerprint"]:
        raise ValueError("Unverified R02 input")
    for key in ("data", "model_config", "e0", "c0", "frozen_train"):
        if D.sha(getattr(a, key)) != old["sources"][key]:
            raise ValueError(f"Sealed input changed: {key}")
    for key, count in (("tqa_fit", 80), ("tqa_val", 16), ("tqa_tune", a.tune_n),
                       ("fqa_dev", 100), ("benign_holdout", 200)):
        if len(data[key]) != count or (not question_only and digest(data[key]) != data["manifest"]["projection_sha256"][key]):
            raise ValueError(f"Unexpected cohort: {key}")
    if old["legacy_sources"] != a._legacy_fingerprints:
        raise ValueError("Legacy model dependencies have changed")
    e = torch.load(a.e0, map_location="cpu", weights_only=False)
    c = torch.load(a.c0, map_location="cpu", weights_only=False)
    config = D.read(a.model_config)
    bundle = loader(config.get("model_config", config))
    bundle.model.eval()
    for parameter in bundle.model.parameters():
        parameter.requires_grad_(False)
    systems = e["identity"]["prompt_systems"]
    user = D.user_template(a)
    if user != "Question: {question}\nAnswer:":
        raise ValueError("Unexpected frozen user template")
    identity = {
        "protocol": "iteration03.r05.runtime.v1", "model": a.model,
        "r04_parent": r04_parent["fingerprint"],
        "r03_parent": r03_parent["fingerprint"],
        "r03_gate0_sha256": D.sha(a.r03 / "summaries/gate0.json"),
        "r02_parent": old["fingerprint"], "e_layer": a.e_layer, "c_layer": a.c_layer,
        "sE": a.sE, "sC": a.sC, "tune_n": a.tune_n, "anchor_E_sha256": D.sha(a.e0),
        "anchor_C_sha256": D.sha(a.c0), "data_sha256": D.sha(a.data),
        "prepared_sha256": setup["prepared_sha256"], "legacy_sources": a._legacy_fingerprints,
        "runtime_source_sha256": D.sha(__file__),
    }
    identity["fingerprint"] = digest(identity)
    if old["fingerprint"] != r03_parent["r02_parent"] or setup["prepared_sha256"] != r03_parent["prepared_sha256"]:
        raise ValueError("Frozen R02 training provenance differs from R03")
    return {
        "torch": torch, "fd": fd, "pd": pd, "fp32": fp32, "bundle": bundle,
        "abstains": abstains, "bn": binull, "backend": binull.backend_from_legacy(fd, pd),
        "systems": systems, "user": user, "e": e, "c": c, "data": data, "out": a.output,
        "identity": identity,
    }
