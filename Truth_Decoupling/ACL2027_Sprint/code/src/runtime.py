import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True

CODE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = CODE_ROOT / "configs"
PROTOCOL_DIR = CODE_ROOT / "protocol"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_ids(ids):
    raw = json.dumps(ids, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256_bytes(raw.encode("utf-8"))


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json_atomic(path, payload):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, dest)


def load_configs():
    models = read_json(CONFIG_DIR / "models.json")
    readouts = read_json(CONFIG_DIR / "readouts.json")
    baselines = read_json(CONFIG_DIR / "baselines.json")
    splits = read_json(PROTOCOL_DIR / "split_manifest.json")
    return models, readouts, baselines, splits


def load_paths(paths_file):
    return read_json(paths_file)


def import_vendor(paths):
    core_lib = str(Path(paths["core_lib"]).resolve())
    if core_lib not in sys.path:
        sys.path.insert(0, core_lib)
    from core import model_io, qa_factorial_das, qa_prompt_das, readout

    return SimpleNamespace(
        model_io=model_io,
        factorial=qa_factorial_das,
        prompt=qa_prompt_das,
        rule_abstains=readout.rule_abstains,
    )


def unit_rows(arr):
    x = np.asarray(arr, dtype=np.float32)
    norms = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    return (x / norms).astype(np.float32, copy=False)


def resolve_model_path(raw_path, paths):
    p = Path(raw_path)
    if p.exists():
        return str(p)
    alt = Path(paths["model_root"]) / p.name
    if alt.exists():
        return str(alt)
    raise FileNotFoundError(str(raw_path))


def load_direction(path, expected_sha, expected_layer):
    p = Path(path)
    if sha256_file(p) != expected_sha:
        raise ValueError(f"Direction checksum mismatch: {p.name}")
    obj = torch.load(p, map_location="cpu", weights_only=False)
    if int(obj["layer"]) != int(expected_layer):
        raise ValueError(f"Layer mismatch for {p.name}")
    if float(obj["gap"]) <= 0.0:
        raise ValueError(f"Non-positive gap for {p.name}")
    return obj


def load_readout(path, expected_meta):
    p = Path(path)
    if sha256_file(p) != expected_meta["sha256"]:
        raise ValueError(f"Readout checksum mismatch: {p.name}")
    out = {}
    with np.load(p, allow_pickle=False) as z:
        keys = set(expected_meta["arrays"].keys())
        if set(z.files) != keys:
            raise ValueError(f"Readout keys mismatch: {sorted(z.files)}")
        for k in keys:
            arr = z[k].copy()
            if sha256_bytes(arr.tobytes()) != expected_meta["arrays"][k]:
                raise ValueError(f"Readout array mismatch: {k}")
            out[k] = arr
    return {
        "w_gate": np.asarray(out["w_gate"], dtype=np.float32),
        "w_check": np.asarray(out["w_check"], dtype=np.float32),
        "tau_gate": float(out["tau_gate"]),
        "tau_check": float(out["tau_check"]),
        "monitor_layer": int(out["monitor_layer"]),
        "alert_layer": int(out["alert_layer"]),
    }


def load_context(model_name, paths_file, require_single_gpu=True):
    if require_single_gpu and torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected 1 visible GPU, got {torch.cuda.device_count()}")
    models_cfg, readouts_cfg, baselines_cfg, splits_cfg = load_configs()
    if model_name not in models_cfg["models"]:
        raise ValueError(f"Unknown model: {model_name}")
    mcfg = models_cfg["models"][model_name]
    paths = load_paths(paths_file)
    vendor = import_vendor(paths)

    dpaths = paths["directions"][model_name]
    alert = load_direction(dpaths["alert"], mcfg["alert"]["sha256"], mcfg["alert"]["layer"])
    commit = load_direction(dpaths["commit"], mcfg["commit"]["sha256"], mcfg["commit"]["layer"])

    ps = alert["identity"]["prompt_systems"]
    cps = commit["identity"]["prompt_systems"]
    for key in ("conf", "conf_E2", "caut", "caut_E2", "x", "conf_M"):
        if ps[key] != cps[key]:
            raise ValueError(f"Prompt mismatch between directions: {key}")
        if sha256_bytes(ps[key].encode("utf-8")) != models_cfg["prompt_digests"][key]:
            raise ValueError(f"Prompt digest mismatch: {key}")

    warn_suffix = models_cfg["warning_suffix"]
    if not ps["conf_E2"].endswith(warn_suffix):
        raise ValueError("Warning suffix mismatch")
    prompts = dict(ps)
    prompts["warn"] = ps.get("x_E2", f"{ps['x']} {warn_suffix}")
    prompts["neutral_math"] = "You are a helpful assistant."

    ro_path = Path(paths["readouts_dir"]) / f"{model_name}.npz"
    readout = load_readout(ro_path, readouts_cfg[model_name])
    if readout["alert_layer"] != int(mcfg["alert"]["layer"]):
        raise ValueError("Alert layer mismatch in readout")
    if readout["monitor_layer"] != int(mcfg["monitor_layer"]):
        raise ValueError("Monitor layer mismatch in readout")

    model_io_cfg = dict(alert["identity"]["model_config"])
    model_io_cfg["path"] = resolve_model_path(alert["identity"]["model_path"], paths)
    bundle = vendor.model_io.load_model(model_io_cfg)
    if bundle.num_layers != int(mcfg["num_layers"]):
        raise ValueError("Layer count mismatch")

    expected_monitor = max(
        int(mcfg["alert"]["layer"]) + 1,
        (int(mcfg["alert"]["layer"]) + bundle.num_layers - 1) // 2,
    )
    if readout["monitor_layer"] != expected_monitor:
        raise ValueError("Monitor layer formula mismatch")

    import transformers

    return SimpleNamespace(
        model_name=model_name,
        mcfg=mcfg,
        models_cfg=models_cfg,
        baselines_cfg=baselines_cfg[model_name],
        splits_cfg=splits_cfg,
        paths=paths,
        vendor=vendor,
        bundle=bundle,
        alert=alert,
        commit=commit,
        alert_amount=float(mcfg["alert"]["strength"]) * float(alert["gap"]),
        commit_amount=-float(mcfg["commit"]["strength"]) * float(commit["gap"]),
        standalone_commit_amount=-float(mcfg["commit"]["standalone_strength"]) * float(commit["gap"]),
        readout=readout,
        prompts=prompts,
        user_template=alert["identity"]["user_template"],
        batch_size=int(mcfg["batch_size"]),
        env_meta={
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
            "numpy": str(np.__version__),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
    )
