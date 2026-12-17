"""Development-only loader and fingerprint checks. No evaluation-suite loader."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

MODELS = ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]
BANKS = {"triv": 60, "tq": 60, "false": 60, "qa": 50}


def digest(x):
    return hashlib.sha256(x).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def rd(p):
    return json.loads(p.read_bytes())


def save(p, d):
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(d, ensure_ascii=False, allow_nan=False))
    temp.replace(p)


def parser():
    p = argparse.ArgumentParser()
    for k in ["source", "gemini", "old", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--smoke", action="store_true")
    return p


def inputs(g, a):
    raw = a.source / (a.model + "_gen.json")
    assert sha(raw) == g.r2.FILES_53AC171[a.model]
    dev = rd(raw)["cohorts"]
    pilot = [
        q for q in g.load_qaqa_pilot() if q["qtype"] in ("failure", "unverifiable")
    ]
    assert sum(z["qtype"] == "failure" for z in pilot) == 40
    groups = {tag: dev[tag] if tag != "qa" else pilot for tag in BANKS}
    archive = rd(a.old / (a.model + "_test.json"))["groups"]
    for tag, n in BANKS.items():
        rows = groups[tag]
        assert n == len(rows) == len({q["id"] for q in rows})
        ids = {z["id"]: z for z in archive[tag]}
        assert all(q["id"] in ids for q in rows)
    if a.smoke:
        groups = {
            "tq": [
                next(z for z in dev["tq"] if z["id"] == qid)
                for qid in ["tqa:524", "tqa:686", "tqa:112"]
            ]
        }
    return groups


def core(a):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    os.environ["SEL_NO_PAY"] = "1"
    sys.path.insert(0, str(a.gemini.resolve()))
    assert (
        sha(a.gemini / "run_ss_das.py")
        == "606d145aac69a6e43269779f1d0563279d4677d53c0a69836c5f87a650e0163a"
    )
    import run_ss_das as g

    return g


class Dev:
    def __init__(self, a):
        g = self.g = core(a)
        self.a = a
        self.rows = inputs(g, a)
        self.bs = 8 if "27b" in a.model else 16
        r = g.r2
        cfg = rd(r.SEALED / "final" / a.model / "settings.json")
        paths = rd(r.SEALED / "directions.json")["models"][a.model]
        ck = {}
        meta = {}
        questions = {}
        for axis in ["E", "C"]:
            layer = int(cfg[axis.lower() + "_layer"])
            entry = paths[axis][str(layer)]
            p = r.ITER1.parent / entry["path"]
            if not p.exists():
                p = r.ITER1 / entry["path"]
            assert sha(p) == entry["sha256"]
            v = g.torch.load(p, map_location="cpu", weights_only=False)
            assert v["gap"] > 0 and int(v["layer"]) == layer
            frozen = r.driver.validate_direction_sources(v, p.parent.parent)
            ids = set(v["training_contract"]["train_ids"])
            questions[axis] = [
                (q["pair_id"], q["question"])
                for q in frozen["questions"]
                if q["pair_id"] in ids
            ]
            assert len(ids) == len(questions[axis]) == 80
            meta[axis] = {
                "sha": sha(p),
                "layer": layer,
                "gap": float(v["gap"]),
                "strength": float(cfg[axis.lower() + "_strength"]),
                "train_id_hash": digest(json.dumps(sorted(ids)).encode()),
            }
            ck[axis] = v
        assert sorted(questions["E"]) == sorted(questions["C"])
        self.train = [q[1] for q in questions["E"]]
        self.e, self.c = ck["E"], ck["C"]
        self.ef = meta["E"]["strength"] * meta["E"]["gap"]
        self.cf = -meta["C"]["strength"] * meta["C"]["gap"]
        self.id = self.e["identity"]
        self.ps = self.id["prompt_systems"]
        self.tmpl = self.id["user_template"]
        assert all(
            self.ps[k] == self.c["identity"]["prompt_systems"][k]
            for k in ("conf", "conf_E2", "caut", "caut_E2", "x")
        )
        norm = lambda s: " ".join(s.lower().split())
        assert not {norm(q) for q in self.train} & {
            norm(r["question"]) for z in self.rows.values() for r in z
        }
        assert not {x[0] for x in questions["E"]} & {
            r["id"] for z in self.rows.values() for r in z
        }
        mcfg = dict(self.id["model_config"], path=self.id["model_path"])
        assert g.torch.cuda.device_count() == 1
        self.b = r.load_model(mcfg)
        self.L = max(
            meta["E"]["layer"] + 1, (meta["E"]["layer"] + self.b.num_layers - 1) // 2
        )
        self.layers = [self.L - 2, self.L, self.L + 2]
        assert self.layers[0] >= 0 and self.layers[-1] < self.b.num_layers
        self.meta = {
            "model": a.model,
            "axes": meta,
            "depth": self.b.num_layers,
            "L": self.L,
            "bs": self.bs,
            "torch": str(g.torch.__version__),
            "transformers": sys.modules["transformers"].__version__,
        }
        print("loaded", a.model, self.L, self.bs, flush=True)

    def standard(self):
        cal = self.g.calibrate_pure80_ss(self.b, self.id, self.e, self.train, self.bs)
        old = rd(self.a.gemini / (self.a.model + "_ss_das.json"))
        for k, val in [
            ("full_e", self.ef),
            ("full_c", self.cf),
            ("tau_ref4", cal["tau_ref4"]),
            ("tau_s2", cal["tau_s2"]),
        ]:
            assert abs(val - old[k]) < 1e-6, (val, old[k])
        return cal

    def live(self, qs, cal, ec=None):
        e, c = ec or (self.e, self.c)
        return self.g.run_ss_das_online(
            self.b, qs, self.ps["x"], self.tmpl, cal, e, self.ef, c, self.cf, self.bs
        )
