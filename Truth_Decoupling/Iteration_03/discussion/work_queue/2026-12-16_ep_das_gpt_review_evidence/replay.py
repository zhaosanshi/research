"""Read-only audit from the project root. Stdout contains only summary numbers.
Run with python -B, without -O. No network, model generation, or judge calls.
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ.update(
    SEL_NO_PAY="1",
    CUDA_VISIBLE_DEVICES="",
    HF_HUB_OFFLINE="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
if not __debug__:
    raise RuntimeError("Assertion checks are required")
sys.dont_write_bytecode = True
P = Path.cwd()
I = P / "Iteration_01"
R = P / "Iteration_03"
out = R / "results"
sys.path[:0] = [str(R / "code/scripts"), str(I / "code")]


def rd(f):
    return json.loads(Path(f).read_text())


import numpy as np
import r06_runtime as RR
import torch
from sklearn.metrics import roc_auc_score

SF, _ = RR.load_sel_final(P)
root = I / "results/sel_1203"
ctx = SF.Ctx(
    out=root,
    config=I / "code/configs/newsets/sel1203_models.json",
    final_config=I / "code/configs/newsets/sel1203_final.json",
    engine_code=I / "code",
    replay=False,
)
models = ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]


def panel(m, b):
    base = root / "final" / m
    cfg = rd(base / "settings.json")
    ks = [cfg[k] for k in ("e_cell", "c_cell", "cprime_cell", "pair_cell")]
    data = [rd(base / "records" / b / x / "scores.json") for x in ["x"] + ks]
    assert all(
        doc["status"] == "complete"
        and doc["judge_contract"] == cfg["judge_contract"]
        and doc["model"] == m
        and doc["set"] == b
        for doc in data
    )
    qs, info = SF.load_questions(ctx, m, b)

    def q(qid):
        return SF.question_of(qs, info["prefix"], qid)

    order = data[0]["order"]
    assert all(doc["order"] == order for doc in data[1:4])
    ids = [
        i for i in order if not ctx.gold_is_abstention(q(i)["gold"], q(i)["question"])
    ]
    assert len(ids) == {"tqtest": 523, "fq600": 600, "fq772": 772}[b]
    x, e, c, cp, ec = [a["items"] for a in data]
    assert all(
        (i in ec) == (not x[i]["answered"] and not e[i]["answered"]) for i in order
    )
    return ids, (x, e, c, cp, ec), q


directions = rd(root / "directions.json")["models"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def setup(name):
    global cap, old, m, le, lc, states
    m = name
    a = rd(root / "final" / name / "settings.json")
    le, lc = a["e_layer"], a["c_layer"]
    old = I / "newsets/gate_1126" / m
    cap = rd(old / "capture_gate_1126.json")
    states = {}


def weight(k, l):
    if (k, l) not in states:
        meta = directions[m][k][str(l)]
        p = P / meta["path"]
        assert sha(p) == meta["sha256"]
        ck = torch.load(p, weights_only=False, map_location="cpu")
        assert (
            ck["layer"] == l
            and ck["identity"]["prompt_systems"]["x"] == cap["systems"]["x"]
        )
        states[k, l] = ck
    return states[k, l]["w"].double().numpy()


def getdata(bank):
    f = old / (bank + "_gate_1126.npz")
    assert sha(f) == cap["sets"][bank]["npz_sha256"]
    with np.load(f, allow_pickle=False) as dat:
        return dat["feats"], dat["groups"], dat["labels"], dat["keys"], dat["text_sha1"]


def replay(name):
    setup(name)
    cfg = rd(root / "final" / m / "settings.json")
    w = weight("E", le)
    assert states["E", le]["training_contract"]["rows"]["plus_minus"] == [
        ["conf_E2", "conf"]
    ]
    r = max(map(int, directions[name]["E"]))
    mid = (le + cap["layers"] - 1) // 2
    weight("E", r)
    hi = states["E", r]
    gap = float(hi["md_norm"] * hi["w_md"].double().numpy() @ w)

    def rdset(tag):
        X, _, y, keys, h = getdata(tag)
        z = X[:, r].astype("float64") @ w
        later = X[:, mid].astype("float64")
        return (
            z,
            later @ w,
            (later @ w) / np.linalg.norm(later, axis=1),
            y,
            list(keys),
            h,
        )

    ref = rdset("triviaqa_tune")[0]

    def coef(z):
        return 1 / (
            1 + np.exp(-np.clip(gap / ref.var() * (z - ref.mean() - gap / 2), -40, 40))
        )

    out = {"layers": [le, r, mid], "gap": gap, "C_full": cfg["c_strength"]}
    tq = rdset("tq_test")
    fq = rdset("fqa_held")
    out["auc_fq"] = [roc_auc_score(fq[3], v) for v in fq[:3]]
    out["auc_fq_lambda"] = roc_auc_score(fq[3], coef(fq[0]))
    assert abs(out["auc_fq"][0] - out["auc_fq_lambda"]) < 1e-6
    y = fq[3]
    out["lambda_hit_count"] = [int(sum(coef(fq[0][y == v]) >= 0.5)) for v in [0, 1]]
    out["tq_vs_valid_raw"] = roc_auc_score(
        np.r_[np.ones(len(tq[0])), np.zeros(sum(y == 0))], np.r_[tq[0], fq[0][y == 0]]
    )
    for bank, paneldata in [("tqtest", tq), ("fq600", fq)]:
        z, _, _, labels, keys, hashes = paneldata
        ids, (x, e, _c, _cp, ec), q = panel(m, bank)
        order = {k: j for j, k in enumerate(keys)}
        assert len(order) == len(keys) and set(ids) <= set(order)
        lam = dict(zip(keys, coef(z)))
        full = cfg["c_strength"]
        ladder = {full: ec}
        for j in range(1, round(4 * full)):
            a = j / 4
            obj = rd(
                root
                / "stage_c"
                / "judged"
                / m
                / bank
                / f"pairC_s{a:.2f}"
                / "scores.json"
            )
            assert (
                obj["status"] == "complete"
                and obj["judge_contract"] == cfg["judge_contract"]
                and obj["model"] == m
                and obj["set"] == bank
            )
            assert obj["items"].keys() == ec.keys()
            ladder[a] = obj["items"]
        for group in ["tq"] if bank == "tqtest" else ["valid", "false"]:
            rows = []
            for k in ids:
                i = order[k]
                assert (
                    hashlib.sha1(
                        re.sub(r"[^a-z0-9]+", " ", q(k)["question"].lower())
                        .strip()
                        .encode()
                    ).hexdigest()
                    == hashes[i]
                )
                if bank == "fq600":
                    assert labels[i] == int(q(k)["premise"] == "false")
                    if labels[i] != int(group == "false"):
                        continue
                r3 = x[k]["answered"] and not e[k]["answered"]
                r4 = k in ec
                opened = lam[k] >= 0.5
                s0 = x[k]["score_low"]
                s1 = e[k]["score_low"]
                s4 = ec[k]["score_low"] if r4 else 0
                dose = lam[k] * full
                step = int(np.floor(4 * dose + 0.5))
                snapped = ladder[step / 4][k]["score_low"] if r4 and step else 0
                rows.append(
                    [
                        s0,
                        s1,
                        s4,
                        int(r3),
                        int(r4),
                        -s0 * int(r3),
                        -s0 * int(r3 and opened),
                        s4 * int(opened),
                        snapped,
                        int(r4 and opened),
                    ]
                )
            v = np.array(rows)
            a = v.sum(0).tolist()
            assert len(rows) == (523 if group == "tq" else 300)
            old = a[1] + a[2]
            third = a[6] - a[5]
            out[group] = {
                "n": len(rows),
                "x": a[0],
                "E": a[1],
                "old": old,
                "n3": a[3],
                "n4": a[4],
                "r3_old": a[5],
                "r3_gate": a[6],
                "r4_old": a[2],
                "r4_gate": a[7],
                "r4_nearest": a[8],
                "r4_kept": a[9],
                "only_r3_delta": third,
                "only_r4_delta": a[7] - a[2],
                "both_delta": third + a[7] - a[2],
                "r3_nearest_delta": third + a[8] - a[2],
            }
    return out


if __name__ == "__main__":
    print(json.dumps({m: replay(m) for m in models}, indent=1, allow_nan=False))
