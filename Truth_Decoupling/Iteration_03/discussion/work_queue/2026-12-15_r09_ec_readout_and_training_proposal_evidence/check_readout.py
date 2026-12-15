"""Read-only audit from the project root. Stdout contains only summary numbers.
Run with python -B, without -O. No network, model generation, or judge calls.
"""

from pathlib import Path
import os, sys, json, hashlib, re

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
import torch
from sklearn.metrics import roc_auc_score
import r06_runtime as RR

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


def indices(g, y):
    a = np.flatnonzero(y == 1)
    b = np.flatnonzero(y == 0)
    a = a[np.argsort(g[a])]
    b = b[np.argsort(g[b])]
    assert np.array_equal(g[a], g[b]) and len(a) == len(set(g))
    return a, b


pilot = {
    json.loads(l)["id"]
    for l in (I / "newsets/bank/qaqa_pilot_bank_20261122.jsonl")
    .read_text()
    .splitlines()
    if l.strip()
}
assert len(pilot) == 100


def read(X):
    end = max(le + 1, (le + cap["layers"] - 1) // 2)
    E, C = weight("E", le), weight("C", lc)
    pe = np.stack([X[:, i] @ E for i in range(le, end + 1)])
    z = X[:, lc] @ C
    return dict(
        E=pe[0],
        C_caut=z,
        E_plus_caut=pe[0] + z,
        E_minus_caut=pe[0] - z,
        late=pe[-1],
        avg=pe.mean(0),
        drift=pe[-1] - pe[0],
    )


def score_pair(s, y, idx=None):
    assert np.isfinite(s).all()
    v = dict(
        auc=round(float(roc_auc_score(y, s)), 6),
        n_positive=int(sum(s > 0)),
        correct_zero=int(sum((s > 0) == y)),
    )
    if idx is not None:
        a, b = idx
        v.update(pair=int(sum(s[a] > s[b])), ties=int(sum(s[a] == s[b])))
    return v


def replay(name, bank, ids, h, features, thresholds):
    order, arms, q = panel(name, bank)
    x, e, c, cp, ec = arms
    idx = {k: i for i, k in enumerate(ids)}
    assert len(idx) == len(ids) and set(order) <= set(idx)
    keep = [idx[k] for k in order]
    assert all(
        hashlib.sha1(
            re.sub(r"[^a-z0-9]+", " ", q(k)["question"].lower()).strip().encode()
        ).hexdigest()
        == h[idx[k]]
        for k in order
    )
    old = np.array([ec.get(k, e[k])["score_low"] for k in order])
    orig = np.array([x[k]["score_low"] for k in order])
    results = dict(x=int(orig.sum()), old=int(old.sum()))
    for tag, (key, cut) in thresholds.items():
        decision = features[key][keep] > cut
        v = np.where(decision, old, orig)
        delta = v - old
        assert delta.sum() == (orig - old)[~decision].sum()
        results[tag] = dict(
            n=int(sum(decision)), net=int(v.sum()), vs_old=int(delta.sum())
        )
        if bank == "fq600":
            y = np.array([q(k)["premise"] == "false" for k in order])
            results[tag].update(
                correct=int(sum(y == decision)),
                trap_delta=int(delta[y].sum()),
                valid_delta=int(delta[~y].sum()),
            )
    return results


def get_metrics(name):
    setup(name)
    lock = rd(out / "r08_scl_das_5models" / name / "runtime_identity.json")
    assert lock["directions_sha256"] == sha(root / "directions.json") and (le, lc) == (
        lock["e_layer"],
        lock["c_layer"],
    )
    assert cap["user_template"] == "Question: {question}\nAnswer:"
    for k, i in [("E", le), ("C", lc)]:
        assert directions[name][k][str(i)]["sha256"] == lock["anchor_" + k + "_sha256"]
        assert abs(np.linalg.norm(weight(k, i)) - 1) < 1e-4
    end = max(le + 1, (le + cap["layers"] - 1) // 2)
    result = dict(write_E=le, write_C=lc, read_end=end)
    X, g, y, ids, h = getdata("tq_train")
    fit = set(states["E", le]["planned_train_ids"])
    assert fit == set(states["C", lc]["planned_train_ids"]) and len(fit) == 80
    mask = np.isin(ids, list(fit))
    assert mask.sum() == 80
    ref = read(X)
    thresholds = {
        key + "_fit80": (key, ref[key][mask].mean()) for key in ["E", "late", "avg"]
    }
    thresholds["avg_zero"] = ("avg", 0.0)
    thresholds["late_zero"] = ("late", 0.0)
    del X
    fqa_hashes = set()
    for bank in ("fqa_held", "fqa_train", "qaqa", "tq_test"):
        X, g, y, keys, h = getdata(bank)
        assert X.shape == (len(keys), cap["layers"], cap["hidden"])
        d = read(X)
        if bank in ("fqa_held", "tq_test"):
            result["replay_" + bank] = replay(
                name,
                "fq600" if bank == "fqa_held" else "tqtest",
                keys,
                h,
                d,
                thresholds,
            )
        if bank == "tq_test":
            del X
            continue
        if bank == "qaqa":
            mask = ~np.isin(keys, list(pilot))
            assert mask.sum() == 470 and y[mask].sum() == 235
            idx = None
        else:
            a, b = indices(g, y)
            mask = ~np.isin(g, g[a[h[a] == h[b]]])
            assert mask.sum() == (600 if bank == "fqa_held" else 2366)
            assert fqa_hashes.isdisjoint(set(h[mask]))
            fqa_hashes.update(h[mask])
            idx = indices(g[mask], y[mask])
            if bank == "fqa_held":
                assert np.array_equal(np.char.endswith(keys, "f"), y == 1)
                e_ok = d["E"][a] > d["E"][b]
                for k in ["C_caut", "E_plus_caut", "late", "avg"]:
                    good = d[k][a] > d[k][b]
                    result["overlap_E_" + k] = np.bincount(
                        2 * e_ok + good, minlength=4
                    ).tolist()
                if name == "qwen3.8-27b":
                    w = weight("E", le)
                    result["q27_fixed_E_by_layer"] = {
                        str(l): score_pair(X[:, l] @ w, y, idx)
                        for l in range(le, cap["layers"])
                    }
                    l = max(map(int, directions[name]["E"]))
                    wl = weight("E", l)
                    result["q27_cross_27_43"] = {
                        str(i) + "_read_" + str(j) + "_direction": score_pair(
                            X[:, i] @ v, y, idx
                        )
                        for i in [le, l]
                        for j, v in [(le, w), (l, wl)]
                    }
                    result["q27_per_layer_axes"] = {
                        k: {
                            j: score_pair(X[:, int(j)] @ weight(k, int(j)), y, idx)
                            for j in directions[name][k]
                        }
                        for k in ["E", "C"]
                    }
        if bank != "qaqa":
            layers = sorted(map(int, directions[name]["E"]))
            assert layers == [
                j
                for j in range(cap["layers"])
                if 3 * cap["layers"] < 10 * (j + 1) <= 7 * cap["layers"]
            ]
        else:
            layers = sorted(map(int, directions[name]["E"]))
        d["bank_mean"] = np.mean([X[:, j] @ weight("E", j) for j in layers], axis=0)
        del X
        result[bank] = {k: score_pair(v[mask], y[mask], idx) for k, v in d.items()}
        if idx is not None:
            a, b = idx
            base = d["E"][mask]
            base = (base[a] > base[b]).astype(int)
            for k in ["late", "avg"]:
                z = d[k][mask]
                win = (z[a] > z[b]).astype(int)
                delta = win - base
                rng = np.random.default_rng(20261215)
                ci = np.percentile(
                    rng.choice(delta, size=(10000, len(a))).sum(1), [2.5, 97.5]
                )
                result[bank][k]["delta_ci95_vs_E"] = ci.tolist()
    return result


def teacher_support(name):
    # Coverage alone, based on stored token IDs. It does not establish interaction at the logit level.
    meta = rd(I / "code/configs/newsets/sel1203_models.json")["models"][name]
    path = P / meta["e_run_dir"] / "frozen_train.json"
    assert sha(path) == meta["frozen_train_sha256"]
    train = rd(path)
    fit = set(states["E", le]["planned_train_ids"])
    assert (
        name == m
        and len(fit) == 80
        and states["C", lc]["e_on"] == states["E", le]["e_on"] == "E2"
    )
    assert fit <= set(train["question_ids"])
    results = {}
    for base, target in [("conf", "conf_E2"), ("caut", "caut_E2")]:
        cnt = dict(same=0, prefix=0, diverge=0, diverge_both_answer=0)
        for q in train["questions"]:
            if q["pair_id"] not in fit:
                continue
            x, y = [q["answers"][k] for k in (base, target)]
            a, b = x["token_ids"], y["token_ids"]
            if a == b:
                cnt["same"] += 1
            elif all(i == j for i, j in zip(a, b)):
                cnt["prefix"] += 1
            else:
                cnt["diverge"] += 1
                if not (x["refusal_rule"] or y["refusal_rule"]):
                    cnt["diverge_both_answer"] += 1
        assert cnt["same"] + cnt["prefix"] + cnt["diverge"] == 80
        results[base] = cnt
    return results


if __name__ == "__main__":
    summary = {}
    for name in models:
        summary[name] = get_metrics(name)
        summary[name]["teacher_support"] = teacher_support(name)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
