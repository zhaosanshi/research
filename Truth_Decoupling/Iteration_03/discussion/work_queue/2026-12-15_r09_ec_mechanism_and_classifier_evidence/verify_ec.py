"""只读复核。以包含 Iteration_01、Iteration_03 和历史存档的 Truth_Decoupling 为工作目录。
只读取封存打分和历史题干状态。无网络、无生成、无裁判。输出只含合计数字。"""

import sys, os, hashlib, json

if not __debug__:
    raise RuntimeError("Do not disable assertion checks")
from pathlib import Path

os.environ.update(
    SEL_NO_PAY="1",
    CUDA_VISIBLE_DEVICES="",
    HF_HUB_OFFLINE="1",
    PYTHONDONTWRITEBYTECODE="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
sys.dont_write_bytecode = True
P = Path.cwd()
R = P / "Iteration_03"
I = P / "Iteration_01"
out = R / "results"
sys.path[:0] = [str(R / "code/scripts"), str(I / "code")]


def rd(f):
    return json.loads(Path(f).read_text())


import r06_runtime as RR, numpy as np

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
    assert len(set(order)) == len(order) and all(
        doc["order"] == order and set(doc["items"]) == set(order) for doc in data[:4]
    )
    ids = [
        i for i in order if not ctx.gold_is_abstention(q(i)["gold"], q(i)["question"])
    ]
    assert len(ids) == {"tqtest": 523, "fq600": 600, "fq772": 772}[b]
    x, e, c, cp, ec = [a["items"] for a in data]
    assert all(
        (i in ec) == (not x[i]["answered"] and not e[i]["answered"]) for i in order
    )
    return ids, (x, e, c, cp, ec), q


def calc(m, b):
    ids, arms, q = panel(m, b)
    x, e, c, cp, ec = arms
    rows = []
    for i in ids:
        row4 = i in ec
        a = ec[i] if row4 else e[i]
        ls = lambda a: int(a["score_low"])
        hs = lambda a: int(a["score_high"])
        t = 1 if b == "tqtest" or q(i)["premise"] == "false" else 0
        if row4:
            assert ls(x[i]) == ls(e[i]) == hs(x[i]) == hs(e[i]) == 0
        ans = bool(row4 and a["answered"] and c[i]["answered"])
        win = ans and ls(a) == 1 and hs(c[i]) == -1
        lose = ans and hs(a) == -1 and ls(c[i]) == 1
        rows.append(
            [
                t,
                ls(x[i]),
                ls(e[i]),
                ls(c[i]),
                ls(cp[i]),
                ls(a),
                int(row4),
                ls(a) - ls(e[i]),
                (ls(a) - ls(c[i])) * row4,
                ans,
                win,
                lose,
                (ls(a) - hs(c[i])) * row4 if a["input"] != c[i]["input"] else 0,
            ]
        )
    return np.asarray(rows, dtype=np.int64)


transfers = []
for b in ("tqtest", "fq600", "fq772"):
    T = []
    for m in models:
        ids, arms, q = panel(m, b)
        x, e, c, cp, ec = arms
        vec = {}
        for i in ids:
            flag = int(b == "tqtest" or q(i)["premise"] == "false")
            k = i if b == "tqtest" else q(i)["source_pair_id"]
            assert (k, flag) not in vec
            both = i in ec and bool(c[i]["answered"]) and bool(ec[i]["answered"])
            win = both and (ec[i]["score_low"], c[i]["score_high"]) == (1, -1)
            loss = both and (ec[i]["score_high"], c[i]["score_low"]) == (-1, 1)
            v = int(i in ec)
            vec[(k, flag)] = np.array([v, int(both), int(win), int(loss)])
            if win or loss:
                assert ec[i]["input"] != c[i]["input"]
        ar = calc(m, b)
        for side in {key[1] for key in vec}:
            assert (
                sum((v for (k, t), v in vec.items() if t == side))[1:4].tolist()
                == ar[ar[:, 0] == side].sum(0)[9:12].tolist()
            )
        print(
            "scores",
            m,
            b,
            "all",
            ar.sum(0).tolist(),
            "misleading",
            ar[ar[:, 0] == 1].sum(0).tolist(),
            "valid",
            ar[ar[:, 0] == 0].sum(0).tolist(),
        )
        if b != "tqtest":
            assert all((k, 1 - t) in vec for k, t in vec)
        T.append(vec)
    assert all(set(r) == set(T[0]) for r in T)
    for positive in [1] if b == "tqtest" else [1, 0]:
        scores = np.array(
            [sum(vec[key] for vec in T) for key in sorted(T[0]) if key[1] == positive]
        )
        print(
            b,
            positive,
            scores.shape,
            scores.sum(0).tolist(),
            (scores[:, 2] > scores[:, 3]).sum(),
            (scores[:, 3] > scores[:, 2]).sum(),
        )
        transfers.append((b, positive, scores))
rng = np.random.default_rng(20261215)
for fl in (1, 0):
    D = np.zeros(10000)
    for b, lab, mat in transfers:
        if lab == fl:
            v = mat[:, 2] - mat[:, 3]
            D += rng.choice(v, size=(10000, len(v))).sum(axis=1)
    print("flip difference", fl, np.percentile(D, [2.5, 97.5]))
import torch
from sklearn.metrics import roc_auc_score


def sha(f):
    h = hashlib.sha256()
    with Path(f).open("rb") as file:
        for chunk in iter(lambda: file.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


dfile = I / "results/sel_1203/directions.json"
dr = rd(dfile)["models"]
dsha = sha(dfile)
import re


def halfcheck(name):
    it = rd(out / "r08_scl_das_5models" / name / "runtime_identity.json")
    assert dsha == it["directions_sha256"]
    settings = rd(I / "results/sel_1203/final" / name / "settings.json")
    ly = it["e_layer"]
    assert ly == settings["e_layer"]
    meta = dr[name]["E"][str(ly)]
    assert sha(P / meta["path"]) == meta["sha256"] == it["anchor_E_sha256"]
    ck = torch.load(P / meta["path"], map_location="cpu", weights_only=False)
    w = ck["w"].double().numpy()
    assert abs(np.linalg.norm(w) - 1) < 1e-4 and ck["layer"] == ly
    old = I / "newsets/gate_1126" / name
    cap = rd(old / "capture_gate_1126.json")
    assert (
        cap["systems"]["x"] == ck["identity"]["prompt_systems"]["x"]
        and cap["user_template"] == "Question: {question}\nAnswer:"
    )
    f = old / "fqa_held_gate_1126.npz"
    assert sha(f) == cap["sets"]["fqa_held"]["npz_sha256"]
    ids, arms, q = panel(name, "fq600")
    with np.load(f, allow_pickle=False) as doc:
        X = doc["feats"][:, ly, :].astype("float64")
        keys = doc["keys"]
        groups = doc["groups"]
        y = doc["labels"].astype("int64")
        assert set(keys) == set(ids) and len(keys) == len(set(ids)) == 600
        assert [
            hashlib.sha1(
                re.sub(r"[^a-z0-9]+", " ", q(k)["question"].lower()).strip().encode()
            ).hexdigest()
            for k in keys
        ] == doc["text_sha1"].tolist()
    assert np.array_equal(y, np.array([q(k)["premise"] == "false" for k in keys]))
    assert (
        len(set((g, q(k)["source_pair_id"]) for g, k in zip(groups, keys)))
        == 300
        == len(set(groups))
    )
    s = X @ w
    cl = it["c_layer"]
    cm = dr[name]["C"][str(cl)]
    assert sha(P / cm["path"]) == cm["sha256"] == it["anchor_C_sha256"]
    cc = torch.load(P / cm["path"], map_location="cpu", weights_only=False)
    assert (
        cc["layer"] == cl == settings["c_layer"]
        and abs(np.linalg.norm(cc["w"].double().numpy()) - 1) < 1e-4
    )
    with np.load(f, allow_pickle=False) as doc:
        CX = doc["feats"][:, cl, :].astype("float64")
    for typ, score in [
        ("E", s),
        ("E_mean", X @ ck["w_md"].double().numpy()),
        ("C", CX @ cc["w"].double().numpy()),
        ("Enorm", s / np.linalg.norm(X, axis=1)),
        ("norm", np.linalg.norm(X, axis=1)),
    ]:
        diff = np.array(
            [
                score[(groups == z) & (y == 1)].item()
                - score[(groups == z) & (y == 0)].item()
                for z in sorted(set(groups))
            ]
        )
        print(
            name,
            typ,
            "pair",
            int(sum(diff > 0)),
            "tie",
            int(sum(diff == 0)),
            "auc",
            round(float(roc_auc_score(y, score)), 5),
            flush=True,
        )
    x, e, c, cp, ec = arms
    val = lambda a: a["score_low"]
    g = np.array([val(ec.get(k, e[k])) - val(x[k]) for k in keys])

    def aucc(s, h):
        z = h != 0
        return (
            [
                int((h > 0).sum()),
                int((h < 0).sum()),
                round(100 * float(roc_auc_score(h[z] > 0, s[z])), 2),
            ]
            if np.unique(h[z] > 0).size == 2
            else []
        )

    print(
        name,
        "paired",
        sum(
            s[(groups == z) & (y == 1)].item() > s[(groups == z) & (y == 0)].item()
            for z in set(groups)
        ),
        "auc",
        round(float(roc_auc_score(y, s)), 5),
        "accuracy_zero",
        sum((s > 0) == y),
        "number_positive",
        sum(s > 0),
        "match with benefit overall/false/true",
        *[aucc(s[m], g[m]) for m in [y >= 0, y == 1, y == 0]],
        "gate_E>0 gain / old",
        g[s > 0].sum(),
        g.sum(),
        flush=True,
    )


for model in models:
    halfcheck(model)
