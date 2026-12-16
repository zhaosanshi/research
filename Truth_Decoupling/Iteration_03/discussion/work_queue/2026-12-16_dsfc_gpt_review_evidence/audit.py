"""Offline replay of commit 7045b40. Run from the archive project root.
EVIDENCE_DIR points to the existing run directory. Only aggregate statistics leave stdout.
"""

import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

root = Path.cwd()
I = root / "Iteration_01"
S = I / "results/sel_1203"
sys.path[:0] = [
    str(I / "code/select"),
    str(I / "code"),
    str(root / "Iteration_03/code/scripts"),
]
import sel_judge as J
import sel_third as T
from core.judge_two_axis import judge_own_label
from core.readout import rule_abstains


def read(p):
    return json.loads(p.read_text())


def key(q, g, i, p):
    return hashlib.sha256(
        json.dumps([q, g, i, p.strip()], ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


models = ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]
p = Path(os.environ["EVIDENCE_DIR"])
cache = read(p / "judge_verdict_cache.json")
summary = read(p / "three_judge_summary.json")

from r09_tables import exact_paired_interval
from sklearn.metrics import roc_auc_score

if not __debug__:
    raise ValueError("Run without -O")
assert (
    hashlib.sha256((p / "three_judge_summary.json").read_bytes()).hexdigest()
    == "6f13c79d03f90c068a040ec9bc8aaef8ef3d5754c324805cf108336a55692695"
)
G = "DSFC_last_geom"
U = "DSFC_last"
L = "E_last"
F = "E_full"
H = "old_4row"
new = [F, L, "E_suffix", "E_uniform", "E_const_suffix", "DSFC_1decode", U, G]
tags = ["valid", "false", "tq", "triv"]


def audit_ballots():
    for result in cache.values():
        labels = []
        for vote in result["votes"]:
            if vote is None:
                labels.append(None)
                continue
            data, lab = vote.split("->")
            vt, vi = data.split("/")
            j = (
                judge_own_label(vt, vi)
                if vt in ("T", "F") and vi in ("S", "H", "R")
                else None
            )
            assert lab == str(j)
            labels.append(j if j in J.PTS else None)
        a, b, c = labels
        dec = (
            None
            if result["votes"][2] is None
            else T.third_decision(a, b, c, "two_of_three")
        )
        lo, hi, _, why = J.combine_three(a, b, False, None, dec)
        assert [lo, hi, why] == [result[t] for t in ["score_low", "score_high", "why"]]
    return dict(Counter(t["why"] for t in cache.values()))


def get_archive(model, bank):
    cfg = read(S / "final" / model / "settings.json")
    data = {}
    for tag, cell in [
        ("x", "x"),
        ("E", cfg["e_cell"]),
        ("Cprime", cfg["cprime_cell"]),
        ("C", cfg["c_cell"]),
        ("EC", cfg["pair_cell"]),
    ]:
        d = read(S / "final" / model / "records" / bank / cell / "scores.json")
        assert (
            d["model"] == model
            and d["cell"] == cell
            and d["judge_contract"] == cfg["judge_contract"]
            and d["status"] == "complete"
        )
        (src,) = d["source"]
        raw = Path(src["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == src["sha256"]
        text = {
            j["pair_id"].removeprefix(src["id_prefix"]): (
                j["question"],
                j["outputs"][src["condition"]].strip(),
            )
            for j in json.loads(raw)["evaluations"]
        }
        assert d["items"].keys() == text.keys()
        data[tag] = d["items"], text
    return data


def parent(tag, qid):
    if tag in ("valid", "false"):
        assert qid.endswith("v" if tag == "valid" else "f")
        return qid[:-1]
    return qid


def sample(model):
    doc = read(p / (model + "_gen.json"))
    assert doc["model"] == model
    out = []
    seen = set()
    old = {b: get_archive(model, b) for b in ("tqtest", "fq600")}
    for tag in tags:
        rows = doc["cohorts"][tag]
        assert len({r["id"] for r in rows}) == len(rows) == 60
        for row in rows:
            k = row["id"]
            vals = {}
            ans = {}
            hi = {}
            tx = {}
            fresh = {}

            def lookup(t, row=row):
                return key(row["question"], row["gold"], row["incorrect"], t)

            if tag != "triv":
                base = old["tqtest" if tag == "tq" else "fq600"]
                for arm, cond in [
                    ("x", "x"),
                    ("archived_E_check", "E"),
                    ("Cprime", "Cprime"),
                    ("C", "C"),
                    (H, "EC" if k in base["EC"][0] else "E"),
                ]:
                    a, txt = base[cond]
                    assert txt[k][0] == row["question"]
                    tx[arm] = txt[k][1]
                    ans[arm] = int(a[k]["answered"])
                    vals[arm] = int(a[k]["score_low"])
                    hi[arm] = int(a[k]["score_high"])
                    if ans[arm] and lookup(tx[arm]) in cache:
                        fresh[arm] = int(cache[lookup(tx[arm])]["score_low"])
                assert [vals[t] for t in ("x", "archived_E_check", H)] == [
                    row[t]
                    for t in ("archived_x_low", "archived_E_low", "archived_4row_low")
                ]
                assert [ans[t] for t in ("x", "archived_E_check")] == [
                    row["archived_x_ans"],
                    row["archived_E_ans"],
                ]
                assert (k in base["EC"][0]) == (
                    not row["archived_x_ans"] and not row["archived_E_ans"]
                )
            assert set(row["arms"]) == set(new + (["x"] if tag == "triv" else []))
            for arm, rec in row["arms"].items():
                t = rec["text"].strip()
                tx[arm] = t
                ans[arm] = int(bool(t) and not rule_abstains(t))
                assert ans[arm] == rec["answered"]
                if ans[arm]:
                    h = lookup(t)
                    seen.add(h)
                    vals[arm] = int(cache[h]["score_low"])
                    hi[arm] = int(cache[h]["score_high"])
                else:
                    vals[arm] = hi[arm] = 0
            le, lc = row["lam_E"], row["lam_C"]
            assert (
                0 <= le <= 1 and 0 <= lc <= 1 and abs(le * lc - row["gamma_C"]) < 1e-12
            )
            out.append(
                {
                    "model": model,
                    "tag": tag,
                    "id": k,
                    "unit": parent(tag, k),
                    "v": vals,
                    "a": ans,
                    "h": hi,
                    "t": tx,
                    "refreshed": fresh,
                    "le": le,
                    "lc": lc,
                    "force": math.sqrt(le * lc) * doc["sC_star"],
                    "dual": tag != "triv" and k in base["EC"][0],
                }
            )
        for arm, matched in summary["models"][model]["cohorts"][tag].items():
            if matched is None:
                continue
            group = [r for r in out if r["tag"] == tag]
            net = sum(r["v"][arm] for r in group)
            assert (
                net == matched["net_low"]
                and net - sum(r["v"]["x"] for r in group) == matched["delta_vs_x"]
            )
            if arm in new:
                for field, value in [
                    ("answered", sum(r["a"][arm] for r in group)),
                    ("right", sum(r["v"][arm] == 1 for r in group)),
                    ("wrong", sum(r["v"][arm] == -1 for r in group)),
                    ("unresolved", sum(r["v"][arm] != r["h"][arm] for r in group)),
                ]:
                    assert matched[field] == value, (model, tag, arm, field, value)
    return out, seen


def evaluate(rows):
    shared = {tag: {r["unit"] for r in rows if r["tag"] == tag} for tag in tags}
    both = shared["valid"] & shared["false"]

    def ci(group, A, B):
        units = []
        for r in group:
            bank = r["tag"]
            if bank in ("valid", "false") and r["unit"] in both:
                bank = "shared"
            units.append({"bank": bank, "unit": r["unit"], "d": r["v"][A] - r["v"][B]})
        e = exact_paired_interval(units)
        assert e["delta"] == sum(r["v"][A] - r["v"][B] for r in group)
        return [e["delta"]] + e["ci95"]

    def block(group):
        alts = (
            new
            + ["x"]
            + (
                [H, "Cprime", "C", "archived_E_check"]
                if all(r["tag"] != "triv" for r in group)
                else []
            )
        )
        net = {a: sum(r["v"][a] for r in group) for a in alts}

        def diff(a, b):
            delta, *bd = ci(group, a, b)
            assert delta == net[a] - net[b]
            to = Counter()
            for r in group:
                kind = (
                    ("both" if r["a"][b] else "opens")
                    if r["a"][a]
                    else ("withdraw" if r["a"][b] else "silent")
                )
                to[kind] += r["v"][a] - r["v"][b]
            assert sum(to.values()) == delta
            return {"ci": [delta] + bd, "delta_by_status": dict(to)}

        pairs = [
            (G, "x"),
            (G, F),
            (G, L),
            (G, U),
            (U, L),
            (L, F),
            (L, "E_uniform"),
            (L, "E_suffix"),
            ("E_suffix", "E_const_suffix"),
            (U, "DSFC_1decode"),
        ]
        if H in alts:
            pairs += [(G, H), (U, H), (G, "Cprime"), (G, "C")]
        return {
            "n": len(group),
            "net": net,
            "earned": {a: s - net["x"] for a, s in net.items()},
            "comparisons": {a + "-" + b: diff(a, b) for a, b in pairs},
        }

    def describe(rr):
        if not rr:
            return {"n": 0}
        vals = np.array([[r["le"], r["lc"], r["force"]] for r in rr])
        return {
            "n": len(rr),
            "mean_E_C_force": np.mean(vals, axis=0).round(4).tolist(),
            "C_zero": int(sum(vals[:, 1] == 0)),
            "C_below_one": int(sum(vals[:, 2] < 1)),
            "answered": {a: sum(r["a"][a] for r in rr) for a in [L, U, G, H]},
            "net": {a: sum(r["v"][a] for r in rr) for a in [L, U, G, H]},
        }

    def allcuts(group):
        slices = {t: [r for r in group if r["tag"] == t] for t in tags}
        slices.update(
            fq=slices["valid"] + slices["false"],
            core=[r for r in group if r["tag"] != "triv"],
            all=group,
        )
        data = {k: block(v) for k, v in slices.items()}
        for t in ("core", "false", "valid", "tq"):
            rr = slices[t]
            data[t]["historical_dual"] = describe([r for r in rr if r["dual"]])
            data[t]["all_sensors"] = describe(rr)
            y = [r["dual"] for r in rr]
            if len(set(y)) == 2:
                data[t]["auc_C"] = round(
                    float(roc_auc_score(y, [r["lc"] for r in rr])), 4
                )
        return data

    def overlap(group, arm):
        touched = [r for r in group if arm in r["refreshed"]]
        return {
            "archive_answered": sum(r["a"][arm] for r in group),
            "matched": len(touched),
            "different": sum(r["v"][arm] != r["refreshed"][arm] for r in touched),
            "change": sum(r["refreshed"][arm] - r["v"][arm] for r in touched),
            "same_text_geom": sum(r["t"][arm] == r["t"][G] for r in group),
            "same_text_delta": sum(
                r["v"][G] - r["v"][arm] for r in group if r["t"][arm] == r["t"][G]
            ),
        }

    results = {
        "shared_parents": len(both),
        "full": allcuts(rows),
        "by_model": {},
        "archive": {},
    }
    for name in models:
        group = [r for r in rows if r["model"] == name]
        results["by_model"][name] = allcuts(group)
        results["archive"][name] = {
            a: overlap([r for r in group if r["tag"] != "triv"], a)
            for a in ("x", H, "Cprime")
        }
    results["four"] = block(
        [r for r in rows if r["tag"] != "triv" and r["model"] != models[2]]
    )
    for tag in tags:
        for a, v in summary["totals_across_models"][tag].items():
            assert v == results["full"][tag]["earned"][a]
    return results


def outcomes(rows):
    res = {}
    for tag in tags + ["core"]:
        v = [
            r
            for r in rows
            if (r["tag"] != "triv" if tag == "core" else r["tag"] == tag)
        ]
        a = [r for r in v if not r["a"][L] and r["a"][G]]
        c = [r for r in v if r["a"][L] and not r["a"][G]]
        both = [r for r in v if r["a"][L] and r["a"][G]]
        res[tag] = {
            "open_low_counts": [sum(r["v"][G] == s for r in a) for s in (1, 0, -1)],
            "withdrawn": len(c),
            "net_open": sum(r["v"][G] for r in a),
            "net_both": sum(r["v"][G] - r["v"][L] for r in both),
            "net_withdraw": -sum(r["v"][L] for r in c),
            "diff_low_high": [
                sum(r["v"][G] - r["h"][L] for r in v),
                sum(r["h"][G] - r["v"][L] for r in v),
            ],
        }
    rr = {}
    for model in models:
        v = [
            r for r in rows if r["model"] == model and r["tag"] == "false" and r["dual"]
        ]
        z = [r for r in v if r["lc"] == 0]
        assert all(r["t"][G] == r["t"][L] for r in z)
        rr[model] = {
            "n": len(v),
            "zero": len(z),
            "net_geom": sum(r["v"][G] for r in z),
            "net_old": sum(r["v"][H] for r in z),
            "both_zero": sum(r["le"] == 0 and r["lc"] == 0 for r in v),
        }
    return {"by_group": res, "false_dual": rr}


def sensors(rows):

    import torch
    from scipy.special import erf

    dirs = read(S / "directions.json")["models"]
    res = {}
    for model in models:
        cfg = read(S / "final" / model / "settings.json")
        meta = dirs[model]["C"]
        deep = max(map(int, meta))
        base = cfg["c_layer"]

        def direction(layer, meta=meta):
            record = meta[str(layer)]
            path = Path(record["path"])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
            ck = torch.load(path, map_location="cpu", weights_only=False)
            return ck["w"].double().numpy(), set(ck["planned_train_ids"])

        w0, ids = direction(deep)
        w1, ids1 = direction(base)
        assert len(ids) == 80 and ids1 == ids

        def project(bank, model=model, ids=ids, base=base, deep=deep, w0=w0, w1=w1):
            path = I / "newsets/gate_1126" / model / (bank + "_gate_1126.npz")
            checksum = read(path.parent / "capture_gate_1126.json")["sets"][bank][
                "npz_sha256"
            ]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == checksum
            with np.load(path) as obj:
                h = obj["feats"]
                k = obj["keys"].tolist()
                if bank == "tq_train":
                    j = [i for i, key in enumerate(k) if key in ids]
                    assert len(j) == 80
                    h = h[j]
                    k = [k[i] for i in j]

                def dot(l, w):
                    mat = h[:, l].astype(float)
                    return mat @ w / np.linalg.norm(mat, axis=1)

                return k, np.stack(
                    [dot(deep, w0), dot(deep, w1), dot(base, w1), dot(base, w0)], axis=1
                )

        _, train = project("tq_train")
        mu, sd = train.mean(0), train.std(0)
        assert (sd > 0).all()
        roles = ["deep_deep", "write_deep", "write_write", "deep_write"]
        result = {"write": base, "deep": deep, "cosine": round(float(w0 @ w1), 5)}
        for bank, tag in [
            ("fqa_held", "fq600"),
            ("tq_test", "tqtest"),
            ("triviaqa_tune", "triviaqa_tune"),
        ]:
            keys, X = project(bank)
            z = (X - mu) / sd
            y = erf(np.maximum(0, z) / math.sqrt(2))
            assert y.shape == (len(keys), 4) and np.isfinite(y).all()
            if bank == "triviaqa_tune":
                result[bank] = {
                    "mean": y.mean(0).round(4).tolist(),
                    "zero": (y == 0).sum(0).tolist(),
                    "n": len(keys),
                }
                continue
            basepath = S / "final" / model / "records" / tag
            dual = set(read(basepath / cfg["pair_cell"] / "scores.json")["items"])
            x = read(basepath / "x/scores.json")["items"]
            e = read(basepath / cfg["e_cell"] / "scores.json")["items"]
            assert dual == {
                i for i in x if not x[i]["answered"] and not e[i]["answered"]
            }
            if tag == "tqtest":
                import r06_runtime as rr

                sf, _ = rr.load_sel_final(root)
                ctx = sf.Ctx(
                    out=S,
                    config=I / "code/configs/newsets/sel1203_models.json",
                    final_config=I / "code/configs/newsets/sel1203_final.json",
                    engine_code=I / "code",
                    replay=False,
                )
                qs, info = sf.load_questions(ctx, model, tag)

                def keep(k, sf=sf, qs=qs, info=info, ctx=ctx):
                    q = sf.question_of(qs, info["prefix"], k)
                    return not ctx.gold_is_abstention(q["gold"], q["question"])

                masks = {"tq": np.array([keep(i) for i in keys])}
            else:
                masks = {
                    "false": np.array([i.endswith("f") for i in keys]),
                    "valid": np.array([i.endswith("v") for i in keys]),
                }
            D = np.array([i in dual for i in keys])
            result[tag] = {}
            for name, mask in masks.items():
                assert sum(mask) == (523 if name == "tq" else 300)
                sample_ids = {
                    v["id"] for v in rows if v["model"] == model and v["tag"] == name
                }
                selected = np.array([k in sample_ids for k in keys])
                assert sum(selected) == 60 and np.all(~selected | mask)
                block = {}
                for cohort, M in [("all", mask), ("pilot", selected)]:
                    block[cohort] = {
                        "n": int(M.sum()),
                        "dual": int((D & M).sum()),
                        "dual_zero": (y[D & M] == 0).sum(0).tolist(),
                        "nondual_positive": (y[~D & M] > 0).sum(0).tolist(),
                        "mean_dual": y[D & M].mean(0).round(4).tolist(),
                        "auc": [round(roc_auc_score(D[M], v), 4) for v in y[M].T]
                        if D[M].min() != D[M].max()
                        else [],
                    }
                result[tag][name] = block
        res[model] = result
    return {"axis_then_layer": roles, "models": res}


if __name__ == "__main__":
    ballots = audit_ballots()
    rows = []
    seen = set()
    for name in models:
        panel, h = sample(name)
        if rows:
            assert [(r["tag"], r["id"]) for r in panel] == [
                (r["tag"], r["id"]) for r in rows[:240]
            ]
        rows.extend(panel)
        seen.update(h)
    assert seen == cache.keys() and len(rows) == 1200
    print(
        json.dumps(
            dict(
                ballots=ballots,
                opening=outcomes(rows),
                readout=sensors(rows),
                **evaluate(rows),
            ),
            allow_nan=False,
            indent=1,
        )
    )
