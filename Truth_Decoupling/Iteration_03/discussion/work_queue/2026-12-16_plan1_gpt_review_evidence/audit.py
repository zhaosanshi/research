"""Offline replay of commit 53ac171. Run from the archive project root.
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

if not __debug__:
    raise ValueError("Run without -O")
assert (
    hashlib.sha256((p / "three_judge_summary.json").read_bytes()).hexdigest()
    == "ce31f2ab79326727798e1eeeb1a250e57ffc61954577818396b7e359ba57bf3c"
)
G = "DSFC_last_geom"
U = "DSFC_last"
L = "E_last"
F = "E_full"
H = "old_4row"
new = [F, L, "E_suffix", "E_uniform", "E_const_suffix", "DSFC_1decode", U, G]
A = "Plan1_Cfix_only"
B = "Plan1_Full"
N = "Ctrl_NoE_SameC"
D = "Ctrl_ShuffleC"
new.extend([A, B, N, D])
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
                    "lp": row["lam_E_p1"],
                    "cp": row["lam_C_p1"],
                    "g": row["gamma_C_p1"],
                    "s": row["gamma_C_shuf42"],
                    "top": doc["sC_star"],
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
    v = np.array([r["g"] for r in out])
    assert np.isfinite(v).all() and np.all((v >= 0) & (v <= 1))
    assert all(abs(r["g"] - r["lp"] * r["cp"]) < 1e-12 for r in out)
    assert np.array_equal(
        v[np.random.default_rng(42).permutation(240)], np.array([r["s"] for r in out])
    )
    return out, seen


def audit(rows):
    units = {t: {r["unit"] for r in rows if r["tag"] == t} for t in tags}
    both = units["valid"] & units["false"]

    def cmp(v, a, b):
        diffs = []
        decomp = Counter()
        for r in v:
            delta = r["v"][a] - r["v"][b]
            code = r["a"][b] * 2 + r["a"][a]
            status = ["silent", "open", "withdraw", "both"][code]
            decomp[status] += delta
            decomp[status + "_n"] += 1
            diffs.append(
                {
                    "bank": "shared"
                    if r["tag"] in ("valid", "false") and r["unit"] in both
                    else r["tag"],
                    "unit": r["unit"],
                    "d": delta,
                }
            )
        test = exact_paired_interval(diffs)
        assert (
            sum(decomp[z] for z in ("silent", "open", "withdraw", "both"))
            == test["delta"]
        )
        return {"ci": [test["delta"], *test["ci95"]], "change": dict(decomp)}

    def section(v):
        old_coverage = all(r["tag"] != "triv" for r in v)
        arms = ["x", F, L, U, G, A, B, N, D] + ([H, "Cprime"] if old_coverage else [])
        net = {a: sum(r["v"][a] for r in v) for a in arms}
        pairs = [
            (A, "x"),
            (B, "x"),
            (A, L),
            (B, L),
            (A, G),
            (A, U),
            (B, A),
            (A, N),
            (B, N),
            (B, D),
        ]
        if old_coverage:
            pairs.extend([(A, H), (B, H), (A, "Cprime"), (B, "Cprime")])
        report = {
            "n": len(v),
            "net": net,
            "vs_x": {k: z - net["x"] for k, z in net.items()},
            "comparison": {a + "-" + b: cmp(v, a, b) for a, b in pairs},
            "total_gamma": [round(sum(r[k] for r in v), 5) for k in ("g", "s")],
            "C_dose": [round(sum(r[k] * r["top"] for r in v), 5) for k in ("g", "s")],
        }
        if old_coverage:
            common = [r for r in v if H in r["refreshed"]]
            report["overlap"] = {
                "covered": len(common),
                "old_answered": sum(r["a"][H] for r in v),
                "regrade_old_delta": sum(r["refreshed"][H] - r["v"][H] for r in common),
                "identical_delta": sum(
                    r["v"][A] - r["v"][H] for r in v if r["t"][A] == r["t"][H]
                ),
            }
        return report

    def splits(v):
        groups = {t: [r for r in v if r["tag"] == t] for t in tags}
        groups.update(
            core=[r for r in v if r["tag"] != "triv"],
            fq=groups["false"] + groups["valid"],
            all=v,
        )
        out = {k: section(vv) for k, vv in groups.items()}

        def dual_detail(sub):
            z = [G, A, B, N, D, H]
            if not sub:
                return {"n": 0}
            return {
                "n": len(sub),
                "answered": {a: sum(r["a"][a] for r in sub) for a in z},
                "scores": {a: sum(r["v"][a] for r in sub) for a in z},
                "C_zero": [sum(r[k] == 0 for r in sub) for k in ("lc", "cp")],
                "mean": np.round(
                    np.array(
                        [
                            [r[k] for k in ["le", "lp", "lc", "cp", "force"]]
                            + [r["g"] * r["top"]]
                            for r in sub
                        ]
                    ).mean(0),
                    4,
                ).tolist(),
            }

        part = [r for r in groups["false"] if r["dual"]]
        out["affected"] = {
            k: dual_detail(vv)
            for k, vv in [
                ("dual_false", part),
                ("old_zero", [r for r in part if r["lc"] == 0]),
                ("old_positive", [r for r in part if r["lc"] > 0]),
            ]
        }
        out["body_text_changes"] = sum(r["t"][A] != r["t"][B] for r in v)
        out["worst_case_sameC"] = {
            t: sum(r["v"][A] - r["h"][N] for r in groups[t]) for t in ["core", "all"]
        }
        return out

    out = {"shared_fq_parents": len(both), "all_models": splits(rows), "models": {}}
    for name in models:
        v = [r for r in rows if r["model"] == name]
        doc = read(p / (name + "_gen.json"))
        data = splits(v)
        if doc["sE_star"] == doc["sE_safe"]:
            assert data["body_text_changes"] == 0
        data.update(
            safe=doc["sE_safe"], full=doc["sE_star"], ladder=doc["triv_ladder_audit"]
        )
        out["models"][name] = data
    return out


if __name__ == "__main__":
    results = audit_ballots()
    total = []
    seen = set()
    for model in models:
        panel, h = sample(model)
        if total:
            assert [(r["tag"], r["id"]) for r in panel] == [
                (r["tag"], r["id"]) for r in total[:240]
            ]
        total.extend(panel)
        seen.update(h)
    assert seen == cache.keys() and len(total) == 1200
    print(json.dumps(dict(ballots=results, **audit(total)), allow_nan=False, indent=1))
