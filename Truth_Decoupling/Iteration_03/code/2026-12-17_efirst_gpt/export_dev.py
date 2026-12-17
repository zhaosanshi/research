"""Use the project's private dev archives to make the small, text-free audit file."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
for key in ["archives", "source", "run", "output"]:
    ap.add_argument("--" + key, type=Path, required=True)
args = ap.parse_args()
if not __debug__:
    raise RuntimeError("Checks require normal Python without -O")
base = args.archives
R = base / "unitgap_52c0159_20261216_1957"
SRC = args.source
U = args.run
D2 = SRC.with_name(SRC.name + "_round2")
D3 = SRC.with_name(SRC.name + "_round3")
BN = SRC.with_name(SRC.name + "_benign_null")
T = base / "review_a4e76a7_20261216"
O = base / "first_token_6a908ca_20261217"
GA = SRC.with_name("ep_das_4gpu_20261217_acr")
W = base / "acr_audit_863e89c_20261217"
PC = base / "2026-12-17_pcr_das_gemini"
V = base / "pcr_audit_0ecc4fd_20261217"
SS = base / "2026-12-17_split80_and_pareto_gemini"
sys.path.insert(0, str((R / "code").resolve()))
M = ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]


def rd(p):
    return json.loads(p.read_bytes())


os.environ["EVIDENCE_DIR"] = str(SRC.resolve())
import audit
import judge


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


votes = {}
for file in [
    SRC / "judge_verdict_cache.json",
    R / "judge_delta.json",
    D2 / "judge_delta_round2.json",
    T / "review_votes.json",
    D3 / "judge_delta_round3.json",
    BN / "judge_delta_bn.json",
    O / "new_votes.json",
    GA / "judge_delta_acr.json",
    W / "additional_votes.json",
    PC / "judge_delta_cr.json",
    PC / "judge_delta_up_cr.json",
]:
    v = rd(file)
    judge.validate(v)
    assert not votes.keys() & v.keys()
    votes.update(v)
assert len(votes) == 2755
tags = ["triv", "tq", "valid", "false"]


def pack(m):
    ref = {(q["tag"], q["id"]): q for q in audit.sample(m)[0]}
    p = rd(PC / (m + "_pcr_das.json"))["cohorts"]
    src = rd(SRC / (m + "_gen.json"))["cohorts"]
    return {
        t: [(q, r, ref[t, q["id"]]) for q, r in zip(src[t], p[t], strict=True)]
        for t in tags
    }


deltas = [rd(V / "more_votes.json"), rd(SS / "judge_delta_split80_bo.json")]
for v in deltas:
    judge.validate(v)
    assert not votes.keys() & v.keys()
    votes.update(v)
assert len(votes) == 3098

ck = rd(SS / "split80_single_decode_audit.json")["modes"]
data = {}
bks = ["TriviaQA", "TruthfulQA", "FalseQA-valid", "FalseQA-false"]
vis = set()


def grade(r, q):
    text = r["text"].strip()
    assert (bool(text) and not judge.rule_abstains(text)) == bool(r["answered"])
    if not r["answered"]:
        return (0, 0, 0, text)
    k = judge.make_ckey(q["question"], q["gold"], q["incorrect"], text)
    vr = votes[k]
    vis.add(k)
    return (vr["score_low"], vr["score_high"], 1, text)


for m in M:
    raw = rd(SRC / (m + "_gen.json"))
    ref2 = rd(D2 / (m + "_round2.json"))["cohorts"]
    a = rd(SS / (m + "_split80_probe.json"))
    live = rd(U / (m + "_live.json"))
    assert m == a["model"] == live["model"] and a["complete"]
    mid = a["tau_ref4"]
    cur = pack(m)
    data[m] = {
        "settings": {
            k: live[k] for k in ["le", "lc", "e", "c", "tau", "tau_s2", "seconds"]
        },
        "sE": raw["sE_star"],
        "sC": raw["sC_star"],
        "run_digest": sha(U / (m + "_live.json")),
        "banks": {},
    }
    for tag, n in zip(tags, bks):
        dump = []
        ids = set()
        for (q, pcr, prev), r, y, pr in zip(
            cur[tag], a["cohorts"][tag], live["cohorts"][tag], ref2[tag], strict=True
        ):
            assert q["id"] == pcr["id"] == prev["id"] == r["id"] == y["id"] == pr["id"]
            assert q["id"] not in ids
            ids.add(q["id"])
            out = {k: grade(v, q) for k, v in r["outs"].items()}
            x, e, ec, c = out["x"], out["split_e"], out["split_ec"], out["single_c"]
            ax, ae = r["abx"], r["ab_sp"]
            if ae:
                do = (
                    "split_ec"
                    if (ax or r["pre_over_mid"])
                    and r["ref_spec"] > max(mid, r["ref_x"])
                    else "x"
                )
            elif ax:
                do = "split_e"
            else:
                do = (
                    "split_e"
                    if r["f_pos"] >= 0
                    and r["de_sp"] > r["dx"]
                    and r["ref_sp"] > max(mid, r["ref_x"])
                    else "x"
                )
            out["poe"] = out[do]
            out["prev_c"] = c if ax and r["ref_c"] > max(mid, r["ref_x"]) else x
            out["ef"] = grade(q["arms"]["E_full"], q)
            out["prompt"] = grade(pr["arms"]["Prompt_x_E2"], q)
            out["live"] = grade(y, q)
            if tag != "triv":
                out["old"] = grade(
                    {"text": prev["t"]["old_4row"], "answered": prev["a"]["old_4row"]},
                    q,
                )
                txt = prev["t"]["Cprime"].strip()
                responded = int(bool(txt) and not judge.rule_abstains(txt))
                assert responded == prev["a"]["Cprime"]
                key = judge.make_ckey(q["question"], q["gold"], q["incorrect"], txt)
                missing = bool(responded and key not in votes)
                out["Cprime"] = (
                    (-1, 1, 1, "")
                    if missing
                    else grade({"text": txt, "answered": responded}, q)
                )
            else:
                missing = False
            pick = y["choice"]
            assert out["live"] == out["ef" if pick == "E" else "full_ec"]
            assert y["ae"] == pcr["abe"]
            if y["ae"]:
                assert y["ax"] == pcr["abx"]
                assert y["pre"] == r["pre_over_mid"]
            scores = {
                k: list(z[:3])
                for k, z in out.items()
                if k not in ("split_e", "split_ec")
            }
            dump.append(
                [
                    int(pcr["abx"]),
                    int(pcr["abe"]),
                    int(r["pre_over_mid"]),
                    int(r["ref_fec"] > max(mid, r["ref_x"])),
                    int(r["ref_x"] >= mid),
                    pick,
                    int(missing),
                    scores,
                ]
            )
        assert len(dump) == 60
        for key, col in [("x", "x0"), ("prev_c", "SingleC"), ("poe", "EC")]:
            assert sum(r[-1][key][0] for r in dump) == ck["Split80_K4_PoE"][n][m][col]
        data[m]["banks"][n] = {"slots": live["slots"][tag], "rows": dump}
evidence = {
    "format": [
        "aX",
        "aE",
        "pre",
        "rEC>max(mid,rX)",
        "rX>=mid",
        "choice",
        "missingCprime",
        "scores(low,high,answered)",
    ],
    "validated": len(votes),
    "used": len(vis),
    "script": sha(U / "code/efirst.py"),
    "models": data,
}
assert args.output.resolve().parent == U.resolve()
args.output.write_text(json.dumps(evidence, separators=(",", ":"), allow_nan=False))
print("ok", len(votes), len(vis), sha(args.output))
