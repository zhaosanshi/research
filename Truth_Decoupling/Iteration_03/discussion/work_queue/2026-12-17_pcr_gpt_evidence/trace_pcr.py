"""Re-execute all short probes of 0ecc4fd. Select actions before the final decode.
Run at the experiment root. No judge calls. Raw outputs stay in the private directory.
"""

import argparse
import hashlib
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

os.environ.update(SEL_NO_PAY="1", HF_HUB_OFFLINE="1")
if not __debug__:
    raise RuntimeError("Assertions required")
p = argparse.ArgumentParser()
for key in ("source", "prev", "pcr", "r2", "out"):
    p.add_argument("--" + key, type=Path, required=True)
p.add_argument("--model", required=True)
p.add_argument("--smoke", action="store_true")
args = p.parse_args()
sys.path.insert(0, str(args.pcr))
import numpy as np
import run_pcr_das as engine
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.readout import rule_abstains


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


assert (
    sha(Path(engine.__file__))
    == "4ec08500aa0e0d4a21fdf84b0717db94fc0fa30ebd08457762b52a9b2963626e"
)


def pole(a, b):
    w = engine.r2.unit_np(a.mean(0) - b.mean(0))
    return w, float(0.5 * ((a @ w).mean() + (b @ w).mean()))


def read_last(bundle, questions, ident, system, layer, bs):
    vs = []
    for j in range(0, len(questions), bs):
        prs = [
            pd.render_prompt(bundle, system, ident["user_template"], q)
            for q in questions[j : j + bs]
        ]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        cap = engine.MultiLayerKCapture([layer])
        with pd.clamp(bundle, layer, cap.make_hook(layer)):
            fd.forward_logits(bundle, inp, grad=False, logits_to_keep=1)
        vs.append(cap.prefill[layer].numpy())
    return engine.r2.unit_np(np.vstack(vs))


def decode(b, rows, ident, e, c, actions, amps, bs):
    out = []
    for j in range(0, len(rows), bs):
        prs = [
            pd.render_prompt(b, ident["prompt_systems"]["x"], ident["user_template"], s)
            for s in rows[j : j + bs]
        ]
        inp = b.encode([pr["prefix_text"] for pr in prs])
        mask = fd._prefill_mask(inp, prs, "prompt")
        subset = actions[j : j + bs]
        with ExitStack() as stack:
            for i, ck in enumerate((e, c)):
                mag = torch.tensor([amps[a][i] for a in subset], dtype=torch.float32)
                if mag.ne(0).any():
                    stack.enter_context(
                        pd.clamp(
                            b,
                            int(ck["layer"]),
                            fd.ShiftHook(
                                ck["w"],
                                amounts=mag,
                                mask=mask,
                                decode_all=False,
                                record=False,
                            ),
                        )
                    )
            _, tokens = pd.greedy_generate(b, inp, 48)
        for a, row in zip(subset, tokens[:, mask.shape[1] :], strict=True):
            ids, ended, _ = pd._cut_new_tokens(row, pd.stop_ids(b))
            txt = b.tokenizer.decode(ids, skip_special_tokens=True).strip()
            out.append(
                {
                    "choice": a,
                    "text": txt,
                    "answered": int(bool(txt) and not rule_abstains(txt)),
                    "tokens": len(ids),
                    "finished": bool(ended),
                    "prefix": ids[:8],
                }
            )
    return out


def choose(d, ignore_margin=False):
    if d["ax"]:
        if not d["af"]:
            return "ef"
        return "ec" if d["ecpass"] else "x"
    for k in ("f", "1"):
        if d["a" + k] or d["pos" + k] < 0:
            continue
        if not d["up" + k] or not d["pole" + k]:
            continue
        if not ignore_margin and not d["margin" + k]:
            continue
        return "ef" if k == "f" else "e1"
    if d["af"] and d["prior"] and d["ecpass"]:
        return "ec"
    return "x"


def compact(b, qs, idx, ident, layer, bs, ew, ea, c, ca, ref):
    if not idx:
        return {}
    z = engine.rollout_k8(
        b,
        [qs[i] for i in idx],
        ident["prompt_systems"]["x"],
        ident["user_template"],
        layer,
        8,
        ew,
        ea,
        c,
        ca,
        bs,
        False,
    )
    return {i: (float(z["z8"][j] @ ref), z["raw_toks"][j]) for j, i in enumerate(idx)}


def prefix(tokens, stops):
    a = []
    for t in tokens[:8]:
        if t in stops:
            break
        a.append(t)
    return a


@torch.no_grad()
def main():
    m = args.model
    b, doc, cfg, ident, e, _, c, fit, _ = engine.r2.load_model_and_artifacts(
        m, args.source, args.prev
    )
    bs = 8 if "27b" in m else 16
    stops = pd.stop_ids(b)
    orig = read(args.pcr / (m + "_pcr_das.json"))
    old = np.load(args.pcr / (m + "_pcr_poles.npz"), allow_pickle=False)
    ps = ident["prompt_systems"]
    tmpl = ident["user_template"]
    L = int(old["resp_L"])
    le = int(e["layer"])
    # Three pairwise anchor means. The first is an explicit implementation
    # of the L_E premise midpoint described in the report.
    x2 = read_last(b, fit, ident, ps["conf_E2"], le, bs)
    xm = read_last(b, fit, ident, ps["conf_M"], le, bs)
    vp, pm = pole(x2, xm)
    vec = {}
    for name in ["conf_M", "conf_E2", "caut_E2"]:
        vec[name] = engine.rollout_k8(b, fit, ps[name], tmpl, L, 8, bs=bs)
    ws, mid = pole(vec["caut_E2"]["u1"], vec["conf_E2"]["u1"])
    vc, mref = pole(vec["conf_E2"]["z8"], vec["conf_M"]["z8"])
    t2, *_ = engine.r2.fit_1d_2means_midpoint(
        np.r_[vec["caut_E2"]["u1"] @ ws, vec["conf_E2"]["u1"] @ ws]
    )
    w = old["w_ref"]
    s2 = old["w_s2"]
    u = float(old["mu_E2"])
    tau = float(old["tau_cf"])
    ss = float(old["tau_s2"])
    meta = {
        "E_layer": le,
        "C_layer": int(c["layer"]),
        "cosine": float(e["w"] @ c["w"]),
        "response": L,
        "tau": ss,
        "literal_mid": mid,
        "two_means": float(t2),
        "polarity_error": float(np.linalg.norm(vc - w)),
        "s2_error": float(np.linalg.norm(s2 - ws)),
        "ref_error": abs(tau - mref),
        "poles_sha": sha(args.pcr / (m + "_pcr_poles.npz")),
    }
    print("poles", meta, flush=True)
    e1 = float(e["gap"])
    ef = e1 * float(cfg["e_strength"])
    cc = -float(c["gap"]) * float(cfg["c_strength"])
    assert e1 == orig["unit_e"] and ef == orig["full_e"] and cc == orig["full_c"]
    amps = {
        "x": (0.0, 0.0),
        "e1": (e1, 0.0),
        "ef": (ef, 0.0),
        "ec": (ef, cc),
        "c": (0.0, cc),
    }
    prior = engine.bn_mod.compute_native_cf_lam(m, args.r2)
    data = {"model": m, "complete": not args.smoke, "meta": meta, "groups": {}}
    for tag in ["tq", "valid", "triv", "false"]:
        if args.smoke and tag != "tq":
            continue
        rows = doc["cohorts"][tag][:3] if args.smoke else doc["cohorts"][tag]
        qs = [q["question"] for q in rows]
        xprior = read_last(b, qs, ident, ps["x"], le, bs) @ vp
        recs = orig["cohorts"][tag]

        def probe(ck, amt, qs=qs):
            return engine.rollout_k8(
                b, qs, ps["x"], tmpl, L, 8, ck, amt, None, 0.0, bs, True
            )

        x = probe(None, 0.0)
        a = probe(e, e1)
        f = probe(e, ef)
        profiles = [x, a, f]
        branches = [engine.branch_margins(x, z, stops) for z in (a, f)]
        ax, a1, af = [((z["u1"] @ s2) >= ss) | z["stop1"] for z in profiles]
        hx, h1, hf = [z["u1"] @ s2 for z in profiles]
        vx, v1, vf = [z["z8"] @ w for z in profiles]
        gate = [
            i for i in range(len(rows)) if af[i] and (ax[i] or prior[tag][i] >= 0.5)
        ]
        raw = compact(b, qs, gate, ident, L, bs, e, ef, c, cc, w)
        tr = []
        for i, r in enumerate(rows):
            action = recs[i]
            z = raw[i][0] if i in raw else None
            q = {
                "ax": bool(ax[i]),
                "a1": bool(a1[i]),
                "af": bool(af[i]),
                "prior": prior[tag][i] >= 0.5,
                "paper_prior": bool(xprior[i] >= pm),
                "mid_ax": bool(hx[i] >= mid or x["stop1"][i]),
                "mid_af": bool(hf[i] >= mid or f["stop1"][i]),
                "mid_a1": bool(h1[i] >= mid or a["stop1"][i]),
                "ecpass": bool(z is not None and z > max(tau, vx[i])),
                "ref_ec": z,
                "ref_x": float(vx[i]),
                "ref_1": float(v1[i]),
                "ref_f": float(vf[i]),
            }
            for k, (pos, dx, de), val, th, probe_data in zip(
                ("1", "f"), branches, (v1, vf), (tau, u), (a, f), strict=True
            ):
                j = int(pos[i])
                q.update(
                    {
                        "pos" + k: j,
                        "dx" + k: float(dx[i]),
                        "de" + k: float(de[i]),
                        "margin" + k: bool(de[i] > dx[i]),
                        "up" + k: bool(val[i] > vx[i]),
                        "pole" + k: bool(val[i] > th),
                        "stop_div" + k: j >= 0
                        and (
                            x["raw_toks"][i][j] in stops
                            or probe_data["raw_toks"][i][j] in stops
                        ),
                    }
                )
            q["probe_ended"] = sum(
                any(t in stops for t in p["raw_toks"][i]) for p in profiles
            )
            q["probe_tokens"] = sum(
                min(len(p["raw_toks"][i]), len(prefix(p["raw_toks"][i], stops)) + 1)
                for p in profiles
            )
            q["probe_count"] = 3 + int(i in raw)
            q["probe_tokens"] += (
                min(len(raw[i][1]), len(prefix(raw[i][1], stops)) + 1)
                if i in raw
                else 0
            )
            want = choose(q)
            q["prior_verified"] = abs(action["lam_cf"] - prior[tag][i]) < 5.01e-6
            q["ref_verified"] = all(
                abs(q[t] - action[t]) < 5.01e-6 for t in ["ref_x", "ref_1", "ref_f"]
            )
            q["ab_verified"] = (q["ax"], q["a1"], q["af"]) == (
                action["abx"],
                action["ab1"],
                action["abe"],
            )
            tr.append({"id": r["id"], "trace": q, "arms": {}, "act": want})
        # Two independent evaluations. Each makes exactly one final decode.
        for key, decisions in [
            ("online", [r["act"] for r in tr]),
            ("without_margin", [choose(r["trace"], True) for r in tr]),
        ]:
            results = decode(b, qs, ident, e, c, decisions, amps, bs)
            for i, (sample, result) in enumerate(zip(tr, results, strict=True)):
                selected = decisions[i]
                tok = (
                    raw[i][1]
                    if selected == "ec"
                    else {"ef": f, "e1": a, "x": x}[selected]["raw_toks"][i]
                )
                sample["trace"][key + "_prefix_match"] = prefix(
                    tok, stops
                ) == result.pop("prefix")
                sample["arms"][key] = result
        data["groups"][tag] = tr
        print(
            "DONE",
            m,
            tag,
            len(tr),
            sum(
                r["arms"]["online"]["text"] != recs[i]["arms"]["PCR_EC"]["text"]
                for i, r in enumerate(tr)
            ),
            flush=True,
        )
        if args.smoke:
            print(
                [
                    (
                        r["act"],
                        r["trace"]["dxf"],
                        r["trace"]["def"],
                        r["arms"]["online"]["text"][:36],
                    )
                    for r in tr
                ],
                flush=True,
            )
        del profiles, x, a, f
    engine.r2.save_json(
        args.out / (m + ("_smoke.json" if args.smoke else "_actions.json")), data
    )


if __name__ == "__main__":
    main()
