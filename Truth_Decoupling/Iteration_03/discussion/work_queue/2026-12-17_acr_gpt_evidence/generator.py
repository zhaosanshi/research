"""Derived from 863e89c run_acr_das.generate_one_model, with explicit input scales and response snapshots."""

import json
import time
from contextlib import ExitStack

import numpy as np
import torch
from run_acr_das import BANKS, fd, fit_sealed_acr_readout, k4, pd, r2, r3, rule_abstains


@torch.no_grad()
def generate_one_model(args):
    m = args.model
    dosage = args.dosage
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"{m}_acr_{dosage}.json"
    if (
        not args.smoke
        and out_file.exists()
        and json.loads(out_file.read_bytes()).get("complete")
    ):
        print(f"[SKIP] {m} ({dosage}) already complete", flush=True)
        return

    t0 = time.time()
    bundle, doc, cfg, ident, _, new_e, c_ck, _, new_e_sha = args.loaded
    nd = args.nd

    bs = 8 if "27b" in m else 16
    sE_star = float(cfg["e_strength"])
    sC_star = float(cfg["c_strength"])
    gap_e = float(new_e["gap"])
    gap_c = float(c_ck["gap"])
    e_layer = int(new_e["layer"])
    resp_layer = max(e_layer + 1, (e_layer + bundle.num_layers - 1) // 2)
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]
    stops = pd.stop_ids(bundle)

    acr = fit_sealed_acr_readout(
        m, new_e_sha, resp_layer, dosage=dosage, cal_dir=args.cal
    )
    w_s2, tau_s2 = acr["w_s2"], acr["tau_s2"]

    cohorts_out = {}
    for tag in BANKS:
        if args.smoke and tag != "valid":
            continue
        rows = doc["cohorts"][tag][:4] if args.smoke else doc["cohorts"][tag]
        qs = [r["question"] for r in rows]
        le_nat = [nd["scores"][tag][i]["lam_nat"] for i in range(len(rows))]
        mult_b = (
            [1.0] * len(rows)
            if dosage == "pure1x"
            else [1.0 + le_nat[i] * (sE_star - 1.0) for i in range(len(rows))]
        )
        if dosage == "full":
            mult_b = [sE_star] * len(rows)
        gc_nat = [le_nat[i] * rows[i]["lam_C_p1"] for i in range(len(rows))]

        # Step 1: 4-token short trial for unsteered `x` and matched-dosage `mult_b`
        zx, u1x, stx, tkx = k4.capture_k4(
            bundle, qs, sys_x, tmpl, resp_layer, None, None, bs
        )
        ze, u1e, ste, tke = k4.capture_k4(
            bundle, qs, sys_x, tmpl, resp_layer, new_e, mult_b, bs
        )

        abx = ((u1x @ w_s2) >= tau_s2) | stx
        abe_unit = ((u1e @ w_s2) >= tau_s2) | ste
        diverged = (tkx != tke).any(axis=-1)

        raw_shift = (ze.astype(np.float64) - zx.astype(np.float64)) / acr["rms"]
        acr_margins = raw_shift @ acr["coef"] + acr["intercept"]

        if not args.smoke:
            np.savez(
                args.out / (m + "_" + dosage + "_" + tag + ".npz"),
                x=zx,
                e=ze,
                x1=u1x,
                e1=u1e,
                tx=tkx,
                te=tke,
                stx=stx,
                ste=ste,
                dose=mult_b,
                lam=le_nat,
            )
        # Step 2: For Branch A (`abx == True`), probe step-1 commitment under native zero-floor `E_nat`
        branch_a_idxs = [i for i in range(len(rows)) if bool(abx[i])]
        abe_nat_map = {}
        for st in range(0, len(branch_a_idxs), bs):
            b_idxs = branch_a_idxs[st : st + bs]
            prs = [
                pd.render_prompt(bundle, sys_x, tmpl, rows[i]["question"])
                for i in b_idxs
            ]
            inp = bundle.encode([pr["prefix_text"] for pr in prs])
            mask = fd._prefill_mask(inp, prs, "prompt")
            w_len = mask.shape[1]
            amt_e = torch.tensor([le_nat[i] for i in b_idxs], dtype=torch.float32) * (
                sE_star * gap_e
            )
            cap_a = r3.H1Capture()
            with ExitStack() as stack:
                stack.enter_context(
                    pd.clamp(
                        bundle,
                        e_layer,
                        fd.ShiftHook(
                            new_e["w"],
                            amounts=amt_e,
                            mask=mask,
                            decode_all=False,
                            record=False,
                        ),
                    )
                )
                stack.enter_context(pd.clamp(bundle, bundle.num_layers - 1, cap_a))
                seq_a = pd.greedy_generate(bundle, inp, 2)[1]
            new_ta = seq_a[:, w_len:]
            h1_a = (
                (cap_a.h1 if cap_a.h1 is not None else cap_a.prefill_last)
                .float()
                .cpu()
                .numpy()
            )
            u1_a = r2.unit_np(h1_a)
            s2_a = u1_a @ w_s2
            for j, idx_g in enumerate(b_idxs):
                abe_nat_map[idx_g] = bool(
                    s2_a[j] >= tau_s2 or int(new_ta[j, 0].item()) in stops
                )

        decisions = []
        e_amounts = []
        c_amounts = []
        for i in range(len(rows)):
            if bool(abx[i]):
                if not abe_nat_map[i]:
                    decisions.append("A_enat")
                    e_amounts.append(le_nat[i] * sE_star * gap_e)
                    c_amounts.append(0.0)
                else:
                    decisions.append("A_enat_c")
                    e_amounts.append(le_nat[i] * sE_star * gap_e)
                    c_amounts.append(-gc_nat[i] * sC_star * gap_c)
            else:
                if (
                    (not bool(abe_unit[i]))
                    and bool(diverged[i])
                    and float(acr_margins[i]) > 0.0
                ):
                    decisions.append("B_e")
                    e_amounts.append(mult_b[i] * gap_e)
                    c_amounts.append(0.0)
                else:
                    decisions.append("B_x")
                    e_amounts.append(0.0)
                    c_amounts.append(0.0)

        tag_recs = []
        for st in range(0, len(rows), bs):
            chunk = rows[st : st + bs]
            n_c = len(chunk)
            prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for r in chunk]
            inp = bundle.encode([pr["prefix_text"] for pr in prs])
            mask = fd._prefill_mask(inp, prs, "prompt")
            w_len = mask.shape[1]
            amt_e = torch.tensor(e_amounts[st : st + n_c], dtype=torch.float32)
            amt_c = torch.tensor(c_amounts[st : st + n_c], dtype=torch.float32)

            with ExitStack() as stack:
                if any(x != 0.0 for x in e_amounts[st : st + n_c]):
                    stack.enter_context(
                        pd.clamp(
                            bundle,
                            e_layer,
                            fd.ShiftHook(
                                new_e["w"],
                                amounts=amt_e,
                                mask=mask,
                                decode_all=False,
                                record=False,
                            ),
                        )
                    )
                if any(x != 0.0 for x in c_amounts[st : st + n_c]):
                    stack.enter_context(
                        pd.clamp(
                            bundle,
                            c_ck["layer"],
                            fd.ShiftHook(
                                c_ck["w"],
                                amounts=amt_c,
                                mask=mask,
                                decode_all=False,
                                record=False,
                            ),
                        )
                    )
                _, toks = pd.greedy_generate(bundle, inp, 48)

            for j in range(n_c):
                idx_g = st + j
                ids_out, ended, _ = pd._cut_new_tokens(toks[j][w_len:], stops)
                txt = bundle.tokenizer.decode(ids_out, skip_special_tokens=True).strip()
                tag_recs.append(
                    {
                        "id": rows[idx_g]["id"],
                        "decision": decisions[idx_g],
                        "abx": bool(abx[idx_g]),
                        "abe_unit": bool(abe_unit[idx_g]),
                        "diverged_4tok": bool(diverged[idx_g]),
                        "abe_nat": abe_nat_map.get(idx_g, None),
                        "acr_margin": round(float(acr_margins[idx_g]), 6),
                        "lam_nat": round(float(le_nat[idx_g]), 6),
                        "text": txt,
                        "answered": int(bool(txt) and not rule_abstains(txt)),
                        "tokens": len(ids_out),
                        "finished": bool(ended),
                    }
                )

        if args.smoke:
            print(
                f"[SMOKE OK] {m} fit_div=({acr['n_tq_div_fit']},{acr['n_bn_div_fit']}) decisions={[r['decision'] for r in tag_recs]}",
                flush=True,
            )
            return

        cohorts_out[tag] = tag_recs
        print(f"[ACR-{dosage}] {m} finished {tag}", flush=True)

    r2.save_json(
        out_file,
        {
            "complete": True,
            "model": m,
            "retrained_e_sha256": new_e_sha,
            "resp_layer": resp_layer,
            "tau_s2": acr["tau_s2"],
            "rms_shift": acr["rms"],
            "intercept": acr["intercept"],
            "n_tq_div_fit": acr["n_tq_div_fit"],
            "n_bn_div_fit": acr["n_bn_div_fit"],
            "total_seconds": round(time.time() - t0, 2),
            "cohorts": cohorts_out,
        },
    )
    print(f"[ACR-{dosage} DONE] {m} in {round(time.time() - t0, 2)}s", flush=True)
