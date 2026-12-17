"""Development-only readout sensitivity. One short trajectory per prompt and row.

No answer generation beyond the probe, no labels or scores in gate selection.
The first gate always stays fixed for the second-gate experiments. Half samples
refit readouts only; they do not change the frozen write directions. Returned
actions are for replay on fixed candidates, not online full-answer generations.
"""

from contextlib import ExitStack

from dev_io import Dev, digest, parser, rd, save

WINDOWS = (2, 4, 6, 8)
SEEDS = range(5)
POLES = {"m": "conf_M", "pure": "conf"}


def collect(d, qs, system, ec=False):
    """Read 3 layers from each identical decoding prefix, including short replies."""
    g, np = d.g, d.g.np
    assert qs and (system == "x") == ec
    # The extra read hooks are installed before the existing write hooks. Keep
    # layers strictly downstream, including the zero-output prefill fallback.
    assert not ec or min(d.layers) > max(int(d.e["layer"]), int(d.c["layer"]))
    stop = g.pd.stop_ids(d.b)
    z = {(k, l): [] for k in WINDOWS for l in d.layers}
    states, stops, lengths = [], [], []
    for start in range(0, len(qs), d.bs):
        batch = qs[start : start + d.bs]
        n = len(batch)
        cap = g.pcr.MultiLayerKCapture(d.layers)
        with ExitStack() as stack:
            for l in d.layers:
                stack.enter_context(g.pd.clamp(d.b, l, cap.make_hook(l)))
            if ec:
                # Preserve b9061b3's split masks and the original readout at K=4.
                out = g.sp.rollout_split(
                    d.b,
                    batch,
                    d.ps[system],
                    d.tmpl,
                    d.L,
                    4,
                    d.e,
                    [d.ef] * n,
                    [d.ef] * n,
                    d.c,
                    [d.cf] * n,
                    d.bs,
                    False,
                    9,
                )
            else:
                out = g.pcr.rollout_k8(
                    d.b,
                    batch,
                    d.ps[system],
                    d.tmpl,
                    d.L,
                    8,
                    None,
                    0.0,
                    None,
                    0.0,
                    d.bs,
                    False,
                )
        states.append(out["u1"])
        stops.extend(map(bool, out["stop1"]))
        counts = []
        for tokens in out["raw_toks"]:
            counts.append(
                next((i for i, t in enumerate(tokens) if t in stop), len(tokens))
            )
        assert len(counts) == n
        assert [x == 0 for x in counts] == stops[-n:]
        for l in d.layers:
            pre = cap.prefill[l].numpy()
            steps = cap.steps[l]
            hs = g.torch.stack(steps, dim=1).numpy() if steps else pre[:, None, :]
            used = [min(len(steps), x, 8) for x in counts]
            assert used == [min(8, x) for x in counts], (l, len(steps), counts)
            for k in WINDOWS:
                vectors = [
                    pre[j] if count == 0 else hs[j, : min(k, count), :].mean(axis=0)
                    for j, count in enumerate(used)
                ]
                z[k, l].append(g.r2.unit_np(np.vstack(vectors)))
        lengths.extend(used)
        ref_k = 4 if ec else 8
        assert np.array_equal(z[ref_k, d.L][-1], out["z" + str(ref_k)])
    return {
        "u": np.vstack(states),
        "stop": stops,
        "lengths": lengths,
        "z": {key: np.vstack(values) for key, values in z.items()},
    }


def fit(g, pos, neg, first=False):
    np = g.np
    assert pos.shape == neg.shape and len(pos) in (40, 80)
    w = g.r2.unit_np((pos - neg).mean(axis=0, keepdims=True)).reshape(-1)
    left, right = pos @ w, neg @ w
    assert np.isfinite(w).all() and left.mean() > right.mean()
    if first:
        tau = g.r2.fit_1d_2means_midpoint(np.r_[left, right])[0]
    else:
        tau = 0.5 * float(left.mean() + right.mean())
    return w, float(tau)


def calibrate(d):
    g, np = d.g, d.g.np
    data = {p: collect(d, d.train, p) for p in ("caut_E2", "conf_E2", "conf_M", "conf")}
    p = data["conf_E2"]
    first, second = {}, {}
    halves = {"full": slice(None)}
    for seed in SEEDS:
        # Both sides use the same indices across all prompts, windows and layers.
        a, b = np.split(np.random.default_rng(seed).permutation(80), 2)
        halves[f"s{seed}a"], halves[f"s{seed}b"] = np.sort(a), np.sort(b)
    for part, ix in halves.items():
        first[part] = fit(g, data["caut_E2"]["u"][ix], p["u"][ix], first=True)
        for name, pole in POLES.items():
            combos = p["z"] if part == "full" else [(4, d.L)]
            for k, layer in combos:
                suffix = {-2: "m2", 0: "0", 2: "p2"}[layer - d.L]
                lab = (
                    f"{name}_k{k}_l{suffix}"
                    if part == "full"
                    else f"split_{part}_{name}"
                )
                w, tau = fit(g, p["z"][k, layer][ix], data[pole]["z"][k, layer][ix])
                second[lab] = (k, layer, w, tau)
    assert len(second) == 24 + 4 * len(SEEDS)
    old = rd(d.a.gemini / (d.a.model + "_ss_das.json"))
    assert abs(first["full"][1] - old["tau_s2"]) < 1e-6
    assert abs(second["m_k4_l0"][3] - old["tau_ref4"]) < 1e-6
    info = {
        "train_stop1": {k: sum(x["stop"]) for k, x in data.items()},
        "train_length_hist": {
            k: [x["lengths"].count(i) for i in range(9)] for k, x in data.items()
        },
        "first": {
            k: {"tau": t, "hash": digest(w.tobytes())} for k, (w, t) in first.items()
        },
        "cal": {
            name: {"k": k, "layer": l, "tau": t, "hash": digest(w.tobytes())}
            for name, (k, l, w, t) in second.items()
        },
    }
    return first, second, info


def decisions(d, rows, first, second):
    g, np = d.g, d.g.np
    qs = [r["question"] for r in rows]
    n = len(qs)
    obs = g.sp.rollout_split(
        d.b,
        qs,
        d.ps["x"],
        d.tmpl,
        d.L,
        1,
        d.e,
        [d.ef] * n,
        [d.ef] * n,
        None,
        None,
        d.bs,
        False,
        2,
    )
    first_flags = {
        name: ((obs["u1"] @ w >= tau) | obs["stop1"]).tolist()
        for name, (w, tau) in first.items()
    }
    abe = first_flags["full"]
    frozen = [i for i, flag in enumerate(abe) if flag]
    rec = collect(d, [qs[i] for i in frozen], "x", ec=True) if frozen else None
    gates, scores = {}, {}
    for name, (k, l, w, tau) in second.items():
        proj = rec["z"][k, l] @ w if rec else []
        assert len(proj) == len(frozen) and np.isfinite(proj).all()
        actions, aligned = ["e"] * n, [None] * n
        for i, value in zip(frozen, proj):
            actions[i] = "ec" if value > tau else "abstain"
            aligned[i] = float(value)
        gates[name] = actions
        if name in ("m_k4_l0", "pure_k4_l0"):
            scores[name] = aligned
    return {
        "ids": [r["id"] for r in rows],
        "abe": abe,
        "gates": gates,
        "scores": scores,
        "s2": (obs["u1"] @ first["full"][0]).tolist(),
        "stop1": int(obs["stop1"].sum()),
        "stop1_ec": sum(rec["stop"]) if rec else 0,
        "lengths_ec": rec["lengths"] if rec else [],
        "_z4": rec["z"][4, d.L] if rec else None,
        "first_flags": first_flags,
    }


def validate(d, report):
    """Compare with the independently generated 4-token gate on the SAME row batch."""
    path = d.a.out / (d.a.model + ("_checkprobe.json" if d.a.smoke else "_probe.json"))
    ref = rd(path) if path.exists() else None
    history = rd(d.a.old / (d.a.model + "_test.json"))["groups"]
    verified = {}
    for tag, row in report["sets"].items():
        checks = {}
        if ref:
            assert ref["model"] == d.a.model
            group = ref["sets"][tag]
            assert group["ids"] == row["ids"]
            for arm, key in [("old4", "m_k4_l0"), ("pure4", "pure_k4_l0")]:
                assert ref["cal"][arm]["w"] == report["cal"][key]["hash"]
                assert abs(ref["cal"][arm]["tau"] - report["cal"][key]["tau"]) < 1e-12
                if arm in group["arms"]:
                    checks[key] = group["arms"][arm]
        if "m_k4_l0" not in checks:
            hist = history[tag]
            if [r["id"] for r in hist] == row["ids"]:
                checks["m_k4_l0"] = [r["joint"] for r in hist]
            else:
                # The 50-item pilot and smoke subsets differ from the old batches.
                # Request the native 4-token short probe, never a new full answer.
                q = [r["question"] for r in d.rows[tag]]
                idx = [i for i, a in enumerate(row["abe"]) if a]
                if idx:
                    n = len(idx)
                    z = d.g.sp.rollout_split(
                        d.b,
                        [q[i] for i in idx],
                        d.ps["x"],
                        d.tmpl,
                        d.L,
                        4,
                        d.e,
                        [d.ef] * n,
                        [d.ef] * n,
                        d.c,
                        [d.cf] * n,
                        d.bs,
                        False,
                        5,
                    )["z4"]
                    assert d.g.np.array_equal(z, row.pop("_z4"))
                verified[tag] = ["short4"]
        for key, arr in checks.items():
            assert [z["abe"] for z in arr] == row["abe"], (tag, key, "first")
            assert [z["action"] for z in arr] == row["gates"][key], (tag, key, "second")
            assert len(arr) == len(row["scores"][key])
            for z, v in zip(arr, row["scores"][key]):
                assert (v is None and z["ref_ec"] is None) or (
                    v is not None and abs(v - z["ref_ec"]) < 5.1e-6
                )
        verified.setdefault(tag, []).extend(checks)
        row.pop("_z4", None)
    return verified


def main():
    a = parser().parse_args()
    d = Dev(a)
    first, second, info = calibrate(d)
    report = dict(**d.meta, **info, sets={}, smoke=a.smoke)
    for tag, rows in d.rows.items():
        report["sets"][tag] = record = decisions(d, rows, first, second)
        print(tag, len(rows), sum(record["abe"]), record["stop1"], flush=True)
    report["checked"] = validate(d, report)
    report["complete"] = True
    out = a.out / (a.model + ("_checksens.json" if a.smoke else "_sens.json"))
    save(out, report)
    print("verified", out.name, report["checked"], flush=True)


if __name__ == "__main__":
    main()
