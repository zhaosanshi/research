"""Offline audit. Run python3 -B verify.py. No model or network required."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from efirst import decide

code = Path(__file__).resolve().parent
base = code.parents[1] / "results" / code.name


def read(name):
    return (base / name).read_bytes()


def sha(name):
    return hashlib.sha256(read(name)).hexdigest()


def paired(ds):
    # Exact discrete distribution of sums of n paired draws with replacement.
    n = len(ds)
    assert n == 60
    pmf = Counter(ds)
    coeff = {0: 1}
    for _ in range(n):
        out = Counter()
        for prev, a in coeff.items():
            for val, b in pmf.items():
                out[prev + val] += a * b
        coeff = out
    N = n**n
    assert sum(coeff.values()) == N

    def quantile(p):
        tot = 0
        for v in sorted(coeff):
            tot += coeff[v]
            if 40 * tot >= p * N:
                return v
        raise RuntimeError("bad distribution")

    return {
        "delta": sum(ds),
        "ci95": [quantile(1), quantile(39)],
        "wins": sum(d > 0 for d in ds),
        "losses": sum(d < 0 for d in ds),
    }


def compute(block, tag):
    results = []
    check = Counter()
    for ax, ae, pre, refup, flag, method, miss, src in block["rows"]:
        # Exact comparison bit supplied in the archived data.
        assert all(z in (0, 1) for z in (ax, ae, pre, refup, flag, miss))
        assert method == decide(ae, ax, pre, 0, refup, 0)
        assert all(
            -1 <= v[0] <= v[1] <= 1 and v[2] in (0, 1) and (v[2] or v == [0, 0, 0])
            for v in src.values()
        )
        x = src["x"]
        e = src["ef"]
        ec = src["full_ec"]
        c = src["single_c"]
        assert src["live"] == (e if method == "E" else ec)
        assert ("old" in src) == ("Cprime" in src) == (tag != "TriviaQA")
        y = dict(src)
        y["rebuild"] = ec if not x[2] and not e[2] else e
        y["basic"] = ec if ae and ax else e
        y["independent_C"] = c if ax else x
        y["fixed_C"] = c if method != "E" else x
        y["screened"] = src["live"] if flag else x
        y["interaction"] = [
            src["live"][i] - e[i] - y["fixed_C"][i] + x[i] for i in (0, 1)
        ]
        check.update([method])
        check["both_changed"] += int(bool(ae and ax) != (not x[2] and not e[2]))
        check["Cprime_missing"] += miss
        check["probe_positive"] += flag
        check["read_positive"] += pre
        check["x_logical"] += ae
        check["ec_logical"] += int(ae and not ax and pre)
        check["live_unresolved"] += int(src["live"][0] != src["live"][1])
        check["live_abstain"] += int(not src["live"][2])
        check["live_noanswer_delta_E"] += e[2] - src["live"][2]
        if method == "extra":
            lo, hi, answer = src["live"]
            check[
                "extra_"
                + ("uncertain" if lo != hi else ("skip" if not answer else str(lo)))
            ] += 1
        results.append(y)
    slots = block["slots"]
    assert len(results) == slots["final"] == slots["e"] == 60
    assert (
        check["x_logical"] <= slots["x"] <= 60
        and check["ec_logical"] <= slots["ec"] <= 60
    )
    out = {"count": dict(check), "slots": slots, "range": {}, "vs": {}}
    for k in results[0]:
        if k == "interaction":
            out["fixed_interaction_low_scores"] = sum(r[k][0] for r in results)
            continue
        out["range"][k] = [sum(z[k][i] for z in results) for i in [0, 1]]
        if k not in ["live", "Cprime"]:
            out["vs"][k] = paired([z["live"][0] - z[k][0] for z in results])
    return out


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    assert (
        sha("dev.json")
        == "fcb94da1da5015cce87a8705910988ef5cd51faec1986884497d8c38e0ac10e6"
    )
    evidence = json.loads(read("dev.json"))
    assert (
        hashlib.sha256((code / "efirst.py").read_bytes()).hexdigest()
        == evidence["script"]
    )
    assert evidence["validated"] == 3098 and len(evidence["models"]) == 5
    compiled = {}
    for tag in ("TriviaQA", "TruthfulQA", "FalseQA-valid", "FalseQA-false"):
        print(tag)
        per_bank = compiled[tag] = {}
        print(
            "model   x   prompt   prev   old   rebuild   E   independent_C   basic   live"
        )
        for m, d in evidence["models"].items():
            z = per_bank[m] = compute(d["banks"][tag], tag)
            print(
                m,
                *(
                    z["range"].get(k, ["-"])[0]
                    for k in (
                        "x",
                        "prompt",
                        "poe",
                        "old",
                        "rebuild",
                        "ef",
                        "independent_C",
                        "basic",
                        "live",
                    )
                ),
            )
    path = base / "metrics.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == compiled
    else:
        path.write_text(
            json.dumps(compiled, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print("Verified all 20 cells.")


if __name__ == "__main__":
    main()
