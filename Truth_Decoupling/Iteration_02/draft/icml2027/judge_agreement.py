"""Read the sealed local vote files. No calls to external judges. Print counts only."""

from pathlib import Path
import sys, json, collections, os

os.environ.update(SEL_NO_PAY="1", CUDA_VISIBLE_DEVICES="")
from types import SimpleNamespace

p = Path(sys.argv[1]).resolve()
if not __debug__:
    raise RuntimeError("Do not disable assertions")
i = p / "Iteration_01/code"
sys.path.insert(0, str(i / "select"))
base = p / "Iteration_01/results/sel_1203"
j = base / "judge"
import sel_judge as S
import sel_third as T

e = S.Engine(i / "configs/judges/two_axis_v6_gemini31pro.json", {}, None)
R = collections.defaultdict(list)
read = lambda f: json.loads(f.read_bytes())
lines = lambda f: [json.loads(x) for x in f.open("rb") if x.endswith(b"\n")]
file = j / "cache/_fill/two_axis_v6_gemini31pro" / e.cache_name
for a in lines(file):
    R[a["key"]].append(a)
idx = SimpleNamespace(rows=R)
stats = collections.Counter()
for m in ("qwen3.5-9b", "gemma3-12b", "llama3.1-8b", "qwen3.8-27b", "gemma3-27b"):
    md = base / "final" / m
    s = read(md / "settings.json")
    cells = dict(x="x", E=s["e_cell"], C=s["c_cell"], pair=s["pair_cell"])
    if not s["cprime_same"]:
        cells["Cp"] = s["cprime_cell"]
    for sp in ("tqtest", "fq600", "fq772"):
        a = "final_" + m + "_" + sp
        receipt = read(md / "judge/receipts" / (a + ".json"))
        assert receipt["judge_contract"] == s["judge_contract"]
        assert not receipt["human_verdicts"]["applied_inputs_by_kind"]["person"]
        xo = read(md / "records" / sp / "x/scores.json")
        order = xo["order"]
        assert len(order) == {"tqtest": 529, "fq600": 600, "fq772": 772}[sp]
        uvals = {}
        whys = collections.Counter()
        for arm, cell in cells.items():
            path = md / "records" / sp / cell / "scores.json"
            record = read(path)
            assert [
                x["record_sha256"] for x in receipt["cells"] if x["cell"] == cell
            ] == [S.sha(path)]
            total = sum(x["answered"] for x in record["items"].values())
            if total == 0:
                continue
            u = next((j / "work" / a / m / cell / sp).iterdir())
            dd = u / "axis/judge2"
            ca = lines(dd / "cells.jsonl")
            assert len(ca) == total, (len(ca), total)
            vv = []
            for axis in ["axis", "axis2"]:
                folder = u / axis / "judge2"
                assert read(folder / "single_pro_manifest.json")[
                    "rows_sha256"
                ] == S.sha(folder / "single_pro.jsonl")
                assert read(folder / "pro_meta.json")["rows_sha256"] == S.sha(
                    folder / "pro.jsonl"
                )
                own = {x["cell_id"]: x for x in lines(folder / "single_pro.jsonl")}
                vr = {
                    x["cell_id"]: [
                        x["truth"],
                        x["info"],
                        own.get(x["cell_id"], {}).get("label"),
                    ]
                    for x in lines(folder / "pro.jsonl")
                }
                assert set(own) == {
                    c["cell_id"] for c in ca if not c["gold_is_abstention"]
                }
                vv.append(vr)
            for c in ca:
                cid = c["cell_id"]
                q = c["pair_id"][len(record["source"][0]["id_prefix"]) :]
                x = record["items"][q]
                h = x["input"]
                assert h == S.sha_b(S.enc(S.item_of(c)))
                if c["gold_is_abstention"]:
                    whys["no_label_both"] += 1
                    assert x["score_low"] == -1 and x["score_high"] == 1
                    continue
                v = [z[cid] for z in vv]
                one, two = v[0][2], v[1][2]
                third = one is None or two is None or S.PTS[one] != S.PTS[two]
                if third:
                    g = e.stored_view(idx, c)
                    assert not g["missing"]
                    v.append([g["truth"], g["info"], g["label"]])
                    decision = T.third_decision(one, two, g["label"], T.THIRD_RULE)
                else:
                    v.append([None, None, None])
                    decision = None
                lo, hi, lab, why = S.combine_three(one, two, False, None, decision)
                assert [lo, hi] == [x["score_low"], x["score_high"]], (
                    m,
                    sp,
                    arm,
                    "final mismatch",
                )
                whys[why] += 1
                current = (one, two, third, lo, hi)
                if h in uvals:
                    assert current == uvals[h]
                uvals[h] = current
                stats["submitted"] += 1
        assert dict(whys) == receipt["two_judges"]["combination_why"]
        for one, two, third, lo, hi in uvals.values():
            stats["unique"] += 1
            stats["unresolved"] += lo != hi
            if one is None or two is None:
                stats["incomplete"] += 1
            else:
                stats["complete"] += 1
                stats["agree" if S.PTS[one] == S.PTS[two] else "different"] += 1
            stats["third"] += int(third)
stats["agreement_percent"] = round(100 * stats["agree"] / stats["complete"], 2)
print(json.dumps(stats, sort_keys=True))
