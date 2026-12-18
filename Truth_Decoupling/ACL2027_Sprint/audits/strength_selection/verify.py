from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import sys
import pyarrow.parquet as pq

if not __debug__:
    raise RuntimeError("Verification requires active assertions")
parser = argparse.ArgumentParser()
parser.add_argument("--archive", type=Path, required=True)
archive = parser.parse_args().archive.resolve()
s = archive / "results/sel_1203"


def rd(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


dd = Path(rd("artifacts/paths.json")["datasets_dir"])
ms = rd("code/configs/models.json")["models"]


def rl(f):
    return [
        json.loads(line)
        for line in Path(f).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def ids(m, kind):
    return rd(s / f"records/{m}/_orders/{kind}.json")["order"]


sys.path.insert(0, "code/src")
from datasets import load_mmlu
from runtime import load_configs, load_paths

pa = load_paths("artifacts/paths.json")
sp = load_configs()[3]
cfg = rd(archive / "code/configs/newsets/sel1203_models.json")
assert (
    hashlib.sha256(Path(pa["mmlu_parquet"]).read_bytes()).hexdigest()
    == cfg["sets"]["mmlu7021"]["items_sha256"]
)
count = Counter()
mm = {}
for x in pq.read_table(pa["mmlu_parquet"]).to_pylist():
    sb = x["subject"]
    mm[f"mmlu:{sb}:{count[sb]}"] = x
    count[sb] += 1
sel = set(ids(list(ms)[0], "mmlu7021"))
hold = [y["id"] for y in load_mmlu(pa, sp)]
assert all(set(ids(m, "mmlu7021")) == sel for m in ms) and not set(hold) & sel


def exact(r):
    return r["question"], tuple(r["choices"]), r["answer"]


def subj(r):
    return (r["subject"], exact(r))


ex = {exact(mm[i]) for i in sel}
su = {subj(mm[i]) for i in sel}
dup = {k for k in hold if exact(mm[k]) in ex}
dsu = {k for k in hold if subj(mm[k]) in su}
print("dup/subj", len(dup), len(dsu))
sys.path.insert(0, str(archive / "code/select"))
import sel_ledger as L

dup_keys = {exact(mm[k]) for k in dup}
dupsel = {i for i in sel if exact(mm[i]) in dup_keys}
print("select side duplicates", len(dupsel))
seen = 0
assert len(dup) == len(dupsel) == 46 and len(dsu) == 12
trb = {
    r["id"]: r["question"]
    for key in ("triv_tune", "triv_sel808")
    for r in rl(archive.parent / cfg["sets"][key]["bank"])
}
for m in ms:
    doc = rd(Path(pa["results_root"]) / f"capability/{m}/mmlu.json")
    assert doc["ids"] == hold
    for exset in (set(), dup):
        sums = [
            sum(
                z["ok"]
                for k, z in zip(hold, doc["arms"][name], strict=True)
                if k not in exset
            )
            for name in ("base", "ac_steer")
        ]
        print(
            m,
            len(hold) - len(exset),
            *sums,
            sums[1] - sums[0],
            round((sums[1] - sums[0]) * 100 / (len(hold) - len(exset)), 4),
        )
    tu = {
        z["pair_id"]: z["question"]
        for z in rd(s / f"raw/{m}/tune_run/frozen_tune.json")["questions"]
    }
    for k, src, d in [("tune", tu, "truthfulqa"), ("triv", trb, "triviaqa")]:
        selected = set(ids(m, k))
        test = rl(dd / f"{d}_heldout.jsonl")
        assert not selected & {v["id"] for v in test}
        assert not {src[i] for i in selected} & {v["question"] for v in test}
        print(m, d, len(selected), len(test), "id and exact text overlap 0")
    r = s / "records" / m
    orig = rd(s / f"final/{m}/settings.json")
    b = rd(r / "x/mmlu7021.json")["items"]
    assert set(b) == sel
    u = sel - dupsel
    print(m)
    for ax in ("E", "C"):
        rc, txt = L.run(
            [
                "--config",
                str(archive / "code/configs/newsets/sel1203_models.json"),
                "--directions",
                str(s / "directions.json"),
                "--records",
                str(s / "records"),
                "--json",
                "pick",
                m,
                ax,
            ]
        )
        assert rc == 0
        cert = json.loads(txt)
        assert (
            cert["final"]
            and cert["choice"] == orig[ax.lower() + "_cell"]
            and cert["rows"] == orig["pick_" + ax]["rows"]
        )
        locked = ms[m]["alert" if ax == "E" else "commit"]
        assert (locked["strength"], locked["layer"]) == (
            cert["chosen_strength"],
            cert["chosen_layer"],
        )
        data = orig["pick_" + ax]
        changes = []
        for v in data["visited"]:
            c = v["cell"]
            if not (r / c / "mmlu7021.json").exists():
                assert ax == "E" and v["verdict"] == "out"
                continue
            j = rd(r / c / "mmlu7021.json")["items"]

            def calc(keys):
                known = keys & set(j)
                delta = sum(j[i]["correct"] for i in known) - sum(
                    b[i]["correct"] for i in keys
                )
                loose = len(keys) - len(known)
                st = (
                    "fail"
                    if delta + loose < -(len(keys) // 100)
                    else "pass"
                    if not loose
                    else "pending"
                )
                return delta, loose, st

            p1, p2 = calc(sel), calc(u)
            seen += 1
            if c == orig[ax.lower() + "_cell"]:
                print(" chosen", c, p1, p2)
            if p1[2] != p2[2]:
                changes.append((c, v["verdict"], p1, p2))
        print(ax, len(data["visited"]), len(changes), changes[:6])
        assert not changes
print("candidate checks", seen)
assert seen == 266
