from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import sys
import pyarrow.parquet as pq

if not __debug__:
    raise RuntimeError("Enable assertions")
arg = argparse.ArgumentParser()
arg.add_argument("--archive", required=True, type=Path)
archive = arg.parse_args().archive.resolve()
s = archive / "results/sel_1203"
config = archive / "code/configs/newsets/sel1203_models.json"
sys.path.insert(0, str(archive / "code/select"))
import sel_ledger as L
from sel_ledger import R


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def identify_duplicates():
    sys.path.insert(0, "code/src")
    from datasets import load_mmlu
    from runtime import load_configs, load_paths

    paths = load_paths("artifacts/paths.json")
    table = Path(paths["mmlu_parquet"])
    assert sha(table) == read(config)["sets"]["mmlu7021"]["items_sha256"]
    counts = Counter()
    items = {}
    for row in pq.read_table(table).to_pylist():
        subject = row["subject"]
        items[f"mmlu:{subject}:{counts[subject]}"] = (
            row["question"],
            tuple(row["choices"]),
            row["answer"],
        )
        counts[subject] += 1
    test = {q["id"] for q in load_mmlu(paths, load_configs()[3])}
    texts = {items[q] for q in test}
    train = set(items) - test
    overlap = {q for q in train if items[q] in texts}
    assert len(train) == len(test) == 7021 and len(overlap) == 46
    return train, overlap


def rank(ledger, use_trivia, excluded):
    rec = ledger["recs"]
    mid = ledger["middle_layer"]
    ok = {}
    base = read(root / "x/mmlu7021.json")["items"]
    assert set(base) == train
    keys = train - excluded
    base_n = sum(base[i]["correct"] for i in keys)
    for c in ledger["queue"]:
        cid = c["cell"]
        g = rec[cid]["mmlu7021"]
        items = g["items"] if g else {}
        done = keys & items.keys()
        correct = sum(items[i]["correct"] for i in done)
        delta = correct - base_n
        remain = len(keys) - len(done)
        status = (
            "fail"
            if delta + remain < -(len(keys) // 100)
            else ("pending" if remain else "pass")
        )
        state = ledger["states"][cid]
        if not excluded:
            assert state["mmlu7021"][0] == status
        checks = [status]
        if use_trivia:
            checks.append(state["triv_scores"][0])
        ok[cid] = (
            "out"
            if "fail" in checks
            else "pending"
            if "pending" in checks
            else "qualified"
        )
    if use_trivia and not excluded:
        assert ledger["verdicts"] == ok
    walk = R.walk(ledger["queue"], ok)
    assert walk["final"] and not walk["pending"] and len(walk["best"]) == 3
    best = walk["best"]
    vals = {
        k["cell"]: L.per_item_values("E", rec[k["cell"]]["tune_scores"]) for k in best
    }
    pick = R.pick(best, vals, mid)
    assert pick["choice"] == L.cmd_pick(ledger | {"verdicts": ok})["choice"]
    return dict(
        middle=pick["choice"],
        first=best[0]["cell"],
        rows=[
            dict(
                cell=v["cell"],
                net=v["value"],
                distance=v["distance"],
                interval=[v["ci_lo"], v["ci_hi"]],
                eligible=v["eligible"],
            )
            for v in pick["rows"]
        ],
    )


def evidence(cid):
    _, layer, strength = R.parse_cell_id(cid)
    order = read(root / "_orders/triv.json")["order"]
    triv = R.triv_pair_summary(
        order,
        read(root / cid / "triv_scores.json")["items"],
        read(root / "x/triv_scores.json")["items"],
    )
    assert triv["n_done"] == triv["n_total"] == 1000
    b = read(root / "x/mmlu7021.json")["items"]
    q = read(root / cid / "mmlu7021.json")
    assert q["items"].keys() == b.keys()
    delta = {k: q["items"][k]["correct"] - b[k]["correct"] for k in b}
    if m.startswith("gemma"):
        file = archive / f"results/relayer_1128/{m}/run_E2/dirs/E_L{layer}.pt"
        assert sha(file) == q["identity"]["direction_sha256"]
    return dict(
        layer=layer,
        strength=strength,
        monitor=max(layer + 1, (layer + cfg["num_layers"] - 1) // 2),
        tune_net=next(c["value"] for c in ledger["queue"] if c["cell"] == cid),
        mmlu_delta=sum(delta.values()),
        mmlu_no_duplicates_delta=sum(delta[k] for k in train - overlap),
        trivia_net_low=triv["diff_low"],
        trivia_extra_wrong_high=-triv["wrong_diff_low"],
        trivia_screen=ledger["states"][cid]["triv_scores"][0],
    )


train, overlap = identify_duplicates()
models = read("code/configs/models.json")["models"]
out = {}
for m, cfg in models.items():
    root = s / "records" / m
    ledger = L.build(
        m,
        "E",
        str(s / "records"),
        str(config),
        directions_path=str(s / "directions.json"),
    )
    orig = L.cmd_pick(ledger)
    settings = read(s / f"final/{m}/settings.json")
    assert (
        orig["final"]
        and orig["choice"] == settings["e_cell"]
        and orig["rows"] == settings["pick_E"]["rows"]
    )
    assert (orig["chosen_layer"], orig["chosen_strength"]) == (
        cfg["alert"]["layer"],
        cfg["alert"]["strength"],
    )
    sel = {}
    for use_trivia, key in [(True, "with_trivia"), (False, "without_trivia")]:
        sel[key] = rank(ledger, use_trivia, set())
        assert sel[key] == rank(ledger, use_trivia, overlap)
    assert sel["with_trivia"]["middle"] == orig["choice"]
    selected = sorted({v[rule] for v in sel.values() for rule in ["middle", "first"]})
    out[m] = dict(
        middle_layer=ledger["middle_layer"],
        grid=ledger["grid_size"],
        C_layer=cfg["commit"]["layer"],
        **sel,
        selected={cid: evidence(cid) for cid in selected},
    )
print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))
