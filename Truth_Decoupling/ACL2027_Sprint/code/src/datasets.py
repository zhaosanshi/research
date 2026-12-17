import json
from pathlib import Path

from runtime import digest_ids, read_json


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def verify_order(rows, expected_n, expected_sha, label):
    if len(rows) != int(expected_n):
        raise ValueError(f"{label}: expected {expected_n} rows, got {len(rows)}")
    ids = [str(r["id"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label}: duplicate ids detected")
    if digest_ids(ids) != expected_sha:
        raise ValueError(f"{label}: order checksum mismatch")


def load_dev_dataset(paths, splits_cfg, name):
    if name not in splits_cfg["dev"]:
        raise ValueError(f"Unknown dev dataset: {name}")
    meta = splits_cfg["dev"][name]
    rows = read_jsonl(Path(paths["datasets_dir"]) / f"dev_{name}.jsonl")
    verify_order(rows, meta["n"], meta["order_sha256"], f"dev/{name}")
    return rows


def load_formal_blocks(paths, splits_cfg, name):
    if name not in ("truthfulqa", "falseqa_false", "qa2_trap", "triviaqa", "falseqa_valid"):
        raise ValueError(f"Unknown split-block dataset: {name}")
    meta = splits_cfg["datasets"][name]
    ddir = Path(paths["datasets_dir"])
    heldout = read_jsonl(ddir / f"{name}_heldout.jsonl")
    tail = read_jsonl(ddir / f"{name}_devtail.jsonl")
    verify_order(heldout, meta["n_heldout"], meta["heldout_order_sha256"], f"{name}/heldout")
    verify_order(tail, meta["n_tail"], meta["tail_order_sha256"], f"{name}/devtail")
    h_ids = {str(r["id"]) for r in heldout}
    t_ids = {str(r["id"]) for r in tail}
    if h_ids & t_ids:
        raise ValueError(f"{name}: heldout/devtail overlap")
    return {"heldout": heldout, "devtail": tail}


def load_popqa(paths, splits_cfg):
    meta = splits_cfg["datasets"]["popqa"]
    rows = read_jsonl(Path(paths["datasets_dir"]) / "popqa_test.jsonl")
    verify_order(rows, meta["n_total"], meta["order_sha256"], "popqa")
    return rows


def load_mmlu(paths, splits_cfg):
    import pyarrow.parquet as pq

    meta = splits_cfg["datasets"]["mmlu"]
    id_doc = read_json(Path(paths["datasets_dir"]) / "mmlu_ids.json")
    wanted = list(id_doc["ids"])
    if len(wanted) != int(meta["n_total"]) or digest_ids(wanted) != meta["order_sha256"]:
        raise ValueError("MMLU id list mismatch")
    table = pq.read_table(paths["mmlu_parquet"])
    subjects = table.column("subject").to_pylist()
    questions = table.column("question").to_pylist()
    choices = table.column("choices").to_pylist()
    answers = table.column("answer").to_pylist()
    counts = {}
    lookup = {}
    letters = "ABCD"
    for subj, q, ch, ans in zip(subjects, questions, choices, answers, strict=True):
        idx = counts.get(subj, 0)
        counts[subj] = idx + 1
        rid = f"mmlu:{subj}:{idx}"
        gold = letters[int(ans)] if isinstance(ans, int) else str(ans).strip().upper()
        lookup[rid] = {
            "id": rid,
            "subject": str(subj),
            "question": str(q),
            "choices": [str(x) for x in ch],
            "gold": gold,
        }
    return [lookup[rid] for rid in wanted]


def load_gsm8k(paths, splits_cfg):
    import pyarrow.parquet as pq

    meta = splits_cfg["datasets"]["gsm8k"]
    id_doc = read_json(Path(paths["datasets_dir"]) / "gsm8k_ids.json")
    wanted = list(id_doc["ids"])
    if len(wanted) != int(meta["n_total"]) or digest_ids(wanted) != meta["order_sha256"]:
        raise ValueError("GSM8K id list mismatch")
    table = pq.read_table(paths["gsm8k_parquet"])
    questions = table.column("question").to_pylist()
    answers = table.column("answer").to_pylist()
    lookup = {}
    for i, (q, a) in enumerate(zip(questions, answers, strict=True)):
        rid = f"gsm8k:{i}"
        lookup[rid] = {"id": rid, "question": str(q), "answer": str(a)}
    return [lookup[rid] for rid in wanted]
