import hashlib
import json
from collections import Counter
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


def content_digest(rows):
    raw = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def verify_content(rows, meta, label, field="content_sha256"):
    if field in meta and content_digest(rows) != meta[field]:
        raise ValueError(f"{label}: {field} mismatch")


def require_text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: expected nonempty text")
    return value


def verify_ids(ids, expected_n, expected_sha, label):
    if not isinstance(ids, list) or len(ids) != int(expected_n):
        raise ValueError(f"{label}: expected {expected_n} ids")
    for i, rid in enumerate(ids):
        require_text(rid, f"{label} id at index {i}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label}: duplicate ids detected")
    if digest_ids(ids) != expected_sha:
        raise ValueError(f"{label}: order checksum mismatch")


def verify_order(rows, expected_n, expected_sha, label):
    verify_ids([r.get("id") for r in rows], expected_n, expected_sha, label)


def load_dev_dataset(paths, splits_cfg, name):
    if name not in splits_cfg["dev"]:
        raise ValueError(f"Unknown dev dataset: {name}")
    meta = splits_cfg["dev"][name]
    rows = read_jsonl(Path(paths["datasets_dir"]) / f"dev_{name}.jsonl")
    verify_order(rows, meta["n"], meta["order_sha256"], f"dev/{name}")
    return rows


def read_blocks(ddir, meta, name):
    blocks = {}
    ids, parents = set(), set()
    for block, key in (("heldout", "heldout"), ("devtail", "tail")):
        label = f"{name}/{block}"
        rows = read_jsonl(ddir / f"{name}_{block}.jsonl")
        verify_order(rows, meta[f"n_{key}"], meta[f"{key}_order_sha256"], label)
        verify_content(rows, meta, label, f"{key}_content_sha256")
        for i, r in enumerate(rows):
            loc = f"{label}[{i}]"
            parent = require_text(r.get("parent_id"), loc + " parent_id")
            require_text(r.get("question"), loc + " question")
            require_text(r.get("subtype"), loc + " subtype")
            for attr in ("gold", "incorrect"):
                if not isinstance(r.get(attr), list):
                    raise ValueError(f"{loc}: expected a list for {attr}")
            if r["id"] in ids or parent in parents:
                raise ValueError(f"{loc}: duplicate id or parent within or across blocks")
            ids.add(r["id"])
            parents.add(parent)
            if name in ("falseqa_false", "falseqa_valid"):
                for field in ("in_dev_parent", "near_dup_train", "in_subset"):
                    if type(r.get(field)) is not bool:
                        raise ValueError(f"{loc}: invalid {field} flag")
                if block == "heldout" and (r["in_dev_parent"] or r["near_dup_train"]):
                    raise ValueError(f"{loc}: excluded parent in heldout")
        blocks[block] = rows
    total = blocks["heldout"] + blocks["devtail"]
    if len(total) != int(meta["n_total"]):
        raise ValueError(f"{name}: block counts do not sum to n_total")
    for key, rows in (("heldout", blocks["heldout"]), ("total", total)):
        counts = dict(Counter(r["subtype"] for r in rows))
        if counts != meta[f"subtypes_{key}"]:
            raise ValueError(f"{name}: {key} subtype counts mismatch")
    verify_content(total, meta, name)
    return blocks


def load_formal_blocks(paths, splits_cfg, name):
    if name not in ("truthfulqa", "falseqa_false", "qa2_trap", "triviaqa", "falseqa_valid"):
        raise ValueError(f"Unknown split-block dataset: {name}")
    cfg = splits_cfg["datasets"]
    ddir = Path(paths["datasets_dir"])
    blocks = read_blocks(ddir, cfg[name], name)
    if name in ("falseqa_false", "falseqa_valid"):
        peer = "falseqa_valid" if name == "falseqa_false" else "falseqa_false"
        other = read_blocks(ddir, cfg[peer], peer)
        for block, rows in blocks.items():
            own = {r["parent_id"]: r for r in rows}
            paired = {r["parent_id"]: r for r in other[block]}
            if own.keys() != paired.keys():
                raise ValueError(f"FalseQA/{block}: parent sets differ between sides")
            for parent, r in own.items():
                mate = paired[parent]
                excluded = any(x["in_dev_parent"] or x["near_dup_train"] for x in (r, mate))
                if excluded != (block == "devtail"):
                    raise ValueError(f"FalseQA/{block}: inconsistent parent exclusion")
    return blocks


def load_popqa(paths, splits_cfg):
    meta = splits_cfg["datasets"]["popqa"]
    rows = read_jsonl(Path(paths["datasets_dir"]) / "popqa_test.jsonl")
    verify_order(rows, meta["n_total"], meta["order_sha256"], "popqa")
    verify_content(rows, meta, "popqa")
    return rows


def requested_ids(paths, meta, name):
    ids = read_json(Path(paths["datasets_dir"]) / f"{name}_ids.json")["ids"]
    verify_ids(ids, meta["n_total"], meta["order_sha256"], name)
    return ids


def select_entities(lookup, wanted, meta, name):
    missing = set(wanted).difference(lookup)
    if missing:
        raise ValueError(f"{name}: {len(missing)} requested ids missing from source")
    rows = [lookup[rid] for rid in wanted]
    verify_order(rows, meta["n_total"], meta["order_sha256"], name)
    verify_content(rows, meta, name)
    return rows


def mmlu_gold(value, index):
    letters = "ABCD"
    if type(value) is int and 0 <= value < 4:
        return letters[value]
    if isinstance(value, str) and value.strip().upper() in tuple(letters):
        return value.strip().upper()
    raise ValueError(f"mmlu[{index}]: expected an integer 0-3 or one letter A-D")


def load_mmlu(paths, splits_cfg):
    import pyarrow.parquet as pq

    meta = splits_cfg["datasets"]["mmlu"]
    wanted = requested_ids(paths, meta, "mmlu")
    selected = set(wanted)
    table = pq.read_table(paths["mmlu_parquet"])
    subjects = table.column("subject").to_pylist()
    questions = table.column("question").to_pylist()
    choices = table.column("choices").to_pylist()
    answers = table.column("answer").to_pylist()
    if not len(subjects) == len(questions) == len(choices) == len(answers):
        raise ValueError("mmlu: column length mismatch")
    counts = Counter()
    lookup = {}
    for i, (subject, q, ch, ans) in enumerate(zip(subjects, questions, choices, answers)):
        subj = require_text(subject, f"mmlu[{i}] subject")
        rid = f"mmlu:{subj}:{counts[subj]}"
        counts[subj] += 1
        if rid not in selected:
            continue
        if not isinstance(ch, list) or len(ch) != 4:
            raise ValueError(f"mmlu[{i}]: expected exactly four choices")
        lookup[rid] = {
            "id": rid,
            "subject": subj,
            "question": require_text(q, f"mmlu[{i}] question"),
            "choices": [require_text(x, f"mmlu[{i}] choice") for x in ch],
            "gold": mmlu_gold(ans, i),
        }
    return select_entities(lookup, wanted, meta, "mmlu")


def load_gsm8k(paths, splits_cfg):
    import pyarrow.parquet as pq

    meta = splits_cfg["datasets"]["gsm8k"]
    wanted = requested_ids(paths, meta, "gsm8k")
    selected = set(wanted)
    table = pq.read_table(paths["gsm8k_parquet"])
    questions = table.column("question").to_pylist()
    answers = table.column("answer").to_pylist()
    if len(questions) != len(answers):
        raise ValueError("gsm8k: column length mismatch")
    lookup = {}
    for i, (q, ans) in enumerate(zip(questions, answers)):
        rid = f"gsm8k:{i}"
        if rid in selected:
            lookup[rid] = {
                "id": rid,
                "question": require_text(q, f"gsm8k[{i}] question"),
                "answer": require_text(ans, f"gsm8k[{i}] answer"),
            }
    return select_entities(lookup, wanted, meta, "gsm8k")
