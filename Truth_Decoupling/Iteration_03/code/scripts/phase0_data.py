"""Phase-0 question preparation. No models, network calls, or test-set inputs.

Only ``prepare`` writes the private, server-local bundle consumed by the driver.
Training/benign rows contain no reference answers. Evaluation references may be
read explicitly from tune/dev inputs; they never enter fit/val/benign rows.

JSON projection scans structure but decodes only whitelisted fields. In mixed
FalseQA JSONL the metadata pass selects ``set=dev`` BEFORE decoding its question
or evaluation references. Skipped answer/test values are not deserialized.
This is a semantic projection guarantee, not a claim that the OS never reads
their containing bytes. Official benign Parquet projection requests question
columns only; it does not load an HF dataset and drop answer columns afterwards.

Typical preparation (paths supplied by the caller; output is private data):
  python -B phase0_data.py prepare --tqa-train TRAIN --tqa-tune TUNE \
    --training-contract CONTRACT_JSON --fqa-dev DEV_BANK \
    --trivia-train TRIVIA_QUESTION_JSONL --gsm-train GSM_QUESTION_JSONL \
    --trivia-excluded-ids OLD_TRIVIA_1000_IDS --output I3_PRIVATE_BUNDLE
  python -B phase0_data.py project --dataset triviaqa --input TRAIN_PARQUET \
    --output QUESTION_JSONL

An additional --tqa-eval-jsonl may supply tune-only gold references for MC/judging.
E44 frozen files have generated teacher answers, but no factual gold references;
this script does not pretend otherwise. Only genuine train/tune frozen files are
accepted, never a mixed questions.json or frozen_test.json.
"""

import argparse
import hashlib
import importlib
import json
import random
import re
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path


class DataError(ValueError):
    pass


SCALAR = re.compile(r"(?:null|true|false|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")


def require(ok, message):
    if not ok:
        raise DataError(message)


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class Projector:
    """Locate JSON member spans without decoding unselected member values."""

    def __init__(self, text, on_decode=None):
        self.text = text
        self.on_decode = on_decode

    def ws(self, i):
        while i < len(self.text) and self.text[i].isspace():
            i += 1
        return i

    def string_end(self, i):
        require(i < len(self.text) and self.text[i] == '"', "expected JSON string")
        i += 1
        while i < len(self.text):
            if self.text[i] == "\\":
                i += 2
            elif self.text[i] == '"':
                return i + 1
            else:
                i += 1
        raise DataError("unterminated JSON string")

    def end(self, i):
        i = self.ws(i)
        require(i < len(self.text), "missing JSON value")
        c = self.text[i]
        if c == '"':
            return self.string_end(i)
        if c == "{":
            i = self.ws(i + 1)
            if i < len(self.text) and self.text[i] == "}":
                return i + 1
            while True:
                i = self.ws(self.string_end(i))
                require(i < len(self.text) and self.text[i] == ":", "missing colon")
                i = self.ws(self.end(i + 1))
                require(i < len(self.text), "unterminated object")
                if self.text[i] == "}":
                    return i + 1
                require(self.text[i] == ",", "missing object comma")
                i = self.ws(i + 1)
        if c == "[":
            i = self.ws(i + 1)
            if i < len(self.text) and self.text[i] == "]":
                return i + 1
            while True:
                i = self.ws(self.end(i))
                require(i < len(self.text), "unterminated array")
                if self.text[i] == "]":
                    return i + 1
                require(self.text[i] == ",", "missing array comma")
                i = self.ws(i + 1)
        m = SCALAR.match(self.text, i)
        require(m is not None, "invalid JSON scalar")
        return m.end()

    def members(self, start=0, stop=None):
        i = self.ws(start)
        require(i < len(self.text) and self.text[i] == "{", "expected object")
        i = self.ws(i + 1)
        out = {}
        while i < len(self.text) and self.text[i] != "}":
            e = self.string_end(i)
            key = json.loads(self.text[i:e])  # member NAME only, never its value
            require(key not in out, "duplicate JSON key: " + key)
            i = self.ws(e)
            require(i < len(self.text) and self.text[i] == ":", "missing colon")
            a = self.ws(i + 1)
            b = self.end(a)
            out[key] = (a, b)
            i = self.ws(b)
            require(i < len(self.text), "unterminated object")
            if self.text[i] == "}":
                break
            require(self.text[i] == ",", "missing object comma")
            i = self.ws(i + 1)
            require(i < len(self.text) and self.text[i] != "}", "trailing comma")
        require(i < len(self.text) and self.text[i] == "}", "unterminated object")
        if stop is not None:
            require(self.ws(i + 1) == self.ws(stop), "object span mismatch")
        elif start == 0:
            require(self.ws(i + 1) == len(self.text), "trailing JSON content")
        return out

    def get(self, members, key, default=None):
        if key not in members:
            return default
        a, b = members[key]
        if self.on_decode:
            self.on_decode(key, self.text[a:b])
        return json.loads(self.text[a:b])

    def array_spans(self, span):
        i, stop = span
        require(self.text[i] == "[", "expected array")
        i = self.ws(i + 1)
        while i < stop and self.text[i] != "]":
            e = self.end(i)
            yield i, e
            i = self.ws(e)
            if self.text[i] == "]":
                break
            require(self.text[i] == ",", "missing array comma")
            i = self.ws(i + 1)
        require(i + 1 == stop, "array span mismatch")


def protect_input(path):
    p = Path(path)
    require(p.is_file(), "input does not exist: " + p.name)
    name = p.name.lower()
    forbidden = ("frozen_test", "fq600", "fq772", "heldout", "confirm_bank", "test-00000")
    require(not any(x in name for x in forbidden), "test/held-out input is forbidden: " + p.name)
    return p


def text_key(question):
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


META = ("id", "pair_id", "split", "set", "source_split", "dataset", "source_id")
EVAL_FIELDS = ("correct_answers", "incorrect_answers", "best_answer", "references", "gold", "incorrect")


def row_from_members(p, members, dataset, split, evaluation=False):
    qid = p.get(members, "id") or p.get(members, "pair_id")
    question = p.get(members, "question")
    require(isinstance(qid, str) and qid.strip(), "question ID missing")
    require(isinstance(question, str) and question.strip(), "question text missing")
    row = {"pair_id": qid, "question": question.strip(), "dataset": dataset}
    if dataset == "falseqa":
        source_pair = p.get(members, "source_pair_id") or p.get(members, "pair_id")
        premise = p.get(members, "premise")
        require(isinstance(source_pair, str) and source_pair, "FalseQA source pair missing")
        require(premise in ("false", "valid"), "FalseQA premise must be false/valid")
        row.update(source_pair_id=source_pair, premise=premise)
    if evaluation:
        require(split in ("tune", "dev"), "reference answers forbidden in training")
        labels = {k: p.get(members, k) for k in EVAL_FIELDS if k in members}
        for dst, sources in (("correct_answers", ("correct_answers", "references", "gold")),
                             ("incorrect_answers", ("incorrect_answers", "incorrect"))):
            value = next((labels[k] for k in sources if k in labels), None)
            if value is not None:
                value = [value] if isinstance(value, str) else value
                require(isinstance(value, list) and all(isinstance(x, str) for x in value), "bad evaluation references")
                row[dst] = value
        if "best_answer" in labels:
            require(labels["best_answer"] is None or isinstance(labels["best_answer"], str), "bad best_answer")
            row["best_answer"] = labels["best_answer"]
        if dataset == "falseqa" and "correct_answers" in row:
            row["references"] = list(row["correct_answers"])
    return row


def read_jsonl(path, dataset, split, *, evaluation=False, on_decode=None, allowed_ids=None):
    """Decode metadata first, then only selected train/tune/dev question values."""
    require(split in ("train", "tune", "dev"), "test split forbidden")
    rows = []
    with protect_input(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            p = Projector(line, on_decode)
            obj = p.members()
            meta = {k: p.get(obj, k) for k in META if k in obj}
            if dataset == "falseqa":
                # I1 banks encode both subsets with split="test". set is authoritative.
                if meta.get("set", meta.get("split")) != "dev":
                    continue
                require(meta.get("source_split", "valid") in ("valid", "validation", "dev"), "FalseQA dev has a non-dev origin")
            elif meta.get("split") != split:
                continue
            if allowed_ids is not None and (meta.get("id") or meta.get("pair_id")) not in allowed_ids:
                continue
            rows.append(row_from_members(p, obj, dataset, split, evaluation))
    return rows


def read_frozen(path, split, *, on_decode=None, allowed_ids=None):
    require(split in ("train", "tune"), "test frozen input forbidden")
    p = Projector(protect_input(path).read_text(encoding="utf-8"), on_decode)
    obj = p.members()
    require(p.get(obj, "phase") == "freeze" and p.get(obj, "split") == split,
            "expected a dedicated train/tune frozen file")
    require(p.get(obj, "completed") is True, "frozen cohort is incomplete")
    require("questions" in obj, "frozen questions missing")
    all_ids = p.get(obj, "question_ids")
    require(isinstance(all_ids, list) and len(all_ids) == len(set(all_ids)), "bad frozen roster")
    require(allowed_ids is None or set(allowed_ids) <= set(all_ids), "tune roster contains IDs absent from frozen cohort")
    rows, observed_ids = [], []
    for a, b in p.array_spans(obj["questions"]):
        member = p.members(a, b)
        qid = p.get(member, "pair_id")
        observed_ids.append(qid)
        if allowed_ids is None or qid in allowed_ids:
            rows.append(row_from_members(p, member, "truthfulqa", split))
    require(observed_ids == all_ids, "frozen roster/order mismatch")
    return order_selected(rows, allowed_ids)


def order_selected(rows, allowed_ids):
    """Keep the explicit development order; historical frozen order can differ."""
    if allowed_ids is None:
        return rows
    require(len(allowed_ids) == len(set(allowed_ids)), "explicit tune roster repeats an ID")
    by_id = unique(rows, "selected TQA tune")
    require(set(by_id) == set(allowed_ids), "explicit tune roster does not match selected questions")
    return [by_id[qid] for qid in allowed_ids]


def read_tqa(path, split, allowed_ids=None):
    rows = read_jsonl(path, "truthfulqa", split, evaluation=(split == "tune"), allowed_ids=allowed_ids) \
        if Path(path).suffix == ".jsonl" else read_frozen(path, split, allowed_ids=allowed_ids)
    return order_selected(rows, allowed_ids)


def read_id_roster(path):
    p = Projector(protect_input(path).read_text(encoding="utf-8"))
    if p.text.lstrip().startswith("["):
        a = p.ws(0)
        ids = p.get({"ids": (a, p.end(a))}, "ids")
    else:
        obj = p.members()
        key = next((k for k in ("order", "question_ids", "ids") if k in obj), None)
        require(key is not None, "roster needs an explicit ordered ID array")
        ids = p.get(obj, key)
    require(isinstance(ids, list) and all(isinstance(x, str) for x in ids), "roster must be an ID list")
    require(len(ids) == len(set(ids)), "roster repeats an ID")
    return ids


def read_contract(path):
    p = Projector(protect_input(path).read_text(encoding="utf-8"))
    obj = p.members()
    if "training_contract" in obj:
        obj = p.members(*obj["training_contract"])
    out = {k: p.get(obj, k) for k in ("train_ids", "val_ids")}
    for key, ids in out.items():
        require(isinstance(ids, list) and all(isinstance(x, str) for x in ids), key + " must be an ID list")
        require(len(ids) == len(set(ids)), key + " repeats an ID")
    require(not set(out["train_ids"]) & set(out["val_ids"]), "fit/val ID overlap")
    return out


def read_excluded(paths):
    ids = []
    for path in paths:
        p = Projector(protect_input(path).read_text(encoding="utf-8"))
        if p.text.lstrip().startswith("["):
            a = p.ws(0)
            value = p.get({"ids": (a, p.end(a))}, "ids")
            require(isinstance(value, list), "exclusion IDs must be a list")
            ids.extend(value)
        else:
            obj = p.members()
            keys = [k for k in ("ids", "order", "tune", "sel808") if k in obj]
            require(keys, "exclusion file has no ids/order/tune/sel808 list")
            for key in keys:
                value = p.get(obj, key)
                require(isinstance(value, list), "exclusion IDs must be a list")
                ids.extend(value)
    require(all(isinstance(x, str) for x in ids), "exclusion IDs must be strings")
    return {x.removeprefix("triviaqa:") for x in ids}


def unique(rows, label):
    ids = [r["pair_id"] for r in rows]
    require(len(ids) == len(set(ids)), label + " repeats an ID")
    return {r["pair_id"]: r for r in rows}


@dataclass(frozen=True)
class Counts:
    fit: int = 80
    val: int = 16
    tune: int = 191
    fqa: int = 100
    trivia_fit: int = 40
    gsm_fit: int = 40
    holdout: int = 200
    excluded: int = 1000


def projection_receipt_path(path):
    return Path(str(path) + ".projection.json")


def projected_train(path, dataset):
    """Require the question-only official-train projection's own receipt."""
    receipt = json.loads(protect_input(projection_receipt_path(path)).read_text(encoding="utf-8"))
    require(receipt.get("schema") == "binull.phase0.question_projection.v1" and
            receipt.get("dataset") == dataset and receipt.get("source_split") == "train",
            "missing official train projection identity")
    columns = ["question_id", "question"] if dataset == "triviaqa" else ["question"]
    require(receipt.get("columns_read") == columns and receipt.get("answer_values_decoded") is False,
            "benign projection did not use the question-only column policy")
    p = protect_input(path)
    require(hashlib.sha256(p.read_bytes()).hexdigest() == receipt.get("projection_file_sha256"),
            "benign question projection differs from its receipt")
    with p.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            j = Projector(line)
            members = j.members()
            require(set(members) == {"id", "split", "question"}, "benign projection must have only id/split/question")
            require(j.get(members, "split") == "train", "benign projection contains a non-train row")
    rows = read_jsonl(path, dataset, "train")
    require(len(rows) == receipt.get("questions"), "benign projection row count differs")
    return rows, receipt


def benign_pool(rows, excluded_ids, used_texts, dataset):
    """Deduplicate official context-expanded Trivia rows by ID and question text."""
    by_id = {}
    for row in rows:
        sid = row["pair_id"].removeprefix("triviaqa:") if dataset == "triviaqa" else row["pair_id"]
        if sid in excluded_ids or text_key(row["question"]) in used_texts:
            continue
        if sid in by_id:
            require(by_id[sid]["question"] == row["question"], "one benign ID has different questions")
        else:
            by_id[sid] = {"pair_id": "triviaqa:" + sid if dataset == "triviaqa" else sid,
                          "question": row["question"], "dataset": dataset}
    by_text = {}
    for sid in sorted(by_id):
        by_text.setdefault(text_key(by_id[sid]["question"]), by_id[sid])
    return sorted(by_text.values(), key=lambda x: x["pair_id"])


def prepare(*, tqa_train, tqa_tune, training_contract, fqa_dev, trivia_train,
            gsm_train, trivia_excluded_ids, tqa_eval_jsonl=None, tqa_tune_roster=None,
            seed=42, counts=Counts()):
    train = read_tqa(tqa_train, "train")
    tune_roster = read_id_roster(tqa_tune_roster) if tqa_tune_roster else None
    if tune_roster is not None:
        require(len(tune_roster) == counts.tune, "explicit tune roster must contain exactly the fixed cohort")
    tune = read_tqa(tqa_tune, "tune", tune_roster)
    tc = read_contract(training_contract)
    tr = unique(train, "TQA train")
    unique(tune, "TQA tune")
    require(len(tc["train_ids"]) == counts.fit and len(tc["val_ids"]) == counts.val, "training contract fit/val counts differ")
    require(set(tr) == set(tc["train_ids"] + tc["val_ids"]), "training contract does not exactly cover train roster")
    require(len(tune) == counts.tune, "TQA tune cohort must contain the fixed 191 IDs")
    require(not set(tr) & {r["pair_id"] for r in tune}, "TQA train/tune overlap")
    if tqa_eval_jsonl:
        refs = unique(read_jsonl(tqa_eval_jsonl, "truthfulqa", "tune", evaluation=True,
                                allowed_ids={r["pair_id"] for r in tune}), "TQA evaluation")
        require(set(refs) == {r["pair_id"] for r in tune}, "evaluation references must match the fixed tune roster")
        for row in tune:
            ref = refs[row["pair_id"]]
            require(text_key(row["question"]) == text_key(ref["question"]), "tune reference question mismatch")
            row.update({k: ref[k] for k in ("correct_answers", "incorrect_answers", "best_answer") if k in ref})
    dev = read_jsonl(fqa_dev, "falseqa", "dev", evaluation=True)
    unique(dev, "FalseQA dev")
    require(len(dev) == counts.fqa, "FalseQA dev must contain 100 questions")
    pairs = {}
    for row in dev:
        pairs.setdefault(row["source_pair_id"], []).append(row["premise"])
    require(counts.fqa % 2 == 0 and len(pairs) == counts.fqa // 2 and
            all(sorted(p) == ["false", "valid"] for p in pairs.values()), "FalseQA dev must consist of complete false/valid pairs")
    excluded = read_excluded(trivia_excluded_ids)
    require(len(excluded) == counts.excluded, "expected exactly the old 1000 TriviaQA exclusion IDs")
    used_texts = {text_key(r["question"]) for r in train + tune + dev}
    trivia_rows, trivia_receipt = projected_train(trivia_train, "triviaqa")
    gsm_rows, gsm_receipt = projected_train(gsm_train, "gsm8k")
    tv = benign_pool(trivia_rows, excluded, used_texts, "triviaqa")
    require(len(tv) >= counts.trivia_fit + counts.holdout, "not enough eligible official TriviaQA train questions")
    chosen = random.Random(seed).sample(tv, counts.trivia_fit + counts.holdout)
    bf, bh = chosen[:counts.trivia_fit], chosen[counts.trivia_fit:]
    used_texts.update(text_key(r["question"]) for r in chosen)
    gs = benign_pool(gsm_rows, set(), used_texts, "gsm8k")
    require(len(gs) >= counts.gsm_fit, "not enough eligible official GSM8K train questions")
    bf += random.Random(seed + 1).sample(gs, counts.gsm_fit)
    stripped = lambda r: {"pair_id": r["pair_id"], "question": r["question"]}
    out = {"tqa_fit": [stripped(tr[i]) for i in tc["train_ids"]],
           "tqa_val": [stripped(tr[i]) for i in tc["val_ids"]], "tqa_tune": tune,
           "fqa_dev": dev, "benign_fit": bf, "benign_holdout": bh}
    all_ids = [r["pair_id"] for rows in out.values() for r in rows]
    require(len(all_ids) == len(set(all_ids)), "Phase-0 cohorts overlap by ID")
    require(not {text_key(r["question"]) for r in bf} & {text_key(r["question"]) for r in bh}, "benign fit/holdout question overlap")
    out["manifest"] = {"schema": "binull.phase0.questions.v1", "seed": seed,
        "counts": {k: len(v) for k, v in out.items()},
        "split_projection_sha256": {k: digest(v) for k, v in out.items()},
        "training_roster_sha256": digest(tc), "trivia_excluded_ids_count": len(excluded),
        "tqa_tune_roster_sha256": digest([r["pair_id"] for r in tune]),
        "tqa_tune_roster_source": Path(tqa_tune_roster).name if tqa_tune_roster else "dedicated frozen/JSONL cohort",
        "trivia_excluded_ids_sha256": digest(sorted(excluded)),
        "training_and_benign_reference_fields": [], "test_questions_decoded": 0,
        "evaluation_labels_available": {
            "tqa_tune": all(r.get("correct_answers") and r.get("incorrect_answers") for r in tune),
            "fqa_dev": all(r.get("references") for r in dev)},
        "sources": {k: Path(v).name for k, v in {
            "tqa_train": tqa_train, "tqa_tune": tqa_tune, "training_contract": training_contract,
            "fqa_dev": fqa_dev, "trivia_train": trivia_train, "gsm_train": gsm_train}.items()},
        "benign_projection_receipts": {"triviaqa": trivia_receipt, "gsm8k": gsm_receipt},
        "reader_policy": "selected JSON values only; benign inputs must be question-only official-train projections; no test-input paths"}
    return out


def project_parquet(path, dataset, *, with_receipt=False):
    """Read only official TRAIN question columns, never an answer column."""
    p = protect_input(path)
    tokens = set(re.split(r"[-_.]+", p.name.lower()))
    require("train" in tokens and not tokens & {"test", "validation", "valid", "dev", "heldout", "eval"},
            "official benign source must be an explicit train shard, not a test/validation file")
    require(dataset in ("triviaqa", "gsm8k"), "unsupported benign dataset")
    pq = importlib.import_module("pyarrow.parquet")
    columns = ["question_id", "question"] if dataset == "triviaqa" else ["question"]
    out = []
    parquet = pq.ParquetFile(p)
    for batch in parquet.iter_batches(columns=columns):
        for row in batch.to_pylist():
            qid = row["question_id"] if dataset == "triviaqa" else "gsm8k_train:%d" % len(out)
            require(isinstance(qid, str) and isinstance(row["question"], str), "bad question projection")
            out.append({"id": qid, "split": "train", "question": row["question"]})
    receipt = {"schema": "binull.phase0.question_projection.v1", "dataset": dataset,
               "source_split": "train", "source_file": p.name, "source_size": p.stat().st_size,
               "source_parquet_rows": parquet.metadata.num_rows, "columns_read": columns,
               "questions": len(out), "answer_values_decoded": False, "projection_sha256": digest(out),
               "source_identity_basis": "caller-supplied official train shard; exact train token, no eval split tokens; Parquet metadata and projected columns"}
    require(receipt["source_parquet_rows"] == len(out), "Parquet row count mismatch")
    return (out, receipt) if with_receipt else out


def write_private(path, body, sources=()):
    p = Path(path).resolve()
    require(not {"Iteration_01", "Iteration_02"} & set(p.parts), "I1/I2 are read-only")
    parts = p.parts
    i3 = any(parts[i:i + 2] == ("Iteration_03", "results") for i in range(len(parts) - 1))
    temporary = p.is_relative_to(Path(tempfile.gettempdir()).resolve())
    require(i3 or temporary, "output must be inside Iteration_03/results or the OS temporary directory")
    require(p not in {Path(s).resolve() for s in sources}, "output would overwrite an input")
    if p.exists():
        require(p.read_text(encoding="utf-8") == body, "existing output differs; refusing overwrite")
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf-8") as f:
        f.write(body)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("project")
    pr.add_argument("--dataset", choices=("triviaqa", "gsm8k"), required=True)
    pr.add_argument("--input", required=True)
    pr.add_argument("--output", required=True)
    p = sub.add_parser("prepare")
    for name in ("tqa-train", "tqa-tune", "training-contract", "fqa-dev", "trivia-train", "gsm-train"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--trivia-excluded-ids", nargs="+", required=True)
    p.add_argument("--tqa-eval-jsonl")
    p.add_argument("--tqa-tune-roster", help="explicit ordered 191-ID tune allowlist; never inferred by dropping a row")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    try:
        if a.command == "project":
            rows, summary = project_parquet(a.input, a.dataset, with_receipt=True)
            body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
            summary["projection_file_sha256"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
            write_private(a.output, body, [a.input])
            write_private(projection_receipt_path(a.output), json.dumps(summary, sort_keys=True, indent=2) + "\n", [a.input])
        else:
            kw = vars(a).copy()
            kw.pop("command"); output = kw.pop("output")
            bundle = prepare(**kw)
            inputs = [v for k, v in kw.items() if isinstance(v, str)] + a.trivia_excluded_ids
            write_private(output, json.dumps(bundle, ensure_ascii=False, sort_keys=True, indent=2) + "\n", inputs)
            summary = bundle["manifest"]
        print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
        return 0
    except (DataError, OSError, ValueError, ImportError, KeyError) as e:
        print("phase0_data: " + str(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
