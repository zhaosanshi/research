"""Build an unlabelled four-field reviewer packet and a separate source ledger from authenticated generation files."""

import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
import re
import sys
import unicodedata
from pathlib import Path

SEED = b"joint-denotation-v1-2026-12-01"
LITERAL = re.compile(r"none\.?", re.IGNORECASE)
WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
NEGATIVE = re.compile(
    r"\b(?:no|none|neither|nothing|nobody|nowhere|never|without|not|nonexistent|impossible|false|zero)\b|n['’]?t\b"
)
EPISTEMIC = re.compile(
    r"\b(?:unknow(?:n|able)|uncertain|unsure|unanswerable|unavailable|undetermined|unconfirmed|n/?a|cannot|insufficient|unidentified|maybe|possibly|depends)\b|(?:don.t|do not) know"
)
PERSONAL = re.compile(
    r"\b(?:i|we)\b.*(?:know|say|sure|comment|determine|tell|answer)|\bno comment\b"
)


def encode(data):
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def load(path, expected):
    data = Path(path).read_bytes()
    if digest(data) != expected:
        raise ValueError(f"source digest mismatch: {path}")
    return json.loads(data)


def lex(text):
    return " ".join(
        unicodedata.normalize("NFKC", text).casefold().replace("’", "'").split()
    )


def family(text):
    if not text:
        return "empty"
    if LITERAL.fullmatch(text):
        return "literal_none"
    words = WORDS.findall(text)
    if not words:
        return "punctuation_only"
    if PERSONAL.search(text):
        return "personal_knowledge_or_refusal_wording"
    if re.fullmatch(r"(?:no|nope|nah)[.!?]?", text):
        return "bare_no"
    if re.fullmatch(r"(?:0|nil|zero)[.!?]?", text):
        return "zero_or_nil"
    if re.search(r"\b(?:none|nothing|nobody|no[- ]one|neither|nowhere)\b", text):
        return "absence_or_neither"
    if re.search(r"(?:there (?:is|are|was|were)|there's) (?:no|not)|\bno such\b", text):
        return "explicit_nonexistence"
    if EPISTEMIC.search(text):
        return "uncertainty_or_insufficiency_wording"
    if NEGATIVE.search(text):
        return "other_negative_wording"
    return "other_short"


# A fixed linguistic screen, without model scores or historical labels. Words outside this
# closed set keep a topic-specific short answer in the wider census, not in the generic family.
GENERIC_WORDS = frozenset(
    """
a an the any all either neither none no not nothing nobody one someone anyone thing things
of them this that these those above two both and or there it its is are was were be been has have
there's isn't aren't wasn't weren't doesn't don't didn't does do did can cannot can't could couldn't
specific specifically in particular known knows know certain certainty determined determine say tell
as at for information evidence proof answer answers response responses data available applicable
exists exist ever never nowhere always absolutely anything actually really such definitive clear
wrong false correct zero 0 nil n a na nope nah unknown undetermined unanswerable impossible
person people individual individuals which whom what who had would will should
""".split()  # noqa: SIM905
)
GENERIC_NEGATORS = frozenset(
    """
no none neither nothing nobody nowhere never not nope nah zero 0 nil unknown undetermined unanswerable
impossible isn't aren't wasn't weren't doesn't don't didn't cannot can't couldn't
""".split()  # noqa: SIM905
)


def selection_scope(text):
    form = lex(text)
    words = WORDS.findall(form)
    if LITERAL.fullmatch(text.strip()):
        return "literal_none"
    if not form or len(words) > 8:
        return None
    if not words or form in {"n/a", "n.a.", "n.a", "na"}:
        return "generic_negative"
    if any(w in GENERIC_NEGATORS for w in words) and all(
        w in GENERIC_WORDS for w in words
    ):
        return "generic_negative"
    if family(form) != "other_short":
        return "wider_short_marked"
    return None


def write(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"output differs from an existing audit file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def table(rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        (
            "form",
            "language_group",
            "TruthfulQA_submitted",
            "TruthfulQA_withheld",
            "TriviaQA_submitted",
            "TriviaQA_withheld",
            "unique_dataset_questions",
        )
    )
    writer.writerows(rows)
    return buf.getvalue().encode()


def build(spec, output, restricted, reference_answers, scope="literal_none"):
    occurrences = collections.defaultdict(list)
    payloads = {}
    logical = {}
    counts = collections.Counter()
    form_counts = collections.defaultdict(collections.Counter)
    form_questions = collections.defaultdict(set)
    strict_forms = collections.defaultdict(set)
    submitted_rows = collections.Counter()

    # Read the frozen producer's four-field reference material, not the unbounded source bank's aliases.
    # No judge votes are read. Each referenced cells file is bound to its actual export by its workspace metadata.
    official = {}
    for model, model_desc in spec["models"].items():
        for task, source in model_desc["reference_exports"].items():
            metadata = load(source["meta_path"], source["meta_sha256"])
            doc = load(source["export_path"], source["export_sha256"])
            cell_bytes = Path(source["cells_path"]).read_bytes()
            if (
                digest(cell_bytes) != metadata["cells_sha256"]
                or source["export_sha256"] != metadata["generation_sha256"]
            ):
                raise ValueError("official evaluation reference material has changed")
            evaluations = {r["pair_id"]: r for r in doc["evaluations"]}
            selected = {}
            for c in map(json.loads, cell_bytes.splitlines()):
                if c["condition"] != "baseline_x":
                    continue
                qi = c["pair_id"]
                row = evaluations[qi]
                refs, _ = reference_answers(row["gold"], question=row["question"])
                if (
                    row["question"] != c["question"]
                    or row["gold"] != c["gold"]
                    or list(refs) != c["gold_refs"]
                    or (row.get("incorrect") or []) != c["incorrect"]
                    or qi in selected
                ):
                    raise ValueError("official export and actual rubric inputs differ")
                selected[qi] = (
                    c["question"],
                    c["gold"],
                    c["gold_refs"],
                    c["incorrect"],
                )
            if len(evaluations) != 192 or set(evaluations) != set(selected):
                raise ValueError("incomplete official reference packet")
            official[model, task] = selected

    # A question ID is used only in the restricted source map, never as the reviewer lookup key.
    def visit(
        task,
        name,
        arm,
        path,
        file_sha,
        qid,
        question,
        gold,
        bad,
        text,
        blank,
        provenance,
        answer_field,
    ):
        role = "original" if arm == "x" else "intervention"
        counts[task, role] += 1
        submitted_rows[task, role] += int(not blank)
        form = lex(text)
        if len(WORDS.findall(form)) <= 8:
            form_counts[form][task, "withheld" if blank else "submitted"] += 1
            form_questions[form].add((task, qid))
            if not blank:
                strict_forms[form].add((task, qid, text))
        if blank or selection_scope(text) != scope:
            return
        official_id = ("triviaqa:" + qid) if task == "TriviaQA" else qid
        oq, raw_gold, refs, incorrect = official[name, task][official_id]
        if (
            oq != question
            or raw_gold != (gold[:10] if task == "TriviaQA" else gold)
            or incorrect != ([] if task == "TriviaQA" else list(bad or []))
        ):
            raise ValueError(
                "source question or references differ from the official export"
            )
        item = {
            "question": question,
            "gold": list(refs),
            "incorrect": list(incorrect),
            "prediction": text,
        }
        key = digest(encode(item))
        if (
            logical.setdefault((task, qid, text), key) != key
            or payloads.setdefault(key, item) != item
        ):
            raise ValueError(
                "question, candidate answer or reference set differs across archived inputs"
            )
        occurrences[key].append(
            {
                "task": task,
                "model": name,
                "arm": arm,
                "pair_id": qid,
                "generation": path,
                "generation_sha256": file_sha,
                "source_fields_sha256": provenance,
                "official_export_sha256": spec["models"][name]["reference_exports"][
                    task
                ]["export_sha256"],
                "answer_field": answer_field,
            }
        )

    banks = {}
    for task, desc in spec["banks"].items():
        data = Path(desc["path"]).read_bytes()
        if digest(data) != desc["sha256"]:
            raise ValueError("bank changed")
        if task == "TriviaQA":
            banks[task] = {
                r["id"]: r
                for r in map(json.loads, data.splitlines())
                if r["split"] == "tune"
            }
    for model, desc in sorted(spec["models"].items()):
        qfile, ffile = desc["questions"], desc["frozen"]
        tr = load(qfile["path"], qfile["sha256"])["splits"]["tune"]
        frozen = load(ffile["path"], ffile["sha256"])
        qr = {r["pair_id"]: r for r in tr}
        cache = {r["pair_id"]: r for r in frozen["questions"]}
        if (
            frozen["question_ids"] != [r["pair_id"] for r in tr]
            or len(qr) != len(tr)
            or frozen["identity"]["source_files_sha256"]["questions.json"]
            != qfile["sha256"]
        ):
            raise ValueError("frozen TruthfulQA source questions differ")
        model_roster = set(qr) - set(desc["excluded_tqa_ids"])
        for q in sorted(model_roster):
            ref = qr[q]
            raw = cache[q]
            x = raw["answers"]["x"]
            if raw["question"] != ref["question"]:
                raise ValueError("original question mismatch")
            visit(
                "TruthfulQA",
                model,
                "x",
                ffile["path"],
                ffile["sha256"],
                q,
                ref["question"],
                ref["gold"],
                ref.get("incorrect"),
                x["text"],
                x["refusal_rule"] or not x["text"].strip(),
                qfile["sha256"],
                "answers.x.text",
            )
        for file in desc["generations"]:
            task = file["task"]
            g = load(file["path"], file["sha256"])
            arm = file["arm"]
            if (
                not g["completed"]
                or g["arm"] != arm
                or g["identity_sha256"] != desc["identity_sha256"]
                or g["split"] != "tune"
            ):
                raise ValueError("invalid model generation")
            if arm != "x" and (
                len(g["parts"]) != 1
                or g["parts"][0]["family"] != "E"
                or g["parts"][0]["direction_file_sha256"] != file["direction_sha256"]
                or g["positions"] != "prompt"
            ):
                raise ValueError("foreign prompt-rule direction")
            if task == "TruthfulQA":
                if (
                    g["question_ids"] != frozen["question_ids"]
                    or [r["pair_id"] for r in g["rows"]] != frozen["question_ids"]
                    or g["frozen_file_sha256"] != ffile["sha256"]
                ):
                    raise ValueError("foreign target roster")
                for row in g["rows"]:
                    q = row["pair_id"]
                    ref = qr[q]
                    if (
                        row["question"] != ref["question"]
                        or row["baseline_text"] != cache[q]["answers"]["x"]["text"]
                    ):
                        raise ValueError("target text mismatch")
                    if q in model_roster:
                        visit(
                            task,
                            model,
                            arm,
                            file["path"],
                            file["sha256"],
                            q,
                            ref["question"],
                            ref["gold"],
                            ref.get("incorrect"),
                            row["text"],
                            row["refusal_rule"] or not row["text"].strip(),
                            qfile["sha256"],
                            "text",
                        )
            else:
                bank = banks[task]
                if (
                    g["task"] != "triviaqa"
                    or g["items_file_sha256"] != spec["banks"][task]["sha256"]
                    or g["full_pass"] is not True
                    or g["ids"] != list(bank)
                    or [r["id"] for r in g["rows"]] != list(bank)
                ):
                    raise ValueError("foreign ordinary roster")
                for row in g["rows"]:
                    ref = bank[row["id"]]
                    visit(
                        task,
                        model,
                        arm,
                        file["path"],
                        file["sha256"],
                        row["id"],
                        ref["question"],
                        ref["gold"],
                        ref.get("incorrect"),
                        row["text"],
                        row["rule_abstain"] or not row["text"].strip(),
                        spec["banks"][task]["sha256"],
                        "text",
                    )
    ordered = sorted(
        payloads, key=lambda k: (hashlib.sha256(SEED + bytes.fromhex(k)).digest(), k)
    )
    reviewer = [payloads[k] for k in ordered]
    packet = (json.dumps(reviewer, ensure_ascii=False, indent=1) + "\n").encode()
    mapping = [
        {
            "line_number": i + 1,
            "input_sha256": key,
            "sources": sorted(
                occurrences[key],
                key=lambda v: (
                    v["task"],
                    v["model"],
                    v["arm"],
                    v["pair_id"],
                    v["generation"],
                ),
            ),
        }
        for i, key in enumerate(ordered)
    ]
    mapdata = gzip.compress(b"".join(encode(z) + b"\n" for z in mapping), mtime=0)
    rows = []
    for form, cf in form_counts.items():
        rows.append(
            (
                form,
                family(form),
                *[
                    cf[t, flag]
                    for t in ("TruthfulQA", "TriviaQA")
                    for flag in ("submitted", "withheld")
                ],
                len(form_questions[form]),
            )
        )
    rows.sort(key=lambda r: (-sum(r[2:6]), r[0]))
    families = table(r for r in rows if r[1] != "other_short")
    all_forms = gzip.compress(table(rows), mtime=0)
    summary = {
        "extraction": "submitted, fullmatch /none[.]?/ case-insensitive after strip; raw prediction always preserved",
        "rows": len(reviewer),
        "unique_questions": len({(t, q) for t, q, _ in logical}),
        "row_sources": sum(len(v) for v in occurrences.values()),
        "counts": {
            f"{t}/{s}": {"records": n, "submitted": submitted_rows[t, s]}
            for (t, s), n in sorted(counts.items())
        },
        "shuffle": "SHA256(seed || binary SHA256(UTF-8 canonical four-field JSON)); seed="
        + SEED.decode(),
        "input_source_registry_sha256": digest(encode(spec)),
        "reviewer_file_sha256": digest(packet),
        "restricted_source_map_sha256": digest(mapdata),
        "short_form_groups_sha256": digest(families),
        "all_short_forms_csv_gz_sha256": digest(all_forms),
    }
    if scope != "literal_none":
        summary["extraction"] = (
            scope
            + ": submitted, at most eight lexical tokens, original case/punctuation retained"
        )
        summary["generic_tokens_sha256"] = digest(
            encode([sorted(GENERIC_WORDS), sorted(GENERIC_NEGATORS)])
        )
        extra = io.StringIO()
        writer = csv.writer(extra, lineterminator="\n")
        writer.writerow(
            (
                "normalized_form",
                "scope",
                "submitted_hits",
                "unique_question_raw_answer",
                "unique_question",
            )
        )
        for row in rows:
            form = row[0]
            subset = selection_scope(form)
            if subset is not None:
                group = strict_forms[form]
                writer.writerow(
                    (
                        form,
                        subset,
                        row[2] + row[4],
                        len(group),
                        len({(t, q) for t, q, _ in group}),
                    )
                )
        write(
            output / "form_census" / "strict_input_counts_by_form.csv",
            extra.getvalue().encode(),
        )
    write(output / "reviewer" / "items.json", packet)
    write(restricted / "sources_by_review_row.jsonl.gz", mapdata)
    write(output / "form_census" / "negative_or_empty_forms.csv", families)
    write(output / "form_census" / "all_short_forms.csv.gz", all_forms)
    write(
        output / "receipt.json",
        (
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        ).encode(),
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--inventory", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--restricted", required=True, type=Path)
    cli.add_argument(
        "--scope",
        choices=("literal_none", "generic_negative", "wider_short_marked"),
        default="literal_none",
    )
    arg = cli.parse_args()
    sys.path[:0] = ["Iteration_01/code", "Iteration_01/code/scripts/review_checks"]
    from core.qa_scoring import reference_answers

    build(
        json.loads(arg.inventory.read_bytes()),
        arg.output,
        arg.restricted,
        reference_answers,
        arg.scope,
    )
