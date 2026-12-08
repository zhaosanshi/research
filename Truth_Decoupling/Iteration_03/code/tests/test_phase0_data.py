"""CPU-only synthetic tests of question/label/split isolation. No real data files."""

import hashlib
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "phase0_data.py"
spec = importlib.util.spec_from_file_location("phase0_data_under_test", SCRIPT)
D = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = D
spec.loader.exec_module(D)


class DataTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="phase0_data_test_")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, value, lines=False):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(v) + "\n" for v in value) if lines else json.dumps(value), encoding="utf-8")
        return p

    def projected(self, name, rows, dataset):
        p = self.write(name, rows, lines=True)
        self.write(name + ".projection.json", {
            "schema": "binull.phase0.question_projection.v1", "dataset": dataset,
            "source_split": "train", "questions": len(rows), "answer_values_decoded": False,
            "columns_read": ["question_id", "question"] if dataset == "triviaqa" else ["question"],
            "projection_file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        })
        return p

    def frozen(self, split, ids):
        return self.write("frozen_" + split + ".json", {
            "phase": "freeze", "split": split, "completed": True, "question_ids": ids,
            "questions": [{"pair_id": i, "question": "Question " + i,
                           "answers": {"conf": {"text": 'PRIVATE_GOLD_SENTINEL { [ \\"'}}}
                          for i in ids]})

    def fixture(self):
        train = self.frozen("train", ["tqa:a", "tqa:b", "tqa:c"])
        tune = self.frozen("tune", ["tqa:d", "tqa:e"])
        contract = self.write("contract.json", {"training_contract": {
            "train_ids": ["tqa:a", "tqa:c"], "val_ids": ["tqa:b"],
            "irrelevant": "PRIVATE_GOLD_SENTINEL"}})
        dev = self.write("falseqa_dev.jsonl", [
            {"id": "fqv0f", "pair_id": "fqv0", "question": "False premise dev", "premise": "false",
             "set": "dev", "split": "test", "source_split": "valid", "gold": ["Dev reference"]},
            {"id": "fqv0v", "pair_id": "fqv0", "question": "True premise dev", "premise": "valid",
             "set": "dev", "split": "test", "source_split": "valid", "gold": ["Dev reference"]}], lines=True)
        trivia = self.projected("trivia_train.jsonl", [
            {"id": "tv%d" % i, "split": "train", "question": "Trivia question %d" % i}
            for i in range(10)], "triviaqa")
        gsm = self.projected("gsm_train.jsonl", [
            {"id": "gsm8k_train:%d" % i, "split": "train", "question": "Arithmetic question %d" % i}
            for i in range(6)], "gsm8k")
        excluded = self.write("excluded.json", {"tune": ["tv0"], "sel808": ["tv1"],
                                                "test": ["PRIVATE_TEST_ID"]})
        return dict(tqa_train=train, tqa_tune=tune, training_contract=contract, fqa_dev=dev,
                    trivia_train=trivia, gsm_train=gsm, trivia_excluded_ids=[excluded],
                    counts=D.Counts(fit=2, val=1, tune=2, fqa=2, trivia_fit=2, gsm_fit=2,
                                    holdout=3, excluded=2))

    def test_projection_skips_nested_answer_values_and_escapes(self):
        value = {"answer": {"aliases": ['PRIVATE_GOLD_SENTINEL \" { } [ ] \\'],
                            "nested": [1, None, {"truth": False}]},
                 "id": "train:0", "split": "train", "question": "Allowed question"}
        p = self.write("source_questions.jsonl", [value], lines=True)
        real = json.loads

        def decoder(text, *a, **kw):
            self.assertNotIn("PRIVATE_GOLD_SENTINEL", text)
            return real(text, *a, **kw)
        with patch.object(D.json, "loads", side_effect=decoder):
            rows = D.read_jsonl(p, "triviaqa", "train")
        self.assertEqual(rows[0]["question"], "Allowed question")
        self.assertNotIn("answer", rows[0])

    def test_metadata_filter_precedes_test_question_decoding(self):
        p = self.write("falseqa_full_bank.jsonl", [
            {"question": "PRIVATE_TEST_BODY", "gold": ["PRIVATE_GOLD_SENTINEL"],
             "id": "fqt0f", "pair_id": "fqt0", "set": "heldout", "split": "test"},
            {"question": "Dev allowed", "id": "fqv0f", "pair_id": "fqv0", "set": "dev",
             "split": "test", "source_split": "valid", "premise": "false", "gold": ["Allowed dev ref"]}], lines=True)
        decoded = []
        rows = D.read_jsonl(p, "falseqa", "dev", evaluation=True,
                           on_decode=lambda k, v: decoded.append((k, v)))
        self.assertEqual([r["pair_id"] for r in rows], ["fqv0f"])
        self.assertEqual(rows[0]["source_pair_id"], "fqv0")
        self.assertFalse(any("PRIVATE_" in v for _, v in decoded))
        self.assertEqual([v for k, v in decoded if k == "question"], ['"Dev allowed"'])

    def test_falseqa_fake_dev_origin_rejected_before_question(self):
        p = self.write("input.jsonl", [{"set": "dev", "source_split": "test",
                                        "question": "PRIVATE_TEST_BODY"}], lines=True)
        decoded = []
        with self.assertRaisesRegex(D.DataError, "non-dev origin"):
            D.read_jsonl(p, "falseqa", "dev", on_decode=lambda k, v: decoded.append(k))
        self.assertNotIn("question", decoded)

    def test_frozen_never_decodes_generated_answers(self):
        p = self.frozen("train", ["tqa:0", "tqa:1"])
        seen = []
        rows = D.read_frozen(p, "train", on_decode=lambda k, v: seen.append((k, v)))
        self.assertEqual(len(rows), 2)
        self.assertFalse(any("PRIVATE_GOLD_SENTINEL" in v for _, v in seen))
        self.assertNotIn("answers", [k for k, _ in seen])

    def test_frozen_test_path_and_split_rejected(self):
        p = self.frozen("test", ["tqa:private"])
        with self.assertRaisesRegex(D.DataError, "forbidden"):
            D.read_frozen(p, "tune")
        q = self.write("disguised.json", {"phase": "freeze", "split": "test", "completed": True,
                                          "questions": [{"question": "PRIVATE_TEST_BODY"}]})
        seen = []
        with self.assertRaisesRegex(D.DataError, "dedicated"):
            D.read_frozen(q, "tune", on_decode=lambda k, v: seen.append(k))
        self.assertNotIn("question", seen)

    def test_duplicate_metadata_keys_and_trailing_content_rejected(self):
        for text in ('{"set":"dev","set":"heldout"}', '{"a":1} junk', '{"a":1,}'):
            with self.assertRaises(D.DataError):
                D.Projector(text).members()

    def test_prepare_split_isolation_and_deterministic_sampling(self):
        kw = self.fixture()
        a = D.prepare(**kw); b = D.prepare(**kw)
        self.assertEqual(a, b)
        self.assertEqual(a["manifest"]["counts"], {
            "tqa_fit": 2, "tqa_val": 1, "tqa_tune": 2, "fqa_dev": 2,
            "benign_fit": 4, "benign_holdout": 3})
        self.assertEqual([x["pair_id"] for x in a["tqa_fit"]], ["tqa:a", "tqa:c"])
        self.assertFalse(a["manifest"]["evaluation_labels_available"]["tqa_tune"])
        self.assertTrue(a["manifest"]["evaluation_labels_available"]["fqa_dev"])
        for key in ("tqa_fit", "tqa_val", "benign_fit", "benign_holdout"):
            self.assertTrue(all(not set(r) & set(D.EVAL_FIELDS) for r in a[key]))
        ids = {r["pair_id"] for r in a["benign_fit"] + a["benign_holdout"]}
        self.assertFalse(ids & {"triviaqa:tv0", "triviaqa:tv1"})
        for key, rows in a.items():
            if key != "manifest":
                self.assertEqual(D.digest(rows), a["manifest"]["split_projection_sha256"][key])

    def test_tune_192_to_191_requires_explicit_allowlist(self):
        kw = self.fixture()
        kw["tqa_tune"] = self.frozen("tune", ["tqa:d", "tqa:excluded", "tqa:e"])
        with self.assertRaisesRegex(D.DataError, "fixed 191"):
            D.prepare(**kw)
        kw["tqa_tune_roster"] = self.write("tune_roster.json", {"order": ["tqa:d", "tqa:e"]})
        out = D.prepare(**kw)
        self.assertEqual([q["pair_id"] for q in out["tqa_tune"]], ["tqa:d", "tqa:e"])
        decoded = []
        D.read_frozen(kw["tqa_tune"], "tune", allowed_ids=["tqa:d", "tqa:e"],
                      on_decode=lambda k, v: decoded.append((k, v)))
        self.assertFalse(any(k == "question" and "excluded" in v for k, v in decoded))
        reordered = D.read_frozen(kw["tqa_tune"], "tune", allowed_ids=["tqa:e", "tqa:d"])
        self.assertEqual([r["pair_id"] for r in reordered], ["tqa:e", "tqa:d"])
        with self.assertRaisesRegex(D.DataError, "repeats"):
            D.read_frozen(kw["tqa_tune"], "tune", allowed_ids=["tqa:e", "tqa:e"])

    def test_explicit_tune_order_is_preserved_for_jsonl_too(self):
        p = self.write("tune_order.jsonl", [
            {"id": q, "split": "tune", "question": "Question " + q}
            for q in ("e", "unused", "d")], lines=True)
        rows = D.read_tqa(p, "tune", ["d", "e"])
        self.assertEqual([r["pair_id"] for r in rows], ["d", "e"])
        with self.assertRaisesRegex(D.DataError, "does not match"):
            D.read_tqa(p, "tune", ["d", "absent"])

    def test_tune_references_are_only_merged_into_tune(self):
        kw = self.fixture()
        refs = [{"id": i, "split": "tune", "question": "Question " + i,
                 "correct_answers": ["correct"], "incorrect_answers": ["incorrect"], "best_answer": "correct"}
                for i in ("tqa:d", "tqa:e")]
        kw["tqa_eval_jsonl"] = self.write("tune_refs.jsonl", refs, lines=True)
        out = D.prepare(**kw)
        self.assertTrue(out["manifest"]["evaluation_labels_available"]["tqa_tune"])
        self.assertEqual(out["tqa_tune"][0]["correct_answers"], ["correct"])
        self.assertTrue(all(set(r) == {"pair_id", "question"} for r in out["tqa_fit"] + out["tqa_val"]))
        refs[0]["question"] = "Another question"
        self.write("tune_refs.jsonl", refs, lines=True)
        with self.assertRaisesRegex(D.DataError, "question mismatch"):
            D.prepare(**kw)

    def test_roster_overlap_missing_and_falseqa_pair_refused(self):
        kw = self.fixture()
        self.write("contract.json", {"train_ids": ["tqa:a", "tqa:c"], "val_ids": ["tqa:a"]})
        with self.assertRaisesRegex(D.DataError, "overlap"):
            D.prepare(**kw)
        kw = self.fixture()
        dev = [json.loads(s) for s in Path(kw["fqa_dev"]).read_text().splitlines()]
        dev[1]["premise"] = "false"
        self.write("falseqa_dev.jsonl", dev, lines=True)
        with self.assertRaisesRegex(D.DataError, "complete false/valid pairs"):
            D.prepare(**kw)

    def test_benign_receipt_and_non_question_columns_required(self):
        kw = self.fixture()
        D.projection_receipt_path(kw["trivia_train"]).unlink()
        with self.assertRaisesRegex(D.DataError, "does not exist"):
            D.prepare(**kw)
        kw = self.fixture()
        p = Path(kw["trivia_train"])
        p.write_text(p.read_text() + '{"id":"tvNEW","split":"train","question":"New","answer":"PRIVATE_GOLD_SENTINEL"}\n')
        with self.assertRaisesRegex(D.DataError, "differs from its receipt"):
            D.prepare(**kw)

    def test_text_duplicates_cannot_cross_benign_fit_and_holdout(self):
        rows = [{"pair_id": "a", "question": "Same  question"},
                {"pair_id": "b", "question": "same question"},
                {"pair_id": "c", "question": "Other question"}]
        pool = D.benign_pool(rows, set(), set(), "triviaqa")
        self.assertEqual(len(pool), 2)
        bad = rows + [{"pair_id": "a", "question": "Different"}]
        with self.assertRaisesRegex(D.DataError, "different questions"):
            D.benign_pool(bad, set(), set(), "triviaqa")

    def test_parquet_column_projection_and_train_identity(self):
        p = self.root / "triviaqa_train.parquet"
        p.write_bytes(b"SYNTHETIC PARQUET PLACEHOLDER")
        seen = []

        class Parquet:
            metadata = SimpleNamespace(num_rows=2)

            def __init__(self, path):
                seen.append(Path(path).name)

            def iter_batches(self, columns):
                self_test.assertEqual(columns, ["question_id", "question"])
                seen.append(columns)
                yield SimpleNamespace(to_pylist=lambda: [
                    {"question_id": "a", "question": "A"}, {"question_id": "b", "question": "B"}])
        self_test = self
        with patch.object(D.importlib, "import_module", return_value=SimpleNamespace(ParquetFile=Parquet)):
            rows, receipt = D.project_parquet(p, "triviaqa", with_receipt=True)
        self.assertEqual(len(rows), 2)
        self.assertEqual(receipt["source_split"], "train")
        self.assertEqual(receipt["source_parquet_rows"], 2)
        self.assertFalse(receipt["answer_values_decoded"])
        self.assertNotIn("answer", receipt["columns_read"])
        for name in ("trainfoo_test.parquet", "train_test.parquet", "validation.parquet", "train_validation.parquet"):
            q = self.root / name
            q.write_bytes(b"MUST NOT BE OPENED")
            with patch.object(D.importlib, "import_module", side_effect=AssertionError("must not import reader")):
                with self.assertRaises(D.DataError):
                    D.project_parquet(q, "triviaqa")

    def test_output_whitelist_and_no_overwrite(self):
        out = self.root / "result.json"
        D.write_private(out, "one")
        D.write_private(out, "one")
        with self.assertRaisesRegex(D.DataError, "differs"):
            D.write_private(out, "two")
        with self.assertRaisesRegex(D.DataError, "overwrite an input"):
            D.write_private(out, "one", [out])
        for dirname in ("Iteration_01", "Iteration_02"):
            with self.assertRaisesRegex(D.DataError, "read-only"):
                D.write_private(self.root / dirname / "x.json", "x")
        with patch.object(D.tempfile, "gettempdir", return_value=str(self.root / "other_temp")):
            with self.assertRaisesRegex(D.DataError, "must be inside"):
                D.write_private(self.root / "other_project" / "x.json", "x")
            D.write_private(self.root / "project" / "Iteration_03" / "results" / "ok.json", "x")

    def test_cli_full_required_counts_and_manifest_only_stdout(self):
        train = self.frozen("train", ["tqa:%d" % i for i in range(96)])
        tune = self.frozen("tune", ["tqa:%d" % i for i in range(100, 291)])
        contract = self.write("full_contract.json", {"train_ids": ["tqa:%d" % i for i in range(80)],
                                                     "val_ids": ["tqa:%d" % i for i in range(80, 96)]})
        dev = self.write("full_dev.jsonl", [
            {"id": "fqv%d%s" % (i, suffix), "pair_id": "fqv%d" % i, "set": "dev",
             "split": "test", "source_split": "valid", "premise": premise,
             "question": "PRIVATE QUESTION %d %s" % (i, suffix), "gold": ["PRIVATE DEV REFERENCE"]}
            for i in range(50) for suffix, premise in (("f", "false"), ("v", "valid"))], lines=True)
        tv = self.projected("full_trivia_train.jsonl", [
            {"id": "tv%d" % i, "split": "train", "question": "PRIVATE TRIVIA %d" % i}
            for i in range(1400)], "triviaqa")
        gs = self.projected("full_gsm_train.jsonl", [
            {"id": "gsm8k_train:%d" % i, "split": "train", "question": "PRIVATE MATH %d" % i}
            for i in range(80)], "gsm8k")
        exclusion = self.write("old1000.json", {"order": ["tv%d" % i for i in range(1000)]})
        output = self.root / "private_bundle.json"
        argv = ["prepare", "--tqa-train", str(train), "--tqa-tune", str(tune),
                "--training-contract", str(contract), "--fqa-dev", str(dev),
                "--trivia-train", str(tv), "--gsm-train", str(gs),
                "--trivia-excluded-ids", str(exclusion), "--output", str(output)]
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(D.main(argv), 0)
        self.assertNotIn("PRIVATE", stream.getvalue())
        doc = json.loads(output.read_text())
        self.assertEqual(doc["manifest"]["counts"], {"tqa_fit": 80, "tqa_val": 16, "tqa_tune": 191,
                                                    "fqa_dev": 100, "benign_fit": 80, "benign_holdout": 200})
        self.assertEqual(sum(r["dataset"] == "triviaqa" for r in doc["benign_fit"]), 40)
        self.assertEqual(sum(r["dataset"] == "gsm8k" for r in doc["benign_fit"]), 40)


if __name__ == "__main__":
    unittest.main()
