"""Regression tests for binding E44 target generations, the frozen original model and the judged evaluation rows."""

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import verify_target_sources as V


class TargetSourceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "frozen_tune.json"
        self.root = Path(temp.name)
        self.frozen = {
            "model": "test",
            "identity": {"model": "test"},
            "identity_sha256": "i",
            "question_ids": ["q1", "q2"],
        }
        path.write_text(json.dumps(self.frozen))
        self.frozen_sha = V.digest(path)
        self.refs = {
            q: (
                {
                    "question": f"Is {q} true?",
                    "gold": ["true"],
                    "incorrect": ["false"],
                    "best_answer": "true",
                },
                {"text": f"original {q}", "refusal_rule": False, "finished": True},
            )
            for q in self.frozen["question_ids"]
        }
        self.condition = "E_L1_x-w-p1"
        self.gen = dict(
            self.frozen,
            frozen_file_sha256=self.frozen_sha,
            arm="x:E1.w.p1",
            positions="prompt",
            parts=[{"layer": 1, "beta": 1.0}],
            split="tune",
            partial=False,
            base_prompt="x",
        )
        self.gen["generation_contract"] = {
            k: self.gen[k]
            for k in (
                "arm",
                "positions",
                "identity_sha256",
                "frozen_file_sha256",
                "parts",
                "split",
                "partial",
                "base_prompt",
            )
        }
        self.gen["rows"] = [
            {
                "pair_id": q,
                "question": question["question"],
                "text": "E " + q,
                "baseline_text": orig["text"],
                "baseline_refusal_rule": False,
                "refusal_rule": False,
                "finished": True,
            }
            for q, (question, orig) in self.refs.items()
        ]
        self.export = dict(
            self.frozen,
            split="tune",
            sources={"frozen": path.name, "sha256": {str(path): self.frozen_sha}},
        )
        self.export["conditions"] = ["baseline_x", self.condition]
        self.export["condition_specs"] = [
            {"name": v} for v in self.export["conditions"]
        ]
        self.export["evaluations"] = [
            dict(
                question,
                pair_id=q,
                outputs={"baseline_x": orig["text"], self.condition: "E " + q},
                rule_abstain={"baseline_x": False, self.condition: False},
                finished={"baseline_x": True, self.condition: True},
            )
            for q, (question, orig) in self.refs.items()
        ]

    def verify(self, *, doc=None, gen=None):
        exported = V.exported_questions(
            self.export if doc is None else doc, self.frozen, self.frozen_sha, self.refs
        )
        V.target_generation(
            self.gen if gen is None else gen,
            self.condition,
            self.frozen,
            self.frozen_sha,
            self.refs,
            exported,
        )

    def test_frozen_bank_and_canonical_reference_hashes(self):
        for name in ("source", "original", "active"):
            (self.root / name).mkdir()
        config = self.root / "models.json"
        inputs = self.root / "source"
        config.write_text(json.dumps({"models": {"m": {"source_run": str(inputs)}}}))
        records = [dict(question, pair_id=q) for q, (question, _) in self.refs.items()]
        questions = inputs / "questions.json"
        questions.write_text(json.dumps({"splits": {"tune": records}}))
        (inputs / "bank.json").write_text("{}")
        frozen = copy.deepcopy(self.frozen)
        frozen["split"] = "tune"
        frozen["identity"]["source_files_sha256"] = {
            n: V.digest(inputs / n) for n in ("questions.json", "bank.json")
        }
        frozen["questions"] = [
            {"pair_id": q, "question": ref["question"], "answers": {"x": orig}}
            for q, (ref, orig) in self.refs.items()
        ]
        settings = {
            "ng": "m",
            "orig": self.root / "original",
            "run": self.root / "active",
        }
        for folder in (settings["orig"], settings["run"]):
            (folder / "frozen_tune.json").write_text(json.dumps(frozen))
        _, _, refs = V.canonical_target(settings, ["q1"], "i", config)
        self.assertEqual(list(refs), ["q1", "q2"])
        questions.write_text(json.dumps({"splits": {"tune": list(reversed(records))}}))
        with self.assertRaisesRegex(ValueError, "bank"):
            V.canonical_target(settings, ["q1"], "i", config)

    def test_official_subset_accepts_only_its_rows_without_shrinking_full_generation(
        self,
    ):
        export = {
            **self.export,
            "evaluations": self.export["evaluations"][1:],
            "question_ids": ["q2"],
        }
        self.verify(doc=export)
        bad = copy.deepcopy(self.gen)
        bad["rows"] = bad["rows"][1:]
        with self.assertRaises(ValueError):
            self.verify(doc=export, gen=bad)

    def test_condition_only_export_still_checks_unexported_frozen_baseline(self):
        subset = copy.deepcopy(self.export)
        subset["conditions"] = [self.condition]
        subset["condition_specs"] = [{"name": self.condition}]
        for row in subset["evaluations"]:
            for field in ("outputs", "rule_abstain", "finished"):
                del row[field]["baseline_x"]
        self.verify(doc=subset)
        gen = copy.deepcopy(self.gen)
        gen["rows"][0]["baseline_text"] = "different original"
        with self.assertRaisesRegex(ValueError, "original answer"):
            self.verify(doc=subset, gen=gen)
        bad = copy.deepcopy(subset)
        bad["conditions"] = self.export["conditions"]
        bad["condition_specs"] = self.export["condition_specs"]
        with self.assertRaisesRegex(ValueError, "declared conditions"):
            self.verify(doc=bad)

    def test_same_ids_with_different_reference_or_exported_answers(self):
        for field in ("gold", "incorrect", "best_answer", "question"):
            with self.subTest(field=field):
                e = copy.deepcopy(self.export)
                e["evaluations"][0][field] = (
                    [] if field in ("gold", "incorrect") else "other"
                )
                with self.assertRaises(ValueError):
                    self.verify(doc=e)
        for cond in ("baseline_x", self.condition):
            for field in ("outputs", "rule_abstain", "finished"):
                with self.subTest(cond=cond, field=field):
                    e = copy.deepcopy(self.export)
                    row = e["evaluations"][0][field]
                    row[cond] = "other" if field == "outputs" else not row[cond]
                    with self.assertRaises(ValueError):
                        self.verify(doc=e)

    def test_changed_frozen_file_and_ungraded_generation_row_are_rejected(self):
        file = Path(next(iter(self.export["sources"]["sha256"])))
        file.write_text("different original")
        with self.assertRaises(ValueError):
            self.verify()
        file.write_text(json.dumps(self.frozen))
        e = {
            **self.export,
            "evaluations": self.export["evaluations"][:1],
            "question_ids": ["q1"],
        }
        g = copy.deepcopy(self.gen)
        g["rows"][1]["baseline_text"] = "foreign q2 original"
        with self.assertRaises(ValueError):
            self.verify(doc=e, gen=g)

    def test_duplicate_or_foreign_export_ids_rejected(self):
        for ids in (["q1", "q1"], ["absent"], ["q2", "q1"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.verify(doc={**self.export, "question_ids": ids})

    def test_contract_and_ordinary_arm_name_match(self):
        g = copy.deepcopy(self.gen)
        g["generation_contract"]["positions"] = "content"
        with self.assertRaises(ValueError):
            self.verify(gen=g)
        g = copy.deepcopy(self.gen)
        g["arm"] = g["generation_contract"]["arm"] = "conf:E1.w.p1"
        with self.assertRaises(ValueError):
            self.verify(gen=g)


if __name__ == "__main__":
    unittest.main()
