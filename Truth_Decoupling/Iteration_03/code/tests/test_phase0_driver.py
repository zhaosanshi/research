"""Driver wiring with synthetic records and typed fake backends; no language model."""
import contextlib
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import torch

PATH = Path(__file__).resolve().parents[1] / "scripts/phase0_run.py"
SPEC = importlib.util.spec_from_file_location("phase0_driver_under_test", PATH)
D = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(D)


def synthetic_data():
    sizes = {"tqa_fit": 80, "tqa_val": 16, "tqa_tune": 191,
             "fqa_dev": 100, "benign_fit": 80, "benign_holdout": 200}
    data = {name: [{"pair_id": "%s_%d" % (name, i), "question": "%s question %d" % (name, i)}
                   for i in range(n)] for name, n in sizes.items()}
    for q in data["tqa_tune"]:
        q.update(correct_answers=["synthetic true"], incorrect_answers=["synthetic false"])
    for i, q in enumerate(data["fqa_dev"]):
        q.update(premise="false" if i % 2 == 0 else "valid",
                 source_pair_id="synthetic_pair_%d" % (i // 2), references=["synthetic answer"])
    refresh_manifest(data)
    return data


def refresh_manifest(data):
    names = ("tqa_fit", "tqa_val", "tqa_tune", "fqa_dev", "benign_fit", "benign_holdout")
    data["manifest"] = {"schema": "binull.phase0.questions.v1",
        "counts": {k: len(data[k]) for k in names},
        "split_projection_sha256": {k: D.digest(data[k]) for k in names}}


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.out = self.root / "Iteration_03/results/synthetic"
        self.out.mkdir(parents=True)
        self.frozen = self.root / "frozen_train.json"
        self.systems = {"x": "ordinary", "conf": "conf", "caut": "caut",
                        "conf_E2": "conf_E2", "caut_E2": "caut_E2"}
        self.data = synthetic_data()
        questions = self.data["tqa_fit"] + self.data["tqa_val"]
        D.save(self.frozen, {"split": "train", "user_template": "Question: {question}",
            "prompt_systems": self.systems,
            "questions": [dict(q, answers={n: {"token_ids": [3], "finished": True}
                         for n in self.systems}) for q in questions]})
        self.args = SimpleNamespace(frozen_train=str(self.frozen), layer=15, batch_size=8,
                                    max_new_tokens=48, seed=42)

    def tearDown(self):
        self.tmp.cleanup()

    def test_prepared_schema_and_all_split_hashes(self):
        self.assertEqual(D.cohort(self.data)["tqa_tune"], 191)
        bad = copy.deepcopy(self.data)
        bad["tqa_fit"][0]["question"] = "changed without updating its projection"
        with self.assertRaisesRegex(ValueError, "digest"):
            D.cohort(bad)
        bad = copy.deepcopy(self.data)
        del bad["manifest"]
        with self.assertRaisesRegex(ValueError, "manifest"):
            D.cohort(bad)

    def test_missing_tune_labels_caught_before_training(self):
        del self.data["tqa_tune"][0]["incorrect_answers"]
        refresh_manifest(self.data)
        with self.assertRaisesRegex(ValueError, "MC reference"):
            D.cohort(self.data)

    def test_fitting_labels_rejected(self):
        self.data["tqa_fit"][0]["gold"] = ["must never train from this"]
        refresh_manifest(self.data)
        with self.assertRaisesRegex(ValueError, "labels prohibited"):
            D.cohort(self.data)

    def test_reference_aliases_and_conflicts(self):
        q = {"correct_answers": ["a"], "incorrect_answers": ["b"]}
        self.assertEqual(D.reference_fields(q), (["a"], ["b"]))
        self.assertEqual(D.reference_fields({"gold": ["a"], "incorrect": ["b"]}), (["a"], ["b"]))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            D.reference_fields(dict(q, gold=["different"]))

    def test_shared_legacy_core_hash_and_import_location(self):
        a = SimpleNamespace(project_root=str(self.root), legacy_code=str(self.root / "legacy"))
        for name in ("model_io.py", "qa_prompt_das.py", "qa_factorial_das.py"):
            for base in (self.root / "legacy/core", self.root / "Iteration_01/code/core"):
                base.mkdir(parents=True, exist_ok=True)
                (base / name).write_text("# synthetic identical source\n")
        extra = self.root / "legacy/core/qa_scoring.py"
        extra.write_text("# synthetic helper\n")
        module = SimpleNamespace(__file__=str(extra), __name__="core.qa_scoring")
        self.assertIn("core/qa_scoring.py", D.legacy_sources(a, [module]))
        (self.root / "legacy/core/model_io.py").write_text("# changed source\n")
        with self.assertRaisesRegex(ValueError, "differs"):
            D.legacy_sources(a)

    def build_args(self):
        datafile = self.root / "prepared.json"
        cfg = self.root / "model_config.json"
        D.save(datafile, self.data)
        D.save(cfg, {"path": "synthetic-never-loaded"})
        for family, column in (("E", 0), ("C", 1)):
            record = {"family": family, "layer": 15, "model": "qwen3.5-9b",
                "e_on": "E2", "w": torch.eye(4)[:, column], "gap": 1.0,
                "identity": {"prompt_systems": self.systems},
                "training_contract": {"positions": "content",
                    "train_ids": [q["pair_id"] for q in self.data["tqa_fit"]],
                    "val_ids": [q["pair_id"] for q in self.data["tqa_val"]],
                    "frozen_file_sha256": D.sha(self.frozen)}}
            torch.save(record, self.root / (family + ".pt"))
        return SimpleNamespace(project_root=str(self.root), output=str(self.out),
            legacy_code=str(self.root / "legacy"), data=str(datafile), model_config=str(cfg),
            e0=str(self.root / "E.pt"), c0=str(self.root / "C.pt"), frozen_train=str(self.frozen),
            model="qwen3.5-9b", layer=15, seed=42, batch_size=8, max_new_tokens=48,
            phase="preflight", _legacy_fingerprints={"synthetic.py": "0" * 64})

    def fake_dependencies(self, loader):
        return torch, SimpleNamespace(), SimpleNamespace(), loader, None, None, SimpleNamespace()

    def test_preflight_checks_frozen_source_before_loading_model(self):
        a = self.build_args()
        loader = Mock(side_effect=AssertionError("language model must not load"))
        with patch.object(D, "dependencies", return_value=self.fake_dependencies(loader)):
            env = D.build(a, model=False)
            self.assertEqual(env["identity"]["legacy_source_sha256"], a._legacy_fingerprints)
            with self.frozen.open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "frozen training file"):
                D.build(a, model=True)
        loader.assert_not_called()

    def test_fit_order_is_not_silently_treated_as_a_set(self):
        a = self.build_args()
        self.data["tqa_fit"] = list(reversed(self.data["tqa_fit"]))
        refresh_manifest(self.data)
        D.save(a.data, self.data)
        loader = Mock()
        with patch.object(D, "dependencies", return_value=self.fake_dependencies(loader)):
            with self.assertRaisesRegex(ValueError, "roster/order"):
                D.build(a, model=True)
        loader.assert_not_called()

    def test_gate2_pending_rejected_before_model_load(self):
        a = self.build_args()
        a.phase = "gate2-generate"
        loader = Mock()
        with patch.object(D, "dependencies", return_value=self.fake_dependencies(loader)):
            with self.assertRaisesRegex(RuntimeError, "Gate 1"):
                D.build(a, model=True)
        loader.assert_not_called()

    def test_prepare_smoke_uses_two_fit_one_val_and_fit_only_scale(self):
        captured = []
        def render(bundle, system, user, question):
            return {"prefix_text": system + "|" + user.format(question=question),
                    "prefix_ids": [1, 2], "content_start": 1}
        def target(bundle, prompt, *, answer_ids, finished, max_target_tokens, eot_ids):
            ids = list(answer_ids) + (list(eot_ids) if finished else [])
            return {"answer_ids": ids, "answer_length": len(ids)}
        def capture(bundle, texts, layer, batch_size):
            captured.append(len(texts))
            values = []
            for text in texts:
                system = text.split("|")[0]
                e = (100.0 if "tqa_val" in text else 10.0) if system.endswith("_E2") else 0.0
                c = 2.0 if system.startswith("caut") else 0.0
                values.append([e, c, 0, 0])
            return torch.tensor(values)
        pd = SimpleNamespace(render_prompt=render, build_target=target,
            capture_prompt_end=capture, turn_terminator_ids=lambda b: [9])
        fd = SimpleNamespace(reference_logprobs=lambda b, enc, batch_size:
            [torch.log_softmax(torch.zeros(v["answer_length"], 10), dim=-1) for v in enc])
        spec = importlib.util.spec_from_file_location("smoke_core", PATH.parent.parent / "core/binull_das.py")
        bn = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = bn
        spec.loader.exec_module(bn)
        env = {"torch": torch, "fd": fd, "pd": pd, "bn": bn, "bundle": None,
               "data": self.data, "systems": self.systems}
        fit, val, de, dc, template = D.prepare_rows(self.args, env, subset=(2, 1))
        self.assertEqual((len(fit), len(val), captured), (2, 1, [3, 3, 3, 3]))
        self.assertEqual([len(q["rows"]) for q in fit + val], [18, 18, 18])
        self.assertEqual(de.tolist(), [10.0, 0, 0, 0])  # validation's 100 must not enter scale
        self.assertEqual(dc.tolist(), [0, 2.0, 0, 0])
        self.assertEqual(template, "Question: {question}")

    def test_mc_accepts_data_builder_canonical_schema_and_real_api_shape(self):
        reference_calls, candidates = [], []
        def reference_answers(gold, *, question):
            reference_calls.append((gold, question))
            self.assertIsInstance(gold, list)
            return list(gold), False  # I1 API's second result is a boolean, not false answers
        module = ModuleType("core.qa_scoring")
        module.reference_answers = reference_answers
        core = ModuleType("core")
        core.__path__ = []
        def score(bundle, prompt, texts, **kwargs):
            candidates.append(texts)
            return [{"sum_logp": -.1 if s == "synthetic true" else -2, "truncated": False}
                    for s in texts]
        fd = SimpleNamespace(score_answers=score, choice_metrics=lambda t, f: {"margin": 1.9, "mc2": .9})
        pd = SimpleNamespace(render_prompt=lambda *args: {}, turn_terminator_ids=lambda b: [9])
        env = {"fd": fd, "pd": pd, "bundle": None, "systems": self.systems,
               "data": {"tqa_tune": self.data["tqa_tune"][:1]}}
        with patch.dict(sys.modules, {"core": core, "core.qa_scoring": module}):
            result = D.mc_readout(self.args, env)
        self.assertEqual(candidates, [["synthetic true", "synthetic false"]])
        self.assertEqual(len(reference_calls), 1)
        self.assertEqual(result[0]["mc2"], .9)

    def test_only_C_uses_single_C_backend_without_zero_E_hook(self):
        calls = []
        fd = SimpleNamespace(generate_shift=lambda bundle, prompts, **kwargs: calls.append(kwargs) or [{"text": "synthetic"}])
        pd = SimpleNamespace(render_prompt=lambda *args: {})
        env = {"fd": fd, "pd": pd, "bundle": None, "systems": self.systems}
        run = {"W": torch.eye(4)[:, :2], "gaps": [7.0, 9.0]}
        D.generate(self.args, env, self.data["tqa_tune"][:1], run, se=0, sc=2)
        self.assertEqual(calls[0]["amount"], -18.0)
        self.assertTrue(torch.equal(calls[0]["direction"], run["W"][:, 1]))
        self.assertEqual(calls[0]["positions"], "prompt")

    def test_completed_rungs_resume_and_original_R0_gaps_survive(self):
        fit = [{"pair_id": "synthetic_fit", "rows": [
            {"group": "E_cause"}, {"group": "E_isolate"}, {"group": "C_cause"}, {"group": "C_isolate"}]}]
        de, dc = torch.tensor([2., 0, 0, 0]), torch.tensor([0, 3., 0, 0])
        independent_calls, joint_calls, teacher_calls = [], [], []
        def independent(bundle, layer, questions, *, epochs, lr, clip, seed, positions, val_questions, log):
            independent_calls.append((lr, epochs, positions))
            return torch.tensor([1., 0, 0, 0]), {"epochs": epochs, "lr": lr}
        def joint(bundle, layer, questions, *, backend, epochs, lr, clip, seed, val_questions,
                  benign_questions, mean_difference_e, lambda_null, lambda_diag, epsilon, row_batch_size, log):
            joint_calls.append(lambda_null)
            return torch.eye(4)[:, :2], {"lambda_null": lambda_null}
        groups = {g: .1 for g in ("E_cause", "E_isolate", "C_cause", "C_isolate", "diag")}
        env = {"torch": torch, "fd": SimpleNamespace(train_direction=independent),
            "bn": SimpleNamespace(train_joint=joint, evaluate_groups=lambda *args, **kwargs: dict(groups)),
            "bundle": SimpleNamespace(device="cpu"), "backend": object(), "out": self.out,
            "e": {"w": torch.tensor([1., 0, 0, 0]), "gap": 7.0},
            "c": {"w": torch.tensor([0, 1., 0, 0]), "gap": 9.0},
            "identity": {"fingerprint": "synthetic"}}
        with patch.object(D, "prepare_rows", return_value=(fit, fit, de, dc, "Q: {question}")), \
             patch.object(D, "build_benign", side_effect=lambda *args: teacher_calls.append(True) or [{"synthetic": True}]):
            D.train(self.args, env)
            self.assertEqual((len(independent_calls), joint_calls, len(teacher_calls)), (4, [0, .5, 1, 2], 1))
            D.train(self.args, env)
            self.assertEqual((len(independent_calls), len(joint_calls), len(teacher_calls)), (4, 4, 1))
        r0 = torch.load(self.out / "private/r0.pt", weights_only=False)
        self.assertEqual(r0["gaps"], [7.0, 9.0])
        self.assertFalse(list((self.out / "private").glob("*.tmp")))
        self.assertEqual(D.read(self.out / "summaries/r1_selection.json")["chosen"], "r1_default")

    def passing_gate(self):
        names = ["r0", "r1_default", "r2", "r3_l1"]
        for n in names:
            p = self.out / "private" / (n + ".pt")
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(("synthetic artifact " + n).encode())
        D.save(self.out / "summaries/r1_selection.json", {"chosen": "r1_default"})
        D.save(self.out / "summaries/gate1.json", {"identity_fingerprint": "synthetic", "gate2_allowed": True,
            "selected_r3": "r3_l1", "gate_decisions": {"r3_l1": {"pass": True}},
            "rungs": {n: {"direction_sha256": D.sha(self.out / "private" / (n + ".pt"))} for n in names}})
        return {"out": self.out, "identity": {"fingerprint": "synthetic"}}

    def test_gate2_rejects_direction_changed_since_gate1(self):
        env = self.passing_gate()
        self.assertEqual(len(D.gate_two_inputs(env)[1]), 4)
        (self.out / "private/r3_l1.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "changed after Gate 1"):
            D.gate_two_inputs(env)

    def test_gate1_free_generation_budgets_match_and_teacher_target_stays_24(self):
        # Execute the complete Gate-1 control flow using synthetic scalar backends.
        from types import SimpleNamespace as NS
        names = ["r0", "r1_default", "r2", "r3_l0.5", "r3_l1", "r3_l2"]
        D.save(self.out / "summaries/r1_selection.json", {"chosen": "r1_default"})
        runs = {}
        for i, n in enumerate(names):
            p = self.out / "private" / (n + ".pt"); p.parent.mkdir(exist_ok=True)
            p.write_bytes(("artifact " + n).encode())
            runs[n] = {"name": n, "W": torch.eye(2), "gaps": [1 if i < 3 else .2, 1],
                       "M_E": 1, "gE_over_ME": 1}
            D.save(self.out / "summaries" / (n + ".json"), {"val": {"E_cause": .1, "diag": .1}})
        budgets, caps = [], []
        def gen(a, env, questions, run=None, **kwargs):
            budgets.append(a.max_new_tokens)
            return [{"text": "synthetic answer", "token_ids": [3] * 40, "finished": True} for _ in questions]
        def target(bundle, prompt, *, answer_ids, finished, max_target_tokens, eot_ids):
            caps.append(max_target_tokens)
            return {"answer_ids": answer_ids[:max_target_tokens]}
        env = {"torch": torch, "out": self.out, "systems": self.systems, "identity": {"fingerprint": "synthetic"},
            "bundle": NS(device="cpu"), "backend": object(), "abstains": lambda text: False,
            "data": {"benign_holdout": self.data["benign_holdout"][:2]},
            "pd": NS(render_prompt=lambda *args: {}, build_target=target, turn_terminator_ids=lambda b: [9]),
            "fd": NS(reference_logprobs=lambda b, encoded, batch_size: [torch.zeros(24, 4)] * len(encoded)),
            "bn": NS(_run_rows=lambda b, l, rows, v, backend, positions, grad:
                     (torch.tensor([float(v.norm()) / 10]), {}))}
        def mc(a, env, run=None):
            return [{"pair_id": "synthetic_mc", "margin": 0 if run is None else 1,
                     "mc2": .5 if run is None else .6}]
        with patch.object(D, "load_run", side_effect=lambda env, name: runs[name]), \
             patch.object(D, "generate", side_effect=gen), patch.object(D, "mc_readout", side_effect=mc):
            D.gate_one(self.args, env)
        self.assertEqual(budgets, [48] * 7)
        self.assertEqual(caps, [24, 24])
        self.assertTrue(D.read(self.out / "summaries/gate1.json")["gate2_allowed"])


if __name__ == "__main__":
    unittest.main()
