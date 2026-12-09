import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts"))
from phase0_protocol import digest
from phase0_run import save, sha
from r04_controllers import (
    ALPHA_CAP, build_controllers, impulse_gain, make_torch_controller, recover_oof, sharpen,
)

spec = importlib.util.spec_from_file_location("r04_arc_das_test_core", CODE / "core/arc_das.py")
arc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arc)


def fixture_hidden(dtype):
    generator = torch.Generator().manual_seed(2)
    hidden = torch.randn((2, 3, 4), generator=generator, dtype=torch.float64).to(dtype)
    values = hidden[0, 0]
    # Smallest representable positive number, including the subnormal region.
    subnormal = torch.nextafter(torch.tensor(0, dtype=dtype), torch.tensor(1, dtype=dtype))
    values.copy_(torch.stack((
        torch.tensor(-0.0, dtype=dtype), torch.tensor(+0.0, dtype=dtype), subnormal, -subnormal
    )))
    return hidden


class HookTests(unittest.TestCase):
    def test_zero_amount_and_zero_alpha_preserve_every_storage_bit(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                for amount, value in ((-0.0, 1.0), (2.0, 0.0)):
                    hidden = fixture_hidden(dtype)
                    self.assertTrue(torch.signbit(hidden[0, 0, 0]))
                    self.assertGreater(hidden[0, 0, 2], 0)
                    hook = arc.Rank1ClosedLoopAddHook(
                        [1, 1, 1, 1], amounts=amount,
                        mask=torch.ones((2, 3), dtype=torch.bool),
                        read_index=torch.tensor([1, 2]),
                        barrier=lambda rows: rows.new_full((2,), value),
                    )
                    output = (hidden, object())
                    after = hook(None, None, output)
                    self.assertEqual(arc.byte_xor(after[0], hidden), 0)
                    self.assertTrue(torch.equal(
                        after[0].contiguous().view(torch.uint8), hidden.contiguous().view(torch.uint8)
                    ))
                    self.assertIs(after, output)
                    self.assertEqual(hook.applied, 1)

    def test_mixed_batch_preserves_zeros_and_reads_unedited_prompt_ends(self):
        hidden = fixture_hidden(torch.float64)
        mask = torch.tensor([[True, True, False], [False, True, True]])

        def controller(rows):
            torch.testing.assert_close(rows, hidden[torch.arange(2), [1, 2]])
            return rows.new_tensor([0.0, 0.5])

        hook = arc.Rank1ClosedLoopAddHook([0, 2, 0, 0], amounts=2,
                                        mask=mask, read_index=torch.tensor([1, 2]),
                                        barrier=controller)
        result = hook(None, None, hidden)
        self.assertEqual(arc.byte_xor(result[0], hidden[0]), 0)
        self.assertEqual(arc.byte_xor(result[1, 0], hidden[1, 0]), 0)
        expected = (hidden[1, 1:].float() + torch.tensor([0., 1., 0., 0.])).double()
        torch.testing.assert_close(result[1, 1:], expected, rtol=0, atol=0)

        decode = [torch.zeros(2, 1, 4), object()]
        self.assertIs(hook(None, None, decode), decode)
        self.assertEqual(hook.applied, 1)
        self.assertEqual(hook.calls, 2)

    def test_float32_cap_rounding_passes_and_bad_gains_fail(self):
        hidden = torch.zeros((1, 1, 2))
        for gain, valid in ((1.35, True), (1.350002, False), (-0.1, False), (float("nan"), False)):
            hook = arc.Rank1ClosedLoopAddHook(
                [3, 4], amounts=1,
                mask=torch.ones((1, 1), dtype=torch.bool), read_index=torch.tensor([0]),
                barrier=lambda rows, value=gain: torch.tensor([value]),
            )
            if valid:
                torch.testing.assert_close(hook(None, None, hidden)[0, 0], torch.tensor([0.81, 1.08]))
            else:
                with self.assertRaises(ValueError):
                    hook(None, None, hidden)

    def test_nonzero_update_lies_on_one_axis(self):
        hidden = torch.zeros(2, 3, 4, dtype=torch.float32)
        axis = torch.tensor([3.0, -4.0, 0.0, 0.0])
        hook = arc.Rank1ClosedLoopAddHook(
            axis, amounts=[1.0, -2.0], mask=torch.ones(2, 3, dtype=torch.bool)
        )
        update = hook(None, None, hidden) - hidden
        expected = torch.tensor([1.0, -2.0])[:, None, None] * (axis / 5)[None, None, :]
        torch.testing.assert_close(update, expected.expand_as(update))
        self.assertEqual(int(torch.linalg.matrix_rank(update.reshape(-1, 4))), 1)


def predict_b1(fold, data, kind):
    assert kind == "B1"
    normalized = (data.astype(np.float64) - fold["mean"]) / fold["std"]
    logits = (normalized @ fold["u_B1"]) * fold["B1_cal"]["coef"][0] + fold["B1_cal"]["intercept"]
    return 1 / (1 + np.exp(-logits))


def auc(pos, neg):
    return np.mean((pos[:, None] > neg).astype(float) + .5 * (pos[:, None] == neg))


def make_artifact(cluster, groups, train, dev):
    n = len(cluster)
    fold_assignment = np.arange(n) // 4
    folds = []
    oof = np.zeros(n)
    for i in range(5):
        fold = {
            "mean": np.array([0.1 * i, 0., 0.]),
            "std": np.array([1. + 0.1 * i, 1.5, 1.]),
            "u_B1": np.array([1., 0., 0.]),
            "B1_cal": {"coef": np.array([0.5 + 0.1 * i]), "intercept": -0.25},
            "oof_test_indices": np.flatnonzero(fold_assignment == i),
            "axis_indices": np.flatnonzero((fold_assignment != i) & (fold_assignment != (i + 1) % 5)),
            "calibration_indices": np.flatnonzero(fold_assignment == (i + 1) % 5),
        }
        indices = fold["oof_test_indices"]
        oof[indices] = predict_b1(fold, train[indices], "B1")
        folds.append(fold)
    dev_b1 = {k: sharpen(np.stack([predict_b1(f, row, "B1") for f in folds]).mean(0))
              for k, row in dev.items()}
    return {
        "hidden_size": 3, "cluster_id": cluster, "groups": groups,
        "ids": np.asarray([f"train_{i}" for i in range(n)]),
        "fold_assignment": fold_assignment, "honest_oof_folds": folds, "deploy_folds": folds,
        "oof_alpha": {"B1": sharpen(oof)}, "dev_alpha": {"B1": dev_b1},
    }


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.cluster = np.tile(np.arange(4), 5)
        self.groups = np.array([f"pair_{i // 4}" if c in (0, 2) else f"group_{i}"
                                for i, c in enumerate(self.cluster)])
        self.train = np.random.default_rng(42).normal(size=(20, 3)).astype(np.float32)
        self.train[:, 0] += self.cluster
        self.dev = {
            "fqa_dev": np.random.default_rng(43).normal(size=(100, 3)).astype(np.float32),
            "tqa_tune": np.random.default_rng(44).normal(size=(191, 3)).astype(np.float32),
            "benign_holdout": np.random.default_rng(45).normal(size=(200, 3)).astype(np.float32),
            "gsm_dev_holdout": np.random.default_rng(46).normal(size=(100, 3)).astype(np.float32),
        }
        self.artifact = make_artifact(self.cluster, self.groups, self.train, self.dev)

    def test_bucket_gain_when_cap_does_or_does_not_bind(self):
        self.assertEqual(impulse_gain({"2": 0.0, "3": 0.7}), ALPHA_CAP)
        self.assertEqual(impulse_gain({"2": 0.6, "3": 0.75}), ALPHA_CAP)
        uncapped = impulse_gain({"2": 0.85, "3": 0.8})
        self.assertEqual(uncapped, 1.25)
        self.assertEqual(uncapped * 0.8, 1.0)

    def test_recovered_fold_prediction_and_leakage_rejection(self):
        p, e = recover_oof(self.artifact, self.train, self.cluster, self.groups, predict_b1)
        self.assertEqual(e, 0.0)
        np.testing.assert_allclose(sharpen(p), self.artifact["oof_alpha"]["B1"])
        self.artifact["honest_oof_folds"][0]["calibration_indices"] = [2, 4, 5]
        with self.assertRaisesRegex(ValueError, "held-out group"):
            recover_oof(self.artifact, self.train, self.cluster, self.groups, predict_b1)

    def test_end_to_end_private_artifact_oof_only_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "private").mkdir()
            anchor = root / "anchor.pt"
            torch.save({"w": torch.tensor([0., 1., 0.])}, anchor)
            identity = {"protocol": "iteration03.r03.runtime.v1", "anchor_E_sha256": sha(anchor),
                        "model": "qwen3.5-9b", "r02_parent": "r02_stub"}
            identity["fingerprint"] = digest(identity)
            save(root / "runtime_identity.json", identity)

            def record_dev(rows):
                data = {
                    "read_train": [{"pair_id": f"train_{i}", "group": g, "cluster_id": int(c)}
                                   for i, (g, c) in enumerate(zip(self.groups, self.cluster))]
                }
                for k, value in rows.items():
                    data[k] = [{"pair_id": f"{k}_{i}"} for i in range(len(value))]
                for i, row in enumerate(data["fqa_dev"]):
                    row["premise"] = "false" if i < 50 else "valid"
                data["manifest"] = {
                    "schema": "iteration03.r03.read_data.v1", "model": identity["model"],
                    "prior_runtime_fingerprint": identity["r02_parent"], "answer_column_decoded": False,
                    "reference_values_decoded": 0, "test_inputs_opened": 0,
                    "all_other_ID_text_intersections": 0,
                    "cohort_sha256": {key: digest(value) for key, value in data.items()},
                }
                data_path = root / "private/read_data.json"
                save(data_path, data)
                features_path = root / "private/read_features.npz"
                np.savez(
                    features_path, X_train=self.train, cluster_id=self.cluster, groups=self.groups,
                    ids_train=self.artifact["ids"], fqa_premise=np.array(["false"] * 50 + ["valid"] * 50),
                    **{f"X_{k}": v for k, v in rows.items()},
                    **{f"ids_{k}": np.array([r["pair_id"] for r in data[k]]) for k in rows},
                )
                artifact = make_artifact(self.cluster, self.groups, self.train, rows)
                capture = {"runtime_fingerprint": identity["fingerprint"],
                           "features_sha256": sha(features_path), "read_data_sha256": sha(data_path)}
                artifact["capture_identity"] = capture
                barriers_path = root / "private/barriers.pt"
                torch.save(artifact, barriers_path)
                save(root / "summaries/gate0.json", {"completed": True, "artifact_sha256": sha(barriers_path),
                                                     "capture_identity": capture})

            with patch.dict(sys.modules, {"r03_barriers": types.SimpleNamespace(auc=auc, predict_fold=predict_b1)}):
                record_dev(self.dev)
                state, summary = build_controllers(root, anchor)
                self.assertEqual(summary["oof_max_abs_error_vs_r03"], 0)
                self.assertLess(summary["dev_c1_max_abs_error_vs_r03"], 1e-12)
                self.assertEqual(summary["cos_read_w0"], 0.0)
                h = torch.from_numpy(self.dev["fqa_dev"])
                torch.testing.assert_close(make_torch_controller(state, "C1", "cpu")(h),
                                           torch.from_numpy(self.artifact["dev_alpha"]["B1"]["fqa_dev"]))
                new_dev = {k: v + 2.0 for k, v in self.dev.items()}
                record_dev(new_dev)
                new_state, new_summary = build_controllers(root, anchor)
                self.assertEqual(state["gains"], new_state["gains"])
                self.assertNotEqual(summary["controllers"]["C2a"]["dev"],
                                    new_summary["controllers"]["C2a"]["dev"])
                with (root / "private/read_data.json").open("a") as stream:
                    stream.write(" ")
                with self.assertRaisesRegex(ValueError, "provenance"):
                    build_controllers(root, anchor)


if __name__ == "__main__":
    unittest.main()
