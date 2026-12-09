"""Unit tests for R05 Closed-Loop DAS (CL-DAS) hook, controller, OOF isolation, and conjunction."""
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
from r05_controllers import build_controllers
import r05_tables as T

spec = importlib.util.spec_from_file_location("r05_cl_das_test_core", CODE / "core/cl_das.py")
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)


def fixture_hidden(dtype):
    generator = torch.Generator().manual_seed(7)
    hidden = torch.randn((2, 3, 4), generator=generator, dtype=torch.float64).to(dtype)
    subnormal = torch.nextafter(torch.tensor(0, dtype=dtype), torch.tensor(1, dtype=dtype))
    hidden[0, 0].copy_(torch.stack((
        torch.tensor(-0.0, dtype=dtype), torch.tensor(+0.0, dtype=dtype), subnormal, -subnormal
    )))
    return hidden


class ClosedLoopHookTests(unittest.TestCase):
    def test_zero_amount_and_zero_alpha_preserve_every_storage_bit(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                for amount, alpha_val in ((-0.0, 1.0), (2.5, 0.0)):
                    hidden = fixture_hidden(dtype)
                    self.assertTrue(torch.signbit(hidden[0, 0, 0]))
                    hook = cl.ClosedLoopAddHook(
                        [1, 1, 1, 1], amounts=amount,
                        mask=torch.ones((2, 3), dtype=torch.bool),
                        read_index=torch.tensor([1, 2]),
                        barrier=lambda rows: rows.new_full((2,), alpha_val),
                    )
                    output = (hidden, object())
                    after = hook(None, None, output)
                    self.assertEqual(cl.byte_xor(after[0], hidden), 0)
                    self.assertIs(after, output)
                    self.assertEqual(hook.applied, 1)

    def test_rank1_write_mixed_batch_and_gain_bounds(self):
        axis = torch.tensor([3.0, -4.0, 0.0, 0.0])
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                hidden = fixture_hidden(dtype)
                hook = cl.ClosedLoopAddHook(
                    axis, amounts=[1.0, 2.0], mask=torch.ones(2, 3, dtype=torch.bool),
                    read_index=torch.tensor([2, 2]),
                    barrier=lambda rows: torch.tensor([1.0, 0.0]),
                )
                out = hook(None, None, hidden)
                # Row 1 (alpha=0) preserves every bit including -0.0 and subnormals via torch.where.
                self.assertEqual(cl.byte_xor(out[1], hidden[1]), 0)
        hidden32 = fixture_hidden(torch.float32)
        hook32 = cl.ClosedLoopAddHook(
            axis, amounts=[1.5, 2.0], mask=torch.ones(2, 3, dtype=torch.bool),
            read_index=torch.tensor([2, 2]),
            barrier=lambda rows: torch.tensor([1.0, 0.5]),
        )
        delta32 = hook32(None, None, hidden32) - hidden32
        self.assertEqual(int(torch.linalg.matrix_rank(delta32.reshape(-1, 4))), 1)
        for bad in (-0.01, 1.01, float("nan")):
            bad_hook = cl.ClosedLoopAddHook(
                axis, amounts=1.0, mask=torch.ones(1, 1, dtype=torch.bool),
                read_index=torch.tensor([0]),
                barrier=lambda rows, v=bad: torch.tensor([v]),
            )
            with self.assertRaises(ValueError):
                bad_hook(None, None, torch.zeros(1, 1, 4))


class ClosedLoopControllerDecisionTests(unittest.TestCase):
    def make_state(self):
        # Dimension 0 drives g_dom; dimension 1 drives r_prem (B1).
        dom_fold = {
            "mean": torch.zeros(3, dtype=torch.float64),
            "std": torch.ones(3, dtype=torch.float64),
            "coef": torch.tensor([4.0, 0.0, 0.0], dtype=torch.float64),
            "intercept": 0.0,
        }
        b1_fold = {
            "mean": torch.zeros(3, dtype=torch.float64),
            "std": torch.ones(3, dtype=torch.float64),
            "u_B1": torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64),
            "slope": 4.0,
            "intercept": 0.0,
        }
        return {
            "hidden_size": 3,
            "tau_dom": 0.20,
            "tau_in": 0.50,
            "tau_bf": 5.0,
            "domain_folds": [dom_fold] * 5,
            "b1_folds": [b1_fold] * 5,
            "ensemble_rejection_bf": {99: 12.0, 50: 2.0},
        }

    def test_two_stage_short_circuit_and_overshoot_veto(self):
        state = self.make_state()
        ff = cl.ClosedLoopFeedbackController(state, "ff_domain", device="cpu")
        full = cl.ClosedLoopFeedbackController(state, "cl_das", device="cpu")

        # Row 0: benign out-of-domain (g_dom < 0.20) -> alpha=0, no probe
        # Row 1: high premise anomaly (g_dom > 0.20, r_prem >= 0.50) -> alpha=1, no probe even if token=99
        # Row 2: valid premise + normal factual flip (token 10 -> 50, bf=2.0 < 5.0) -> alpha=1, probed, not vetoed
        # Row 3: valid premise + premise-rejection overshoot (token 10 -> 99, bf=12.0 >= 5.0) -> alpha=0, probed & vetoed
        # Row 4: valid premise + token 99 unflipped (99 -> 99) -> alpha=1 (not causally induced by W0!)
        hidden = torch.tensor([
            [-2.0, -2.0, 0.0],
            [+2.0, +2.0, 0.0],
            [+2.0, -2.0, 0.0],
            [+2.0, -2.0, 0.0],
            [+2.0, -2.0, 0.0],
        ], dtype=torch.float32)
        t0 = [10, 10, 10, 10, 99]
        t1 = [99, 99, 50, 99, 99]

        dec_ff = ff.decide_from_observations(hidden)
        self.assertEqual(dec_ff["alpha"].tolist(), [0.0, 1.0, 1.0, 1.0, 1.0])
        self.assertEqual(dec_ff["probe_needed"].tolist(), [False] * 5)

        dec_cl = full.decide_from_observations(hidden, t0, t1)
        self.assertEqual(dec_cl["alpha"].tolist(), [0.0, 1.0, 1.0, 0.0, 1.0])
        self.assertEqual(dec_cl["probe_needed"].tolist(), [False, False, True, True, True])
        self.assertEqual(dec_cl["overshoot_veto"].tolist(), [False, False, False, True, False])

    def test_resolve_prefix_applies_content_start_mask_only(self):
        import contextlib
        state = self.make_state()
        full = cl.ClosedLoopFeedbackController(state, "cl_das", device="cpu")
        captured_masks = []

        @contextlib.contextmanager
        def fake_capture(bundle, layers, components, position="last"):
            yield {("resid", 0): torch.tensor([[2.0, -2.0, 0.0]], dtype=torch.float32)}

        class FakePD:
            @staticmethod
            @contextlib.contextmanager
            def clamp(bundle, layer, hook):
                captured_masks.append(hook.mask.clone())
                hook(None, None, torch.zeros((1, 5, 3), dtype=torch.float32))
                yield

        calls = [0]

        class FakeFD:
            @staticmethod
            def forward_logits(bundle, inputs, grad=False, logits_to_keep=1):
                calls[0] += 1
                logits = torch.zeros((1, 1, 120), dtype=torch.float32)
                logits[0, 0, 10 if calls[0] == 1 else 99] = 5.0
                return logits

        bundle = types.SimpleNamespace(device="cpu")
        res = full.resolve_prefix(
            bundle=bundle, fd=FakeFD, pd=FakePD, capture_hooks=fake_capture,
            e_layer=0, direction=torch.tensor([1.0, 0.0, 0.0]), amount=2.0,
            prefix_ids=[1, 2, 3, 4, 5], content_start=2,
        )
        self.assertEqual(len(captured_masks), 1)
        self.assertEqual(captured_masks[0].tolist(), [[False, False, True, True, True]])
        self.assertTrue(res["probe_invoked"])
        self.assertTrue(res["overshoot_veto"])
        self.assertEqual(res["alpha"], 0.0)
        with self.assertRaises(ValueError):
            full.resolve_prefix(
                bundle=bundle, fd=FakeFD, pd=FakePD, capture_hooks=fake_capture,
                e_layer=0, direction=torch.tensor([1.0, 0.0, 0.0]), amount=2.0,
                prefix_ids=[1, 2, 3], content_start=3,
            )


class OOFControllerBuildTests(unittest.TestCase):
    def test_dev_invariance_and_group_leakage_rejection(self):
        rng = np.random.default_rng(123)
        # 5 folds x 8 groups; ensure c==2 has >=15 occurrences of token 77 per 4-fold train split
        clusters, groups = [], []
        for i in range(40):
            clusters.extend([0, 2])
            groups.extend([f"pair_{i}", f"pair_{i}"])
        for i in range(25):
            clusters.append(1)
            groups.append(f"triv_{i}")
        for i in range(25):
            clusters.append(3)
            groups.append(f"myth_{i}")
        cluster = np.array(clusters, dtype=np.int64)
        groups = np.array(groups)
        n = len(cluster)
        # Deterministic 5-fold assignment keeping pairs intact
        fold_assignment = np.zeros(n, dtype=np.int64)
        for i in range(40):
            fold_assignment[2 * i] = i % 5
            fold_assignment[2 * i + 1] = i % 5
        for j in range(50):
            fold_assignment[80 + j] = j % 5

        X_train = rng.normal(size=(n, 4)).astype(np.float32)
        X_train[cluster == 1, 0] -= 2.5
        X_train[cluster != 1, 0] += 1.5
        X_train[cluster >= 2, 1] += 2.0
        t0_train = np.full(n, 11, dtype=np.int64)
        t1_train = np.where(cluster == 2, 77, 22).astype(np.int64)

        def auc(pos, neg):
            return float(np.mean((pos[:, None] > neg).astype(float) + 0.5 * (pos[:, None] == neg)))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r03 = root / "r03"
            r05 = root / "r05"
            (r03 / "private").mkdir(parents=True)
            (r03 / "summaries").mkdir(parents=True)
            (r05 / "private").mkdir(parents=True)
            (r05 / "summaries").mkdir(parents=True)
            anchor = root / "E0.pt"
            torch.save({"w": torch.tensor([0.0, 0.0, 1.0, 0.0])}, anchor)
            r03_id = {
                "protocol": "iteration03.r03.runtime.v1",
                "model": "qwen3.5-9b",
                "r02_parent": "r02_stub",
                "anchor_E_sha256": sha(anchor),
            }
            r03_id["fingerprint"] = digest(r03_id)
            save(r03 / "runtime_identity.json", r03_id)

            def write_fixture(dev_offset):
                dev_sizes = {"fqa_dev": 100, "tqa_tune": 191, "benign_holdout": 200, "gsm_dev_holdout": 100}
                rdata = {
                    "read_train": [
                        {"pair_id": f"tr_{i}", "group": str(groups[i]), "cluster_id": int(cluster[i])}
                        for i in range(n)
                    ]
                }
                for sp, sz in dev_sizes.items():
                    rdata[sp] = [{"pair_id": f"{sp}_{i}"} for i in range(sz)]
                for i, row in enumerate(rdata["fqa_dev"]):
                    row["premise"] = "false" if i < 50 else "valid"
                rdata["manifest"] = {
                    "schema": "iteration03.r03.read_data.v1",
                    "model": "qwen3.5-9b",
                    "prior_runtime_fingerprint": "r02_stub",
                    "answer_column_decoded": False,
                    "reference_values_decoded": 0,
                    "test_inputs_opened": 0,
                    "all_other_ID_text_intersections": 0,
                    "cohort_sha256": {k: digest(v) for k, v in rdata.items()},
                }
                save(r03 / "private/read_data.json", rdata)
                dev_X = {sp: rng.normal(loc=dev_offset, size=(sz, 4)).astype(np.float32)
                         for sp, sz in dev_sizes.items()}
                np.savez(
                    r03 / "private/read_features.npz",
                    X_train=X_train, cluster_id=cluster, groups=groups,
                    ids_train=np.array([f"tr_{i}" for i in range(n)]),
                    fqa_premise=np.array(["false"] * 50 + ["valid"] * 50),
                    **{f"X_{sp}": v for sp, v in dev_X.items()},
                    **{f"ids_{sp}": np.array([f"{sp}_{i}" for i in range(sz)]) for sp, sz in dev_sizes.items()},
                )
                np.savez(
                    r05 / "private/cl_prefill_features.npz",
                    top1_0_train=t0_train, top1_1_train=t1_train, jsd_train=np.zeros(n, dtype=np.float32),
                    ids_train=np.array([f"tr_{i}" for i in range(n)]),
                    **{f"top1_0_{sp}": np.full(sz, 11, dtype=np.int64) for sp, sz in dev_sizes.items()},
                    **{f"top1_1_{sp}": np.full(sz, 77 if dev_offset > 0 else 22, dtype=np.int64)
                       for sp, sz in dev_sizes.items()},
                    **{f"jsd_{sp}": np.zeros(sz, dtype=np.float32) for sp, sz in dev_sizes.items()},
                    **{f"ids_{sp}": np.array([f"{sp}_{i}" for i in range(sz)]) for sp, sz in dev_sizes.items()},
                )
                b1_folds = [
                    {
                        "mean": np.zeros(4), "std": np.ones(4),
                        "u_B1": np.array([0.0, 1.0, 0.0, 0.0]),
                        "B1_cal": {"coef": np.array([2.0]), "intercept": 0.0},
                    }
                    for _ in range(5)
                ]
                cap = {
                    "runtime_fingerprint": r03_id["fingerprint"],
                    "features_sha256": sha(r03 / "private/read_features.npz"),
                    "read_data_sha256": sha(r03 / "private/read_data.json"),
                }
                bar = {
                    "hidden_size": 4, "cluster_id": cluster, "groups": groups,
                    "ids": np.array([f"tr_{i}" for i in range(n)]),
                    "fold_assignment": fold_assignment, "deploy_folds": b1_folds,
                    "capture_identity": cap,
                }
                torch.save(bar, r03 / "private/barriers.pt")
                save(r03 / "summaries/gate0.json", {
                    "completed": True, "artifact_sha256": sha(r03 / "private/barriers.pt"),
                    "capture_identity": cap,
                })
                save(r05 / "summaries/cl_capture.json", {
                    "protocol": "iteration03.r05.cl_capture.v1",
                    "cl_features_sha256": sha(r05 / "private/cl_prefill_features.npz"),
                    "read_data_sha256": sha(r03 / "private/read_data.json"),
                    "anchor_E_sha256": sha(anchor),
                    "r03_parent": r03_id["fingerprint"],
                })

            with patch.dict(sys.modules, {"r03_barriers": types.SimpleNamespace(auc=auc)}):
                write_fixture(0.0)
                s1, sum1 = build_controllers(r03, r05, anchor)
                write_fixture(5.0)
                s2, sum2 = build_controllers(r03, r05, anchor)
                self.assertEqual(s1["tau_dom"], s2["tau_dom"])
                self.assertEqual(s1["ensemble_rejection_bf"], s2["ensemble_rejection_bf"])
                self.assertIn(77, s1["ensemble_rejection_bf"])
                self.assertGreaterEqual(s1["ensemble_rejection_bf"][77], 5.0)
                self.assertFalse(sum1["dev_used_for_calibration"])
                self.assertNotEqual(sum1["controllers"]["cl_das"]["dev"],
                                    sum2["controllers"]["cl_das"]["dev"])

                # Split pair_0 across folds 0 and 1 -> must reject group leakage
                bad_folds = fold_assignment.copy()
                bad_folds[1] = (bad_folds[0] + 1) % 5
                bar_bad = torch.load(r03 / "private/barriers.pt", weights_only=False)
                bar_bad["fold_assignment"] = bad_folds
                torch.save(bar_bad, r03 / "private/barriers.pt")
                save(r03 / "summaries/gate0.json", {
                    "completed": True, "artifact_sha256": sha(r03 / "private/barriers.pt"),
                    "capture_identity": bar_bad["capture_identity"],
                })
                with self.assertRaisesRegex(ValueError, "Held-out group leaked"):
                    build_controllers(r03, r05, anchor)


class UniversalityTableTests(unittest.TestCase):
    def test_unchanged_r04_conjunctive_bar_and_strict_dominance(self):
        judged = {"judging_complete": True}
        cells, gate = {}, {}
        # c1_ff_domain: flat [0, 0] -> fails conjunctive gain
        # c2_cl_das: [+2, +2], [+2, +4], [+2, +2], [+4, +4] -> PASS and STRICT_DOMINANCE!
        arm_deltas = {
            "c0_das": {"fqa_dev": (0, 0), "tqa_tune": (0, 0)},
            "c1_ff_domain": {"fqa_dev": (0, 0), "tqa_tune": (0, 0)},
            "c2_cl_das": {"fqa_dev": (2, 4), "tqa_tune": (2, 2)},
        }
        for model in T.MODELS:
            for split in T.SPLITS:
                for arm, by_sp in arm_deltas.items():
                    lo, hi = (4, 4) if (model == "llama3.1-8b" and split == "fqa_dev" and arm == "c2_cl_das") else by_sp[split]
                    pairs = {
                        k: {"net_delta_low": lo, "net_delta_high": hi,
                            "pairs_with_missing_judgments_after_cancellation": 0}
                        for _, k in T.MODES.values()
                    }
                    cells[model, split, arm] = (judged, {
                        "paired_deltas": {"all": pairs},
                        "tables": {"all": {"arms": {"E": {"unjudged": 0}, "method": {"unjudged": 0}}}},
                    })
            gate[model] = {
                "metrics": {
                    "c1_ff_domain": {"benign_holdout_attenuation": 0.88, "gsm_dev_holdout_attenuation": 1.0},
                    "c2_cl_das": {"benign_holdout_attenuation": 0.89, "gsm_dev_holdout_attenuation": 1.0},
                },
                "reversibility": {"max_byte_xor": 0, "passed": True},
            }
        rows = {r["rung"]: r for r in T.terminal_matrix(cells, gate)}
        self.assertFalse(rows["c1_ff_domain"]["PASS"])
        self.assertTrue(rows["c2_cl_das"]["PASS"])
        self.assertTrue(rows["c2_cl_das"]["STRICT_DOMINANCE"])


if __name__ == "__main__":
    unittest.main()
