"""Unit and falsification tests for R09 Minimalist Five-Line CL-DAS (`ed9fe7a`)."""
import argparse
import ast
import collections
import contextlib
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = CODE_DIR / "scripts"
# Resolve the frozen core before any optional judge parser imports a same-named package.
sys.path.insert(0, str(CODE_DIR.parents[1] / "Iteration_01/code"))
PROJECT_ROOT = CODE_DIR.parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from phase0_protocol import digest
from phase0_run import read, save, sha
import r09_controllers as Ctrl
import r09_eval as Eval
import r09_judge as Judge
import r09_run as Run
import r09_runtime as Runtime
import r09_tables as Tables

Core = Runtime.load_trial_core()


class PureVectorAndFiveLineRuleTests(unittest.TestCase):
    def test_trial_core_has_zero_regex_or_lexical_tables(self):
        src_path = CODE_DIR / "core/trial_cl_das.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "re")
            elif isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "re")

    def test_choose_five_line_and_fixed_roster_exhaustive_truth_table(self):
        expected_five = {
            (False, False, False): "x",
            (False, True, False): "x",
            (True, False, False): "x",
            (True, True, False): "x",
            (False, False, True): "pair",
            (False, True, True): "E",
            (True, False, True): "E",
            (True, True, True): "E",
        }
        for (xa, ea, susp), want in expected_five.items():
            got = Core.choose_five_line(xa, ea, susp)
            self.assertEqual(got, want)
            self.assertEqual(Core.choose_five_line(xa, ea, susp, False), want)
            want_ep = "E" if ((not susp) and xa and (not ea)) else want
            self.assertEqual(Core.choose_five_line(xa, ea, susp, True), want_ep)
            self.assertNotEqual(got, "C")
            self.assertNotEqual(want_ep, "C")
            old = Core.choose_five_line(xa, ea, True)
            sel = Core.choose_fixed_roster(xa, ea, susp)
            # Fixed-roster control preserves exact submission status of `old` when `pair` is unchanged
            if not (not xa and not ea):
                ans_old = ea
                ans_sel = xa if sel == "x" else ea
                self.assertEqual(ans_old, ans_sel)

    def test_window_mean_zero_length_uses_unsteered_q_fallback(self):
        q_unsteered = np.array([1.0, -2.0, 3.5, 0.25], dtype=np.float64)
        steered_artifact = np.full((8, 4), 99.0, dtype=np.float64)
        w14 = Core.window_mean_sequence(steered_artifact, 0, q_unsteered, 0, 4)
        w58 = Core.window_mean_sequence(steered_artifact, 0, q_unsteered, 4, 8)
        np.testing.assert_allclose(w14, q_unsteered, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(w58, q_unsteered, atol=0.0, rtol=0.0)

        seq2 = np.array([[2.0, 4.0, 6.0, 8.0], [10.0, 20.0, 30.0, 40.0]], dtype=np.float64)
        # valid_len=2 on [0,4) repeats index 1 three times: (seq2[0] + 3*seq2[1]) / 4
        want_14 = (seq2[0] + 3.0 * seq2[1]) / 4.0
        want_58 = seq2[1]
        np.testing.assert_allclose(Core.window_mean_sequence(seq2, 2, q_unsteered, 0, 4), want_14)
        np.testing.assert_allclose(Core.window_mean_sequence(seq2, 2, q_unsteered, 4, 8), want_58)

    def test_center_and_unit_preserves_zero_vector_without_nan(self):
        mu = np.array([1.5, -0.5, 2.0], dtype=np.float64)
        mat = np.array([[1.5, -0.5, 2.0], [4.5, 3.5, 2.0]], dtype=np.float64)
        out = Core.center_and_unit(mat, mu)
        np.testing.assert_allclose(out[0], np.zeros(3), atol=0.0)
        self.assertAlmostEqual(float(np.linalg.norm(out[1])), 1.0, places=12)

    def test_causal_response_layer_closed_form_and_validation(self):
        expected = {
            (15, 32): 23,  # qwen3.5-9b
            (16, 32): 23,  # llama3.1-8b
            (24, 48): 35,  # gemma3-12b
            (27, 64): 45,  # qwen3.8-27b
            (31, 62): 46,  # gemma3-27b
            (0, 2): 1,     # 2-layer causal KV toy model
            (0, 1): 0,     # 1-layer degenerate boundary
            (31, 32): 31,  # final-layer degenerate boundary
        }
        for (le, nl), want in expected.items():
            self.assertEqual(Core.causal_response_layer(le, nl), want)
        for bad_le, bad_nl in ((32, 32), (-1, 32), (0, 0), (5, 3)):
            with self.assertRaises(ValueError):
                Core.causal_response_layer(bad_le, bad_nl)


class OrthogonalBasisAndReadoutTests(unittest.TestCase):
    def test_orthogonal_sum_diff_exact_and_lbfgs_equivalence_and_swap_symmetry(self):
        rng = np.random.default_rng(12345)
        n, d = 160, 8
        labels = np.repeat([0, 1, 2, 3], n // 4)
        q_blk = rng.normal(size=(n, d))
        x_blk = rng.normal(size=(n, d))
        e_blk = x_blk + (labels[:, None] >= 2) * 0.9 + rng.normal(scale=0.4, size=(n, d))
        blocks = {
            "Q": q_blk,
            "x14": x_blk,
            "x58": rng.normal(size=(n, d)),
            "e14": e_blk,
            "emb_x14": rng.normal(size=(n, d)),
            "emb_e14": rng.normal(size=(n, d)),
        }

        xa = (rng.uniform(size=n) > 0.25).astype(np.int8)
        ea = (rng.uniform(size=n) > 0.30).astype(np.int8)
        # Inject skewed benign-heavy double abstentions (~85% benign, ~15% trap)
        xa[:24] = 0
        ea[:24] = 0
        xa[-4:] = 0
        ea[-4:] = 0

        ro_dir, st_dir = Ctrl.fit_arm_state(
            Core, "arm5_cl_das", blocks, labels, x_answered=xa, e_answered=ea, orthogonal_basis=False
        )
        ro_ort, _ = Ctrl.fit_arm_state(
            Core, "arm5_cl_das", blocks, labels, x_answered=xa, e_answered=ea, orthogonal_basis=True
        )

        p_dir = ro_dir.predict_proba(blocks)
        p_ort = ro_ort.predict_proba(blocks)
        self.assertLess(float(np.max(np.abs(p_dir - p_ort))), 1e-5)

        ro_exact = Core.TrialClosedLoopReadout(
            "arm5_cl_das",
            {
                "hidden_size": d,
                "orthogonal_basis": True,
                "shift_scale": st_dir["shift_scale"],
                "block_means": st_dir["block_means"],
                "coef": Core.rotate_three_block_coef_to_orthogonal(st_dir["coef"], d),
                "intercept": st_dir["intercept"],
            },
        )
        self.assertLess(float(np.max(np.abs(p_dir - ro_exact.predict_proba(blocks)))), 1e-13)

        # Swap-averaged diagnostic agrees across bases; when block means match, swapping inputs is symmetric
        sw_dir = ro_dir.swap_averaged_margin(blocks)
        sw_exact = ro_exact.swap_averaged_margin(blocks)
        np.testing.assert_allclose(sw_dir, sw_exact, atol=1e-13)

        shared_mu = 0.5 * (st_dir["block_means"]["x14"] + st_dir["block_means"]["e14"])
        ro_sym_mu = Core.TrialClosedLoopReadout(
            "arm5_cl_das",
            {
                "hidden_size": d,
                "orthogonal_basis": False,
                "shift_scale": st_dir["shift_scale"],
                "block_means": {"Q": st_dir["block_means"]["Q"], "x14": shared_mu, "e14": shared_mu},
                "coef": st_dir["coef"],
                "intercept": st_dir["intercept"],
            },
        )
        swapped_blocks = dict(blocks, x14=blocks["e14"], e14=blocks["x14"])
        np.testing.assert_allclose(
            ro_sym_mu.swap_averaged_margin(blocks),
            ro_sym_mu.swap_averaged_margin(swapped_blocks),
            atol=1e-13,
        )

    def test_double_abstention_balanced_weights_invariants(self):
        labels = np.array([0] * 40 + [1] * 20 + [2] * 30 + [3] * 10, dtype=np.int64)
        sw_base = Core.compute_double_abstention_balanced_weights(labels)
        for c in range(4):
            self.assertAlmostEqual(float(sw_base[labels == c].sum()), 25.0, places=10)
        self.assertAlmostEqual(float(sw_base.sum()), 100.0, places=10)

        xa = np.ones(100, dtype=np.int8)
        ea = np.ones(100, dtype=np.int8)
        # 18 benign double abstentions vs only 2 trap double abstentions
        xa[:18] = 0
        ea[:18] = 0
        xa[60:62] = 0
        ea[60:62] = 0
        sw_bal = Core.compute_double_abstention_balanced_weights(labels, xa, ea)
        dbl = (xa == 0) & (ea == 0)
        self.assertAlmostEqual(float(sw_bal.sum()), 100.0, places=10)
        self.assertAlmostEqual(
            float(sw_bal[dbl & (labels < 2)].sum()),
            float(sw_bal[dbl & (labels >= 2)].sum()),
            places=10,
        )
        np.testing.assert_allclose(sw_bal[~dbl], sw_base[~dbl], atol=0.0, rtol=0.0)

        # Boundary: one-sided double abstentions do not divide by zero
        xa_one = np.ones(100, dtype=np.int8)
        ea_one = np.ones(100, dtype=np.int8)
        xa_one[:5] = 0
        ea_one[:5] = 0
        sw_one = Core.compute_double_abstention_balanced_weights(labels, xa_one, ea_one)
        np.testing.assert_allclose(sw_one, sw_base, atol=1e-12)

    def test_five_cohort_inv_sqrt_weights_and_orthogonal_equivalence(self):
        rng = np.random.default_rng(202701)
        y4 = np.array([0] * 60 + [1] * 40 + [2] * 60 + [3] * 20, dtype=np.int64)
        is_triv = np.array([False] * 60 + [True] * 20 + [False] * 20 + [False] * 80)
        is_gsm = np.array([False] * 60 + [False] * 20 + [True] * 20 + [False] * 80)
        y5 = Core.derive_five_cohort_labels(y4, is_triv, is_gsm)
        self.assertEqual([int(np.sum(y5 == c)) for c in range(5)], [60, 20, 20, 60, 20])
        with self.assertRaises(ValueError):
            Core.derive_five_cohort_labels(y4, is_triv, is_triv)

        n = len(y5)
        sw0 = Core.compute_five_cohort_inv_sqrt_balanced_weights(y5)
        self.assertAlmostEqual(float(sw0.sum()), float(n), places=10)
        self.assertAlmostEqual(float(sw0[y5 < 3].sum()), 0.5 * n, places=10)
        self.assertAlmostEqual(float(sw0[y5 >= 3].sum()), 0.5 * n, places=10)

        xa = np.ones(n, dtype=np.int8)
        ea = np.ones(n, dtype=np.int8)
        xa[:12] = 0
        ea[:12] = 0
        xa[-3:] = 0
        ea[-3:] = 0
        sw_dbl = Core.compute_five_cohort_inv_sqrt_balanced_weights(y5, xa, ea)
        dbl = (xa == 0) & (ea == 0)
        self.assertAlmostEqual(float(sw_dbl.sum()), float(n), places=10)
        self.assertAlmostEqual(float(sw_dbl[dbl & (y5 < 3)].sum()), float(sw_dbl[dbl & (y5 >= 3)].sum()), places=10)
        np.testing.assert_allclose(sw_dbl[~dbl], sw0[~dbl], atol=0.0, rtol=0.0)

        d = 6
        q_blk = rng.normal(size=(n, d))
        x_blk = rng.normal(size=(n, d))
        e_blk = x_blk + (y5[:, None] >= 3) * 0.8 + rng.normal(scale=0.35, size=(n, d))
        blocks = {"Q": q_blk, "x14": x_blk, "x58": rng.normal(size=(n, d)), "e14": e_blk}
        ro_dir, st_dir = Ctrl.fit_arm_state(Core, "arm5_cl_das", blocks, y5, x_answered=xa, e_answered=ea, orthogonal_basis=False)
        ro_ort, _ = Ctrl.fit_arm_state(Core, "arm5_cl_das", blocks, y5, x_answered=xa, e_answered=ea, orthogonal_basis=True)
        self.assertEqual(ro_dir.n_classes, 5)
        self.assertEqual(ro_dir.trap_class_start, 3)
        self.assertLess(float(np.max(np.abs(ro_dir.predict_proba(blocks) - ro_ort.predict_proba(blocks)))), 1e-5)
        ro_rot = Core.TrialClosedLoopReadout(
            "arm5_cl_das",
            dict(st_dir, orthogonal_basis=True, coef=Core.rotate_three_block_coef_to_orthogonal(st_dir["coef"], d)),
        )
        self.assertLess(float(np.max(np.abs(ro_dir.predict_proba(blocks) - ro_rot.predict_proba(blocks)))), 1e-13)
        np.testing.assert_allclose(ro_dir.score_margin(blocks), ro_rot.score_margin(blocks), atol=1e-13)
        np.testing.assert_allclose(
            ro_dir.factual_or_trap_margin(blocks), ro_rot.factual_or_trap_margin(blocks), atol=1e-13
        )
        swapped5 = dict(blocks, x14=blocks["e14"], e14=blocks["x14"])
        np.testing.assert_allclose(
            ro_dir.swap_averaged_factual_or_trap_margin(blocks),
            ro_dir.swap_averaged_factual_or_trap_margin(swapped5),
            atol=1e-13,
        )

    def test_pooled_half_weight_single_read_oof_runs_cleanly(self):
        rng = np.random.default_rng(77)
        n, d = 100, 6
        labels = np.tile([0, 1, 2, 3], 25)
        fold = np.repeat(np.arange(5), 20)
        blocks = {
            "Q": rng.normal(size=(n, d)),
            "x14": rng.normal(size=(n, d)),
            "e14": rng.normal(size=(n, d)) + 0.5 * (labels[:, None] == 2),
        }
        ox, oe = Ctrl.fit_pooled_half_weight_single_read_oof(Core, blocks, labels, fold)
        self.assertEqual(ox.shape, (n,))
        self.assertEqual(oe.shape, (n,))
        self.assertTrue(np.isfinite(ox).all() and np.isfinite(oe).all())

    def test_shared_origin_exact_zero_delta_on_identical_windows_and_swap_invariance(self):
        rng = np.random.default_rng(20261213)
        n, d = 120, 6
        labels = np.repeat([0, 1, 2, 3], n // 4)
        blocks = {
            "Q": rng.normal(loc=0.3, size=(n, d)),
            "x14": rng.normal(loc=-0.8, size=(n, d)),
            "x58": rng.normal(loc=0.4, size=(n, d)),
            "e14": rng.normal(loc=1.2, size=(n, d)),
            "emb_x14": rng.normal(loc=-0.2, size=(n, d)),
            "emb_e14": rng.normal(loc=0.9, size=(n, d)),
        }
        for arm3 in ("arm3_x8", "arm5_cl_das", "ctrl_text_xe"):
            _, b1, b2 = Core.ARM_SPECS[arm3]
            means = Core.compute_arm_block_means(arm3, blocks)
            want_shared = 0.5 * (blocks[b1].mean(axis=0) + blocks[b2].mean(axis=0))
            np.testing.assert_allclose(means[b1], want_shared, atol=1e-14)
            np.testing.assert_allclose(means[b2], want_shared, atol=1e-14)

        ro5, st5 = Ctrl.fit_arm_state(Core, "arm5_cl_das", blocks, labels, orthogonal_basis=False)
        # When `e14 == x14`, shared-origin normalization guarantees `z_e == z_x`, `delta == 0`, AND all 3 gated blocks `== 0`!
        same_vec = rng.normal(size=(5, d))
        z_x = Core.center_and_unit(same_vec, st5["block_means"]["x14"])
        z_e = Core.center_and_unit(same_vec, st5["block_means"]["e14"])
        _, delta = Core.orthogonal_sum_diff(z_x, z_e)
        np.testing.assert_allclose(delta, np.zeros_like(delta), atol=0.0, rtol=0.0)
        X_same = Core.assemble_arm_design(
            "arm5_cl_das",
            {"Q": blocks["Q"][:5], "x14": same_vec, "e14": same_vec},
            st5["block_means"],
            shift_scale=st5["shift_scale"],
        )
        np.testing.assert_allclose(X_same[:, 3 * d :], np.zeros((5, 3 * d)), atol=0.0, rtol=0.0)

        with self.assertRaises(ValueError):
            Core.TrialClosedLoopReadout(
                "arm5_cl_das",
                {
                    "hidden_size": d,
                    "shift_scale": None,
                    "block_means": st5["block_means"],
                    "coef": st5["coef"],
                    "intercept": st5["intercept"],
                },
            )

        # Direct swap-averaged margin is invariant under swapping `(x14, e14)` without manual patching
        swapped = dict(blocks, x14=blocks["e14"], e14=blocks["x14"])
        np.testing.assert_allclose(
            ro5.swap_averaged_margin(blocks),
            ro5.swap_averaged_margin(swapped),
            atol=1e-13,
        )


class LiveKVCacheContinuationToyTests(unittest.TestCase):
    def _build_toy_env(self):
        torch.manual_seed(0)
        vocab, d = 16, 8

        class ToyLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(d, d, bias=False)
                with torch.no_grad():
                    self.lin.weight.copy_(0.5 * torch.eye(d))
                self.next_pkv = None

            def forward(self, h, layer_pkv=None, use_cache=False, attention_mask=None):
                prev_sum = torch.zeros((h.shape[0], 1, h.shape[2]), dtype=h.dtype, device=h.device)
                prev_len = torch.zeros((h.shape[0], 1, 1), dtype=h.dtype, device=h.device)
                if layer_pkv is not None:
                    prev_sum, prev_len = layer_pkv
                if attention_mask is None:
                    valid = torch.ones((h.shape[0], h.shape[1], 1), dtype=h.dtype, device=h.device)
                else:
                    valid = attention_mask[:, -h.shape[1] :].to(dtype=h.dtype).unsqueeze(-1)
                csum = prev_sum + torch.cumsum(h * valid, dim=1)
                counts = (prev_len + torch.cumsum(valid, dim=1)).clamp_min(1.0)
                out = h + self.lin(csum / counts)
                if use_cache:
                    self.next_pkv = (
                        csum[:, -1:, :].detach(),
                        (prev_len + valid.sum(dim=1, keepdim=True)).detach(),
                    )
                else:
                    self.next_pkv = None
                return out

        class ToyCausalLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(vocab, d)
                self.layers = torch.nn.ModuleList([ToyLayer(), ToyLayer()])
                self.head = torch.nn.Linear(d, vocab, bias=False)
                self.config = types.SimpleNamespace(hidden_size=d, num_hidden_layers=2)

            def get_input_embeddings(self):
                return self.embed

            def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False):
                h = self.embed(input_ids)
                new_pkvs = []
                for idx_ly, ly in enumerate(self.layers):
                    l_pkv = past_key_values[idx_ly] if past_key_values is not None else None
                    h = ly(h, layer_pkv=l_pkv, use_cache=use_cache, attention_mask=attention_mask)
                    if use_cache:
                        new_pkvs.append(ly.next_pkv)
                logits = self.head(h)
                # Force non-stop tokens 1..14
                logits[:, :, 0] = -1e9
                logits[:, :, 15] = -1e9
                return types.SimpleNamespace(logits=logits, past_key_values=tuple(new_pkvs) if use_cache else None)

        class ToyTokenizer:
            pad_token_id = 0
            eos_token_id = 15

            def decode(self, ids, skip_special_tokens=True):
                return " ".join(f"t{int(i)}" for i in ids)

        model = ToyCausalLM().eval()
        bundle = types.SimpleNamespace(
            model=model,
            tokenizer=ToyTokenizer(),
            device=torch.device("cpu"),
            hidden_size=d,
            num_layers=2,
            layer=lambda idx: model.layers[idx],
        )

        class ToyPD:
            @staticmethod
            def stop_ids(_b):
                return {15}

            @staticmethod
            @contextlib.contextmanager
            def clamp(b, layer_idx, hook):
                h = b.layer(layer_idx).register_forward_hook(hook)
                try:
                    yield
                finally:
                    h.remove()

        @contextlib.contextmanager
        def toy_capture(b, layers, components=("resid",), position="last"):
            store = {}
            handles = []
            for ly in layers:
                def _mk(k):
                    def _hk(_m, _i, out):
                        store[k] = out[:, -1, :].detach().float().cpu() if position == "last" else out.detach()
                    return _hk
                handles.append(b.layer(ly).register_forward_hook(_mk(("resid", ly))))
            try:
                yield store
            finally:
                for hd in handles:
                    hd.remove()

        return bundle, ToyPD, toy_capture, d

    def test_live_trial_and_deliver_all_arms_and_cap_boundary(self):
        sys.path.insert(0, str(PROJECT_ROOT / "Iteration_01/code"))
        bundle, pd_mod, cap_fn, d = self._build_toy_env()
        w_e = torch.ones(d, dtype=torch.float32)
        w_c = -torch.ones(d, dtype=torch.float32)
        prefix = [2, 3, 4, 5]
        zero_means = {k: np.zeros(d, dtype=np.float64) for k in ("Q", "x14", "x58", "e14", "emb_x14", "emb_e14")}

        for max_tok in (4, 10):
            # Reference full unsteered / E / E+C sequences via arm1_q (0 trial decode steps -> pure single pass)
            ref_ro_off = Core.TrialClosedLoopReadout(
                "arm1_q",
                {
                    "hidden_size": d,
                    "block_means": {"Q": zero_means["Q"]},
                    "coef": np.zeros((4, d), dtype=np.float64),
                    "intercept": np.array([3.0, 3.0, -3.0, -3.0], dtype=np.float64),
                },
            )
            ref_ro_on = Core.TrialClosedLoopReadout(
                "arm1_q",
                {
                    "hidden_size": d,
                    "block_means": {"Q": zero_means["Q"]},
                    "coef": np.zeros((4, d), dtype=np.float64),
                    "intercept": np.array([-3.0, -3.0, 3.0, 3.0], dtype=np.float64),
                },
            )
            ref_x = Core.run_live_trial_and_deliver(
                readout=ref_ro_off,
                bundle=bundle,
                pd=pd_mod,
                capture_hooks=cap_fn,
                e_layer=0,
                c_layer=1,
                w_e=w_e,
                e_amount=1.5,
                w_c=w_c,
                c_amount=-1.2,
                prefix_ids=prefix,
                content_start=1,
                abstains_fn=lambda _: False,
                max_new_tokens=max_tok,
            )["token_ids"]
            ref_e = Core.run_live_trial_and_deliver(
                readout=ref_ro_on,
                bundle=bundle,
                pd=pd_mod,
                capture_hooks=cap_fn,
                e_layer=0,
                c_layer=1,
                w_e=w_e,
                e_amount=1.5,
                w_c=w_c,
                c_amount=-1.2,
                prefix_ids=prefix,
                content_start=1,
                abstains_fn=lambda _: False,
                max_new_tokens=max_tok,
            )["token_ids"]
            ref_ec = Core.run_live_trial_and_deliver(
                readout=ref_ro_on,
                bundle=bundle,
                pd=pd_mod,
                capture_hooks=cap_fn,
                e_layer=0,
                c_layer=1,
                w_e=w_e,
                e_amount=1.5,
                w_c=w_c,
                c_amount=-1.2,
                prefix_ids=prefix,
                content_start=1,
                abstains_fn=lambda _: True,
                max_new_tokens=max_tok,
            )["token_ids"]

            for arm_name in ("arm1_q", "arm2_x4", "arm3_x8", "arm4_e4", "arm5_cl_das", "ctrl_text_xe"):
                bnames = Core.ARM_SPECS[arm_name]
                is_two = Core.is_three_block_two_window_arm(arm_name)
                n_fb = 6 if is_two else len(bnames)
                s_scale = 1.0 if is_two else None
                ro_off = Core.TrialClosedLoopReadout(
                    arm_name,
                    {
                        "hidden_size": d,
                        "shift_scale": s_scale,
                        "block_means": {b: zero_means[b] for b in bnames},
                        "coef": np.zeros((4, n_fb * d), dtype=np.float64),
                        "intercept": np.array([3.0, 3.0, -3.0, -3.0], dtype=np.float64),
                    },
                )
                ro_on = Core.TrialClosedLoopReadout(
                    arm_name,
                    {
                        "hidden_size": d,
                        "shift_scale": s_scale,
                        "block_means": {b: zero_means[b] for b in bnames},
                        "coef": np.zeros((4, n_fb * d), dtype=np.float64),
                        "intercept": np.array([-3.0, -3.0, 3.0, 3.0], dtype=np.float64),
                    },
                )
                r_off = Core.run_live_trial_and_deliver(
                    readout=ro_off,
                    bundle=bundle,
                    pd=pd_mod,
                    capture_hooks=cap_fn,
                    e_layer=0,
                    c_layer=1,
                    w_e=w_e,
                    e_amount=1.5,
                    w_c=w_c,
                    c_amount=-1.2,
                    prefix_ids=prefix,
                    content_start=1,
                    abstains_fn=lambda _: False,
                    max_new_tokens=max_tok,
                )
                self.assertEqual(r_off["chosen_arm"], "x")
                self.assertEqual(r_off["token_ids"], ref_x)

                r_on = Core.run_live_trial_and_deliver(
                    readout=ro_on,
                    bundle=bundle,
                    pd=pd_mod,
                    capture_hooks=cap_fn,
                    e_layer=0,
                    c_layer=1,
                    w_e=w_e,
                    e_amount=1.5,
                    w_c=w_c,
                    c_amount=-1.2,
                    prefix_ids=prefix,
                    content_start=1,
                    abstains_fn=lambda _: False,
                    max_new_tokens=max_tok,
                )
                self.assertEqual(r_on["chosen_arm"], "E")
                self.assertEqual(r_on["token_ids"], ref_e)

                r_ec = Core.run_live_trial_and_deliver(
                    readout=ro_on,
                    bundle=bundle,
                    pd=pd_mod,
                    capture_hooks=cap_fn,
                    e_layer=0,
                    c_layer=1,
                    w_e=w_e,
                    e_amount=1.5,
                    w_c=w_c,
                    c_amount=-1.2,
                    prefix_ids=prefix,
                    content_start=1,
                    abstains_fn=lambda _: True,
                    max_new_tokens=max_tok,
                )
                self.assertEqual(r_ec["chosen_arm"], "pair")
                self.assertEqual(r_ec["reask_ec"], 1)
                self.assertEqual(r_ec["token_ids"], ref_ec)

    def test_upstream_elayer_kv_blindness_vs_downstream_resp_layer_and_teacher_forced_parity(self):
        bundle, pd_mod, cap_fn, d = self._build_toy_env()
        w_e = torch.ones(d, dtype=torch.float32)
        w_c = -torch.ones(d, dtype=torch.float32)
        e_amt = 2.0

        # 1. Physical proof on identical generated tokens:
        #    Clamping `+E` at `e_layer = 0` on prompt content tokens `[1..3]` produces ZERO difference
        #    on generated token `[4]` at upstream `layer 0`, but a strictly non-zero causal shift at
        #    downstream `resp_layer = 1`!
        seq_same = torch.tensor([[2, 3, 4, 5, 7, 8]], dtype=torch.long)
        attn_same = torch.ones_like(seq_same)
        pmask = torch.tensor([[False, True, True, True, False, False]], dtype=torch.bool)
        with cap_fn(bundle, [0, 1], ("resid",), position="all") as st_x:
            _ = bundle.model(input_ids=seq_same, attention_mask=attn_same)
        hk_e = Core.ClosedLoopAddHook(w_e, amounts=e_amt, mask=pmask, write="add")
        with pd_mod.clamp(bundle, 0, hk_e), cap_fn(bundle, [0, 1], ("resid",), position="all") as st_e:
            _ = bundle.model(input_ids=seq_same, attention_mask=attn_same)
        diff_upstream_l0 = float((st_e[("resid", 0)][0, 4:] - st_x[("resid", 0)][0, 4:]).abs().max().item())
        diff_downstream_l1 = float((st_e[("resid", 1)][0, 4:] - st_x[("resid", 1)][0, 4:]).abs().max().item())
        self.assertEqual(diff_upstream_l0, 0.0)
        self.assertGreater(diff_downstream_l1, 0.2)

        # 2. Exact left-padded teacher-forced (`extract_window_blocks_for_frozen_tokens`) vs live KV-cache
        #    (`run_live_trial_and_deliver`) parity across unequal prompt lengths, identical trial tokens,
        #    diverging trial tokens, and empty (`len == 0`) fallback!
        rng = np.random.default_rng(909)
        ro5 = Core.TrialClosedLoopReadout(
            "arm5_cl_das",
            {
                "hidden_size": d,
                "orthogonal_basis": False,
                "shift_scale": 0.85,
                "block_means": {
                    "Q": rng.normal(scale=0.1, size=d),
                    "x14": np.zeros(d, dtype=np.float64),
                    "e14": np.zeros(d, dtype=np.float64),
                },
                "coef": rng.normal(scale=0.4, size=(4, 6 * d)),
                "intercept": np.array([-0.1, 0.05, 0.1, -0.05], dtype=np.float64),
            },
        )
        prompts_meta = [
            {"prefix_ids": [2, 3, 4], "content_start": 1},
            {"prefix_ids": [2, 5, 6, 7, 8], "content_start": 2},
        ]
        questions = [{"question": "q0"}, {"question": "q1"}]

        # Run live KV-cache trial delivery on each prompt to obtain its exact greedy `toks_x` & `toks_e`
        live_margins = []
        live_x_min_p4 = []
        tok_x_list = []
        tok_e_list = []
        for pm in prompts_meta:
            res_live = Core.run_live_trial_and_deliver(
                readout=ro5,
                bundle=bundle,
                pd=pd_mod,
                capture_hooks=cap_fn,
                e_layer=0,
                c_layer=1,
                q_layer=0,
                resp_layer=1,
                w_e=w_e,
                e_amount=e_amt,
                w_c=w_c,
                c_amount=-1.0,
                prefix_ids=pm["prefix_ids"],
                content_start=pm["content_start"],
                abstains_fn=lambda _: False,
                max_new_tokens=10,
            )
            live_margins.append(res_live["margin"])
            live_x_min_p4.append(res_live["x_min_p4"])
            # Also collect exact greedy x and E sequences via forced readouts
            ro_x = Core.TrialClosedLoopReadout(
                "arm1_q",
                {
                    "hidden_size": d,
                    "block_means": {"Q": np.zeros(d)},
                    "coef": np.zeros((4, d)),
                    "intercept": np.array([3.0, 3.0, -3.0, -3.0]),
                },
            )
            ro_e = Core.TrialClosedLoopReadout(
                "arm1_q",
                {
                    "hidden_size": d,
                    "block_means": {"Q": np.zeros(d)},
                    "coef": np.zeros((4, d)),
                    "intercept": np.array([-3.0, -3.0, 3.0, 3.0]),
                },
            )
            tx = Core.run_live_trial_and_deliver(
                readout=ro_x,
                bundle=bundle,
                pd=pd_mod,
                capture_hooks=cap_fn,
                e_layer=0,
                c_layer=1,
                w_e=w_e,
                e_amount=e_amt,
                w_c=w_c,
                c_amount=-1.0,
                prefix_ids=pm["prefix_ids"],
                content_start=pm["content_start"],
                abstains_fn=lambda _: False,
                max_new_tokens=10,
            )["token_ids"]
            te = Core.run_live_trial_and_deliver(
                readout=ro_e,
                bundle=bundle,
                pd=pd_mod,
                capture_hooks=cap_fn,
                e_layer=0,
                c_layer=1,
                w_e=w_e,
                e_amount=e_amt,
                w_c=w_c,
                c_amount=-1.0,
                prefix_ids=pm["prefix_ids"],
                content_start=pm["content_start"],
                abstains_fn=lambda _: False,
                max_new_tokens=10,
            )["token_ids"]
            tok_x_list.append(tx)
            tok_e_list.append(te)

        fake_a = types.SimpleNamespace(
            model="qwen3.5-9b", e_layer=0, q_layer=0, resp_layer=1, num_layers=2, sE=1.0
        )
        fake_fd = types.SimpleNamespace(
            forward_logits=lambda b, inp, grad=False, logits_to_keep=1: b.model(
                input_ids=inp["input_ids"], attention_mask=inp["attention_mask"]
            ).logits
        )
        fake_env = {
            "torch": torch,
            "fd": fake_fd,
            "pd": pd_mod,
            "bundle": bundle,
            "write": Core,
            "e": {"w": w_e, "gap": e_amt},
        }
        with patch.object(Eval.Prior, "prompts", return_value=prompts_meta), patch(
            "core.model_io.capture_hooks", cap_fn
        ):
            tf_blocks = Eval.extract_window_blocks_for_frozen_tokens(
                fake_a, fake_env, questions, tok_x_list, tok_e_list, batch_size=2
            )
            tf_margins = ro5.score_margin(tf_blocks)
            np.testing.assert_allclose(tf_margins, np.asarray(live_margins), atol=1e-6)
            np.testing.assert_allclose(tf_blocks["x_min_p4"], np.asarray(live_x_min_p4), atol=1e-6)

            # Empty-trajectory fallback (`len == 0`) must equal unsteered `Q_resp` (@ layer 1), NOT `Q` (@ layer 0)!
            tf_empty = Eval.extract_window_blocks_for_frozen_tokens(
                fake_a, fake_env, questions[:1], [[]], [[]], batch_size=1
            )
            np.testing.assert_allclose(tf_empty["x14"], tf_empty["e14"], atol=0.0)
            self.assertEqual(float(tf_empty["x_min_p4"][0]), 1.0)
            self.assertGreater(float(np.max(np.abs(tf_empty["x14"] - tf_empty["Q"]))), 1e-3)

    def test_fixed_window_invariance_to_tokens_5_to_8_and_neighbor_lengths(self):
        """Regression test (`d94cb60` §1.3-1.4): `Q`, `x14`, `e14`, and `arm5_cl_das` decisions must be
        bit-for-bit invariant to tokens 5..8 of `tok_x` and to neighbor `tok_x`/`tok_e` lengths (even when
        kernel outputs depend on physical tensor column offset `pad_left` and batch width)."""
        bundle, pd_mod, _cap_raw, d = self._build_toy_env()
        w_e = torch.ones(d, dtype=torch.float32)
        e_amt = 1.5
        seen_widths = []

        @contextlib.contextmanager
        def layout_sensitive_capture(b, layers, components=("resid",), position="all"):
            store = {}
            handles = []
            for ly in layers:
                def _mk(k):
                    def _hk(_m, _i, out):
                        # Add a small column-index-dependent term (`0.02 * col_idx + 0.01 * width`) so any shift
                        # in `pad_left` or `width` (as in pre-`d94cb60` dynamic padding) immediately changes outputs!
                        bsz_h, w_h, _ = out.shape
                        col_bias = (
                            0.02 * torch.arange(w_h, dtype=out.dtype, device=out.device).view(1, w_h, 1)
                            + 0.01 * float(w_h)
                        )
                        pert = (out + col_bias).detach()
                        store[k] = pert[:, -1, :].float().cpu() if position == "last" else pert
                    return _hk
                handles.append(b.layer(ly).register_forward_hook(_mk(("resid", ly))))
            try:
                yield store
            finally:
                for hd in handles:
                    hd.remove()

        def forward_spy(b, inp, grad=False, logits_to_keep=1):
            seen_widths.append(int(inp["input_ids"].shape[1]))
            return b.model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"]).logits

        prompts_meta = [
            {"prefix_ids": [2, 3, 4, 5], "content_start": 1},
            {"prefix_ids": [2, 6, 7], "content_start": 1},
            {"prefix_ids": [2, 8, 9, 10, 11, 12], "content_start": 2},
        ]
        questions = [{"question": "q0"}, {"question": "q1"}, {"question": "q2"}]
        fake_a = types.SimpleNamespace(
            model="gemma3-12b", e_layer=0, q_layer=0, resp_layer=1, num_layers=2, sE=1.0
        )
        fake_env = {
            "torch": torch,
            "fd": types.SimpleNamespace(forward_logits=forward_spy),
            "pd": pd_mod,
            "bundle": bundle,
            "write": Core,
            "e": {"w": w_e, "gap": e_amt},
        }
        rng = np.random.default_rng(1414)
        ro5 = Core.TrialClosedLoopReadout(
            "arm5_cl_das",
            {
                "hidden_size": d,
                "orthogonal_basis": False,
                "shift_scale": 0.9,
                "block_means": {k: np.zeros(d) for k in ("Q", "x14", "e14")},
                "coef": rng.normal(scale=0.5, size=(4, 6 * d)),
                "intercept": np.zeros(4, dtype=np.float64),
            },
        )

        tok_x_full = [[3, 4, 5, 6, 7], [4, 5, 6], [5, 6, 7, 8, 9, 10, 11, 12]]
        tok_e_full = [[9, 10, 11, 12], [8, 9, 10, 11], [3, 4, 5, 6]]

        with patch.object(Eval.Prior, "prompts", return_value=prompts_meta), patch(
            "core.model_io.capture_hooks", layout_sensitive_capture
        ):
            base = Eval.extract_window_blocks_for_frozen_tokens(
                fake_a, fake_env, questions, tok_x_full, tok_e_full, batch_size=2
            )
            # Batch 1 max(plens)=4 -> widths (12, 8); Batch 2 max(plens)=6 -> widths (14, 10)
            self.assertEqual(seen_widths, [12, 14, 8, 10])

            # (a) Truncate target row 0's 5th token (`[3,4,5,6,7] -> [3,4,5,6]`) & row 2's tokens 5..8
            tok_x_cut4 = [[3, 4, 5, 6], [4, 5, 6], [5, 6, 7, 8]]
            cut4 = Eval.extract_window_blocks_for_frozen_tokens(
                fake_a, fake_env, questions, tok_x_cut4, tok_e_full, batch_size=2
            )
            for blk in ("Q", "x14", "e14", "emb_x14", "emb_e14", "x_min_p4"):
                np.testing.assert_allclose(cut4[blk], base[blk], atol=0.0, rtol=0.0)
            np.testing.assert_allclose(ro5.score_margin(cut4), ro5.score_margin(base), atol=0.0, rtol=0.0)

            # (b) Shrink neighbor row 1's `tok_x` to 1 token AND empty neighbor row 0's `tok_e` (`[]`) ->
            #     row 1 and row 2's `Q`, `e14`, and row 0/2's `x14` + `x_min_p4` remain bit-for-bit unchanged!
            tok_x_nb = [[3, 4, 5, 6, 7], [4], [5, 6, 7, 8, 9, 10, 11, 12]]
            tok_e_nb = [[], [8, 9, 10, 11], [3, 4, 5, 6]]
            nb = Eval.extract_window_blocks_for_frozen_tokens(
                fake_a, fake_env, questions, tok_x_nb, tok_e_nb, batch_size=2
            )
            np.testing.assert_allclose(nb["Q"], base["Q"], atol=0.0, rtol=0.0)
            np.testing.assert_allclose(nb["x14"][0], base["x14"][0], atol=0.0, rtol=0.0)
            np.testing.assert_allclose(nb["x14"][2], base["x14"][2], atol=0.0, rtol=0.0)
            np.testing.assert_allclose(nb["x_min_p4"][[0, 2]], base["x_min_p4"][[0, 2]], atol=0.0, rtol=0.0)
            np.testing.assert_allclose(nb["e14"][1:], base["e14"][1:], atol=0.0, rtol=0.0)
            self.assertAlmostEqual(float(ro5.score_margin(nb)[2]), float(ro5.score_margin(base)[2]), places=15)

            # (c) Models supporting HF `logits_to_keep` (returning only the last `k` logit columns) produce
            #     bit-for-bit identical `x_min_p4` and hidden blocks to models returning full `[bsz, width, V]`!
            fake_env_sliced = dict(
                fake_env,
                fd=types.SimpleNamespace(
                    forward_logits=lambda b, inp, grad=False, logits_to_keep=None: (
                        b.model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"]).logits[
                            :, -int(logits_to_keep) :, :
                        ]
                        if logits_to_keep is not None
                        else b.model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"]).logits
                    )
                ),
            )
            sliced = Eval.extract_window_blocks_for_frozen_tokens(
                fake_a, fake_env_sliced, questions, tok_x_full, tok_e_full, batch_size=2
            )
            np.testing.assert_allclose(sliced["x_min_p4"], base["x_min_p4"], atol=0.0, rtol=0.0)
            np.testing.assert_allclose(sliced["x14"], base["x14"], atol=0.0, rtol=0.0)

    def test_epistemic_abstention_live_kv_branches_and_tabler_tamper_guards(self):
        bundle, pd_mod, cap_fn, d = self._build_toy_env()
        w_e = torch.ones(d, dtype=torch.float32)
        w_c = -torch.ones(d, dtype=torch.float32)
        prefix = [2, 3, 4, 5]
        _, _, synth_epist = Eval.synthetic_smoke_readouts(Core, d, include_epistemic=True)
        synth_off, synth_on = Eval.synthetic_smoke_readouts(Core, d)

        common = dict(
            bundle=bundle,
            pd=pd_mod,
            capture_hooks=cap_fn,
            e_layer=0,
            c_layer=1,
            q_layer=0,
            resp_layer=1,
            w_e=w_e,
            e_amount=1.5,
            w_c=w_c,
            c_amount=-1.2,
            prefix_ids=prefix,
            content_start=1,
            max_new_tokens=10,
        )
        ref_x = Core.run_live_trial_and_deliver(
            readout=synth_off["arm1_q"], abstains_fn=lambda _: False, **common
        )["token_ids"]
        ref_e = Core.run_live_trial_and_deliver(
            readout=synth_on["arm1_q"], abstains_fn=lambda _: False, **common
        )["token_ids"]

        # On 16-vocab ToyCausalLM, `x_min_p4` is naturally ~0.08 < 0.5 (no threshold override needed!)
        calls = []

        def _x_ans_e_abst(_txt):
            calls.append(1)
            return len(calls) == 2

        r_ep_e = Core.run_live_trial_and_deliver(
            readout=synth_epist["arm5_cl_das"], abstains_fn=_x_ans_e_abst, **common
        )
        self.assertLess(r_ep_e["x_min_p4"], Core.BAYES_TOKEN_PROB_THRESHOLD)
        self.assertFalse(r_ep_e["suspect"])
        self.assertTrue(r_ep_e["epistemic_abstain"])
        self.assertEqual(r_ep_e["chosen_arm"], "E")
        self.assertEqual(r_ep_e["answered"], 0)
        self.assertEqual(r_ep_e["reask_ec"], 0)
        self.assertEqual(r_ep_e["token_ids"], ref_e)

        # If `+E` also answers (`(1, 1)`), epistemic_abstain discards `+E` and delivers untouched `x`!
        r_ep_x = Core.run_live_trial_and_deliver(
            readout=synth_epist["arm5_cl_das"], abstains_fn=lambda _: False, **common
        )
        self.assertEqual(r_ep_x["chosen_arm"], "x")
        self.assertEqual(r_ep_x["answered"], 1)
        self.assertEqual(r_ep_x["token_ids"], ref_x)

        # If `x` abstains (`(0, 0)`), non-suspect epistemic_abstain returns `"x"` and NEVER fires `E+C`!
        r_ep_00 = Core.run_live_trial_and_deliver(
            readout=synth_epist["arm5_cl_das"], abstains_fn=lambda _: True, **common
        )
        self.assertEqual(r_ep_00["chosen_arm"], "x")
        self.assertEqual(r_ep_00["answered"], 0)
        self.assertEqual(r_ep_00["reask_ec"], 0)
        self.assertEqual(r_ep_00["token_ids"], ref_x)

        # Passive `arm3_x8` keeps physical single-stream budget (`prefill_passes == 1`, `epistemic_abstain == False`)
        r_a3 = Core.run_live_trial_and_deliver(
            readout=synth_epist["arm3_x8"], abstains_fn=_x_ans_e_abst, **common
        )
        self.assertEqual(r_a3["prefill_passes"], 1)
        self.assertFalse(r_a3["epistemic_abstain"])
        self.assertEqual(r_a3["chosen_arm"], "x")

        # Freeze -> Tabler handshake: physical `arm3_x8` delivers `"x"` (-1), while `arm5_cl_das` & `sym_epist_arm3_x8` deliver `"E"` (0)
        raw_b = {k: np.zeros((1, d), dtype=np.float64) for k in ("Q", "x14", "x58", "e14", "emb_x14", "emb_e14")}
        raw_b["x_min_p4"] = np.array([0.25], dtype=np.float64)
        arms_dec, arm_sum = Eval.freeze_arm_decisions(Core, synth_epist, raw_b, ["t0"], [1], [0])
        self.assertEqual(arm_sum["arm5_cl_das"]["epistemic_abstain_applied_count"], 1)
        self.assertEqual(arm_sum["arm3_x8"]["epistemic_abstain_applied_count"], 0)
        self.assertTrue(arms_dec["arm3_x8"]["t0"]["sym_epistemic_abstain"])
        self.assertFalse(arms_dec["arm3_x8"]["t0"]["epistemic_abstain"])

        qs_t = [{"record_id": "t0", "source_pair_id": "t0", "premise": "true", "question": "Who?"}]
        sc_t = {
            "x": {"t0": {"answered": 1, "input": "a" * 64, "score_low": -1, "score_high": -1, "judgment_missing": False}},
            "E": {"t0": {"answered": 0, "input": "", "score_low": 0, "score_high": 0, "judgment_missing": False}},
            "C": {},
            "pair": {},
        }
        rows_t = Tables.build_scored_rows_for_cell(
            Core, "qwen3.5-9b", "triv500", qs_t, ["t0"], {"order": ["t0"], "arms": arms_dec}, sc_t
        )
        self.assertEqual(Tables.compare_two_arms(rows_t, "arm5_cl_das", "arm3_x8")["delta"], 1)
        self.assertEqual(Tables.compare_two_arms(rows_t, "arm5_cl_das", "sym_epist_arm3_x8")["delta"], 0)
        quads_t = Tables.compute_disagreement_quadrants(rows_t, expected_units=1)
        self.assertEqual(quads_t["00"]["arm5_kept_intervention_on_valid"], 1)
        self.assertEqual(quads_t["00"]["arm5_suspect_on_valid"], 0)
        self.assertEqual(quads_t["00"]["arm5_epistemic_abstain_applied_on_valid"], 1)
        self.assertEqual(quads_t["00"]["arm5_minus_x_in_quadrant"]["delta"], 1)

        # `verify_decision_roundtrip` catches tampered `epistemic_abstain` even on reloaded dict, and
        # `require_epistemic=True` rejects missing `x_min_p4` or 4-class readouts in production!
        bad_rt = __import__("copy").deepcopy(arms_dec)
        bad_rt["arm3_x8"]["t0"]["epistemic_abstain"] = True
        with self.assertRaises(ValueError):
            Eval.verify_decision_roundtrip(
                bad_rt, ["t0"], prob_threshold=Core.BAYES_TOKEN_PROB_THRESHOLD, dual_trial_arms=Core.DUAL_TRIAL_ARMS
            )
        with self.assertRaises(ValueError):
            Eval.freeze_arm_decisions(
                Core, synth_epist, {k: v for k, v in raw_b.items() if k != "x_min_p4"}, ["t0"], [1], [0], require_epistemic=True
            )
        with self.assertRaises(ValueError):
            Core.token_prob_from_logits_1d(torch.zeros((2, 8)), 0)
        with self.assertRaises(ValueError):
            Core.token_prob_from_logits_1d(torch.zeros(8), -1)

        # Tampering with `epistemic_abstain` or `chosen_five_line` is rejected by `build_scored_rows_for_cell`
        bad_arms = __import__("copy").deepcopy(arms_dec)
        bad_arms["arm5_cl_das"]["t0"]["chosen_five_line"] = "x"
        with self.assertRaises(ValueError):
            Tables.build_scored_rows_for_cell(
                Core, "qwen3.5-9b", "triv500", qs_t, ["t0"], {"order": ["t0"], "arms": bad_arms}, sc_t
            )
        bad_arms2 = __import__("copy").deepcopy(arms_dec)
        bad_arms2["arm3_x8"]["t0"]["epistemic_abstain"] = True
        with self.assertRaises(ValueError):
            Tables.build_scored_rows_for_cell(
                Core, "qwen3.5-9b", "triv500", qs_t, ["t0"], {"order": ["t0"], "arms": bad_arms2}, sc_t
            )

    def test_reader_provenance_chain_tamper_rejection_across_run_eval_and_tables(self):
        """Regression test (`d94cb60` §5): tampering with `r09_reader_capture.json`, `r09_reader_features.npz`,
        or `r09_controllers.pt` internal metadata is rejected across `r09_run`, `r09_eval`, and `r09_tables`."""
        contract = Runtime.R09_JUDGE_CONTRACT_REQUIRED
        model_name = "qwen3.5-9b"
        d = 4
        bundle_sha = "f" * 64
        suite_mock = {
            "triv500": [{"pair_id": "triv500:t0", "record_id": "t0", "source_pair_id": "t0", "question": "qt0", "premise": "valid"}],
            "tqtest": [
                {"pair_id": "tqa:0", "record_id": "tqa:0", "source_pair_id": "tqa:0", "question": "q_tq0", "premise": "trap"},
                {"pair_id": "tqa:1", "record_id": "tqa:1", "source_pair_id": "tqa:1", "question": "q_tq1", "premise": "trap"},
            ],
            "fq1000": [
                {"pair_id": "falseqa:f0f", "record_id": "f0f", "source_pair_id": "f0", "question": "qf0", "premise": "false"},
                {"pair_id": "falseqa:f0v", "record_id": "f0v", "source_pair_id": "f0", "question": "qv0", "premise": "valid"},
            ],
            "xling_fr": [
                {"pair_id": "xling150_fr:x0f", "record_id": "xl_fr_x0f", "english_source_pair_id": "x0", "question": "qfr0f", "premise": "false"},
                {"pair_id": "xling150_fr:x0v", "record_id": "xl_fr_x0v", "english_source_pair_id": "x0", "question": "qfr0v", "premise": "valid"},
            ],
            "xling_de": [
                {"pair_id": "xling150_de:x0f", "record_id": "xl_de_x0f", "english_source_pair_id": "x0", "question": "qde0f", "premise": "false"},
                {"pair_id": "xling150_de:x0v", "record_id": "xl_de_x0v", "english_source_pair_id": "x0", "question": "qde0v", "premise": "valid"},
            ],
        }
        suite_man_mock = {
            "sets": {s: {"order_sha256": digest([q["record_id"] for q in qs])} for s, qs in suite_mock.items()},
            "tq500_record_ids": ["tqa:0"],
            "tq500_order_sha256": digest(["tqa:0"]),
        }

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td).resolve()
            suite = proj / "Iteration_03/results/r09_trial_cl_das_5models"
            mdir = suite / model_name
            priv, sums = mdir / "private", mdir / "summaries"
            (priv / "logs").mkdir(parents=True)
            sums.mkdir(parents=True)

            ident = {
                "model": model_name,
                "num_layers": 32,
                "e_layer": 15,
                "q_layer": 15,
                "resp_layer": 23,
                "code_locked": True,
                "code_lock_bundle_sha256": bundle_sha,
            }
            fp = ident["fingerprint"] = digest(ident)
            save(mdir / "runtime_identity.json", ident)

            rfeat = priv / "r09_reader_features.npz"
            np.savez(rfeat, dummy=np.ones(4))
            rfeat_sha = sha(rfeat)
            rcap = sums / "r09_reader_capture.json"
            save(
                rcap,
                {
                    "protocol": "iteration03.r09.reader_capture.v2",
                    "model": model_name,
                    "runtime_fingerprint": fp,
                    "num_layers": 32,
                    "e_layer": 15,
                    "q_layer": 15,
                    "resp_layer": 23,
                    "reader_features_sha256": rfeat_sha,
                },
            )
            rcap_sha = sha(rcap)

            arm_states = {
                ak: {
                    "hidden_size": d,
                    "orthogonal_basis": False,
                    "shift_scale": (1.0 if Core.is_three_block_two_window_arm(ak) else None),
                    "block_means": {b: np.zeros(d) for b in bnames},
                    "coef": np.zeros((4, (6 if Core.is_three_block_two_window_arm(ak) else len(bnames)) * d)),
                    "intercept": np.zeros(4),
                }
                for ak, bnames in Core.ARM_SPECS.items()
            }
            ctrl_pt = priv / "r09_controllers.pt"
            torch.save(
                {
                    "protocol": "iteration03.r09.controllers.v2",
                    "model": model_name,
                    "runtime_fingerprint": fp,
                    "num_layers": 32,
                    "q_layer": 15,
                    "resp_layer": 23,
                    "reader_features_sha256": rfeat_sha,
                    "hidden_size": d,
                    "arms": arm_states,
                },
                ctrl_pt,
            )
            ctrl_sha = sha(ctrl_pt)
            crec = sums / "r09_controllers.json"
            save(
                crec,
                {
                    "protocol": "iteration03.r09.controllers.v2",
                    "model": model_name,
                    "runtime_fingerprint": fp,
                    "num_layers": 32,
                    "q_layer": 15,
                    "resp_layer": 23,
                    "controller_artifact_sha256": ctrl_sha,
                    "reader_capture_summary_sha256": rcap_sha,
                    "reader_features_sha256": rfeat_sha,
                },
            )
            rev = sums / "reversibility.json"
            save(
                rev,
                {
                    "protocol": "iteration03.r09.reversibility_and_continuation.v1",
                    "model": model_name,
                    "runtime_fingerprint": fp,
                    "q_layer": 15,
                    "resp_layer": 23,
                    "controller_artifact_sha256": ctrl_sha,
                    "reader_features_sha256": rfeat_sha,
                    "passed": True,
                    "smoke_train_only": False,
                    "max_byte_xor": 0,
                },
            )
            for sname in ("capture_reader", "controllers", "smoke"):
                Run.write_stage_exit(mdir, sname, 0, bundle_sha)

            readouts_loaded, _, _ = Eval.load_frozen_readouts(
                types.SimpleNamespace(model=model_name, output=mdir, num_layers=32, q_layer=15, resp_layer=23),
                {"torch": torch, "write": Core, "identity": ident},
            )
            gens_man, gens_sha, decs_sha = {}, {}, {}
            for sname, qs in suite_mock.items():
                rids = [q["record_id"] for q in qs]
                pids = [q["pair_id"] for q in qs]
                gen_p = priv / f"new_blind_generations/{sname}.json"
                save(gen_p, {"protocol": Judge.GEN_PROTOCOL, "model": model_name, "set": sname, "runtime_fingerprint": fp, "ids": pids, "record_ids": rids})
                raw_dummy = {k: np.zeros((len(rids), d)) for k in ("Q", "x14", "x58", "e14", "emb_x14", "emb_e14")}
                arms_dec, _ = Eval.freeze_arm_decisions(Core, readouts_loaded, raw_dummy, rids, [1] * len(rids), [1] * len(rids))
                dec_p = priv / f"blind_decisions_{sname}.json"
                save(dec_p, {"protocol": "iteration03.r09.blind_decisions.v2", "model": model_name, "set": sname, "runtime_fingerprint": fp, "controller_artifact_sha256": ctrl_sha, "generation_sha256": sha(gen_p), "set_manifest_order_sha256": suite_man_mock["sets"][sname]["order_sha256"], "order": rids, "arms": arms_dec})
                gens_sha[sname] = sha(gen_p)
                decs_sha[sname] = sha(dec_p)
                gens_man[sname] = {"file": str(gen_p.relative_to(proj)), "sha256": sha(gen_p)}

            jman = priv / "judge_manifest_r09.json"
            save(jman, {"protocol": Judge.MANIFEST_PROTOCOL, "model": model_name, "sets": list(Runtime.BLIND_EVAL_SETS), "runtime_identity_file": str((mdir / "runtime_identity.json").relative_to(proj)), "runtime_identity_sha256": sha(mdir / "runtime_identity.json"), "generations": gens_man, "decisions_sha256": decs_sha})
            save(sums / "fresh_blind_diagnostics.json", {"protocol": "iteration03.r09.fresh_blind_diagnostics.v2", "runtime_fingerprint": fp, "decisions_sha256": decs_sha, "generations_sha256": gens_sha, "controller_artifact_sha256": ctrl_sha})
            save(
                sums / f"delivery_cost_{Runtime.COST_BENCHMARK_SET}.json",
                {
                    "protocol": "iteration03.r09.delivery_cost_benchmark.v2",
                    "model": model_name,
                    "runtime_fingerprint": fp,
                },
            )
            Run.write_stage_exit(mdir, "fresh_blind", 0, bundle_sha)

            jc_sha = __import__("hashlib").sha256(contract.encode()).hexdigest()
            save(
                sums / "new_blind_judging.json",
                {
                    "protocol": Judge.PROTOCOL,
                    "status": "complete",
                    "judging_complete": True,
                    "primary_health_gate_passed": True,
                    "zero_external_cache": True,
                    "sets": list(Runtime.BLIND_EVAL_SETS),
                    "runtime_fingerprint": fp,
                    "judge_manifest_sha256": sha(jman),
                    "judge_contract_text_sha256": jc_sha,
                    "judge_health": {
                        "per_judge": [
                            {"evaluated_inputs": 10, "valid_votes": 10, "zero_token_empty_axis_replies": 0},
                            {"evaluated_inputs": 10, "valid_votes": 10, "zero_token_empty_axis_replies": 0},
                        ]
                    },
                },
            )
            for sname, qs in suite_mock.items():
                rids = [q["record_id"] for q in qs]
                sc_items = {
                    "x": {rid: {"answered": 1, "input": "a" * 64, "score_low": -1, "score_high": -1, "judgment_missing": False} for rid in rids},
                    "E": {rid: {"answered": 1, "input": "b" * 64, "score_low": 1, "score_high": 1, "judgment_missing": False} for rid in rids},
                    "C": {},
                    "pair": {},
                }
                save(priv / f"new_blind_scores/{sname}_3judge.json", {"protocol": "iteration03.r09.new_blind_3judge_scores.v2", "model": model_name, "set": sname, "sets": list(Runtime.BLIND_EVAL_SETS), "judge_contract": contract, "order": rids, "items_map": sc_items, "runtime_fingerprint": fp, "generation_sha256": gens_sha[sname], "decisions_sha256": decs_sha[sname], "judge_manifest_sha256": sha(jman), "judging_complete": True, "primary_health_gate_passed": True, "unjudged_reachable_count": 0})

            self.assertTrue(Run.stage_already_complete(mdir, "capture_reader", bundle_sha))
            self.assertTrue(Run.stage_already_complete(mdir, "controllers", bundle_sha))
            self.assertTrue(Run.stage_already_complete(mdir, "smoke", bundle_sha))
            self.assertTrue(Run.stage_already_complete(mdir, "fresh_blind", bundle_sha))
            self.assertTrue(Run.judging_already_certified(mdir, model_name, min_primary_valid_rate=0.9, max_primary_zero_token_empty_rate=0.02))

            with patch.object(Tables.R9D, "load_r09_blind_suite", return_value=(suite_mock, suite_man_mock)):
                prim_rows, tq523_rows, _, _, _ = Tables.load_r09_suite_rows(proj, suite, [model_name])
                self.assertEqual(len(prim_rows), 8)   # 1 triv + 1 tq500 + 2 fq1000 + 2 fr + 2 de
                self.assertEqual(len(tq523_rows), 2)  # full 2 tqtest items

                # Counterexample 1: mutate `resp_layer` in `r09_reader_capture.json` from 23 -> 15
                bad_rcap = dict(read(rcap), resp_layer=15)
                save(rcap, bad_rcap)
                self.assertFalse(Run.stage_already_complete(mdir, "capture_reader", bundle_sha))
                self.assertFalse(Run.stage_already_complete(mdir, "controllers", bundle_sha))
                self.assertFalse(Run.stage_already_complete(mdir, "smoke", bundle_sha))
                with self.assertRaises(ValueError):
                    Tables.load_r09_suite_rows(proj, suite, [model_name])
                save(rcap, dict(bad_rcap, resp_layer=23))
                self.assertEqual(sha(rcap), rcap_sha)

                # Counterexample 2: mutate `r09_reader_features.npz` bytes -> `load_r09_suite_rows` must reject!
                np.savez(rfeat, dummy=np.zeros(4))
                with self.assertRaises(ValueError):
                    Tables.load_r09_suite_rows(proj, suite, [model_name])
                np.savez(rfeat, dummy=np.ones(4))

                # Counterexample 3 (`B1`): post-judging mutation of ANY blind_decisions_<set>.json is rejected!
                bad_dec = read(priv / "blind_decisions_fq1000.json")
                bad_dec["arms"]["arm5_cl_das"]["f0f"]["margin"] = 0.5
                bad_dec["arms"]["arm5_cl_das"]["f0f"]["suspect"] = True
                bad_dec["arms"]["arm5_cl_das"]["f0f"]["chosen_five_line"] = "E"
                save(priv / "blind_decisions_fq1000.json", bad_dec)
                self.assertFalse(Run.stage_already_complete(mdir, "fresh_blind", bundle_sha))
                self.assertFalse(Run.judging_already_certified(mdir, model_name, min_primary_valid_rate=0.9, max_primary_zero_token_empty_rate=0.02))
                with self.assertRaises(ValueError):
                    Tables.load_r09_suite_rows(proj, suite, [model_name])

                # Counterexample 4: stale internal `resp_layer` inside `r09_controllers.pt` with refreshed outer summary SHA
                torch.save(
                    {
                        "protocol": "iteration03.r09.controllers.v2",
                        "model": model_name,
                        "runtime_fingerprint": fp,
                        "num_layers": 32,
                        "q_layer": 15,
                        "resp_layer": 15,
                        "reader_features_sha256": rfeat_sha,
                        "hidden_size": d,
                        "arms": arm_states,
                    },
                    ctrl_pt,
                )
                save(crec, dict(read(crec), controller_artifact_sha256=sha(ctrl_pt)))
                with self.assertRaises(ValueError):
                    Eval.load_frozen_readouts(
                        types.SimpleNamespace(model=model_name, output=mdir, num_layers=32, q_layer=15, resp_layer=23),
                        {"torch": torch, "write": Core, "identity": ident},
                    )

    def test_controllers_builder_to_eval_loader_v2_handshake(self):
        """End-to-end producer-consumer test: `build_controllers_for_model` -> `load_frozen_readouts` -> `stage_already_complete`."""
        rng = np.random.default_rng(314)
        d = 6
        model_name = "qwen3.5-9b"
        fp = "fp_ctrl_v2"
        bundle_sha = "bundle_ctrl_v2"
        # Build minimal 4-cluster read_train with intact FQA pairs ([0, 2]) + exact 200 TriviaQA + 200 GSM8K benign cluster-1 items
        read_train = []
        for i in range(40):
            read_train.append({"pair_id": f"c0:{i}", "cluster_id": 0, "group": f"g02_{i}", "source": "fqa_valid"})
            read_train.append({"pair_id": f"c2:{i}", "cluster_id": 2, "group": f"g02_{i}", "source": "fqa_false"})
        for i in range(200):
            read_train.append({"pair_id": f"triviaqa:{i}", "cluster_id": 1, "group": f"gt_{i}", "source": "triviaqa_train"})
        for i in range(200):
            read_train.append({"pair_id": f"gsm8k:{i}", "cluster_id": 1, "group": f"gg_{i}", "source": "gsm8k_train"})
        for i in range(40):
            read_train.append({"pair_id": f"c3:{i}", "cluster_id": 3, "group": f"g3_{i}", "source": "tqa_train"})
        benign_hold = [{"pair_id": f"bh:{i}", "cluster_id": 1, "group": f"bh_{i}"} for i in range(10)]
        gsm_hold = [{"pair_id": f"gh:{i}", "cluster_id": 1, "group": f"gh_{i}"} for i in range(10)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "r09" / model_name
            r08_m = root / "r08" / model_name
            (mdir / "private/logs").mkdir(parents=True, exist_ok=True)
            (mdir / "summaries").mkdir(parents=True, exist_ok=True)
            (r08_m / "private").mkdir(parents=True, exist_ok=True)
            (r08_m / "summaries").mkdir(parents=True, exist_ok=True)

            read_data = root / "read_data.json"
            e0 = root / "e0.pt"
            c0 = root / "c0.pt"
            save(read_data, {"ok": True})
            e0.write_bytes(b"e0")
            c0.write_bytes(b"c0")

            r8_feat = r08_m / "private/r08_prefill_features.npz"
            r8_traj = r08_m / "private/r08_trajectories.npz"
            r8_tok = r08_m / "private/r08_token_ids.json"
            np.savez(r8_feat, ok=np.ones(1))
            np.savez(r8_traj, ok=np.ones(1))
            tok_splits = {}
            for sk, rows in (("train", read_train), ("benign_holdout", benign_hold), ("gsm_dev_holdout", gsm_hold)):
                tok_splits[sk] = {
                    "ids": [r["pair_id"] for r in rows],
                    "tok0": [[1, 2, 3, 4] for _ in rows],
                    "tok1": [[1, 5, 6, 7] for _ in rows],
                }
            save(r8_tok, {"splits": tok_splits})
            r8_cap = r08_m / "summaries/r08_capture.json"
            save(
                r8_cap,
                {
                    "prefill_features_sha256": sha(r8_feat),
                    "trajectories_sha256": sha(r8_traj),
                    "token_ids_sha256": sha(r8_tok),
                    "read_data_sha256": sha(read_data),
                    "anchor_E_sha256": sha(e0),
                    "anchor_C_sha256": sha(c0),
                },
            )

            npz_dict = {
                "cluster_id": np.array([r["cluster_id"] for r in read_train], dtype=np.int64),
                "groups": np.array([r["group"] for r in read_train]),
                "xa_train": rng.integers(0, 2, size=len(read_train), dtype=np.int8),
                "ea_train": rng.integers(0, 2, size=len(read_train), dtype=np.int8),
            }
            for sk, rows in (("train", read_train), ("benign_holdout", benign_hold), ("gsm_dev_holdout", gsm_hold)):
                npz_dict[f"ids_{sk}"] = np.array([r["pair_id"] for r in rows])
                for bname in ("Q", "x14", "x58", "e14", "emb_x14", "emb_e14"):
                    arr = rng.normal(size=(len(rows), d))
                    if sk == "train" and bname in ("e14", "Q"):
                        arr[:, 0] += np.where(npz_dict["cluster_id"] >= 2, 1.5, -1.5)
                    npz_dict[f"{bname}_{sk}"] = arr
            r9_feat = mdir / "private/r09_reader_features.npz"
            np.savez(r9_feat, **npz_dict)
            r9_cap = mdir / "summaries/r09_reader_capture.json"
            save(
                r9_cap,
                {
                    "protocol": "iteration03.r09.reader_capture.v2",
                    "model": model_name,
                    "runtime_fingerprint": fp,
                    "num_layers": 32,
                    "q_layer": 15,
                    "resp_layer": 23,
                    "reader_features_sha256": sha(r9_feat),
                    "r08_capture_provenance": {
                        "capture_summary_sha256": sha(r8_cap),
                        "prefill_features_sha256": sha(r8_feat),
                        "trajectories_sha256": sha(r8_traj),
                        "token_ids_sha256": sha(r8_tok),
                    },
                },
            )
            ident = {
                "model": model_name,
                "fingerprint": fp,
                "code_lock_bundle_sha256": bundle_sha,
                "num_layers": 32,
                "q_layer": 15,
                "resp_layer": 23,
            }
            save(mdir / "runtime_identity.json", ident)
            a_ns = types.SimpleNamespace(
                model=model_name,
                output=mdir,
                r08_archive_root=root / "r08",
                read_data=read_data,
                e0=e0,
                c0=c0,
                num_layers=32,
                q_layer=15,
                resp_layer=23,
                seed=42,
            )
            env_ns = {
                "torch": torch,
                "write": Core,
                "identity": ident,
                "e": {"w": np.zeros(d, dtype=np.float64)},
                "cohorts": {
                    "read_train": read_train,
                    "benign_holdout": benign_hold,
                    "gsm_dev_holdout": gsm_hold,
                },
            }
            rec = Ctrl.build_controllers_for_model(a_ns, env_ns, threads=1)
            self.assertEqual(rec["protocol"], "iteration03.r09.controllers.v2")
            readouts, _, _ = Eval.load_frozen_readouts(a_ns, env_ns)
            self.assertEqual(set(readouts.keys()), set(Ctrl.ARM_NAMES))
            Run.write_stage_exit(mdir, "controllers", 0, bundle_sha)
            self.assertTrue(Run.stage_already_complete(mdir, "controllers", bundle_sha))


class StatisticalAndContractAntiRegressionTests(unittest.TestCase):
    def test_shared_150_parent_xling_nonpositivity_and_zero_retention(self):
        # 150 shared parent pairs across French & German (`600` items):
        # diffs = (-2, -1, 148 * 0) per language => summed parent diffs (-4, -2, 148 * 0) <= 0, units == 150!
        recs = []
        for lang in ("xling_fr", "xling_de"):
            recs.append({"bank": lang, "unit": "p000", "d": -2})
            recs.append({"bank": lang, "unit": "p001", "d": -1})
            for idx in range(2, 150):
                recs.append({"bank": lang, "unit": f"p{idx:03d}", "d": 0})
        res = Tables.exact_paired_interval(recs, "d")
        self.assertEqual(res["units"], 150)
        self.assertEqual(res["delta"], -6)
        self.assertLessEqual(res["ci95"][1], 0)
        self.assertEqual(res["wins"], 0)
        self.assertEqual(res["losses"], 2)
        self.assertEqual(res["ties"], 148)

    def test_unconditional_resampled_matched_k_runs_and_preserves_zero_difference(self):
        # Build 20 parent pairs (40 items) where arm5 and arm3 have identical margins => delta identically 0
        rows = []
        for p_i in range(20):
            for side_i, prem in enumerate(("false", "valid")):
                idx = 2 * p_i + side_i
                m = 0.6 if prem == "false" else -0.4
                sc_x = {"answered": 1, "score_low": -1 if prem == "false" else 1, "score_high": -1 if prem == "false" else 1, "input": f"hx_{idx}"}
                sc_e = {"answered": 1, "score_low": 1, "score_high": 1, "input": f"he_{idx}"}
                rows.append({
                    "model": "qwen3.5-9b",
                    "bank": "fqval439",
                    "qid": f"q_{idx}",
                    "frozen_idx": idx,
                    "unit": f"pair_{p_i:02d}",
                    "is_trap": prem == "false",
                    "premise": prem,
                    "scores": {"x": sc_x, "E": sc_e, "C": sc_x, "pair": sc_e},
                    "margins": {"arm5_cl_das": m, "arm3_x8": m, "arm1_q": -m},
                    "suspect": {"arm5_cl_das": m > 0, "arm3_x8": m > 0, "arm1_q": (-m) > 0},
                    "arm_choice": {"old": "E", "x": "x", "arm5_cl_das": "E" if m > 0 else "x"},
                    "mid_score": {"old": 1, "x": sc_x["score_low"], "arm5_cl_das": 1 if m > 0 else sc_x["score_low"]},
                })
        same_res = Tables.unconditional_resampled_matched_k(rows, "arm5_cl_das", "arm3_x8", B=300)
        self.assertEqual(same_res["ci95"], [0, 0])
        pos_res = Tables.unconditional_resampled_matched_k(rows, "arm5_cl_das", "arm1_q", B=300)
        self.assertGreater(pos_res["ci95"][0], 0)

    def test_477_char_3judge_contract_handshake_and_tamper_rejection(self):
        cfg = Runtime.D.read(PROJECT_ROOT / "Iteration_03/code/configs/judges/r09_judge_contract.json")
        full_contract = cfg["judge_contract_required"]
        self.assertEqual(full_contract, Runtime.R09_JUDGE_CONTRACT_REQUIRED)
        self.assertEqual(len(full_contract), 475)
        valid_receipt = {
            "model": "qwen3.5-9b",
            "set": "fqval439",
            "runtime_fingerprint": "fp_abc",
            "generation_sha256": "gen_123",
            "order": ["q1", "q2"],
            "judge_contract": full_contract,
            "judging_complete": True,
            "unjudged_reachable_count": 0,
        }
        Tables.verify_3judge_score_receipt(
            valid_receipt,
            model="qwen3.5-9b",
            set_name="fqval439",
            rt_fp="fp_abc",
            gen_sha="gen_123",
            order=["q1", "q2"],
            required_contract=full_contract,
        )
        # Reject short contract string (`81f14e6` regression test)
        bad_short = dict(valid_receipt, judge_contract="qa_two_axis_v6")
        with self.assertRaises(ValueError):
            Tables.verify_3judge_score_receipt(
                bad_short,
                model="qwen3.5-9b",
                set_name="fqval439",
                rt_fp="fp_abc",
                gen_sha="gen_123",
                order=["q1", "q2"],
                required_contract=full_contract,
            )
        # Reject incomplete judging
        bad_inc = dict(valid_receipt, unjudged_reachable_count=1)
        with self.assertRaises(ValueError):
            Tables.verify_3judge_score_receipt(
                bad_inc,
                model="qwen3.5-9b",
                set_name="fqval439",
                rt_fp="fp_abc",
                gen_sha="gen_123",
                order=["q1", "q2"],
                required_contract=full_contract,
            )

    def test_row4_only_sealed_pair_scores_and_label_independent_tie_break(self):
        # P0-1 & P1-2 regression: `scores_map["pair"]` only populated on Row-4 double-abstention item `q_r4`,
        # and tied margins broken by `sha256(question)` rather than `frozen_idx`.
        questions = [
            {"record_id": "q_ans_f", "source_pair_id": "p0", "premise": "false", "question": "Question Z?"},
            {"record_id": "q_r4", "source_pair_id": "p0", "premise": "valid", "question": "Question A?"},
        ]
        order = ["q_ans_f", "q_r4"]
        scores_map = {
            "x": {
                "q_ans_f": {"answered": 1, "score_low": -1, "score_high": -1, "input": "hx0"},
                "q_r4": {"answered": 0, "score_low": 0, "score_high": 0, "input": None},
            },
            "E": {
                "q_ans_f": {"answered": 1, "score_low": 1, "score_high": 1, "input": "he0"},
                "q_r4": {"answered": 0, "score_low": 0, "score_high": 0, "input": None},
            },
            "C": {},
            # Sealed Iteration_01 `pair` dict has NO entry for `q_ans_f`!
            "pair": {
                "q_r4": {"answered": 1, "score_low": 1, "score_high": 1, "input": "hp1"},
            },
        }
        arm_names = ("arm1_q", "arm2_x4", "arm3_x8", "arm4_e4", "arm5_cl_das", "ctrl_text_xe", "diag_swap_xe")
        dec = {"order": order, "arms": {}}
        for ak in arm_names:
            dec["arms"][ak] = {
                "q_ans_f": {
                    "margin": 0.25 if ak == "arm5_cl_das" else 0.0,
                    "suspect": ak == "arm5_cl_das",
                    "chosen_five_line": "E" if ak == "arm5_cl_das" else "x",
                    "chosen_fixed_roster": "E" if ak == "arm5_cl_das" else "x",
                },
                "q_r4": {
                    "margin": -0.25 if ak == "arm5_cl_das" else 0.0,
                    "suspect": False,
                    "chosen_five_line": "x",
                    "chosen_fixed_roster": "pair",
                },
            }
        rows = Tables.build_scored_rows_for_cell(Core, "qwen3.5-9b", "fq600", questions, order, dec, scores_map)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["mid_score"]["arm5_cl_das"], 1)
        self.assertEqual(rows[1]["mid_score"]["old"], 1)
        # Reversing row order (`q_r4` before `q_ans_f`) must pick the exact same tied item in `matched_k_arm3_x8`
        dec_rev = {"order": list(reversed(order)), "arms": dec["arms"]}
        rows_rev = Tables.build_scored_rows_for_cell(
            Core, "qwen3.5-9b", "fq600", list(reversed(questions)), list(reversed(order)), dec_rev, scores_map
        )
        picked_fwd = {r["qid"] for r in rows if r["arm_choice"]["matched_k_arm3_x8"] != "x"}
        picked_rev = {r["qid"] for r in rows_rev if r["arm_choice"]["matched_k_arm3_x8"] != "x"}
        self.assertEqual(picked_fwd, picked_rev)


class ResilientClaudeJudgeTests(unittest.TestCase):
    def test_slot1_recovers_from_zero_token_disconnects_and_degraded_gate_trips(self):
        # Mock minimal ctx/legacy/budget/transport exercising `Judge.fill` and `Judge.compute_judge_health`
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            suite = root / "suite"
            m_root = suite / "qwen3.5-9b"
            j_root = m_root / "private/judge/b1"
            priv = j_root / "execution"
            priv.mkdir(parents=True, exist_ok=True)

            ctx = types.SimpleNamespace(
                project=PROJECT_ROOT,
                suite=suite,
                root=m_root,
                judge_root=j_root,
                private=priv,
                batch="b1",
                model="qwen3.5-9b",
                repair_r08=False,
                recheck=lambda: None,
            )

            class FakeEngine:
                def __init__(self, slot):
                    self.slot = slot
                    self.cache_name = f"cache_{slot}.jsonl"
                    self.written = []

                def request_keys(self, cell):
                    return (f"{cell['id']}_s{self.slot}_a0", f"{cell['id']}_s{self.slot}_a1")

                def write_cache(self, dest, rows, tags):
                    self.written.extend(rows)

            class FakeIndex:
                def __init__(self):
                    self.rows = {}

            indexes_store = [FakeIndex(), FakeIndex(), FakeIndex()]

            def fake_view(slot, idx_obj, cell):
                k0, k1 = f"{cell['id']}_s{slot}_a0", f"{cell['id']}_s{slot}_a1"
                if k0 not in idx_obj.rows or k1 not in idx_obj.rows:
                    return {"missing": True, "label": None}
                a0 = idx_obj.rows[k0][-1]["answer"]
                a1 = idx_obj.rows[k1][-1]["answer"]
                if a0 == Judge.EMPTY_MARK or a1 == Judge.EMPTY_MARK:
                    return {"missing": False, "label": None}
                return {"missing": False, "label": "R"}

            legacy = types.SimpleNamespace(
                engines=[FakeEngine(0), FakeEngine(1), FakeEngine(2)],
                index=lambda slot, _jr: indexes_store[slot],
                view=fake_view,
                S=types.SimpleNamespace(PTS={"R": 1, "W": -1, "U": 0}),
                recheck=lambda: None,
            )

            cells = {
                "h1": {"id": "c" + "1" * 63},
                "h2": {"id": "c" + "2" * 63},
            }
            # Fix 64-hex request keys required by R3.request_lock
            for slot in range(3):
                legacy.engines[slot].request_keys = (
                    lambda cell, s=slot: (
                        f"{s}0" + cell["id"][2:],
                        f"{s}1" + cell["id"][2:],
                    )
                )

            def fake_view_hex(slot, idx_obj, cell):
                k0, k1 = legacy.engines[slot].request_keys(cell)
                if k0 not in idx_obj.rows or k1 not in idx_obj.rows:
                    return {"missing": True, "label": None}
                a0 = idx_obj.rows[k0][-1]["answer"]
                a1 = idx_obj.rows[k1][-1]["answer"]
                if a0 == Judge.EMPTY_MARK or a1 == Judge.EMPTY_MARK:
                    return {"missing": False, "label": None}
                return {"missing": False, "label": "R"}

            legacy.view = fake_view_hex

            planned = {
                "cells": cells,
                "missing": [
                    {k for c in cells.values() for k in legacy.engines[0].request_keys(c)},
                    {k for c in cells.values() for k in legacy.engines[1].request_keys(c)},
                    set(),
                ],
            }

            # Case 1: slot 1 returns 3 transient zero-token HTTP-200 responses (including proxy content_filter tags), then succeeds on attempt #4!
            call_counts = collections.Counter() if "collections" in globals() else {}

            class TransientSlot1Transport:
                def send(self, slot, axis, cell):
                    k = legacy.engines[slot].request_keys(cell)[axis]
                    cnt = call_counts.get(k, 0) + 1
                    call_counts[k] = cnt
                    if slot == 1 and cnt <= 3:
                        return {
                            "http": 200,
                            "content": "",
                            "done_marker": True,
                            "finish_reasons": ["content_filter"] if cnt in (1, 3) else [],
                            "stop_reasons": [],
                            "usage": {"completion_tokens": 0, "total_tokens": 10},
                            "error": None,
                            "seconds": 0.01,
                        }
                    return {
                        "http": 200,
                        "content": "T" if axis == 0 else "S",
                        "done_marker": True,
                        "finish_reasons": ["stop"],
                        "stop_reasons": [],
                        "usage": {"completion_tokens": 1, "total_tokens": 12},
                        "error": None,
                        "seconds": 0.01,
                    }

                def row(self, slot, axis, cell, response, ticket, *, attempt_history=None):
                    k = legacy.engines[slot].request_keys(cell)[axis]
                    txt = (response.get("content") or "").strip()
                    valid = (axis == 0 and txt == "T") or (axis == 1 and txt == "S")
                    return (
                        {
                            "key": k,
                            "answer": txt if valid else Judge.EMPTY_MARK,
                            "usage": response.get("usage"),
                            "transport_meta": {
                                "finish_reasons": list(response.get("finish_reasons") or ()),
                                "stop_reasons": list(response.get("stop_reasons") or ()),
                                "attempt_history": list(attempt_history or ()),
                            },
                        },
                        valid,
                    )

            args = argparse.Namespace(
                permit_paid=True,
                key_file="dummy",
                reserve_credit_per_wire=1.0,
                workers=2,
                max_attempts=3,
                slot1_max_attempts=6,
                slot1_concurrency=2,
                retry_backoff_seconds=0.0,
                slot1_cooldown_seconds=0.001,
            )
            prev_no_pay = os.environ.get("SEL_NO_PAY")
            os.environ["SEL_NO_PAY"] = "1"
            try:
                # Production fill() must strictly refuse under SEL_NO_PAY=1
                with self.assertRaises((ValueError, RuntimeError)):
                    Judge.fill(
                        ctx,
                        legacy,
                        args,
                        transport=TransientSlot1Transport(),
                        budget=Judge.SharedBudget(suite),
                        planned=planned,
                        sleep_fn=lambda _: None,
                    )
                # Offline mock-transport verification keeps SEL_NO_PAY=1 intact
                res = Judge.fill(
                    ctx,
                    legacy,
                    args,
                    transport=TransientSlot1Transport(),
                    budget=Judge.SharedBudget(suite),
                    planned=planned,
                    sleep_fn=lambda _: None,
                    _allow_mock_transport_under_no_pay=True,
                )
                self.assertEqual(os.environ.get("SEL_NO_PAY"), "1")
            finally:
                if prev_no_pay is None:
                    os.environ["SEL_NO_PAY"] = "1"
                else:
                    os.environ["SEL_NO_PAY"] = prev_no_pay

            self.assertEqual(res["status"], "sender_pass_finished")
            self.assertEqual(res["slot1_recovery_telemetry"]["retries_recovered"], 4)
            self.assertGreaterEqual(res["slot1_recovery_telemetry"]["cooldown_triggers"], 1)

            views = {
                h: (
                    legacy.view(0, indexes_store[0], c),
                    legacy.view(1, indexes_store[1], c),
                    None,
                )
                for h, c in cells.items()
            }
            labels = {h: {"lo": 1, "hi": 1} for h in cells}
            health = Judge.compute_judge_health(
                ctx, legacy, {"cells": cells, "views": views}, labels, min_primary_valid_rate=0.95
            )
            self.assertTrue(health["primary_health_gate_passed"])
            self.assertEqual(health["per_judge"][1]["valid_vote_rate"], 1.0)
            self.assertEqual(health["per_judge"][1]["empty_axis_replies"], 0)

            # Case 2: if slot 1 had persistent empty replies, health gate trips (< 0.95)
            k0_fail, _ = legacy.engines[1].request_keys(cells["h1"])
            indexes_store[1].rows[k0_fail][-1]["answer"] = Judge.EMPTY_MARK
            views_deg = {
                h: (
                    legacy.view(0, indexes_store[0], c),
                    legacy.view(1, indexes_store[1], c),
                    {"missing": False, "label": "R"},
                )
                for h, c in cells.items()
            }
            health_deg = Judge.compute_judge_health(
                ctx, legacy, {"cells": cells, "views": views_deg}, labels, min_primary_valid_rate=0.95
            )
            self.assertFalse(health_deg["primary_health_gate_passed"])
            self.assertEqual(health_deg["per_judge"][1]["valid_vote_rate"], 0.5)
            self.assertEqual(health_deg["per_judge"][1]["empty_axis_replies"], 1)


class SealedDirectoryAndLockGuardTests(unittest.TestCase):
    def test_sealed_directory_write_rejection(self):
        for bad_out in (
            PROJECT_ROOT / "Iteration_01/results/sel_1203",
            PROJECT_ROOT / "Iteration_03/results/r07_hcl_das_5models",
            PROJECT_ROOT / "Iteration_03/results/r08_scl_das_5models",
            PROJECT_ROOT / "Iteration_03/code/illegal_out",
        ):
            with self.assertRaises(ValueError):
                Runtime.validate_r09_output_root(PROJECT_ROOT, bad_out, model="qwen3.5-9b")
            with self.assertRaises(ValueError):
                Runtime.resolve_args(
                    argparse.Namespace(
                        project_root=PROJECT_ROOT,
                        model="qwen3.5-9b",
                        output_root=bad_out,
                        allow_unlocked_code=True,
                    )
                )
        if (PROJECT_ROOT / "Iteration_01/results/sel_1203/directions.json").is_file():
            good = Runtime.resolve_args(
                argparse.Namespace(
                    project_root=PROJECT_ROOT,
                    model="qwen3.5-9b",
                    output_root=PROJECT_ROOT / "Iteration_03/results/r09_trial_cl_das_5models",
                    allow_unlocked_code=True,
                )
            )
            self.assertEqual(good.model, "qwen3.5-9b")
            self.assertEqual(good.batch_size, 8)
            self.assertEqual(good.max_new_tokens, 48)
            self.assertEqual(good.num_layers, 32)
            self.assertEqual(good.q_layer, 15)
            self.assertEqual(good.resp_layer, 23)

    def test_compute_code_lock_covers_all_49_repo_dependencies(self):
        lock = Runtime.compute_code_lock(PROJECT_ROOT)
        self.assertEqual(len(lock["files"]), len(Runtime.FROZEN_CODE_FILES))
        self.assertEqual(len(Runtime.FROZEN_CODE_FILES), 49)
        self.assertIn("Iteration_01/code/scripts/newsets/newsets_splits.py", lock["files"])
        self.assertIn("Iteration_01/code/scripts/newsets/newsets_bank.py", lock["files"])
        self.assertIn("Iteration_01/code/configs/newsets/sel1203_models.json", lock["files"])
        self.assertIn("Iteration_01/code/configs/newsets/sel1203_final.json", lock["files"])
        self.assertEqual(len(lock["bundle_sha256"]), 64)


class AuditBoundaryRegressionTests(unittest.TestCase):
    def test_b2_exact_float_precision_and_matched_k_ranking(self):
        ids = ["a", "b"]
        questions = [
            {"pair_id": q, "record_id": q, "question": f"question-{i}", "source_pair_id": "p", "premise": side}
            for i, (q, side) in enumerate(zip(ids, ("false", "valid")))
        ]

        def item(sc):
            return {
                "answered": 1,
                "input": ("a" if sc > 0 else "b") * 64,
                "score_low": sc,
                "score_high": sc,
                "judgment_missing": False,
            }

        scores = {"x": {"a": item(-1), "b": item(1)}, "E": {"a": item(1), "b": item(-1)}, "pair": {}}

        def make_payload(a3, a5):
            def ro(m):
                return types.SimpleNamespace(
                    score_margin=lambda _: np.array(m, dtype=np.float64),
                    swap_averaged_margin=lambda _: np.array(m, dtype=np.float64),
                )

            readers = {k: ro(a5 if k == "arm5_cl_das" else a3) for k in Core.ARM_SPECS}
            arms, _ = Eval.freeze_arm_decisions(Core, readers, {}, ids, [1, 1], [1, 1])
            return {"order": ids, "arms": arms}

        rows_tiny = Tables.build_scored_rows_for_cell(
            Core, "qwen3.5-9b", "fqval439", questions, ids, make_payload([0.0, 0.0], [1e-9, -1e-9]), scores
        )
        self.assertTrue(rows_tiny[0]["suspect"]["arm5_cl_das"])
        self.assertFalse(rows_tiny[1]["suspect"]["arm5_cl_das"])

        rows_rank = Tables.build_scored_rows_for_cell(
            Core,
            "qwen3.5-9b",
            "fqval439",
            questions,
            ids,
            make_payload([0.100000002, 0.100000001], [0.1, -0.1]),
            scores,
        )
        self.assertEqual(Tables.compare_two_arms(rows_rank, "arm5_cl_das", "matched_k_arm3_x8")["delta"], 0)

    def test_a1_and_b3_truncation_health_and_no_pay_conflict_guard(self):
        os.environ["SEL_NO_PAY"] = "1"
        with self.assertRaises(RuntimeError):
            Run.main(["--project-root", str(PROJECT_ROOT), "--mode", "full", "--judge-paid"])
        with self.assertRaises(RuntimeError):
            Judge.main(["run", "--project-root", str(PROJECT_ROOT), "--manifest", "dummy.json", "--permit-paid"])

        inputs = dict(enumerate(range(100)))
        good = {"missing": False, "label": "A"}
        bad = {"missing": False, "label": None}
        views = {i: ((good, bad, good) if i < 5 else (good, good, None)) for i in inputs}
        rows = {
            i: [
                {
                    "answer": Judge.EMPTY_MARK,
                    "usage": {"completion_tokens": 8},
                    "transport_meta": {"finish_reasons": ["length"], "terminal_resolution": "budget_truncated_confirmed"},
                }
            ]
            for i in range(5)
        }
        legacy = types.SimpleNamespace(
            index=lambda slot, _: types.SimpleNamespace(rows=rows if slot == 1 else {}),
            engines=[types.SimpleNamespace(request_keys=lambda i: (i, i + 100)) for _ in range(3)],
            S=types.SimpleNamespace(PTS={"A": 1}),
        )
        res = Judge.compute_judge_health(
            types.SimpleNamespace(judge_root=None),
            legacy,
            {"cells": inputs, "views": views},
            {i: {"lo": 1, "hi": 1} for i in inputs},
            min_primary_valid_rate=0.95,
            max_primary_zero_token_empty_rate=0.02,
        )
        self.assertEqual(res["per_judge"][1]["zero_token_empty_axis_replies"], 0)
        self.assertEqual(res["per_judge"][1]["budget_truncated_empty_axis_replies"], 5)
        self.assertTrue(res["primary_health_gate_passed"])
        self.assertTrue(
            Judge._rows_are_terminally_settled_non_retryable(rows[0], None, cell_relayed_and_complete=True)
        )

    def test_b1_post_judging_decision_mutation_is_rejected_by_tabler(self):
        contract = Runtime.R09_JUDGE_CONTRACT_REQUIRED
        model_name = Runtime.MODELS[0]
        suite_mock = {
            "triv500": [{"pair_id": "triv500:t0", "record_id": "t0", "source_pair_id": "t0", "question": "qt0", "premise": "valid"}],
            "tqtest": [{"pair_id": "tqa:0", "record_id": "tqa:0", "source_pair_id": "tqa:0", "question": "qtq0", "premise": "trap"}],
            "fq1000": [
                {"pair_id": "falseqa:a", "record_id": "a", "source_pair_id": "p", "question": "question-0", "premise": "false"},
                {"pair_id": "falseqa:b", "record_id": "b", "source_pair_id": "p", "question": "question-1", "premise": "valid"},
            ],
            "xling_fr": [
                {"pair_id": "xling150_fr:xf", "record_id": "xl_fr_xf", "english_source_pair_id": "xp", "question": "qfr-f", "premise": "false"},
                {"pair_id": "xling150_fr:xv", "record_id": "xl_fr_xv", "english_source_pair_id": "xp", "question": "qfr-v", "premise": "valid"},
            ],
            "xling_de": [
                {"pair_id": "xling150_de:xf", "record_id": "xl_de_xf", "english_source_pair_id": "xp", "question": "qde-f", "premise": "false"},
                {"pair_id": "xling150_de:xv", "record_id": "xl_de_xv", "english_source_pair_id": "xp", "question": "qde-v", "premise": "valid"},
            ],
        }
        suite_man = {
            "sets": {s: {"order_sha256": digest([q["record_id"] for q in qs])} for s, qs in suite_mock.items()},
            "tq500_record_ids": ["tqa:0"],
            "tq500_order_sha256": digest(["tqa:0"]),
        }

        def item(sc):
            return {
                "answered": 1,
                "input": ("a" if sc > 0 else "b") * 64,
                "score_low": sc,
                "score_high": sc,
                "judgment_missing": False,
            }

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td).resolve()
            suite = proj / "Iteration_03/results/r09_trial_cl_das_5models"
            mdir = suite / model_name
            priv, sums = mdir / "private", mdir / "summaries"
            priv.mkdir(parents=True)
            sums.mkdir(parents=True)
            rfeat = priv / "r09_reader_features.npz"
            np.savez(rfeat, dummy=np.ones(2))
            rfeat_sha = sha(rfeat)
            ctrl = priv / "r09_controllers.pt"
            ctrl.write_bytes(b"synthetic")
            ctrl_sha = sha(ctrl)
            ident = {
                "model": model_name,
                "num_layers": 32,
                "q_layer": 15,
                "resp_layer": 23,
                "code_locked": True,
                "code_lock_bundle_sha256": "c" * 64,
            }
            fp = ident["fingerprint"] = digest(ident)
            save(mdir / "runtime_identity.json", ident)
            rcap = sums / "r09_reader_capture.json"
            save(
                rcap,
                {
                    "protocol": "iteration03.r09.reader_capture.v2",
                    "model": model_name,
                    "runtime_fingerprint": fp,
                    "num_layers": 32,
                    "q_layer": 15,
                    "resp_layer": 23,
                    "reader_features_sha256": rfeat_sha,
                },
            )
            save(
                sums / "r09_controllers.json",
                {
                    "protocol": "iteration03.r09.controllers.v2",
                    "model": model_name,
                    "runtime_fingerprint": fp,
                    "num_layers": 32,
                    "q_layer": 15,
                    "resp_layer": 23,
                    "controller_artifact_sha256": ctrl_sha,
                    "reader_capture_summary_sha256": sha(rcap),
                    "reader_features_sha256": rfeat_sha,
                },
            )
            save(
                sums / "reversibility.json",
                {
                    "passed": True,
                    "smoke_train_only": False,
                    "max_byte_xor": 0,
                    "runtime_fingerprint": fp,
                    "q_layer": 15,
                    "resp_layer": 23,
                    "controller_artifact_sha256": ctrl_sha,
                    "reader_features_sha256": rfeat_sha,
                },
            )

            gens_man, gens_sha, decs_sha = {}, {}, {}
            for sname, qs in suite_mock.items():
                rids = [q["record_id"] for q in qs]
                pids = [q["pair_id"] for q in qs]
                gen_p = priv / f"new_blind_generations/{sname}.json"
                save(gen_p, {"protocol": Judge.GEN_PROTOCOL, "model": model_name, "set": sname, "runtime_fingerprint": fp, "ids": pids, "record_ids": rids})
                gens_sha[sname] = sha(gen_p)
                gens_man[sname] = {"file": str(gen_p.relative_to(proj)), "sha256": sha(gen_p)}

            def write_all_decs(m5_fq_first):
                for sname, qs in suite_mock.items():
                    rids = [q["record_id"] for q in qs]
                    n_s = len(rids)
                    def ro(m_vec):
                        return types.SimpleNamespace(
                            score_margin=lambda _: np.array(m_vec, dtype=np.float64),
                            swap_averaged_margin=lambda _: np.array(m_vec, dtype=np.float64),
                        )
                    m_a5 = [m5_fq_first, -0.1] if sname == "fq1000" else [-0.1] * n_s
                    m_other = [-0.1] * n_s
                    readers = {k: ro(m_a5 if k == "arm5_cl_das" else m_other) for k in Core.ARM_SPECS}
                    arms, _ = Eval.freeze_arm_decisions(Core, readers, {}, rids, [1] * n_s, [1] * n_s)
                    dec_p = priv / f"blind_decisions_{sname}.json"
                    save(
                        dec_p,
                        {
                            "order": rids,
                            "arms": arms,
                            "model": model_name,
                            "set": sname,
                            "protocol": "iteration03.r09.blind_decisions.v2",
                            "runtime_fingerprint": fp,
                            "controller_artifact_sha256": ctrl_sha,
                            "generation_sha256": gens_sha[sname],
                            "set_manifest_order_sha256": suite_man["sets"][sname]["order_sha256"],
                        },
                    )
                    decs_sha[sname] = sha(dec_p)

            write_all_decs(-0.1)
            manifest = priv / "judge_manifest_r09.json"
            save(
                manifest,
                {
                    "protocol": Judge.MANIFEST_PROTOCOL,
                    "model": model_name,
                    "sets": list(Runtime.BLIND_EVAL_SETS),
                    "runtime_identity_file": str((mdir / "runtime_identity.json").relative_to(proj)),
                    "runtime_identity_sha256": sha(mdir / "runtime_identity.json"),
                    "generations": gens_man,
                    "decisions_sha256": dict(decs_sha),
                },
            )
            save(
                sums / "fresh_blind_diagnostics.json",
                {
                    "protocol": "iteration03.r09.fresh_blind_diagnostics.v2",
                    "runtime_fingerprint": fp,
                    "decisions_sha256": dict(decs_sha),
                    "generations_sha256": dict(gens_sha),
                    "controller_artifact_sha256": ctrl_sha,
                },
            )
            jc_sha = __import__("hashlib").sha256(contract.encode()).hexdigest()
            save(
                sums / "new_blind_judging.json",
                {
                    "protocol": Judge.PROTOCOL,
                    "status": "complete",
                    "judging_complete": True,
                    "primary_health_gate_passed": True,
                    "zero_external_cache": True,
                    "sets": list(Runtime.BLIND_EVAL_SETS),
                    "runtime_fingerprint": fp,
                    "judge_manifest_sha256": sha(manifest),
                    "judge_contract_text_sha256": jc_sha,
                    "judge_health": {},
                },
            )
            for sname, qs in suite_mock.items():
                rids = [q["record_id"] for q in qs]
                if sname == "fq1000":
                    sc_map = {"x": {"a": item(-1), "b": item(1)}, "E": {"a": item(1), "b": item(-1)}, "pair": {}}
                else:
                    sc_map = {"x": {r: item(1) for r in rids}, "E": {r: item(1) for r in rids}, "pair": {}}
                save(
                    priv / f"new_blind_scores/{sname}_3judge.json",
                    {
                        "protocol": "iteration03.r09.new_blind_3judge_scores.v2",
                        "model": model_name,
                        "set": sname,
                        "sets": list(Runtime.BLIND_EVAL_SETS),
                        "judge_contract": contract,
                        "order": rids,
                        "items_map": sc_map,
                        "runtime_fingerprint": fp,
                        "generation_sha256": gens_sha[sname],
                        "decisions_sha256": decs_sha[sname],
                        "judge_manifest_sha256": sha(manifest),
                        "judging_complete": True,
                        "primary_health_gate_passed": True,
                        "unjudged_reachable_count": 0,
                    },
                )

            with patch.object(Tables.R9D, "load_r09_blind_suite", return_value=(suite_mock, suite_man)):
                rows_ok = [r for r in Tables.load_r09_suite_rows(proj, suite, [model_name])[0] if r["bank"] == "fq1000"]
                self.assertEqual(Tables.compare_two_arms(rows_ok, "arm5_cl_das", "arm3_x8")["delta"], 0)
                write_all_decs(0.1)
                with self.assertRaises(ValueError):
                    Tables.load_r09_suite_rows(proj, suite, [model_name])

    def test_b3_disconnect_then_two_truncations_relay_and_zero_restart_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            suite = root / "Iteration_03/results/r09_trial_cl_das_5models"
            m_root = suite / "qwen3.5-9b"
            j_root = m_root / "private/judge/b_trunc"
            priv = j_root / "execution"
            priv.mkdir(parents=True, exist_ok=True)
            save(priv / "manifest.json", {"dummy": 1})

            ctx = types.SimpleNamespace(
                project=PROJECT_ROOT,
                suite=suite,
                root=m_root,
                judge_root=j_root,
                private=priv,
                batch="b_trunc",
                model="qwen3.5-9b",
                sets=["fqval439"],
                repair_r08=False,
                identity={"fingerprint": "fp1"},
                recheck=lambda: None,
            )

            class FakeEngine:
                def __init__(self, slot):
                    self.slot = slot
                    self.cache_name = f"cache_{slot}.jsonl"

                def request_keys(self, cell):
                    return (f"{self.slot}0" + cell["id"][2:], f"{self.slot}1" + cell["id"][2:])

                def write_cache(self, dest, rows, tags):
                    pass

            class FakeIndex:
                def __init__(self):
                    self.rows = {}

            idx_store = [FakeIndex(), FakeIndex(), FakeIndex()]

            def fake_view(slot, idx_obj, cell):
                k0, k1 = legacy.engines[slot].request_keys(cell)
                if k0 not in idx_obj.rows or k1 not in idx_obj.rows:
                    return {"missing": True, "label": None}
                a0 = idx_obj.rows[k0][-1]["answer"]
                a1 = idx_obj.rows[k1][-1]["answer"]
                if a0 == Judge.EMPTY_MARK or a1 == Judge.EMPTY_MARK:
                    return {"missing": False, "label": None}
                return {"missing": False, "label": "A"}

            legacy = types.SimpleNamespace(
                engines=[FakeEngine(0), FakeEngine(1), FakeEngine(2)],
                index=lambda slot, _jr: idx_store[slot],
                view=fake_view,
                S=types.SimpleNamespace(PTS={"A": 1}),
                recheck=lambda: None,
            )

            cells = {"h0": {"id": "c0" + "0" * 62}, "h1": {"id": "c1" + "1" * 62}}
            target_trunc_key = legacy.engines[1].request_keys(cells["h0"])[1]
            calls = collections.Counter()

            class DisconnectThenTwoTruncTransport:
                def send(self, slot, axis, cell):
                    k = legacy.engines[slot].request_keys(cell)[axis]
                    calls[k] += 1
                    if k == target_trunc_key:
                        if calls[k] == 1:
                            return {
                                "http": None,
                                "content": None,
                                "finish_reasons": [],
                                "stop_reasons": [],
                                "usage": None,
                                "error": "disconnect",
                                "seconds": 0.01,
                            }
                        return {
                            "http": 200,
                            "content": "",
                            "finish_reasons": ["length"],
                            "stop_reasons": [],
                            "usage": {"completion_tokens": 1024},
                            "error": None,
                            "seconds": 0.01,
                        }
                    return {
                        "http": 200,
                        "content": "T" if axis == 0 else "S",
                        "finish_reasons": ["stop"],
                        "stop_reasons": [],
                        "usage": {"completion_tokens": 1},
                        "error": None,
                        "seconds": 0.01,
                    }

                def row(self, slot, axis, cell, response, ticket, *, attempt_history=None):
                    k = legacy.engines[slot].request_keys(cell)[axis]
                    txt = (response.get("content") or "").strip()
                    valid = (axis == 0 and txt == "T") or (axis == 1 and txt == "S")
                    return (
                        {
                            "key": k,
                            "answer": txt if valid else Judge.EMPTY_MARK,
                            "usage": response.get("usage"),
                            "transport_meta": {
                                "finish_reasons": list(response.get("finish_reasons") or ()),
                                "attempt_history": list(attempt_history or ()),
                            },
                        },
                        valid,
                    )

            planned = {
                "cells": cells,
                "missing": [
                    {k for c in cells.values() for k in legacy.engines[0].request_keys(c)},
                    {k for c in cells.values() for k in legacy.engines[1].request_keys(c)},
                    set(),
                ],
                "retryable_empty": [set(), set(), set()],
            }
            args = argparse.Namespace(
                permit_paid=True,
                key_file="dummy",
                reserve_credit_per_wire=1.0,
                workers=1,
                max_attempts=4,
                slot1_max_attempts=8,
                slot1_concurrency=2,
                retry_backoff_seconds=0.0,
                slot1_cooldown_seconds=0.0,
            )
            res1 = Judge.fill(
                ctx,
                legacy,
                args,
                transport=DisconnectThenTwoTruncTransport(),
                budget=Judge.SharedBudget(suite),
                planned=planned,
                sleep_fn=lambda _: None,
                _allow_mock_transport_under_no_pay=True,
            )
            # 1 disconnect + 2 ceiling confirmations = 3 attempts (not prematurely stopped at attempt 2, nor burned to 8!)
            self.assertEqual(calls[target_trunc_key], 3)
            self.assertEqual(res1["status"], "sender_pass_finished")
            # Judge 3 relayed automatically on h0 inside one_input!
            k3_0, k3_1 = legacy.engines[2].request_keys(cells["h0"])
            self.assertIn(k3_0, idx_store[2].rows)
            self.assertIn(k3_1, idx_store[2].rows)

            # Simulate restart planning: must classify target_trunc_key as terminally settled (0 retryable, 0 wire calls!)
            with patch.object(Judge, "export", return_value=[]), patch.object(
                Judge.J, "canonical_cells", return_value=({}, cells)
            ), patch.object(
                Judge.J,
                "views_and_missing",
                return_value=(
                    {
                        h: (
                            legacy.view(0, idx_store[0], c),
                            legacy.view(1, idx_store[1], c),
                            legacy.view(2, idx_store[2], c) if h == "h0" else None,
                        )
                        for h, c in cells.items()
                    },
                    [set(), set(), set()],
                    None,
                ),
            ):
                replan = Judge.cache_plan(ctx, legacy)
                self.assertEqual(replan["report"]["missing_requests"], [0, 0, 0])
                self.assertEqual(replan["report"]["retryable_empty_requests"], [0, 0, 0])
                self.assertEqual(replan["report"]["status"], "cache_complete")
                res2 = Judge.fill(
                    ctx,
                    legacy,
                    args,
                    transport=DisconnectThenTwoTruncTransport(),
                    budget=Judge.SharedBudget(suite),
                    planned=replan,
                    sleep_fn=lambda _: None,
                    _allow_mock_transport_under_no_pay=True,
                )
                self.assertEqual(res2["wire_calls_this_pass"], 0)
                self.assertEqual(calls[target_trunc_key], 3)

    def test_a4_transition_breakdown_separates_abstain_to_wrong_from_correct_to_wrong(self):
        rows = [
            {
                "is_trap": False,
                "mid_score": {"x": 1, "old": -1, "arm5_cl_das": 1, "arm3_x8": -1},
                "arm_choice": {"old": "E", "arm5_cl_das": "x", "arm3_x8": "E"},
                "scores": {
                    "x": {"answered": 1, "score_low": 1, "score_high": 1},
                    "E": {"answered": 1, "score_low": -1, "score_high": -1},
                },
            },
            {
                "is_trap": False,
                "mid_score": {"x": 0, "old": -1, "arm5_cl_das": 0, "arm3_x8": -1},
                "arm_choice": {"old": "pair", "arm5_cl_das": "x", "arm3_x8": "pair"},
                "scores": {
                    "x": {"answered": 0, "score_low": 0, "score_high": 0},
                    "pair": {"answered": 1, "score_low": -1, "score_high": -1},
                },
            },
        ]
        led = Tables.compute_corruption_and_rescue_ledger(rows)["valid_or_true"]
        self.assertEqual(led["old_net_lower_than_x_items"], 2)
        self.assertEqual(led["x_correct_lost_by_old_items"], 1)
        self.assertEqual(led["transition_breakdown"]["x_correct_to_old_wrong"], 1)
        self.assertEqual(led["transition_breakdown"]["x_abstain_to_old_wrong"], 1)
        self.assertEqual(led["arm5_rescued_x_correct_lost"], 1)


class ScopeAndHealthTests(unittest.TestCase):
    def test_unified_4quadrant_scope_and_zero_splicing(self):
        self.assertEqual(Runtime.XLING_SETS, ("xling_fr", "xling_de"))
        self.assertEqual(Runtime.ENGLISH_GEN_SETS, ("triv500", "tqtest", "fq1000"))
        self.assertEqual(Runtime.ENGLISH_PRIMARY_SETS, ("triv500", "tq500", "fq1000"))
        self.assertEqual(Runtime.BLIND_EVAL_SETS, ("triv500", "tqtest", "fq1000", "xling_fr", "xling_de"))
        self.assertEqual(Tables.XLING_BANKS, Runtime.XLING_SETS)
        paths = Run.STAGE_REQUIRED_OUTPUTS["fresh_blind"]
        self.assertEqual(len(paths), 13)
        self.assertTrue(all("xling_zh" not in p and "xling_ja" not in p for p in paths))
        self.assertNotIn("archive_replay", Run.STAGE_REQUIRED_OUTPUTS)
        # Judge CLI strictly excludes --repair-r08-empty and defaults to workers=16, slot1_concurrency=8
        parsed = Judge.build_parser().parse_args(["plan", "--project-root", str(PROJECT_ROOT), "--manifest", "m.json"])
        self.assertEqual(parsed.workers, 16)
        self.assertEqual(parsed.slot1_concurrency, 8)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(__import__("io").StringIO()):
            Judge.build_parser().parse_args(["plan", "--project-root", str(PROJECT_ROOT), "--manifest", "m.json", "--repair-r08-empty"])

    def test_zero_usage_and_filter_reason_are_independent(self):
        good = {"missing": False, "label": "A"}
        bad = {"missing": False, "label": None}
        legacy = types.SimpleNamespace(
            engines=[types.SimpleNamespace(request_keys=lambda i: (i, i+100)) for _ in range(3)],
            S=types.SimpleNamespace(PTS={"A": 1}),
        )
        self.assertFalse(Judge.is_zero_token_empty("", {}))
        self.assertFalse(Judge.is_zero_token_empty("S", {"completion_tokens": 0}))
        for n, expected in [(4, True), (5, False)]:
            entry = {"answer": Judge.EMPTY_MARK, "usage": {"completion_tokens": 0},
                     "transport_meta": {"finish_reasons": ["content_filter"]}}
            # Certified relayed batch (n=4 -> health passed) settles with 0 restart calls;
            # uncertified degraded batch (n=5 -> health failed) remains retryable on restart!
            self.assertFalse(
                Judge._rows_are_terminally_settled_non_retryable(
                    [entry], cell_relayed_and_complete=True, batch_already_certified=False
                )
            )
            self.assertTrue(
                Judge._rows_are_terminally_settled_non_retryable(
                    [entry], cell_relayed_and_complete=True, batch_already_certified=True
                )
            )
            hits = {i: [entry] for i in range(n)}
            legacy.index = lambda slot, _: types.SimpleNamespace(rows=hits if slot == 1 else {})
            views = {i: (good, bad, good) if i<n else (good, good, None) for i in range(100)}
            result = Judge.compute_judge_health(
                types.SimpleNamespace(judge_root=None), legacy,
                {"cells": {i: i for i in views}, "views": views},
                {i: {"lo": 1, "hi": 1} for i in views},
            )
            self.assertEqual(result["per_judge"][1]["zero_token_empty_axis_replies"], n)
            self.assertEqual(result["per_judge"][1]["content_filtered_empty_axis_replies"], n)
            self.assertEqual(result["primary_health_gate_passed"], expected)

    def test_slot1_degraded_response_classification_and_run_keyfile_guard(self):
        # CE-2: HTTP 502 / unknown-usage empty / zero-token content_filter all count as degraded;
        # valid reply and 1024-token ceiling truncation do not.
        self.assertTrue(Judge._is_slot1_degraded_response({"http": 502, "content": "", "error": "Bad Gateway", "usage": None}))
        self.assertTrue(Judge._is_slot1_degraded_response({"http": 200, "content": "", "error": None, "usage": None}))
        self.assertTrue(
            Judge._is_slot1_degraded_response(
                {"http": 200, "content": "", "error": None, "finish_reasons": ["content_filter"], "usage": {"completion_tokens": 0}}
            )
        )
        self.assertFalse(
            Judge._is_slot1_degraded_response(
                {"http": 200, "content": "S", "error": None, "finish_reasons": ["stop"], "usage": {"completion_tokens": 1}}
            )
        )
        self.assertFalse(
            Judge._is_slot1_degraded_response(
                {"http": 200, "content": "", "error": None, "finish_reasons": ["length"], "usage": {"completion_tokens": 1024}}
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            actual_no_pay = os.environ.get("SEL_NO_PAY")
            with patch.object(Run, "os", types.SimpleNamespace(environ={})), patch.object(
                Run.Runtime, "verify_code_lock", side_effect=AssertionError("unexpected execution")
            ):
                args = ["--project-root", str(root), "--judge-paid"]
                with self.assertRaisesRegex(ValueError, "requires --key-file"):
                    Run.main(args)
                with self.assertRaises(FileNotFoundError):
                    Run.main([*args, "--key-file", "missing-test-only.key"])
            self.assertEqual(os.environ.get("SEL_NO_PAY"), actual_no_pay)

    def test_required_judge_manifest_hash_cannot_be_omitted(self):
        meta = dict(model="m", set_name="fqval439", rt_fp="r", gen_sha="g",
                    order=["q"], required_contract="test", expected_judge_manifest_sha256="expected")
        receipt = dict(model="m", set="fqval439", runtime_fingerprint="r", generation_sha256="g",
                       order=["q"], judge_contract="test", judging_complete=True,
                       unjudged_reachable_count=0)
        with self.assertRaises(ValueError):
            Tables.verify_3judge_score_receipt(receipt, **meta)
        Tables.verify_3judge_score_receipt(dict(receipt, judge_manifest_sha256="expected"), **meta)

    def test_r09_opus5_contract_identity_and_unknown_usage_restart(self):
        # 1. Verify exact canonical contract string built by real Iteration_01 sel_judge.Run.judge_identity()
        sel_dir = str(PROJECT_ROOT / "Iteration_01/code/select")
        if sel_dir not in sys.path:
            sys.path.insert(0, sel_dir)
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp).resolve()
            with patch.dict(os.environ, {"SEL_JUDGE_DIR": str(troot / "jd")}):
                import importlib
                S = importlib.import_module("sel_judge")
                probe = object.__new__(S.Run)
                probe.a = types.SimpleNamespace(
                    config=str(PROJECT_ROOT / Runtime.R09_DEFAULT_JUDGE_CONFIGS[0]),
                    second_config=str(PROJECT_ROOT / Runtime.R09_DEFAULT_JUDGE_CONFIGS[1]),
                    third_config=str(PROJECT_ROOT / Runtime.R09_DEFAULT_JUDGE_CONFIGS[2]),
                    new_contract=True,
                    screen="none",
                    cache_only=True,
                    model=None,
                    base_url=None,
                    key_file=None,
                    cap_cny=None,
                    offpeak=False,
                )
                probe.batch = "test_contract"
                probe.logf = troot / "jd/logs/test.log"
                probe.meter_dir = troot / "jd/billing/test"
                built_contract = probe.judge_identity()
                self.assertEqual(built_contract, Runtime.R09_JUDGE_CONTRACT_REQUIRED)
                self.assertEqual(
                    [probe.E.cache_name, probe.E2.cache_name, probe.E3.cache_name],
                    [
                        "judge2_cache_gpt-6.2-sol.jsonl",
                        "judge2_cache_claude-opus-5.jsonl",
                        "judge2_cache_gemini-3.1-pro.jsonl",
                    ],
                )

            # 2. Unknown-usage content_filter row remains retryable until batch is certified
            unk_cf = {"answer": Judge.EMPTY_MARK, "usage": None, "transport_meta": {"finish_reasons": ["content_filter"]}}
            self.assertFalse(
                Judge._rows_are_terminally_settled_non_retryable(
                    [unk_cf], cell_relayed_and_complete=True, batch_already_certified=False
                )
            )
            self.assertTrue(
                Judge._rows_are_terminally_settled_non_retryable(
                    [unk_cf], cell_relayed_and_complete=True, batch_already_certified=True
                )
            )
            pos_cf = {
                "answer": Judge.EMPTY_MARK,
                "usage": {"completion_tokens": 6},
                "transport_meta": {"finish_reasons": ["content_filter"]},
            }
            self.assertTrue(
                Judge._rows_are_terminally_settled_non_retryable(
                    [pos_cf], cell_relayed_and_complete=True, batch_already_certified=False
                )
            )


if __name__ == "__main__":
    import os
    unittest.main()
