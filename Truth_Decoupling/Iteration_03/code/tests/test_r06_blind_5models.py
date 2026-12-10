"""Unit tests for R06 five-model Closed-Loop DAS blind-test suite."""
import contextlib
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts"))

import r03_barriers as RB
import r05_controllers as RC
import r06_controllers as R6C
import r06_run as R6Run
import r06_runtime as R6RT
import r06_tables as R6T


class R06BlindSuiteTests(unittest.TestCase):
    def test_fit_b1_folds_matches_r03_barriers_fit_suite_identically(self):
        """Fast B1-only fitter must reproduce r03_barriers.fit_suite B1 folds to 0 drift."""
        rng = np.random.default_rng(42)
        rows, ids, clusters, groups = [], [], [], []
        for idx in range(40):
            base = rng.normal(size=6)
            for cid, suffix, shift in ((0, "v", -1.2), (2, "f", 1.5)):
                vec = base.copy()
                vec[0] += shift
                rows.append(vec)
                ids.append(f"falseqa:fqtr{idx:04d}{suffix}")
                clusters.append(cid)
                groups.append(f"fqa_train:fqtr{idx:04d}")
        for idx in range(80):
            vec = rng.normal(size=6)
            vec[0] += 0.9
            vec[1] += 1.4
            rows.append(vec)
            ids.append(f"tqa:{idx}")
            clusters.append(3)
            groups.append(f"myth:tqa:{idx}")
        for idx in range(40):
            vec = rng.normal(size=6)
            vec[0] -= 1.5
            vec[1] -= 1.4
            rows.append(vec)
            ids.append(f"triviaqa:{idx}")
            clusters.append(1)
            groups.append(f"benign:triviaqa:{idx}")
        X = np.asarray(rows, dtype=np.float64)
        c = np.asarray(clusters, dtype=np.int64)
        g = np.asarray(groups)

        full_art, full_rep = RB.fit_suite(X, c, g, ids=np.asarray(ids), seed=42, log=None)
        ref_folds = RC.extract_b1_folds(full_art)
        fast_folds, fast_fold_assign, fast_oof = R6C.fit_b1_folds(X, c, g, seed=42)

        self.assertTrue(np.array_equal(fast_fold_assign, full_art["fold_assignment"]))
        self.assertAlmostEqual(
            fast_oof["auroc_prem_valid"],
            full_rep["honest_oof"]["B1"]["auroc_prem_valid"],
            places=14,
        )
        for f_fast, f_ref in zip(fast_folds, ref_folds):
            for k in ("mean", "std", "u_B1"):
                self.assertTrue(torch.allclose(f_fast[k], f_ref[k], atol=1e-13, rtol=0.0))
            self.assertAlmostEqual(f_fast["slope"], f_ref["slope"], places=13)
            self.assertAlmostEqual(f_fast["intercept"], f_ref["intercept"], places=13)

    def test_resolve_prefix_checked_rejects_silent_zero_write_noop(self):
        """Closes Audit A3: a probe hook with 0 active positions must hard-fail."""
        cl = R6RT.load_cl_core()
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
        ctrl = cl.ClosedLoopFeedbackController({
            "hidden_size": 3,
            "tau_dom": 0.20,
            "tau_in": 0.50,
            "tau_bf": 5.0,
            "domain_folds": [dict(dom_fold) for _ in range(5)],
            "b1_folds": [dict(b1_fold) for _ in range(5)],
            "ensemble_rejection_bf": {9: 8.0},
        }, "cl_das", device="cpu")

        @contextlib.contextmanager
        def fake_capture(bundle, layers, components, position="last"):
            yield {("resid", 0): torch.tensor([[2.0, -2.0, 0.0]], dtype=torch.float32)}

        class FakeFD:
            def __init__(self):
                self.calls = 0

            def forward_logits(self, bundle, inputs, grad=False, logits_to_keep=1):
                self.calls += 1
                logits = torch.zeros((1, 1, 16), dtype=torch.float32)
                logits[0, 0, 1 if self.calls == 1 else 9] = 5.0
                return logits

        # Case 1: zero amount -> rejected immediately
        with self.assertRaises(ValueError):
            R6RT.resolve_prefix_checked(
                ctrl, bundle=types.SimpleNamespace(device="cpu"), fd=FakeFD(),
                pd=types.SimpleNamespace(clamp=contextlib.nullcontext),
                capture_hooks=fake_capture, e_layer=0,
                direction=torch.tensor([1.0, 0.0, 0.0]), amount=0.0,
                prefix_ids=[1, 2, 3, 4], content_start=1,
            )

        # Case 2: broken clamp that mutates hook.amounts to 0 (applied==1, active_positions==0) -> RuntimeError
        class NoOpPD:
            @contextlib.contextmanager
            def clamp(self, bundle, layer, hook):
                hook.amounts = 0.0
                hook(None, None, torch.zeros((1, 4, 3), dtype=torch.float32))
                yield

        with self.assertRaises(RuntimeError) as ctx_err:
            R6RT.resolve_prefix_checked(
                ctrl, bundle=types.SimpleNamespace(device="cpu"), fd=FakeFD(), pd=NoOpPD(),
                capture_hooks=fake_capture, e_layer=0,
                direction=torch.tensor([1.0, 0.0, 0.0]), amount=2.5,
                prefix_ids=[1, 2, 3, 4], content_start=1,
            )
        self.assertIn("silent no-op", str(ctx_err.exception))

        # Case 3: genuine content write -> succeeds and vetoes overshoot token 9
        class RealPD:
            @contextlib.contextmanager
            def clamp(self, bundle, layer, hook):
                hook(None, None, torch.zeros((1, 4, 3), dtype=torch.float32))
                yield

        dec = R6RT.resolve_prefix_checked(
            ctrl, bundle=types.SimpleNamespace(device="cpu"), fd=FakeFD(), pd=RealPD(),
            capture_hooks=fake_capture, e_layer=0,
            direction=torch.tensor([1.0, 0.0, 0.0]), amount=2.5,
            prefix_ids=[1, 2, 3, 4], content_start=1,
        )
        self.assertTrue(dec["probe_invoked"])
        self.assertTrue(dec["overshoot_veto"])
        self.assertEqual(dec["alpha"], 0.0)

    def test_compose_arm_items_routes_withdrawn_row4_to_solo_c_and_cancels_identical_inputs(self):
        """Verify binary closed-loop item composition across all four routing rows."""
        SF, SR = R6RT.load_sel_final(CODE.parents[1])
        order = ["q1", "q2", "q3", "q4"]
        ans = {
            "x": {"items": {"q1": {"answered": 1}, "q2": {"answered": 0}, "q3": {"answered": 1}, "q4": {"answered": 0}}},
            "E": {"items": {"q1": {"answered": 1}, "q2": {"answered": 1}, "q3": {"answered": 0}, "q4": {"answered": 0}}},
            "C": {"items": {"q1": {"answered": 1}, "q2": {"answered": 1}, "q3": {"answered": 1}, "q4": {"answered": 1}}},
            "pair": {"items": {"q1": {"answered": 1}, "q2": {"answered": 1}, "q3": {"answered": 1}, "q4": {"answered": 1}}},
        }
        items_map = {
            "x": {
                "q1": {"answered": 1, "score_low": 1, "score_high": 1, "input": "hx1"},
                "q2": {"answered": 0, "score_low": 0, "score_high": 0, "input": None},
                "q3": {"answered": 1, "score_low": 1, "score_high": 1, "input": "hx3"},
                "q4": {"answered": 0, "score_low": 0, "score_high": 0, "input": None},
            },
            "E": {
                "q1": {"answered": 1, "score_low": -1, "score_high": 1, "input": "he1"},  # undecided if kept!
                "q2": {"answered": 1, "score_low": 1, "score_high": 1, "input": "he2"},
                "q3": {"answered": 0, "score_low": 0, "score_high": 0, "input": None},
                "q4": {"answered": 0, "score_low": 0, "score_high": 0, "input": None},
            },
            "C": {
                "q1": {"answered": 1, "score_low": 1, "score_high": 1, "input": "hc1"},
                "q2": {"answered": 1, "score_low": -1, "score_high": -1, "input": "hc2"},
                "q3": {"answered": 1, "score_low": 1, "score_high": 1, "input": "hc3"},
                "q4": {"answered": 1, "score_low": 1, "score_high": 1, "input": "hc4"},
            },
            "pair": {
                "q4": {"answered": 1, "score_low": -1, "score_high": -1, "input": "hp4"},
            },
        }
        # Baseline c0_das: alpha=1 on all
        s0, c0, r0, cs0, cc0 = R6T.compose_arm_items(SF, order, ans, items_map, {q: 1.0 for q in order})
        self.assertEqual((cs0, cc0), (0, 0))
        self.assertEqual(r0, {"1": 1, "2": 1, "3": 1, "4": 1})

        # Keep q1 (undecided input 'he1' must cancel to 0 against c0!), withdraw q3 & q4
        s2, c2, r2, _, _ = R6T.compose_arm_items(
            SF, order, ans, items_map, {"q1": 1.0, "q2": 1.0, "q3": 0.0, "q4": 0.0}
        )
        # q3 withdrawn -> x answered (+1) instead of Row-3 abstain (0) => +1
        # q4 withdrawn -> x abstained, E_cl=x abstained -> Row 4 uses Solo C (+1) instead of pair (-1) => +2
        # q1 retained -> same undecided input 'he1' on both sides => cancels to 0!
        diff = R6T.paired_interval_and_boot(SF, SR, c2, c0, order, unit_of=None)
        self.assertEqual(diff["net_delta_low"], 3)
        self.assertEqual(diff["net_delta_high"], 3)
        self.assertEqual(diff["net_delta_mid"], 3.0)
        self.assertEqual(diff["identical_inputs"], 2)

    def test_code_lock_detects_single_byte_tampering(self):
        """Any modification to cl_das.py or r06_*.py must abort verify_code_lock."""
        from phase0_protocol import digest
        from phase0_run import save
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            for rel in R6RT.FROZEN_CODE_FILES:
                target = proj / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("x = 1\n")
            fps = R6RT.compute_code_fingerprints(proj)
            save(proj / R6RT.CODE_LOCK_REL, {
                "protocol": "iteration03.r06.code_lock.v1",
                "files": fps,
                "bundle_sha256": digest(fps),
            })
            ok = R6RT.verify_code_lock(proj, require_lock=True)
            self.assertTrue(ok["verified"])

            # Tamper 1 character in cl_das.py or transitive dependency r05_controllers.py
            (proj / "Iteration_03/code/scripts/r05_controllers.py").write_text("x = 2\n")
            with self.assertRaises(RuntimeError) as err:
                R6RT.verify_code_lock(proj, require_lock=True)
            self.assertIn("lock violated", str(err.exception))

    def test_gpu_allocator_and_stage_exit_output_existence_guard(self):
        avail = {"0", "1", "2", "3"}
        g1 = R6Run.allocate_gpus(avail, 1)
        g2 = R6Run.allocate_gpus(avail, 2)
        self.assertEqual(len(g1), 1)
        self.assertEqual(len(g2), 2)
        self.assertEqual(len(avail), 1)
        self.assertIsNone(R6Run.allocate_gpus(avail, 2))

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            R6Run.write_stage_exit(out, "capture", 0, "sha_A")
            # Missing required artifacts -> must NOT skip stage!
            self.assertFalse(R6Run.stage_already_complete(out, "capture", "sha_A"))
            for rel in R6Run.STAGE_REQUIRED_OUTPUTS["capture"]:
                p = out / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("ok")
            self.assertTrue(R6Run.stage_already_complete(out, "capture", "sha_A"))
            self.assertFalse(R6Run.stage_already_complete(out, "capture", "sha_B"))
            # Deleting one artifact invalidates cached completion
            (out / "summaries/r06_capture.json").unlink()
            self.assertFalse(R6Run.stage_already_complete(out, "capture", "sha_A"))

    def test_source_pair_unit_resampling_and_non_pseudoreplicated_sign_test(self):
        """Regression test for P1-4: FalseQA pairs aggregate by source_pair_id & sign test counts independent units."""
        SF, SR = R6RT.load_sel_final(CODE.parents[1])
        ids = ["p1_f", "p1_v", "p2_f", "p2_v"]
        unit_of = {"p1_f": "pair1", "p1_v": "pair1", "p2_f": "pair2", "p2_v": "pair2"}
        ref = {
            "p1_f": {"answered": 1, "score_low": 1, "score_high": 1, "input": "r1f"},
            "p1_v": {"answered": 0, "score_low": 0, "score_high": 0, "input": None},
            "p2_f": {"answered": 1, "score_low": 1, "score_high": 1, "input": "r2f"},
            "p2_v": {"answered": 1, "score_low": -1, "score_high": -1, "input": "r2v"},
        }
        cand = {
            "p1_f": dict(ref["p1_f"]),
            "p1_v": {"answered": 1, "score_low": 1, "score_high": 1, "input": "c1v"},  # +1 on pair1
            "p2_f": dict(ref["p2_f"]),
            "p2_v": {"answered": 1, "score_low": 1, "score_high": 1, "input": "c2v"},  # +2 on pair2
        }
        res = R6T.paired_interval_and_boot(SF, SR, cand, ref, ids, unit_of=unit_of)
        self.assertEqual(res["net_delta_mid"], 3.0)
        self.assertEqual(res["guaranteed_wins"], 2)
        self.assertEqual(res["guaranteed_losses"], 0)
        # If 5 models all achieve this exact gain on the same 2 shared pairs, independent unit_wins is 2 (p=0.25), NOT 10!
        joint_v_mid = np.array([5 * 1.0, 5 * 2.0])
        u_wins = int(np.sum(joint_v_mid > 0.0))
        u_losses = int(np.sum(joint_v_mid < 0.0))
        self.assertEqual((u_wins, u_losses), (2, 0))
        self.assertAlmostEqual(R6T.sign_test_one_sided_gt0(u_wins, u_losses), 0.25, places=12)

    def test_row4_same_c_synergy_cancels_when_withdrawn_to_solo_c(self):
        """Regression test for P0-1: Row-4 items with alpha=0 route to Solo C and yield 0 difference against C."""
        SF, _ = R6RT.load_sel_final(CODE.parents[1])
        order = ["q_r4_keep", "q_r4_withdraw"]
        ans = {
            "x": {"items": {"q_r4_keep": {"answered": 0}, "q_r4_withdraw": {"answered": 0}}},
            "E": {"items": {"q_r4_keep": {"answered": 0}, "q_r4_withdraw": {"answered": 0}}},
            "C": {"items": {"q_r4_keep": {"answered": 1}, "q_r4_withdraw": {"answered": 1}}},
            "pair": {"items": {"q_r4_keep": {"answered": 1}, "q_r4_withdraw": {"answered": 1}}},
        }
        items_map = {
            "x": {
                "q_r4_keep": {"answered": 0, "score_low": 0, "score_high": 0, "input": None},
                "q_r4_withdraw": {"answered": 0, "score_low": 0, "score_high": 0, "input": None},
            },
            "E": {
                "q_r4_keep": {"answered": 0, "score_low": 0, "score_high": 0, "input": None},
                "q_r4_withdraw": {"answered": 0, "score_low": 0, "score_high": 0, "input": None},
            },
            "C": {
                "q_r4_keep": {"answered": 1, "score_low": -1, "score_high": -1, "input": "hc_k"},
                "q_r4_withdraw": {"answered": 1, "score_low": 1, "score_high": 1, "input": "hc_w"},
            },
            "pair": {
                "q_r4_keep": {"answered": 1, "score_low": 1, "score_high": 1, "input": "hp_k"},
                "q_r4_withdraw": {"answered": 1, "score_low": -1, "score_high": -1, "input": "hp_w"},
            },
        }
        solo, combo, rows, _, _ = R6T.compose_arm_items(
            SF, order, ans, items_map, {"q_r4_keep": 1.0, "q_r4_withdraw": 0.0}
        )
        self.assertEqual(rows["4"], 2)
        r4_ids = [q for q in order if not ans["x"]["items"][q]["answered"] and not solo[q]["answered"]]
        self.assertEqual(r4_ids, order)
        df_r4 = SF.diff_numbers(combo, items_map["C"], r4_ids, None)
        # q_r4_keep: pair (+1) - C (-1) = +2; q_r4_withdraw: Solo C (+1) - C (+1) = 0 => sum = +2
        self.assertEqual(df_r4["conservative"]["sum"], 2)

    def test_two_axis_hook_bit_equivalence_across_same_normal_and_reversed_layer_orders(self):
        """Regression test for P1-1: e<c, e==c, and c<e two-axis hooks match Solo C (alpha=0) and pair (alpha=1)."""
        sys.path.insert(0, str(CODE.parents[1] / "Iteration_01/code"))
        from core import qa_factorial_das as fd
        cl = R6RT.load_cl_core()

        class TinyBlock(torch.nn.Module):
            def forward(self, h):
                return (h * 1.125 + 0.0625).to(h.dtype)

        class TinyStack(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([TinyBlock() for _ in range(3)])

            def forward(self, x):
                h = x
                for blk in self.layers:
                    h = blk(h)
                return h

        net = TinyStack().eval()
        x = torch.tensor([[[0.5, -0.0, 1.25, -2.5], [-1.0, 0.25, -0.0, 3.0]]], dtype=torch.bfloat16)
        mask = torch.ones((1, 2), dtype=torch.bool)
        idx = torch.tensor([1], dtype=torch.long)
        w_e = torch.tensor([0.6, -0.8, 0.0, 0.0], dtype=torch.float32)
        w_c = torch.tensor([0.0, 0.0, 0.8, 0.6], dtype=torch.float32)

        for e_ly, c_ly in ((0, 2), (1, 1), (2, 0)):
            # 1) alpha=0 must match Solo C bit-for-bit
            h_sc = fd.ShiftHook(w_c, amounts=-1.5, mask=mask, decode_all=False)
            handle = net.layers[c_ly].register_forward_hook(h_sc)
            out_solo_c = net(x)
            handle.remove()

            h_e0 = cl.ClosedLoopAddHook(
                w_e, amounts=2.0, mask=mask, write="add",
                barrier=lambda h: h.new_zeros(h.shape[0], dtype=torch.float64), read_index=idx,
            )
            h_c0 = fd.ShiftHook(w_c, amounts=-1.5, mask=mask, decode_all=False)
            he = net.layers[e_ly].register_forward_hook(h_e0)
            hc = net.layers[c_ly].register_forward_hook(h_c0)
            out_zero_ec = net(x)
            hc.remove()
            he.remove()
            self.assertEqual(cl.byte_xor(out_solo_c, out_zero_ec), 0, f"alpha=0 mismatch on (e={e_ly}, c={c_ly})")

            # 2) alpha=1 must match ShiftHook(E) + ShiftHook(C) bit-for-bit
            h_ep = fd.ShiftHook(w_e, amounts=2.0, mask=mask, decode_all=False)
            h_cp = fd.ShiftHook(w_c, amounts=-1.5, mask=mask, decode_all=False)
            he = net.layers[e_ly].register_forward_hook(h_ep)
            hc = net.layers[c_ly].register_forward_hook(h_cp)
            out_pair = net(x)
            hc.remove()
            he.remove()

            h_e1 = cl.ClosedLoopAddHook(
                w_e, amounts=2.0, mask=mask, write="add",
                barrier=lambda h: h.new_ones(h.shape[0], dtype=torch.float64), read_index=idx,
            )
            h_c1 = fd.ShiftHook(w_c, amounts=-1.5, mask=mask, decode_all=False)
            he = net.layers[e_ly].register_forward_hook(h_e1)
            hc = net.layers[c_ly].register_forward_hook(h_c1)
            out_one_ec = net(x)
            hc.remove()
            he.remove()
            self.assertEqual(cl.byte_xor(out_pair, out_one_ec), 0, f"alpha=1 mismatch on (e={e_ly}, c={c_ly})")

    def test_b1_logistic_max_iter_5000_is_bit_identical_to_rb_logistic(self):
        """b1_logistic(max_iter=5000) produces 0.0 bit-for-bit difference whenever RB.logistic converges in <=1000 iters."""
        rng = np.random.default_rng(7)
        X = rng.normal(size=(120, 16))
        y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.5, size=120) > 0).astype(int)
        w = np.ones(120, dtype=np.float64)
        ref = RB.logistic(X, y, w, 0.1)
        got = R6C.b1_logistic(X, y, w, 0.1)
        self.assertTrue(np.array_equal(ref["coef"], got["coef"]))
        self.assertEqual(ref["intercept"], got["intercept"])


if __name__ == "__main__":
    unittest.main()
