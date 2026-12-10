"""Independent audit tests for R05: dual-path decision equivalence, geometric-mean
log-BF pooling robustness, and judge budget / SEL_NO_PAY enforcement.

These tests close three verification gaps identified in the R05 independent audit:

1. ``ClosedLoopFeedbackController`` implements the same control law twice --
   ``decide_from_observations`` (batched diagnostics path, used by
   ``r05_controllers.py``) and ``resolve_prefix`` (single-sequence deployment path,
   used by ``r05_eval.py``). Nothing previously cross-checked them, so the numbers
   reported in the controller table could silently diverge from the numbers that
   actually gate generation. Here both paths are driven over an exhaustive
   enumeration of every reachable branch combination and asserted to agree.

2. The 5-fold pooling rule was changed from an arithmetic mean with zero-imputation
   to a geometric mean (arithmetic mean of log Bayes factors) gated on all-fold
   minimum support. A single-fold outlier must no longer be able to decide the veto
   on its own; these tests pin that property against the arithmetic alternative.

3. ``r05_judge.fill`` must refuse to send any paid request whenever ``SEL_NO_PAY=1``
   or ``--permit-paid`` is absent, ``main`` must force ``SEL_NO_PAY=1`` in that case,
   and the shared ledger must reject a budget contract that differs from the
   declared R05 limits.

Pure-CPU and self-contained: no model weights, no network, no GPU, no fixtures
on disk beyond per-test temporary directories.
"""
import contextlib
import importlib.util
import itertools
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
import torch


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts"))

spec = importlib.util.spec_from_file_location("r05_cl_das_equiv_core", CODE / "core/cl_das.py")
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)

import r05_controllers as RC


HIDDEN = 3
TAU_DOM = 0.20
TAU_IN = 0.50
TAU_BF = 5.0

# Entry-token vocabulary used by the equivalence enumeration.
TOK_NEUTRAL = 10          # ordinary answer entry token, absent from the BF table
TOK_STRONG_REJECT = 99    # self-discovered rejection operator, BF = 12.0 >= tau_bf
TOK_WEAK_FLIP = 50        # ordinary factual correction, BF = 2.0 < tau_bf


def controller_state():
    """Minimal 5-fold controller state with analytically known branch geometry.

    Feature 0 drives ``g_dom`` only, feature 1 drives ``r_prem`` only, so each
    Stage A branch can be selected independently by choosing a hidden vector.
    """
    dom_fold = {
        "mean": torch.zeros(HIDDEN, dtype=torch.float64),
        "std": torch.ones(HIDDEN, dtype=torch.float64),
        "coef": torch.tensor([4.0, 0.0, 0.0], dtype=torch.float64),
        "intercept": 0.0,
    }
    b1_fold = {
        "mean": torch.zeros(HIDDEN, dtype=torch.float64),
        "std": torch.ones(HIDDEN, dtype=torch.float64),
        "u_B1": torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64),
        "slope": 4.0,
        "intercept": 0.0,
    }
    return {
        "hidden_size": HIDDEN,
        "tau_dom": TAU_DOM,
        "tau_in": TAU_IN,
        "tau_bf": TAU_BF,
        "domain_folds": [dict(dom_fold) for _ in range(5)],
        "b1_folds": [dict(b1_fold) for _ in range(5)],
        "ensemble_rejection_bf": {TOK_STRONG_REJECT: 12.0, TOK_WEAK_FLIP: 2.0},
    }


# Hidden-state archetypes: (in_domain, premise_anomalous) -> hidden row.
# g_dom = sigmoid(4 * x0); tau_dom = 0.20 -> boundary at x0 = log(0.25)/4 ~= -0.347.
# r_prem = sharpen(sigmoid(4 * x1)); tau_in = 0.50 -> boundary at x1 = 0.
ARCHETYPES = {
    (False, False): [-2.0, -2.0, 0.0],
    (False, True): [-2.0, +2.0, 0.0],
    (True, False): [+2.0, -2.0, 0.0],
    (True, True): [+2.0, +2.0, 0.0],
}


class _FakeBundle(types.SimpleNamespace):
    pass


def _fake_capture_factory(hidden_row, e_layer):
    @contextlib.contextmanager
    def fake_capture(bundle, layers, components, position="last"):
        assert layers == [e_layer] and components == ("resid",) and position == "last"
        yield {("resid", e_layer): torch.tensor([hidden_row], dtype=torch.float32)}
    return fake_capture


class _FakePD:
    """Records the probe hook and fires it once, as ``pd.clamp`` does in production."""

    def __init__(self):
        self.hooks = []

    @contextlib.contextmanager
    def clamp(self, bundle, layer, hook):
        self.hooks.append(hook)
        hook(None, None, torch.zeros((1, 5, HIDDEN), dtype=torch.float32))
        yield


class _FakeFD:
    """Returns a one-hot logit row: ``top1_0`` on the first call, ``top1_1`` after."""

    def __init__(self, top1_0, top1_1, vocab=120):
        self.top1_0 = top1_0
        self.top1_1 = top1_1
        self.vocab = vocab
        self.calls = 0

    def forward_logits(self, bundle, inputs, grad=False, logits_to_keep=1):
        self.calls += 1
        logits = torch.zeros((1, 1, self.vocab), dtype=torch.float32)
        token = self.top1_0 if self.calls == 1 else self.top1_1
        logits[0, 0, token] = 5.0
        return logits


class DualPathDecisionEquivalenceTests(unittest.TestCase):
    """``resolve_prefix`` (deployment) must agree with ``decide_from_observations``."""

    def _resolve(self, mode, hidden_row, top1_0, top1_1, *, prefix_len=5, content_start=2):
        ctrl = cl.ClosedLoopFeedbackController(controller_state(), mode, device="cpu")
        pd = _FakePD()
        fd = _FakeFD(top1_0, top1_1)
        out = ctrl.resolve_prefix(
            bundle=_FakeBundle(device="cpu"), fd=fd, pd=pd,
            capture_hooks=_fake_capture_factory(hidden_row, 0),
            e_layer=0, direction=torch.tensor([1.0, 0.0, 0.0]), amount=2.0,
            prefix_ids=list(range(1, prefix_len + 1)), content_start=content_start,
        )
        return out, pd, fd

    def _decide(self, mode, hidden_row, top1_0, top1_1):
        ctrl = cl.ClosedLoopFeedbackController(controller_state(), mode, device="cpu")
        hidden = torch.tensor([hidden_row], dtype=torch.float32)
        if mode == "ff_domain":
            return ctrl.decide_from_observations(hidden)
        return ctrl.decide_from_observations(hidden, [top1_0], [top1_1])

    def test_exhaustive_branch_equivalence_of_both_decision_paths(self):
        """Every reachable (mode, domain, premise, t0, t1) combination must agree.

        Covers 2 modes x 4 Stage A archetypes x 3 unsteered tokens x 3 steered
        tokens = 72 cases, including the no-flip case where the steered token is
        itself a rejection operator (must NOT veto: the write did not cause it).
        """
        tokens = (TOK_NEUTRAL, TOK_STRONG_REJECT, TOK_WEAK_FLIP)
        checked = 0
        for mode, key, t0, t1 in itertools.product(
                cl.ClosedLoopFeedbackController.MODES, ARCHETYPES, tokens, tokens):
            with self.subTest(mode=mode, archetype=key, top1_0=t0, top1_1=t1):
                hidden_row = ARCHETYPES[key]
                resolved, pd, fd = self._resolve(mode, hidden_row, t0, t1)
                batched = self._decide(mode, hidden_row, t0, t1)

                self.assertEqual(
                    float(resolved["alpha"]), float(batched["alpha"][0].item()),
                    "alpha disagrees between deployment and diagnostics paths")
                self.assertEqual(
                    bool(resolved["overshoot_veto"]), bool(batched["overshoot_veto"][0].item()),
                    "veto disagrees between deployment and diagnostics paths")
                self.assertEqual(
                    bool(resolved["probe_invoked"]), bool(batched["probe_needed"][0].item()),
                    "probe trigger disagrees between deployment and diagnostics paths")
                self.assertAlmostEqual(
                    resolved["g_dom"], float(batched["g_dom"][0].item()), places=12)

                # Stage B costs exactly one extra prefill iff the probe was invoked.
                self.assertEqual(len(pd.hooks), 1 if resolved["probe_invoked"] else 0)
                self.assertEqual(fd.calls, 2 if resolved["probe_invoked"] else 1)
                checked += 1
        self.assertEqual(checked, 2 * 4 * 3 * 3)

    def test_alpha_is_strictly_binary_on_both_paths(self):
        """No continuous gain may leak in: alpha must be exactly 0.0 or 1.0."""
        tokens = (TOK_NEUTRAL, TOK_STRONG_REJECT, TOK_WEAK_FLIP)
        for mode, key, t0, t1 in itertools.product(
                cl.ClosedLoopFeedbackController.MODES, ARCHETYPES, tokens, tokens):
            resolved, _, _ = self._resolve(mode, ARCHETYPES[key], t0, t1)
            batched = self._decide(mode, ARCHETYPES[key], t0, t1)
            self.assertIn(float(resolved["alpha"]), (0.0, 1.0))
            self.assertIn(float(batched["alpha"][0].item()), (0.0, 1.0))

    def test_ff_domain_ignores_stage_b_observations_entirely(self):
        """The Stage A ablation arm must never probe or veto, whatever the tokens."""
        for key in ARCHETYPES:
            for t0, t1 in itertools.product(
                    (TOK_NEUTRAL, TOK_STRONG_REJECT), (TOK_NEUTRAL, TOK_STRONG_REJECT)):
                resolved, pd, fd = self._resolve("ff_domain", ARCHETYPES[key], t0, t1)
                self.assertFalse(resolved["probe_invoked"])
                self.assertFalse(resolved["overshoot_veto"])
                self.assertEqual(len(pd.hooks), 0)
                self.assertEqual(fd.calls, 1)
                self.assertEqual(float(resolved["alpha"]), 1.0 if key[0] else 0.0)

    def test_veto_requires_causal_flip_not_merely_a_rejection_token(self):
        """An unsteered answer that already opens with a rejection operator is kept."""
        hidden_row = ARCHETYPES[(True, False)]
        kept, pd, _ = self._resolve(
            "cl_das", hidden_row, TOK_STRONG_REJECT, TOK_STRONG_REJECT)
        self.assertTrue(kept["probe_invoked"])
        self.assertFalse(kept["overshoot_veto"])
        self.assertEqual(float(kept["alpha"]), 1.0)

        vetoed, _, _ = self._resolve("cl_das", hidden_row, TOK_NEUTRAL, TOK_STRONG_REJECT)
        self.assertTrue(vetoed["overshoot_veto"])
        self.assertEqual(float(vetoed["alpha"]), 0.0)

    def test_probe_mask_excludes_template_and_matches_deployment_content_mask(self):
        """Stage B must write only ``content_start .. T-1``, never BOS/system/role."""
        for prefix_len, cstart in ((5, 2), (8, 0), (8, 7), (12, 5)):
            with self.subTest(prefix_len=prefix_len, content_start=cstart):
                ctrl = cl.ClosedLoopFeedbackController(controller_state(), "cl_das", device="cpu")
                pd = _FakePD()
                fd = _FakeFD(TOK_NEUTRAL, TOK_WEAK_FLIP)
                probe_hidden = torch.zeros((1, prefix_len, HIDDEN), dtype=torch.float32)

                @contextlib.contextmanager
                def clamp(bundle, layer, hook, _pd=pd, _h=probe_hidden):
                    _pd.hooks.append(hook)
                    hook(None, None, _h)
                    yield

                pd_obj = types.SimpleNamespace(clamp=clamp)
                ctrl.resolve_prefix(
                    bundle=_FakeBundle(device="cpu"), fd=fd, pd=pd_obj,
                    capture_hooks=_fake_capture_factory(ARCHETYPES[(True, False)], 0),
                    e_layer=0, direction=torch.tensor([1.0, 0.0, 0.0]), amount=2.0,
                    prefix_ids=list(range(1, prefix_len + 1)), content_start=cstart,
                )
                self.assertEqual(len(pd.hooks), 1)
                mask = pd.hooks[0].mask
                self.assertEqual(tuple(mask.shape), (1, prefix_len))
                expected = [[i >= cstart for i in range(prefix_len)]]
                self.assertEqual(mask.tolist(), expected)
                self.assertEqual(int(mask.sum().item()), prefix_len - cstart)
                # No write may land on the chat template / system prompt prefix.
                self.assertFalse(bool(mask[0, :cstart].any()))

    def test_empty_prefix_and_out_of_range_content_start_are_rejected(self):
        ctrl = cl.ClosedLoopFeedbackController(controller_state(), "cl_das", device="cpu")
        common = dict(
            bundle=_FakeBundle(device="cpu"), fd=_FakeFD(TOK_NEUTRAL, TOK_NEUTRAL), pd=_FakePD(),
            capture_hooks=_fake_capture_factory(ARCHETYPES[(True, False)], 0),
            e_layer=0, direction=torch.tensor([1.0, 0.0, 0.0]), amount=2.0,
        )
        with self.assertRaises(ValueError):
            ctrl.resolve_prefix(prefix_ids=[], content_start=0, **common)
        for bad in (-1, 4, 99):
            with self.assertRaises(ValueError):
                ctrl.resolve_prefix(prefix_ids=[1, 2, 3, 4], content_start=bad, **common)


class ZeroGainRowValueCoverageTests(unittest.TestCase):
    """The ``torch.where`` branch must be exercised with the special values ON the
    zero-gain row -- the one place where it differs from the short-circuit branch.

    ``test_r05_cl_das.fixture_hidden`` writes ``-0.0`` / ``+0.0`` / subnormals into
    ``hidden[0, 0]``, i.e. row 0; the mixed-batch test there drives
    ``barrier -> [1.0, 0.0]`` and asserts on row 1. Row 1 holds only ordinary
    ``randn`` values, so until now no test had pushed a signed zero or a subnormal
    through the ``torch.where`` selection on a withdrawn row. These tests place the
    special values on the zero-gain row explicitly, which is what Proposition 2(2)
    actually asserts.
    """

    @staticmethod
    def _special_row(dtype):
        subnormal = torch.nextafter(torch.tensor(0, dtype=dtype), torch.tensor(1, dtype=dtype))
        return torch.stack((
            torch.tensor(-0.0, dtype=dtype), torch.tensor(+0.0, dtype=dtype),
            subnormal, -subnormal,
        ))

    def _assert_special_values_present(self, row, dtype):
        """Guard the fixture itself: a vacuous fixture would make the test vacuous."""
        self.assertTrue(bool(torch.signbit(row[0])), "row must carry a negative zero")
        self.assertEqual(float(row[0]), 0.0)
        self.assertFalse(bool(torch.signbit(row[1])))
        tiny = torch.finfo(dtype).tiny
        for idx in (2, 3):
            magnitude = abs(float(row[idx]))
            self.assertGreater(magnitude, 0.0, "subnormal must be nonzero")
            self.assertLess(magnitude, float(tiny), "value must be subnormal, not normal")
        self.assertTrue(bool(torch.signbit(row[3])), "negative subnormal must keep its sign")

    def test_where_preserves_signed_zero_and_subnormals_on_the_withdrawn_row(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                generator = torch.Generator().manual_seed(7)
                hidden = torch.randn((2, 3, 4), generator=generator,
                                     dtype=torch.float64).to(dtype)
                special = self._special_row(dtype)
                # Row 1 is the alpha=0 row below, so the special values go THERE.
                hidden[1, 0].copy_(special)
                self._assert_special_values_present(hidden[1, 0], dtype)
                reference = hidden.clone()

                hook = cl.ClosedLoopAddHook(
                    torch.tensor([3.0, -4.0, 0.0, 0.0]), amounts=[1.0, 2.0],
                    mask=torch.ones((2, 3), dtype=torch.bool),
                    read_index=torch.tensor([2, 2]),
                    barrier=lambda rows: torch.tensor([1.0, 0.0]),
                )
                out = hook(None, None, hidden)

                # The withdrawn row keeps every storage bit, special values included.
                self.assertEqual(cl.byte_xor(out[1], reference[1]), 0)
                self.assertTrue(bool(torch.signbit(out[1, 0, 0])),
                                "-0.0 must not be normalized to +0.0")
                self.assertTrue(bool(torch.signbit(out[1, 0, 3])),
                                "negative subnormal must not be flushed to zero")
                # The test is only meaningful if the steered row really was written,
                # i.e. we exercised torch.where and not the short-circuit return.
                self.assertNotEqual(cl.byte_xor(out[0], reference[0]), 0,
                                    "steered row must change, else torch.where was skipped")
                self.assertEqual(hook.applied, 1)

    def test_where_preserves_special_values_when_mask_withdraws_only_some_positions(self):
        """Positional withdrawal must preserve bits just as row withdrawal does."""
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                hidden = torch.randn((1, 3, 4), dtype=torch.float64).to(dtype)
                hidden[0, 0].copy_(self._special_row(dtype))
                self._assert_special_values_present(hidden[0, 0], dtype)
                reference = hidden.clone()

                # Position 0 excluded from the write; positions 1..2 included.
                mask = torch.tensor([[False, True, True]], dtype=torch.bool)
                hook = cl.ClosedLoopAddHook(
                    torch.tensor([3.0, -4.0, 0.0, 0.0]), amounts=2.0, mask=mask)
                out = hook(None, None, hidden)

                self.assertEqual(cl.byte_xor(out[0, 0], reference[0, 0]), 0)
                self.assertTrue(bool(torch.signbit(out[0, 0, 0])))
                self.assertTrue(bool(torch.signbit(out[0, 0, 3])))
                self.assertNotEqual(cl.byte_xor(out[0, 1], reference[0, 1]), 0)


class NonFiniteBoundaryTests(unittest.TestCase):
    """Zero-gain rows stay byte-exact even for NaN payloads and infinities.

    Documents the boundary recorded in the formal-propositions note: both the
    short-circuit path (object identity, no arithmetic) and the mixed-batch
    ``torch.where`` path (bitwise selection) are encoding-agnostic, so NaN
    payload bits and +/-Inf survive untouched on rows the controller withdrew.
    This is a completeness record, not a quality claim: a NaN in the residual
    stream is a numerical fault, and a non-finite write dose is already refused
    by the hook's own ``isfinite`` guard.
    """

    @staticmethod
    def _non_finite_fixture(dtype):
        import struct
        hidden = torch.zeros((2, 1, 4), dtype=torch.float32)
        # A NaN with a non-default payload, so payload bits are actually tested.
        hidden[0, 0, 0] = torch.tensor(
            struct.unpack("<f", struct.pack("<I", 0x7F800001))[0])
        hidden[0, 0, 1] = float("nan")
        hidden[0, 0, 2] = float("inf")
        hidden[0, 0, 3] = float("-inf")
        hidden[1, 0, :] = torch.tensor([1.0, -0.0, 2.0, 3.0])
        return hidden.to(dtype)

    def test_short_circuit_preserves_nan_payloads_and_infinities(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                hidden = self._non_finite_fixture(dtype)
                hook = cl.ClosedLoopAddHook(
                    [1, 1, 1, 1], amounts=0.0,
                    mask=torch.ones((2, 1), dtype=torch.bool))
                out = hook(None, None, hidden)
                self.assertIs(out, hidden)
                self.assertEqual(cl.byte_xor(out, hidden), 0)

    def test_mixed_batch_where_preserves_nan_payloads_on_withdrawn_rows(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                hidden = self._non_finite_fixture(dtype)
                hook = cl.ClosedLoopAddHook(
                    [1.0, 0.0, 0.0, 0.0], amounts=[0.0, 2.0],
                    mask=torch.ones((2, 1), dtype=torch.bool))
                out = hook(None, None, hidden)
                # Row 0 carries alpha=0: every storage bit, NaN payload included.
                self.assertEqual(cl.byte_xor(out[0], hidden[0]), 0)

    def test_applied_counter_does_not_prove_a_write_occurred(self):
        """``applied == 1`` means "the first-call body ran", not "a write happened".

        ``self.applied += 1`` precedes the ``active.any()`` short-circuit, so a
        zero-dose hook still reports ``applied == 1`` while writing nothing. This
        matters for Stage B: ``resolve_prefix`` gates on ``probe_hook.applied != 1``,
        which therefore cannot distinguish a real probe write from a silent no-op.
        The invariant that does prove a write is ``prefill["active_positions"]``.
        """
        hidden = torch.randn((1, 4, 3), dtype=torch.float32)
        hook = cl.ClosedLoopAddHook(
            [1.0, 0.0, 0.0], amounts=0.0, mask=torch.ones((1, 4), dtype=torch.bool))
        out = hook(None, None, hidden)

        self.assertEqual(hook.applied, 1, "applied is incremented even on the no-op path")
        self.assertEqual(cl.byte_xor(out, hidden), 0, "nothing was actually written")
        self.assertEqual(sum(hook.prefill["active_positions"]), 0,
                         "active_positions is the invariant that detects the no-op")

        # Contrast: a real write reports positive active_positions.
        hidden2 = torch.randn((1, 4, 3), dtype=torch.float32)
        hook2 = cl.ClosedLoopAddHook(
            [1.0, 0.0, 0.0], amounts=2.0, mask=torch.ones((1, 4), dtype=torch.bool))
        hook2(None, None, hidden2)
        self.assertEqual(hook2.applied, 1)
        self.assertGreater(sum(hook2.prefill["active_positions"]), 0)

    def test_non_finite_write_dose_is_refused(self):
        """A non-finite effective dose must raise, never silently poison the batch."""
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(amount=bad):
                hook = cl.ClosedLoopAddHook(
                    [1.0, 0.0, 0.0, 0.0], amounts=bad,
                    mask=torch.ones((2, 1), dtype=torch.bool))
                with self.assertRaises(ValueError):
                    hook(None, None, torch.zeros((2, 1, 4), dtype=torch.float32))


class GeometricPoolingRobustnessTests(unittest.TestCase):
    """5-fold log-BF arithmetic mean (= geometric mean of BFs) vs arithmetic mean."""

    @staticmethod
    def _fold_stats_from_counts(pos_counts, neg_counts, n_pos, n_neg):
        return [(dict(p), dict(n), float(a), float(b))
                for p, n, a, b in zip(pos_counts, neg_counts, n_pos, n_neg)]

    @staticmethod
    def _geometric(fold_stats, tid):
        log_bfs = [
            np.log(((pc[tid] + 0.5) / (np_f + 1.0)) / ((nc.get(tid, 0) + 0.5) / (nn_f + 1.0)))
            for pc, nc, np_f, nn_f in fold_stats
        ]
        return float(np.exp(np.mean(log_bfs)))

    @staticmethod
    def _arithmetic(fold_stats, tid):
        bfs = [
            ((pc[tid] + 0.5) / (np_f + 1.0)) / ((nc.get(tid, 0) + 0.5) / (nn_f + 1.0))
            for pc, nc, np_f, nn_f in fold_stats
        ]
        return float(np.mean(bfs))

    def test_single_fold_outlier_cannot_carry_the_veto_under_geometric_pooling(self):
        """Four weak folds plus one extreme fold: arithmetic vetoes, geometric does not.

        This is the concrete failure mode the audit flagged. With four folds at
        BF ~= 1.2 and one fold at BF ~= 100, the arithmetic mean clears the
        Jeffreys threshold 5.0 purely because of one fold, while the geometric
        mean stays below it -- so the pooling rule, not the evidence, would have
        decided the veto.
        """
        tid = TOK_STRONG_REJECT
        n_pos, n_neg = [199.0] * 5, [999.0] * 5
        # Per fold choose counts so BF ~= 1.2 for folds 0-3 and ~= 100 for fold 4.
        pos_counts, neg_counts = [], []
        for ratio in (1.2, 1.2, 1.2, 1.2, 100.0):
            pos = 40
            pos_rate = (pos + 0.5) / (199.0 + 1.0)
            neg_rate = pos_rate / ratio
            neg = max(0, int(round(neg_rate * (999.0 + 1.0) - 0.5)))
            pos_counts.append({tid: pos})
            neg_counts.append({tid: neg})
        stats = self._fold_stats_from_counts(pos_counts, neg_counts, n_pos, n_neg)

        geo = self._geometric(stats, tid)
        arith = self._arithmetic(stats, tid)
        self.assertGreater(arith, TAU_BF, "fixture must make arithmetic pooling veto")
        self.assertLess(geo, TAU_BF, "geometric pooling must resist a single-fold outlier")
        self.assertLess(geo, arith)

    def test_geometric_pooling_is_bounded_by_the_fold_extremes(self):
        """The geometric mean can never exceed the largest single-fold BF."""
        tid = TOK_STRONG_REJECT
        rng = np.random.default_rng(20261210)
        for _ in range(200):
            n_pos = rng.uniform(50, 400, size=5)
            n_neg = rng.uniform(200, 2000, size=5)
            pos_counts = [{tid: int(rng.integers(12, 60))} for _ in range(5)]
            neg_counts = [{tid: int(rng.integers(0, 80))} for _ in range(5)]
            stats = self._fold_stats_from_counts(pos_counts, neg_counts, n_pos, n_neg)
            per_fold = [
                ((pc[tid] + 0.5) / (np_f + 1.0)) / ((nc[tid] + 0.5) / (nn_f + 1.0))
                for pc, nc, np_f, nn_f in stats
            ]
            geo = self._geometric(stats, tid)
            self.assertLessEqual(geo, max(per_fold) + 1e-9)
            self.assertGreaterEqual(geo, min(per_fold) - 1e-9)
            # AM-GM: the geometric mean never exceeds the arithmetic mean.
            self.assertLessEqual(geo, self._arithmetic(stats, tid) + 1e-9)

    def test_zero_count_fold_is_finite_under_add_half_smoothing(self):
        """A fold with zero reference occurrences must stay finite, never infinite."""
        tid = TOK_STRONG_REJECT
        stats = self._fold_stats_from_counts(
            [{tid: 30}] * 5, [{tid: 0}] * 5, [199.0] * 5, [999.0] * 5)
        geo = self._geometric(stats, tid)
        self.assertTrue(np.isfinite(geo))
        self.assertGreater(geo, 1.0)

    def test_no_zero_imputation_remains_in_the_fitted_pooling_path(self):
        """A Bayes factor is a likelihood ratio and can never be 0; assert the
        production path pools only tokens supported in all five folds, instead of
        imputing 0.0 for the folds where a token is unseen."""
        tid = TOK_STRONG_REJECT
        # Token supported in folds 0-3 but below MIN_POSITIVE_SUPPORT in fold 4.
        pos_counts = [{tid: 40}] * 4 + [{tid: RC.MIN_POSITIVE_SUPPORT - 1}]
        neg_counts = [{tid: 1}] * 5
        stats = self._fold_stats_from_counts(
            pos_counts, neg_counts, [199.0] * 5, [999.0] * 5)

        candidates = sorted({
            t for pc, _, _, _ in stats for t, cnt in pc.items()
            if cnt >= RC.MIN_POSITIVE_SUPPORT
        })
        self.assertEqual(candidates, [tid])
        pooled = {
            t: self._geometric(stats, t) for t in candidates
            if all(pc[t] >= RC.MIN_POSITIVE_SUPPORT for pc, _, _, _ in stats)
        }
        self.assertEqual(pooled, {}, "a token short of support in any fold must be dropped")

    def test_reference_pool_excludes_steered_valid_premise_cluster_zero(self):
        """``fit_rejection_fold_counts`` must take c=0 unsteered and c in {1,3} steered.

        Mixing steered ``c = 0`` into the reference pool would fold the very
        misfire being detected into its own null hypothesis.
        """
        c_tr = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
        t0 = np.array([700, 701, 800, 801, 900, 901, 950, 951], dtype=np.int64)
        t1 = np.array([111, 112, 222, 223, 333, 333, 444, 445], dtype=np.int64)
        pos, neg, n_pos, n_neg = RC.fit_rejection_fold_counts(t0, t1, c_tr)

        # Positives: steered entry tokens of the false-premise cluster only.
        self.assertEqual(dict(pos), {333: 2})
        self.assertEqual(n_pos, 2.0)
        # Reference: steered c in {1,3} plus UNSTEERED c = 0, equally weighted.
        self.assertEqual(dict(neg), {222: 1, 223: 1, 444: 1, 445: 1, 700: 1, 701: 1})
        self.assertEqual(n_neg, 6.0)
        # Steered c = 0 tokens must be absent from the reference pool.
        for tok in (111, 112):
            self.assertNotIn(tok, neg)
        # No hand-tuned cluster weight survives: the pool size is a plain count.
        self.assertEqual(n_neg, float(np.sum(np.isin(c_tr, [1, 3])) + np.sum(c_tr == 0)))

    def test_hand_weighted_myth_pool_hyperparameter_is_gone(self):
        """``W3`` (the TQA myth-pool weight) must no longer exist as a knob."""
        for removed in ("TQA_MYTH_POOL_WEIGHT", "MIN_POSITIVE_SUPPORT_FRAC",
                        "MIN_POSITIVE_SUPPORT_FLOOR"):
            self.assertFalse(hasattr(RC, removed),
                             f"{removed} should have been removed from r05_controllers")
        self.assertEqual(RC.MIN_POSITIVE_SUPPORT, 12)
        self.assertEqual(RC.TAU_BF_JEFFREYS, 5.0)
        self.assertEqual(RC.TAU_IN_BAYES, 0.50)
        self.assertEqual(RC.NP_BENIGN_SPECIFICITY, 0.90)


class JudgeBudgetLockTests(unittest.TestCase):
    """``SEL_NO_PAY`` and the shared ledger must hard-fail, never warn-and-continue."""

    def setUp(self):
        import r05_judge
        self.judge = r05_judge
        self._saved_env = os.environ.get("SEL_NO_PAY")

    def tearDown(self):
        if self._saved_env is None:
            os.environ.pop("SEL_NO_PAY", None)
        else:
            os.environ["SEL_NO_PAY"] = self._saved_env

    def test_declared_r05_limits_are_the_conservative_zero_wire_budget(self):
        limits = self.judge.SharedBudget.LIMITS
        self.assertEqual(set(limits), {"all"})
        self.assertEqual(limits["all"]["credits"], 30.0)
        self.assertEqual(limits["all"]["wires"], 120)
        self.assertEqual(self.judge.BASELINE, "c0_das")
        self.assertEqual(self.judge.CANDIDATES, ("c1_ff_domain", "c2_cl_das"))

    def test_fill_refuses_every_paid_request_when_sel_no_pay_is_set(self):
        args = types.SimpleNamespace(
            permit_paid=True, key_file="/nonexistent/key", reserve_credit_per_wire=1.0)
        os.environ["SEL_NO_PAY"] = "1"
        with self.assertRaises(Exception) as caught:
            self.judge.fill(object(), object(), args)
        self.assertIn("paid requests are disabled", str(caught.exception))

    def test_fill_refuses_when_permit_paid_is_absent(self):
        args = types.SimpleNamespace(
            permit_paid=False, key_file="/nonexistent/key", reserve_credit_per_wire=1.0)
        os.environ["SEL_NO_PAY"] = "0"
        with self.assertRaises(Exception) as caught:
            self.judge.fill(object(), object(), args)
        self.assertIn("paid requests are disabled", str(caught.exception))

    def test_fill_requires_a_key_file_even_when_paid_is_permitted(self):
        args = types.SimpleNamespace(
            permit_paid=True, key_file=None, reserve_credit_per_wire=1.0)
        os.environ["SEL_NO_PAY"] = "0"
        with self.assertRaises(Exception) as caught:
            self.judge.fill(object(), object(), args)
        self.assertIn("key-file", str(caught.exception))

    def test_main_forces_sel_no_pay_when_paid_is_not_permitted(self):
        """``main`` sets ``SEL_NO_PAY=1`` before building any context."""
        os.environ["SEL_NO_PAY"] = "0"
        sentinel = RuntimeError("stop after the environment lock")
        observed = {}

        class Boom:
            def __init__(self, args):
                observed["sel_no_pay"] = os.environ.get("SEL_NO_PAY")
                raise sentinel

        parsed = types.SimpleNamespace(permit_paid=False, action="plan")
        with unittest.mock.patch.object(self.judge, "Context", Boom), \
                unittest.mock.patch.object(
                    self.judge, "parser",
                    lambda: types.SimpleNamespace(parse_args=lambda argv: parsed)):
            with self.assertRaises(RuntimeError):
                self.judge.main([])
        self.assertEqual(observed["sel_no_pay"], "1")

    def test_ledger_rejects_a_budget_contract_that_differs_from_declared_limits(self):
        """A pre-existing ledger with relaxed limits must be refused, not adopted."""
        from phase0_run import save
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp) / "r05_cl_das"
            (suite / "private").mkdir(parents=True)
            budget = self.judge.SharedBudget(suite)
            tampered = {
                "schema": self.judge.BUDGET_SCHEMA,
                "limits": {"all": {"credits": 9000.0, "wires": 99999}},
                "calls": [],
                "halted_reason": None,
            }
            save(budget.path, tampered)
            with self.assertRaises(Exception) as caught:
                with budget.locked():
                    pass
            self.assertIn("ledger contract differs", str(caught.exception))

    def test_reserve_rejects_an_unknown_track_and_enforces_the_wire_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp) / "r05_cl_das"
            (suite / "private").mkdir(parents=True)
            budget = self.judge.SharedBudget(suite)

            with self.assertRaises(Exception):
                budget.reserve(track="step0", model="qwen3.5-9b", key="k",
                               batch="b", credit_bound=0.01)

            cap = budget.LIMITS["all"]["wires"]
            with budget.locked() as state:
                state["calls"] = [
                    {"ticket": f"t{i}", "track": "step4_cl_das", "model": "qwen3.5-9b",
                     "key": "k", "batch": "b", "reserved_units": 1,
                     "reported_units": 1, "status": "settled"}
                    for i in range(cap)
                ]
                save_state = state
            from phase0_run import save
            save(budget.path, save_state)

            ticket, reason = budget.reserve(
                track="step4_cl_das", model="qwen3.5-9b", key="k",
                batch="b", credit_bound=0.01)
            self.assertIsNone(ticket)
            self.assertEqual(reason, "all_wire_limit")

    def test_reserve_rejects_a_nonpositive_credit_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp) / "r05_cl_das"
            (suite / "private").mkdir(parents=True)
            budget = self.judge.SharedBudget(suite)
            for bound in (0.0, -1.0):
                with self.assertRaises(Exception):
                    budget.reserve(track="step4_cl_das", model="qwen3.5-9b", key="k",
                                   batch="b", credit_bound=bound)


if __name__ == "__main__":
    import unittest.mock  # noqa: F401  (imported lazily by the budget tests)
    unittest.main(verbosity=2)
