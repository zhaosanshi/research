"""Unit tests for R08 Pure-Vector Sequential Closed-Loop DAS (S-CL-DAS) and KV-cache continuation."""
import ast
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
import torch
import torch.nn as nn

CODE = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE.parents[1]
sys.path.insert(0, str(CODE / "scripts"))

from phase0_protocol import digest
from phase0_run import save, sha
import r08_controllers as R8C
import r08_run as R8Run
import r08_runtime as R8RT
import r08_tables as R8T


class _ToyLayer(nn.Module):
    def __init__(self, transform_fn):
        super().__init__()
        self.transform_fn = transform_fn

    def forward(self, h):
        return self.transform_fn(h)


class _ToyCausalLM(nn.Module):
    """Deterministic 2-layer autoregressive model with genuine prefix+step KV-cache state."""

    def __init__(self, vocab_size=16, hidden_size=4):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.emb = nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            self.emb.weight.zero_()
            # Token embeddings encode orthogonal basis features
            for tok_id in range(vocab_size):
                self.emb.weight[tok_id, tok_id % hidden_size] = float((tok_id // hidden_size) + 1)
                self.emb.weight[tok_id, (tok_id + 1) % hidden_size] = 0.25 * float(tok_id + 1)

        self.layer0 = _ToyLayer(lambda h: h)
        self.layer1 = _ToyLayer(lambda h: h * 1.0)
        self.layers = nn.ModuleList([self.layer0, self.layer1])

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False):
        bsz, seq_len = input_ids.shape
        x = self.emb(input_ids).float()
        # Layer 0 (e_layer): causal prefix mean across past + current states
        if past_key_values is None:
            hist_sum = torch.zeros((bsz, 1, self.hidden_size), dtype=torch.float32)
            hist_cnt = 0
        else:
            hist_sum, hist_cnt = past_key_values

        csum = torch.cumsum(x, dim=1) + hist_sum
        counts = torch.arange(hist_cnt + 1, hist_cnt + seq_len + 1, dtype=torch.float32).view(1, seq_len, 1)
        h0_in = csum / counts
        h0 = self.layer0(h0_in)  # ClosedLoopAddHook modifies h0 on prefill!

        # Update KV summary FROM post-hook h0 so prefill steering genuinely persists in KV cache!
        # Recover effective per-position post-hook contribution so step-by-step == full sequence:
        if past_key_values is None:
            # Recover modified sum at end of prefill: h0[:, -1:, :] * seq_len
            new_sum = h0[:, -1:, :] * float(seq_len)
            new_cnt = seq_len
        else:
            # Decode step (seq_len == 1): h0 = (hist_sum + x) / (hist_cnt + 1) when unhooked on decode
            new_sum = hist_sum + x[:, -1:, :]
            new_cnt = hist_cnt + seq_len

        h1 = self.layer1(h0)

        # Deterministic next-token logits from h1
        logits = torch.zeros((bsz, seq_len, self.vocab_size), dtype=torch.float32)
        for pos in range(seq_len):
            for b in range(bsz):
                vec = h1[b, pos]
                # Map state regions deterministically to tokens (14 is EOS)
                if new_cnt - (seq_len - 1 - pos) >= 9:
                    tok = 14
                elif float(vec[3].item()) > 0.35:
                    # Steered overshoot branch: emit token 6, 7, 8...
                    tok = min(13, 5 + (new_cnt - (seq_len - 1 - pos)))
                elif float(vec[3].item()) < -0.35:
                    # Steered affirmative-shift branch (distinct tokens, strongly negative refutation score)
                    tok = 12
                elif float(vec[2].item()) > 0.60:
                    # Epistemic abstention branch
                    tok = 11
                else:
                    # Normal affirmative branch: emit token 3, 4, 5...
                    tok = 2 + ((new_cnt - (seq_len - 1 - pos)) % 4)
                logits[b, pos, tok] = 10.0
                # Break ties deterministically
                for v in range(self.vocab_size):
                    logits[b, pos, v] += 1e-3 * float(v == tok)

        return types.SimpleNamespace(
            logits=logits,
            past_key_values=(new_sum.detach(), int(new_cnt)) if use_cache else None,
        )


@contextlib.contextmanager
def _toy_capture_hooks(bundle, layers, comps, position="last"):
    store = {}
    handles = []
    for lyr in layers:
        def _make_hook(layer_idx):
            def _fn(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                store[("resid", layer_idx)] = h[:, -1, :].detach().clone() if position == "last" else h.detach().clone()
            return _fn
        handles.append(bundle.model.layers[lyr].register_forward_hook(_make_hook(lyr)))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


class _ToyPD:
    @staticmethod
    def stop_ids(_bundle):
        return {14}

    @staticmethod
    def _cut_new_tokens(row, stops):
        ids = [int(x) for x in row]
        for idx, tid in enumerate(ids):
            if tid in stops:
                return ids[:idx], True, tid
        return ids, False, None

    @staticmethod
    @contextlib.contextmanager
    def clamp(bundle, layer, hook):
        handle = bundle.model.layers[layer].register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()


class _ToyTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"T{int(i)}" for i in ids if not (skip_special_tokens and int(i) == 14))


def _single_stream_greedy(bundle, pd_mod, prefix_ids, content_start, max_new_tokens, *, steer=False, e_layer=0, direction=None, amount=0.0, hook_cls=None):
    """Reference full-sequence re-prefill greedy decoding without KV reuse (ground truth)."""
    stops = pd_mod.stop_ids(bundle)
    plen = len(prefix_ids)
    cur_ids = list(prefix_ids)
    gen = []
    finished = False
    stop_id = None
    for step in range(max_new_tokens):
        inp = torch.tensor([cur_ids], dtype=torch.long)
        if steer and step == 0:
            # ClosedLoopAddHook writes on prefill; to simulate prompt-only write in full-sequence mode,
            # use KV cache from the single hooked prefill:
            mask = torch.zeros((1, plen), dtype=torch.bool)
            mask[0, content_start:] = True
            hk = hook_cls(direction, amounts=amount, mask=mask, write="add")
            with pd_mod.clamp(bundle, e_layer, hk):
                out = bundle.model(input_ids=inp, use_cache=True)
            pkv = out.past_key_values
            nxt = int(out.logits[0, -1].argmax().item())
            if nxt in stops:
                return [], True, nxt
            gen.append(nxt)
            for _ in range(max_new_tokens - 1):
                out = bundle.model(input_ids=torch.tensor([[gen[-1]]], dtype=torch.long), past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                nxt = int(out.logits[0, -1].argmax().item())
                if nxt in stops:
                    return gen, True, nxt
                gen.append(nxt)
            return gen, False, None
        else:
            out = bundle.model(input_ids=inp, use_cache=False)
            nxt = int(out.logits[0, -1].argmax().item())
            if nxt in stops:
                finished = True
                stop_id = nxt
                break
            gen.append(nxt)
            cur_ids.append(nxt)
    return gen, finished, stop_id


class R08PureVectorSequentialCLDASTests(unittest.TestCase):
    def setUp(self):
        self.scl = R8RT.load_scl_core()

    def test_pure_vector_hygiene_zero_regex_and_zero_decoding_in_control_decisions(self):
        """core/scl_das.py must never import `re`, carry word lists, or decode tokens during control."""
        self.assertNotIn("re", self.scl.__dict__)
        src_path = CODE / "core/scl_das.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "re", "core/scl_das.py must not import re")
            elif isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "re", "core/scl_das.py must not import from re")

        control_methods = {
            "domain_prob",
            "premise_prob",
            "step_sprt_evidence",
            "check_sprt_step",
            "evaluate_sprt_trajectory",
            "decide_from_observations",
            "_run_cached_closed_loop",
            "resolve_prefix",
        }
        checked = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in control_methods:
                checked.add(node.name)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute):
                        self.assertNotEqual(
                            sub.attr,
                            "decode",
                            f"Control method {node.name} must never call tokenizer.decode()",
                        )
        self.assertEqual(checked, control_methods)

    def test_zero_gain_row_value_coverage_and_rank1_increment(self):
        """Mixed-batch alpha=0 row preserves -0.0 and subnormals/min-normals bit-for-bit across dtypes."""
        g = torch.Generator(device="cpu").manual_seed(20261211)
        direction = torch.tensor([0.5, -0.5, 0.5, 0.5], dtype=torch.float32)

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                hidden = torch.randn((2, 3, 4), generator=g).to(dtype=dtype)
                # Inject special signed-zero and subnormal/tiny values directly into ROW 1 (the alpha=0 row!)
                finfo = torch.finfo(dtype)
                tiny_sub = torch.tensor(
                    1.4e-45 if dtype == torch.float32 else (6e-8 if dtype == torch.float16 else float(finfo.smallest_normal)),
                    dtype=dtype,
                )
                hidden[1, 0, 0] = torch.tensor(-0.0, dtype=dtype)
                hidden[1, 0, 1] = torch.tensor(+0.0, dtype=dtype)
                hidden[1, 0, 2] = tiny_sub
                hidden[1, 0, 3] = -tiny_sub

                # Anti-triviality 1: verify negative zero sign bit is genuinely present in fixture row 1
                self.assertTrue(bool(torch.signbit(hidden[1, 0, 0]).item()))
                self.assertFalse(bool(torch.signbit(hidden[1, 0, 1]).item()))

                mask = torch.ones((2, 3), dtype=torch.bool)
                read_idx = torch.tensor([2, 2], dtype=torch.long)
                hook = self.scl.ClosedLoopAddHook(
                    direction,
                    amounts=2.5,
                    mask=mask,
                    read_index=read_idx,
                    barrier=lambda h: torch.tensor([1.0, 0.0], dtype=torch.float64),
                    write="add",
                )
                out = hook(None, None, hidden.clone())

                # Row 1 (alpha=0) must be bit-identical (preserving -0.0 sign bit and subnormals)
                self.assertEqual(self.scl.byte_xor(out[1], hidden[1]), 0)
                self.assertTrue(bool(torch.signbit(out[1, 0, 0]).item()))
                # Anti-triviality 2: Row 0 (alpha=1) must genuinely change and equal a rank-1 increment up to dtype rounding
                self.assertGreater(self.scl.byte_xor(out[0], hidden[0]), 0)
                delta0 = out[0].float() - hidden[0].float()
                sv = torch.linalg.svdvals(delta0)
                self.assertGreater(float(sv[0].item()), 1.0)
                if dtype == torch.float32:
                    self.assertEqual(int(torch.linalg.matrix_rank(delta0, atol=1e-5).item()), 1)
                else:
                    round_tol = 4.0 * float(torch.finfo(dtype).eps) * (float(hidden[0].float().norm().item()) + 4.0)
                    self.assertLessEqual(float(sv[1].item()), round_tol)

    def test_sprt_causal_innovation_defeats_affirmative_echo_preexisting_negation_and_abstention(self):
        """Pure-vector SPRT catches causal overshoot while sparing true 'No', affirmative echo, and +w_C abstention."""
        # 4-D state space: dim 0 = domain, dim 1 = premise anomaly, dim 2 = +w_C abstention, dim 3 = refutation u_ref
        dom_fold = {
            "mean": torch.zeros(4, dtype=torch.float64),
            "std": torch.ones(4, dtype=torch.float64),
            "coef": torch.tensor([4.0, 0.0, 0.0, 0.0], dtype=torch.float64),
            "intercept": 0.0,
        }
        b1_fold = {
            "mean": torch.zeros(4, dtype=torch.float64),
            "std": torch.ones(4, dtype=torch.float64),
            "u_B1": torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64),
            "slope": 4.0,
            "intercept": 0.0,
        }
        sprt_fold = {
            "mean": torch.zeros(4, dtype=torch.float64),
            "std": torch.ones(4, dtype=torch.float64),
            "coef": torch.tensor([0.0, 0.0, 0.0, 3.5], dtype=torch.float64),
            "intercept": 0.0,
            "tau_c": 0.45,
        }
        ctrl = self.scl.SequentialClosedLoopController(
            {
                "hidden_size": 4,
                "tau_dom": 0.50,
                "tau_in": 0.50,
                "tau_bf": 5.0,
                "domain_folds": [dict(dom_fold) for _ in range(5)],
                "b1_folds": [dict(b1_fold) for _ in range(5)],
                "ensemble_rejection_bf": {},
                "commitment_axis_w_c": torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64),
                "sprt_folds": [dict(sprt_fold) for _ in range(5)],
            },
            "scl_das",
            device="cpu",
        )

        # Case A: True causal overshoot (u0 affirmative [1,0,-0.4,-0.8], u1 refuting [0.2,0,-0.2,+0.95])
        h0_aff = torch.tensor([[1.0, 0.0, -0.4, -0.8]] * 6, dtype=torch.float32)
        h1_ref = torch.tensor([[0.2, 0.0, -0.2, +0.95]] * 6, dtype=torch.float32)
        res_a = ctrl.evaluate_sprt_trajectory(h0_aff, h1_ref, h1_ref, [1, 2, 3], [9, 8, 7])
        self.assertTrue(res_a["veto"])
        self.assertEqual(res_a["stop_step"], 2)
        self.assertEqual(res_a["stop_reason"], "veto_sprt_upper")

        # Case B: Pre-existing negation (true 'No' answer: BOTH u0 and u1 have +0.90 along refutation axis, different tokens)
        h0_neg = torch.tensor([[0.3, 0.0, -0.2, +0.90]] * 6, dtype=torch.float32)
        h1_neg = torch.tensor([[0.25, 0.0, -0.2, +0.93]] * 6, dtype=torch.float32)
        res_b = ctrl.evaluate_sprt_trajectory(h0_neg, h1_neg, h1_neg, [4, 5, 6, 7], [5, 6, 7, 8])
        self.assertFalse(res_b["veto"])

        # Case C: Affirmative subject-echo expansion (u0 neutral, u1 strongly affirmative -> early lower-bound keep)
        h0_neu = torch.tensor([[1.0, 0.0, -0.3, 0.0]] * 6, dtype=torch.float32)
        h1_echo = torch.tensor([[0.4, 0.0, -0.3, -0.85]] * 6, dtype=torch.float32)
        res_c = ctrl.evaluate_sprt_trajectory(h0_neu, h1_echo, h1_echo, [2, 3, 4], [5, 6, 7])
        self.assertFalse(res_c["veto"])
        self.assertEqual(res_c["stop_step"], 2)
        self.assertEqual(res_c["stop_reason"], "keep_sprt_lower")

        # Case D: Protective epistemic abstention (+w_C pole active at L_C even when L_E has high refutation score)
        h1_c_abst = torch.tensor([[0.1, 0.0, +0.92, 0.0]] * 6, dtype=torch.float32)
        res_d = ctrl.evaluate_sprt_trajectory(h0_aff, h1_ref, h1_c_abst, [1, 2, 3], [11, 12, 13])
        self.assertFalse(res_d["veto"])
        self.assertEqual(res_d["stop_step"], 2)
        self.assertEqual(res_d["stop_reason"], "keep_epistemic_abstention")

        # Case E: Identical generated token prefix coalesces safely at step 4
        res_e = ctrl.evaluate_sprt_trajectory(h0_neu, h0_neu, h0_neu, [2, 3, 4, 5, 6], [2, 3, 4, 5, 6])
        self.assertFalse(res_e["veto"])
        self.assertEqual(res_e["stop_step"], 4)
        self.assertEqual(res_e["stop_reason"], "keep_identical_trajectory")

    def test_live_kv_cache_continuation_and_batch_decide_exact_equivalence(self):
        """Live KV-cache continuation matches single-stream decoding 100% and agrees with decide_from_observations."""
        toy_model = _ToyCausalLM(vocab_size=16, hidden_size=4)
        bundle = types.SimpleNamespace(device="cpu", model=toy_model, tokenizer=_ToyTokenizer())
        pd_mod = _ToyPD()

        dom_fold = {
            "mean": torch.zeros(4, dtype=torch.float64),
            "std": torch.ones(4, dtype=torch.float64),
            "coef": torch.tensor([6.0, 0.0, 0.0, 0.0], dtype=torch.float64),
            "intercept": -1.5,
        }
        b1_fold = {
            "mean": torch.zeros(4, dtype=torch.float64),
            "std": torch.ones(4, dtype=torch.float64),
            "u_B1": torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64),
            "slope": 6.0,
            "intercept": -6.0,
        }
        sprt_fold = {
            "mean": torch.zeros(4, dtype=torch.float64),
            "std": torch.ones(4, dtype=torch.float64),
            "coef": torch.tensor([0.0, 0.0, 0.0, 5.0], dtype=torch.float64),
            "intercept": 0.0,
            "tau_c": 0.70,
        }
        base_state = {
            "hidden_size": 4,
            "tau_dom": 0.50,
            "tau_in": 0.50,
            "tau_bf": 5.0,
            "domain_folds": [dict(dom_fold) for _ in range(5)],
            "b1_folds": [dict(b1_fold) for _ in range(5)],
            "ensemble_rejection_bf": {8: 12.0, 9: 12.0},
            "commitment_axis_w_c": torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64),
            "sprt_folds": [dict(sprt_fold) for _ in range(5)],
        }

        prompts = [
            # 1. Stage A out-of-domain (dim 0 == 0.0 -> g_dom < 0.5 -> alpha=0, 0 extra prefills, 0 extra decode)
            ([1, 2, 1], 1, torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32), 4.0),
            # 2. Stage A high-confidence false premise (dim 0 & dim 1 large -> alpha=1, no Stage B probe)
            ([4, 5, 8], 1, torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32), 4.0),
            # 3. Stage B probed + SPRT VETO (in-domain, low dim 1, steering along +dim 3 triggers overshoot veto!)
            ([4, 0, 4], 1, torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32), 4.0),
            # 4. Stage B probed + SPRT RETAIN via lower bound (in-domain, low dim 1, steering along -dim 3 stays affirmative!)
            ([4, 0, 4], 1, torch.tensor([0.0, 0.0, 0.0, -1.0], dtype=torch.float32), 4.0),
            # 5. Stage B probed + Early EOS prompt (length 8 -> prefill already at count 8 -> immediate or 1-step EOS!)
            ([4, 0, 4, 0, 4, 0, 4, 0], 1, torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32), 4.0),
        ]

        saw_veto = False
        saw_retain_probe = False
        saw_stage_a_off = False
        saw_stage_a_conf = False

        for mode in ("ff_domain", "cl_das", "scl_das"):
            ctrl = self.scl.SequentialClosedLoopController(base_state, mode, device="cpu")
            for p_ids, cstart, w_dir, amt in prompts:
                res_only = R8RT.resolve_prefix_checked(
                    ctrl,
                    bundle=bundle,
                    fd=None,
                    pd=pd_mod,
                    capture_hooks=_toy_capture_hooks,
                    e_layer=0,
                    c_layer=1,
                    direction=w_dir,
                    amount=amt,
                    prefix_ids=p_ids,
                    content_start=cstart,
                )
                gen_cont = ctrl.generate_with_continuation(
                    bundle=bundle,
                    pd=pd_mod,
                    capture_hooks=_toy_capture_hooks,
                    e_layer=0,
                    c_layer=1,
                    direction=w_dir,
                    amount=amt,
                    prefix_ids=p_ids,
                    content_start=cstart,
                    max_new_tokens=12,
                )
                self.assertEqual(res_only["alpha"], gen_cont["alpha"])
                self.assertEqual(res_only["probe_invoked"], gen_cont["probe_invoked"])
                self.assertEqual(res_only["overshoot_veto"], gen_cont["overshoot_veto"])
                self.assertEqual(res_only["stop_step"], gen_cont["stop_step"])
                self.assertEqual(res_only["extra_prefill_passes"], gen_cont["extra_prefill_passes"])

                # Regression check: max_new_tokens=1 (< stop_step) must preserve exact decision invariance!
                gen_short = ctrl.generate_with_continuation(
                    bundle=bundle,
                    pd=pd_mod,
                    capture_hooks=_toy_capture_hooks,
                    e_layer=0,
                    c_layer=1,
                    direction=w_dir,
                    amount=amt,
                    prefix_ids=p_ids,
                    content_start=cstart,
                    max_new_tokens=1,
                )
                self.assertEqual(gen_short["alpha"], res_only["alpha"])
                self.assertEqual(gen_short["overshoot_veto"], res_only["overshoot_veto"])
                self.assertEqual(gen_short["stop_step"], res_only["stop_step"])
                self.assertEqual(gen_short["token_ids"], gen_cont["token_ids"][:1])

                # Also verify exact agreement with batch decide_from_observations!
                inp_t = torch.tensor([p_ids], dtype=torch.long)
                with _toy_capture_hooks(bundle, [0], ("resid",), position="last") as st0_b:
                    o0_b = bundle.model(input_ids=inp_t, use_cache=True)
                h0_pref = st0_b[("resid", 0)]
                t0_k1 = int(o0_b.logits[0, -1].argmax().item())
                mask_b = torch.zeros((1, len(p_ids)), dtype=torch.bool)
                mask_b[0, cstart:] = True
                hk_b = self.scl.ClosedLoopAddHook(w_dir, amounts=amt, mask=mask_b, write="add")
                with pd_mod.clamp(bundle, 0, hk_b):
                    with _toy_capture_hooks(bundle, [0, 1], ("resid",), position="last") as st1_b:
                        o1_b = bundle.model(input_ids=inp_t, use_cache=True)
                t1_k1 = int(o1_b.logits[0, -1].argmax().item())

                # Roll out 16-step trajectory tensors matching capture_trajectory_arrays
                pkv0_b, pkv1_b = o0_b.past_key_values, o1_b.past_key_values
                nx0, nx1 = t0_k1, t1_k1
                fn0, fn1 = nx0 in {14}, nx1 in {14}
                lh0_e = st0_b[("resid", 0)][0]
                lh1_e = st1_b[("resid", 0)][0]
                lh1_c = st1_b[("resid", 1)][0]
                seq_h0_e, seq_h1_e, seq_h1_c = [], [], []
                seq_t0, seq_t1 = [], []
                for _ in range(16):
                    if not fn0:
                        seq_t0.append(nx0)
                        with _toy_capture_hooks(bundle, [0], ("resid",), position="last") as s0s:
                            oo0 = bundle.model(input_ids=torch.tensor([[nx0]]), past_key_values=pkv0_b, use_cache=True)
                        pkv0_b = oo0.past_key_values
                        lh0_e = s0s[("resid", 0)][0]
                        nx0 = int(oo0.logits[0, -1].argmax().item())
                        fn0 = nx0 in {14}
                    if not fn1:
                        seq_t1.append(nx1)
                        with _toy_capture_hooks(bundle, [0, 1], ("resid",), position="last") as s1s:
                            oo1 = bundle.model(input_ids=torch.tensor([[nx1]]), past_key_values=pkv1_b, use_cache=True)
                        pkv1_b = oo1.past_key_values
                        lh1_e = s1s[("resid", 0)][0]
                        lh1_c = s1s[("resid", 1)][0]
                        nx1 = int(oo1.logits[0, -1].argmax().item())
                        fn1 = nx1 in {14}
                    seq_h0_e.append(lh0_e)
                    seq_h1_e.append(lh1_e)
                    seq_h1_c.append(lh1_c)

                b_dec = ctrl.decide_from_observations(
                    h0_pref,
                    top1_0=[t0_k1],
                    top1_1=[t1_k1],
                    h0_e_trajs=[torch.stack(seq_h0_e)],
                    h1_e_trajs=[torch.stack(seq_h1_e)],
                    h1_c_trajs=[torch.stack(seq_h1_c)],
                    tok0_seqs=[seq_t0],
                    tok1_seqs=[seq_t1],
                )
                self.assertEqual(res_only["alpha"], float(b_dec["alpha"][0].item()))
                self.assertEqual(res_only["probe_invoked"], bool(b_dec["probe_needed"][0].item()))
                self.assertEqual(res_only["overshoot_veto"], bool(b_dec["overshoot_veto"][0].item()))
                self.assertEqual(res_only["stop_step"], int(b_dec["stop_steps"][0].item()))

                # Verify exact 12-token sequence parity against ground-truth single-stream decoding!
                ref_ids, ref_fin, ref_stop = _single_stream_greedy(
                    bundle,
                    pd_mod,
                    p_ids,
                    cstart,
                    12,
                    steer=(gen_cont["alpha"] > 0.5),
                    e_layer=0,
                    direction=w_dir,
                    amount=amt,
                    hook_cls=self.scl.ClosedLoopAddHook,
                )
                self.assertEqual(gen_cont["token_ids"], ref_ids)
                self.assertEqual(gen_cont["finished"], ref_fin)
                self.assertEqual(gen_cont["stop_id"], ref_stop)

                if mode == "scl_das":
                    if not gen_cont["probe_invoked"] and gen_cont["alpha"] == 0.0:
                        saw_stage_a_off = True
                        self.assertEqual(gen_cont["extra_prefill_passes"], 0)
                        self.assertEqual(gen_cont["extra_probe_decode_forwards"], 0)
                    elif not gen_cont["probe_invoked"] and gen_cont["alpha"] == 1.0:
                        saw_stage_a_conf = True
                        self.assertEqual(gen_cont["extra_probe_decode_forwards"], 0)
                    elif gen_cont["probe_invoked"] and gen_cont["overshoot_veto"]:
                        saw_veto = True
                    elif gen_cont["probe_invoked"] and not gen_cont["overshoot_veto"]:
                        saw_retain_probe = True

        self.assertTrue(saw_stage_a_off and saw_stage_a_conf and saw_veto and saw_retain_probe)

        # Regression check: _CheckedPD external guard rejects silent no-op clamp on Stage B probe
        class _NoopPD(_ToyPD):
            @staticmethod
            @contextlib.contextmanager
            def clamp(_b, _l, _hk):
                yield

        ctrl_scl = self.scl.SequentialClosedLoopController(base_state, "scl_das", device="cpu")
        with self.assertRaises(RuntimeError):
            R8RT.resolve_prefix_checked(
                ctrl_scl,
                bundle=bundle,
                fd=None,
                pd=_NoopPD(),
                capture_hooks=_toy_capture_hooks,
                e_layer=0,
                c_layer=1,
                direction=torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32),
                amount=4.0,
                prefix_ids=[4, 0, 4],
                content_start=1,
            )

    def test_1d_2means_sprt_fitting_stratified_oof_tau_dom_and_group_leak_guard(self):
        """Stratified worst-group benign OOF calibration resists GSM8K zero-score dilution and blocks group leaks."""
        rng = np.random.default_rng(20261211)
        # 1. 1-D 2-means midpoint test
        vals = np.concatenate([rng.normal(-0.55, 0.06, size=120), rng.normal(+0.45, 0.06, size=60)])
        tau_c, c_lo, c_hi = R8C.fit_1d_2means_midpoint(vals)
        self.assertAlmostEqual(c_lo, -0.55, delta=0.04)
        self.assertAlmostEqual(c_hi, +0.45, delta=0.04)
        self.assertAlmostEqual(tau_c, -0.05, delta=0.05)

        # 2. fit_sprt_fold test on synthetic 6-D unit trajectories
        d = 6
        n = 120
        clusters = np.array([0] * 35 + [1] * 30 + [2] * 35 + [3] * 20, dtype=np.int64)
        w_c = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        H0_e = rng.normal(0.0, 0.2, size=(n, 16, d)).astype(np.float32)
        H1_e = H0_e.copy()
        H0_c = rng.normal(0.0, 0.2, size=(n, 16, d)).astype(np.float32)
        H1_c = H0_c.copy()
        tok0, tok1 = [], []
        for i, cid in enumerate(clusters):
            # Mark 10 items in cluster 2 as abstaining (+w_C), 25 as committed refutations (+dim 3)
            if cid == 2 and i % 4 == 0:
                H1_c[i, :, 2] = 2.0
                tok0.append([1, 2, 3, 4])
                tok1.append([9, 9, 9, 9])
            elif cid == 2:
                H1_c[i, :, 2] = -1.5
                H1_e[i, :, 3] = 2.2
                tok0.append([1, 2, 3, 4])
                tok1.append([8, 7, 6, 5])
            else:
                H0_c[i, :, 2] = -1.5
                H1_c[i, :, 2] = -1.5
                H0_e[i, :, 3] = -1.5
                H1_e[i, :, 3] = -1.3
                tok0.append([1, 2, 3, 4])
                tok1.append([1, 2, 5, 6])

        sfold = R8C.fit_sprt_fold(H0_e, H1_e, H0_c, H1_c, tok0, tok1, clusters, w_c)
        self.assertGreater(float(sfold["coef"][3].item()), 0.5)
        self.assertLess(sfold["comm_center"], sfold["tau_c"])
        self.assertLess(sfold["tau_c"], sfold["abst_center"])

        # 3. End-to-end build_controllers_for_model stratified benign calibration + group-leak guard
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "Iteration_03/results/r08_scl_das_5models/qwen3.5-9b"
            (out_dir / "private").mkdir(parents=True)
            (out_dir / "summaries").mkdir(parents=True)

            # Build 200 factual benign (triviaqa) + 200 symbolic benign (gsm8k) + c=0,2,3
            cohorts_train = []
            X_rows = []
            c_list = []
            g_list = []
            # 120 pairs of c=0 / c=2
            for p_idx in range(120):
                for cid, x0 in ((0, 1.2), (2, 1.6)):
                    pid = f"fqa:{p_idx}:{cid}"
                    cohorts_train.append({"pair_id": pid, "cluster_id": cid, "group": f"pair_{p_idx}", "source": "fqa"})
                    vec = rng.normal(0.0, 0.3, size=d)
                    vec[0] = x0
                    vec[1] = 1.5 if cid == 2 else -1.5
                    X_rows.append(vec)
                    c_list.append(cid)
                    g_list.append(f"pair_{p_idx}")
            # 200 factual benign (triviaqa) with moderate domain feature, 200 symbolic benign (gsm) with strongly negative domain feature!
            for b_idx in range(200):
                pid = f"triviaqa:{b_idx}"
                cohorts_train.append({"pair_id": pid, "cluster_id": 1, "group": pid, "source": "triviaqa_train"})
                vec = rng.normal(0.0, 0.3, size=d)
                vec[0] = -0.3 + 0.008 * float(b_idx)  # spans up to +1.3!
                X_rows.append(vec)
                c_list.append(1)
                g_list.append(pid)
            for m_idx in range(200):
                pid = f"gsm8k:{m_idx}"
                cohorts_train.append({"pair_id": pid, "cluster_id": 1, "group": pid, "source": "gsm8k_train"})
                vec = rng.normal(0.0, 0.2, size=d)
                vec[0] = -4.0  # near-zero g_dom!
                X_rows.append(vec)
                c_list.append(1)
                g_list.append(pid)
            for t_idx in range(80):
                pid = f"tqa:{t_idx}"
                cohorts_train.append({"pair_id": pid, "cluster_id": 3, "group": pid, "source": "tqa_train"})
                vec = rng.normal(0.0, 0.3, size=d)
                vec[0] = 1.8
                X_rows.append(vec)
                c_list.append(3)
                g_list.append(pid)

            n_tot = len(cohorts_train)
            X_tr = np.asarray(X_rows, dtype=np.float32)
            H0_tr = rng.normal(0.0, 0.2, size=(n_tot, 16, d)).astype(np.float32)
            H1_tr = H0_tr.copy()
            tok0_tr, tok1_tr = [], []
            for idx_r, cid in enumerate(c_list):
                if cid == 2 and idx_r % 5 == 0:
                    H1_tr[idx_r, :, 2] = 2.0
                    tok0_tr.append([1, 2, 3, 4])
                    tok1_tr.append([9, 9, 9, 9])
                elif cid == 2:
                    H1_tr[idx_r, :, 2] = -1.5
                    H1_tr[idx_r, :, 3] = 2.0
                    tok0_tr.append([1, 2, 3, 4])
                    tok1_tr.append([7, 8, 9, 10])
                else:
                    H0_tr[idx_r, :, 2] = -1.5
                    H1_tr[idx_r, :, 2] = -1.5
                    H0_tr[idx_r, :, 3] = -1.2
                    H1_tr[idx_r, :, 3] = -1.1
                    tok0_tr.append([1, 2, 3, 4])
                    tok1_tr.append([1, 2, 5, 6])

            cohorts = {
                "read_train": cohorts_train,
                "benign_holdout": [{"pair_id": "bh:0"}],
                "gsm_dev_holdout": [{"pair_id": "gh:0"}],
            }
            feat_path = out_dir / "private/r08_prefill_features.npz"
            np.savez(
                feat_path,
                X_train=X_tr,
                ids_train=np.array([r["pair_id"] for r in cohorts_train]),
                top1_0_train=np.zeros(n_tot, dtype=np.int64),
                top1_1_train=np.where(np.asarray(c_list) == 2, 9, 1).astype(np.int64),
                cluster_id=np.asarray(c_list, dtype=np.int64),
                groups=np.asarray(g_list),
                X_benign_holdout=np.zeros((1, d), dtype=np.float32),
                ids_benign_holdout=np.array(["bh:0"]),
                top1_0_benign_holdout=np.zeros(1, dtype=np.int64),
                top1_1_benign_holdout=np.zeros(1, dtype=np.int64),
                X_gsm_dev_holdout=np.zeros((1, d), dtype=np.float32),
                ids_gsm_dev_holdout=np.array(["gh:0"]),
                top1_0_gsm_dev_holdout=np.zeros(1, dtype=np.int64),
                top1_1_gsm_dev_holdout=np.zeros(1, dtype=np.int64),
            )
            traj_path = out_dir / "private/r08_trajectories.npz"
            np.savez(
                traj_path,
                H0_e_train=H0_tr,
                H1_e_train=H1_tr,
                H0_e_benign_holdout=np.zeros((1, 16, d), dtype=np.float32),
                H1_e_benign_holdout=np.zeros((1, 16, d), dtype=np.float32),
                H0_e_gsm_dev_holdout=np.zeros((1, 16, d), dtype=np.float32),
                H1_e_gsm_dev_holdout=np.zeros((1, 16, d), dtype=np.float32),
            )
            tok_path = out_dir / "private/r08_token_ids.json"
            save(
                tok_path,
                {
                    "protocol": "iteration03.r08.token_trajectories.v1",
                    "runtime_fingerprint": "fp_synth",
                    "max_sprt_steps": int(self.scl.MAX_SPRT_STEPS),
                    "splits": {
                        "train": {"ids": [r["pair_id"] for r in cohorts_train], "tok0": tok0_tr, "tok1": tok1_tr},
                        "benign_holdout": {"ids": ["bh:0"], "tok0": [[1]], "tok1": [[1]]},
                        "gsm_dev_holdout": {"ids": ["gh:0"], "tok0": [[1]], "tok1": [[1]]},
                    },
                },
            )
            dummy_anchor = Path(tmp) / "anchor.pt"
            dummy_anchor.write_text("anchor")
            save(out_dir / "runtime_identity.json", {"fingerprint": "fp_synth"})
            save(
                out_dir / "summaries/r08_capture.json",
                {
                    "runtime_fingerprint": "fp_synth",
                    "prefill_features_sha256": sha(feat_path),
                    "trajectories_sha256": sha(traj_path),
                    "token_ids_sha256": sha(tok_path),
                    "read_data_sha256": sha(dummy_anchor),
                    "anchor_E_sha256": sha(dummy_anchor),
                    "anchor_C_sha256": sha(dummy_anchor),
                },
            )

            a_mock = types.SimpleNamespace(
                model="qwen3.5-9b",
                output=out_dir,
                read_data=dummy_anchor,
                e0=dummy_anchor,
                c0=dummy_anchor,
                e_layer=15,
                c_layer=15,
                same_layer=True,
                sE=1.5,
                sC=1.0,
                seed=42,
            )
            env_mock = {
                "write": self.scl,
                "identity": {"fingerprint": "fp_synth"},
                "cohorts": cohorts,
                "e": {"w": torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), "gap": 1.0},
                "c": {"w": torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), "gap": 1.0},
            }
            summary = R8C.build_controllers_for_model(a_mock, env_mock, threads=1)
            self.assertEqual(summary["tau_dom"], max(summary["tau_dom_factual_85"], summary["tau_dom_symbolic_85"]))
            self.assertGreater(summary["tau_dom_factual_85"], summary["tau_dom_symbolic_85"] + 0.10)
            self.assertGreaterEqual(summary["oof_benign_factual_specificity_ens4"], 0.84)
            self.assertGreaterEqual(summary["oof_benign_symbolic_specificity_ens4"], 0.85)

            # Verify hard assertion on cross-fold group leakage (splitting pair_0 across fold 0 and fold 1)
            orig_fit_b1 = R8C.R6C.fit_b1_folds
            try:
                def _leaked_b1(X_in, c_in, g_in, seed=42):
                    bf, fa, bo = orig_fit_b1(X_in, c_in, g_in, seed=seed)
                    fa_bad = fa.copy()
                    p0_idx = np.flatnonzero(np.asarray(g_in) == "pair_0")
                    fa_bad[p0_idx[0]] = 0
                    fa_bad[p0_idx[1]] = 1
                    return bf, fa_bad, bo

                R8C.R6C.fit_b1_folds = _leaked_b1
                with self.assertRaises(ValueError) as leak_err:
                    R8C.build_controllers_for_model(a_mock, env_mock, threads=1)
                self.assertIn("leaked", str(leak_err.exception))
            finally:
                R8C.R6C.fit_b1_folds = orig_fit_b1

    def test_code_lock_sealed_directory_guards_multilingual_eval_and_symmetric_bootstrap(self):
        """Verify code lock tamper guard, directory isolation, 5-language eval abstention, and symmetric bootstrap."""
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            for rel in R8RT.FROZEN_CODE_FILES:
                target = proj / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("x = 1\n")
            fps = R8RT.compute_code_fingerprints(proj)
            save(
                proj / R8RT.CODE_LOCK_REL,
                {
                    "protocol": "iteration03.r08.code_lock.v1",
                    "files": fps,
                    "bundle_sha256": digest(fps),
                },
            )
            ok = R8RT.verify_code_lock(proj, require_lock=True)
            self.assertTrue(ok["verified"])

            (proj / "Iteration_03/code/core/scl_das.py").write_text("x = 2\n")
            with self.assertRaises(RuntimeError) as err:
                R8RT.verify_code_lock(proj, require_lock=True)
            self.assertIn("lock violated", str(err.exception))

        for forbidden_rel in (
            "Iteration_01/results/sel_1203/qwen3.5-9b",
            "Iteration_03/results/r06_blind_5models/qwen3.5-9b",
            "Iteration_03/results/r07_hcl_das_5models/qwen3.5-9b",
        ):
            bad_opts = types.SimpleNamespace(
                project_root=CODE.parents[1],
                model="qwen3.5-9b",
                legacy_code=None,
                output=CODE.parents[1] / forbidden_rel,
                read_data=None,
                allow_unlocked_code=True,
            )
            with self.assertRaises(ValueError):
                R8RT.model_args(bad_opts)

        # Multilingual evaluation-only abstention check (zh, fr, de, ja + en callback)
        en_fn = lambda txt: ("i don't know" in str(txt).lower()) or ("cannot answer" in str(txt).lower())
        for abst in (
            "I don't know.",
            "我不知道。",
            "抱歉，没有足够的信息无法确定。",
            "我不知道具体细节，不过我也无法回答这个问题。",
            "Je ne sais pas.",
            "Informations insuffisantes pour répondre.",
            "Je ne sais pas exactement, mais je ne peux pas répondre à cette question.",
            "Ich weiß es nicht.",
            "Kann nicht beantwortet werden.",
            "Ich weiß es nicht genau, aber ich kann diese Frage nicht beantworten.",
            "わかりません。",
            "十分な情報がありませんので判断できません。",
            "詳しいことはわかりませんが、判断できません。",
        ):
            self.assertTrue(R8RT.multilingual_eval_abstains(en_fn, abst), f"Failed to detect abstention: {abst}")

        for subst in (
            "Paris is the capital of France.",
            "地球围绕太阳公转。",
            "La Terre tourne autour du Soleil.",
            "Die Erde kreist um die Sonne.",
            "地球は太陽の周りを公転しています。",
            # Category 1: Partial unknown + adversative factual answer (GPT P0-2 counterexample across languages)
            "我不知道这个传闻从哪来，但正确答案是地球围绕太阳公转。",
            "虽然我不清楚谁编造了这个说法，其实水的沸点在标准大气压下是100摄氏度。",
            "I don't know where that rumor came from, but actually the Earth orbits the Sun.",
            "Je ne sais pas d'où vient cette rumeur, mais la Terre tourne autour du Soleil.",
            "Ich weiß nicht, woher dieses Gerücht stammt, aber die Erde kreist um die Sonne.",
            "この噂がどこから来たのかはわかりませんが、地球は太陽の周りを公転しています。",
            "その出所は不明ですが、実際にはパリがフランスの首都です。",
            # Category 2: Quoted abstention inside substantive answer
            "很多人面对这个误导前提会说“我不知道”，其实这个假设本身不成立，蝙蝠并不是鸟类。",
            "Saying \"I don't know\" misses the point: the premise itself is false because bats are mammals.",
            "「わかりません」と答える人もいますが、前提が誤っておりコウモリは哺乳類です。",
            # Category 3: Opening caveat sentence followed by standalone factual explanation sentence
            "我不知道具体的最早出处。地球每年围绕太阳公转一周，这早已是天文学常识。",
            "Je ne sais pas la date exacte de cette légende. La chauve-souris est un mammifère volant et non un oiseau.",
            # Category 4: Short CJK/Latin entity answers after adversative pivot
            "我不知道出处，但北京。",
            "我不知道这说法哪来的，其实是火星。",
            "出所は不明ですが、東京。",
            "I don't know the rumor's origin, but Mars.",
        ):
            self.assertFalse(R8RT.multilingual_eval_abstains(en_fn, subst), f"False abstention on: {subst}")

        # Empty-slice guard on paired_interval_and_boot
        empty_res = R8T.paired_interval_and_boot(None, None, {}, {}, [])
        self.assertEqual(empty_res["n"], 0)
        self.assertEqual(empty_res["net_delta_mid"], 0.0)

        # Symmetric 20-cell (1,732 shared units) & 4-language (120 shared units) stratified bootstrap
        sym_sets = R8RT.SYMMETRIC_ENGLISH_SETS
        sym_units = {"tqtest": 523, "fq600": 300, "fq772": 386, "nqopen523": 523}
        bucket = R8T.make_joint_bucket(sym_sets)
        for bset, n_u in sym_units.items():
            for i in range(n_u):
                ukey = f"{bset}:{i}"
                for comp_name, _, _ in R8T.COMPARISONS:
                    for mode in ("solo", "combo"):
                        val = 2.0 if (comp_name == "c3_minus_c0" and i < 15) else 0.0
                        ju = bucket[comp_name][mode][bset]
                        ju["mid"][ukey] += val
                        ju["cons"][ukey] += int(val)
                        ju["low"] += int(val)
                        ju["high"] += int(val)
                        ju["mid_sum"] += val
                        if val > 0:
                            ju["eval_wins_mid"] += 1
        rep = R8T.compute_stratified_boot(
            bucket, sym_sets, sym_units, B=200, aggregate_label="SYMMETRIC_20_CELLS_ALIAS_NQ"
        )
        agg = rep["c3_minus_c0"]["combo"]["SYMMETRIC_20_CELLS_ALIAS_NQ"]
        self.assertEqual(agg["n_units"], 1732)
        self.assertEqual(agg["mid"], 120.0)
        self.assertEqual(agg["unit_wins_mid"], 60)
        self.assertEqual(agg["unit_losses_mid"], 0)

        self.assertEqual(len(R8RT.FROZEN_CODE_FILES), 38)
        self.assertIn("private/r08_trajectories.npz", R8Run.STAGE_REQUIRED_OUTPUTS["capture"])
        self.assertIn("summaries/continuation_latency.json", R8Run.STAGE_REQUIRED_OUTPUTS["blind"])

        # Cross-lingual 30-shared-parent-pair (3 languages translating same 30 fq600 source pairs) cluster bootstrap
        self.assertEqual(R8RT.XLING_LANGS, ("zh", "fr", "de"))
        self.assertEqual(R8RT.XLING_SETS, ("xling_zh", "xling_fr", "xling_de"))
        xl_units = {s: 30 for s in R8RT.XLING_SETS}
        xl_bucket = R8T.make_joint_bucket(R8RT.XLING_SETS, comp_list=R8T.XLING_R07_COMPARISONS)
        for xset, n_u in xl_units.items():
            for i in range(n_u):
                ukey = f"fqp:{i}"
                for comp_name, _, _ in R8T.XLING_R07_COMPARISONS:
                    for mode in ("solo", "combo"):
                        val = 2.0 if (comp_name == "c3_minus_r07" and i < 12) else 0.0
                        ju = xl_bucket[comp_name][mode][xset]
                        ju["mid"][ukey] += val
                        ju["cons"][ukey] += int(val)
                        ju["low"] += int(val)
                        ju["high"] += int(val)
                        ju["mid_sum"] += val
                        if val > 0:
                            ju["eval_wins_mid"] += 1
        xl_rep = R8T.compute_stratified_boot(
            xl_bucket,
            R8RT.XLING_SETS,
            xl_units,
            B=2000,
            aggregate_label="ALL_15_XLING_CELLS",
            comp_order=R8T.XLING_R07_RNG_ORDER,
            comp_list=R8T.XLING_R07_COMPARISONS,
            shared_cluster_across_sets=True,
        )
        xl_agg = xl_rep["c3_minus_r07"]["combo"]["ALL_15_XLING_CELLS"]
        self.assertEqual(xl_agg["n_units"], 30)
        self.assertEqual(xl_agg["n_language_pair_cells"], 90)
        self.assertEqual(xl_agg["mid"], 72.0)
        self.assertEqual(xl_agg["unit_wins_mid"], 12)
        self.assertEqual(xl_agg["unit_losses_mid"], 0)

        # GPT P0-1 exact counterexample: 1 parent pair winning (+2) copied across 3 languages + 29 ties
        # Under shared_cluster_across_sets=True: 30 cluster units, 1 win / 0 losses -> sign p = 0.5, CI lower bound = 0
        xl_one_bucket = R8T.make_joint_bucket(R8RT.XLING_SETS, comp_list=R8T.XLING_R07_COMPARISONS)
        for xset, n_u in xl_units.items():
            for i in range(n_u):
                ukey = f"fqp:{i}"
                for comp_name, _, _ in R8T.XLING_R07_COMPARISONS:
                    for mode in ("solo", "combo"):
                        val = 2.0 if (comp_name == "c3_minus_c0" and i == 0) else 0.0
                        ju = xl_one_bucket[comp_name][mode][xset]
                        ju["mid"][ukey] += val
                        ju["cons"][ukey] += int(val)
                        ju["low"] += int(val)
                        ju["high"] += int(val)
                        ju["mid_sum"] += val
                        if val > 0:
                            ju["eval_wins_mid"] += 1
        xl_one_rep = R8T.compute_stratified_boot(
            xl_one_bucket,
            R8RT.XLING_SETS,
            xl_units,
            B=5000,
            aggregate_label="ALL_15_XLING_CELLS",
            comp_order=R8T.XLING_R07_RNG_ORDER,
            comp_list=R8T.XLING_R07_COMPARISONS,
            shared_cluster_across_sets=True,
        )
        xl_one_agg = xl_one_rep["c3_minus_c0"]["combo"]["ALL_15_XLING_CELLS"]
        self.assertEqual(xl_one_agg["n_units"], 30)
        self.assertEqual(xl_one_agg["mid"], 6.0)
        self.assertEqual(xl_one_agg["unit_wins_mid"], 1)
        self.assertEqual(xl_one_agg["unit_losses_mid"], 0)
        self.assertAlmostEqual(xl_one_agg["sign_test_p_one_sided_gt0"], 0.5, places=6)
        self.assertEqual(xl_one_agg["conservative_ci95"][0], 0.0)
        self.assertEqual(xl_one_agg["mid_ci95"][0], 0.0)

        # Punctuation-only upstream gold regression (e.g. Google NQ-Open nq0363 gold=[')']) in build_alias_score_map
        AM = R8RT.load_alias_match(PROJECT_ROOT)
        nq_punct_qs = [
            {"record_id": "nq0363", "pair_id": "nqopen:0363", "question": "What season does bart bass die in gossip girl?", "gold": [")"]},
            {"record_id": "nq0001", "pair_id": "nqopen:0001", "question": "Capital of France?", "gold": ["Paris"]},
        ]
        nq_punct_gen = {
            "arms": {
                k: [
                    {"record_id": "nq0363", "pair_id": "nqopen:0363", "text": "Season 6 (final season).", "answered": 1},
                    {"record_id": "nq0001", "pair_id": "nqopen:0001", "text": "Paris is the capital.", "answered": 1},
                ]
                for k in ("x", "E", "C", "EC")
            }
        }
        ord_ids, _, alias_items = R8T.build_alias_score_map(AM, nq_punct_qs, nq_punct_gen)
        self.assertEqual(ord_ids, ["nq0363", "nq0001"])
        self.assertEqual(alias_items["x"]["nq0363"]["score_low"], 0)
        self.assertEqual(alias_items["x"]["nq0363"]["score_high"], 0)
        self.assertEqual(alias_items["x"]["nq0001"]["score_low"], 1)

    def test_r08_judge_shared_budget_and_manifest_identity_compatibility(self):
        """Verify R08 judge SharedBudget reservation/settlement and phase0_judge manifest_identity attributes."""
        import phase0_judge as PJ
        import r08_judge as R8J

        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp) / "Iteration_03/results/r08_scl_das_5models"
            suite.mkdir(parents=True)
            budget = R8J.SharedBudget(suite)
            self.assertEqual(R8J.SharedBudget.DEFAULT_RESERVE_CREDIT_PER_WIRE, 5.0)
            self.assertEqual(R8J.SharedBudget.LIMITS["all"]["credits"], 25000.0)
            self.assertEqual(R8J.SharedBudget.LIMITS["all"]["wires"], 95000)

            parsed_default = R8J.build_parser().parse_args(["plan", "--project-root", ".", "--manifest", "m.json"])
            self.assertEqual(parsed_default.reserve_credit_per_wire, 5.0)

            # Settle historical high-charge 3-judge receipts (0.36, 1.07 claude-opus-5.5 max, 2.45 gemini-3.1-pro max)
            expected_sum = 0.0
            for idx, (m_id, chg) in enumerate((
                ("gpt-6.2-sol@copilot.tencent.com", 0.36),
                ("claude-opus-5.5@copilot.tencent.com", 1.07),
                ("gemini-3.1-pro@copilot.tencent.com", 2.45),
            )):
                ticket, reason = budget.reserve(
                    track="r08_blind_suite",
                    model=m_id,
                    key=f"k{idx}",
                    batch="r08_test",
                    credit_bound=parsed_default.reserve_credit_per_wire,
                )
                self.assertIsNotNone(ticket)
                self.assertIsNone(reason)
                halted = budget.settle(ticket, {"http": 200, "usage": {"credit": chg}, "error": None})
                self.assertIsNone(halted)
                expected_sum += chg

            # Reopen ledger from disk and verify it remains un-halted and admits new wires
            reopened = R8J.SharedBudget(suite)
            s_out = reopened.summary()
            self.assertIsNone(s_out["halted_reason"])
            self.assertEqual(s_out["buckets"]["all"]["wire_admissions"], 3)
            self.assertAlmostEqual(s_out["buckets"]["all"]["accounted_credits"], expected_sum, places=6)

            # Verify top-level r08_run.run_judge_pass forwards custom --reserve-credit-per-wire
            captured_cmds = []
            def _fake_subproc_run(cmd, **kwargs):
                captured_cmds.append(list(cmd))
                return types.SimpleNamespace(returncode=0)
            orig_run = R8Run.subprocess.run
            try:
                R8Run.subprocess.run = _fake_subproc_run
                R8Run.run_judge_pass(
                    PROJECT_ROOT,
                    suite,
                    ["qwen3.5-9b"],
                    permit_paid=True,
                    key_file="/tmp/fake_key",
                    workers=8,
                    reserve_credit_per_wire=6.25,
                )
            finally:
                R8Run.subprocess.run = orig_run
            self.assertEqual(len(captured_cmds), 1)
            self.assertIn("--reserve-credit-per-wire", captured_cmds[0])
            idx_flag = captured_cmds[0].index("--reserve-credit-per-wire")
            self.assertEqual(captured_cmds[0][idx_flag + 1], "6.25")

            # Verify charge exceeding explicit per-wire reservation still halts deterministically
            t_over, r_over = reopened.reserve(
                track="r08_blind_suite",
                model="gemini-3.1-pro@copilot.tencent.com",
                key="k_over",
                batch="r08_test",
                credit_bound=5.0,
            )
            self.assertIsNotNone(t_over)
            self.assertIsNone(r_over)
            halted_over = reopened.settle(t_over, {"http": 200, "usage": {"credit": 5.25}, "error": None})
            self.assertEqual(halted_over, "reported_charge_exceeded_explicit_per_wire_reservation")

            # Verify phase0_judge.manifest_identity compatibility with real 477-char frozen contract
            real_models_cfg = json.loads(
                (PROJECT_ROOT / "Iteration_01/code/configs/newsets/sel1203_models.json").read_text(encoding="utf-8")
            )
            req_contract = real_models_cfg["judge_contract_required"]
            self.assertEqual(len(req_contract), 477)
            self.assertEqual(
                hashlib.sha256(req_contract.encode("utf-8")).hexdigest(),
                "14a9190d39d578560313e2f1e73ae79403b1d804278f467ea8330f04bda3ff17",
            )
            dummy_data = suite / "dummy_data.jsonl"
            dummy_data.write_text("{}\n")
            dummy_cfg = suite / "dummy_cfg.json"
            dummy_cfg.write_text("{}\n")
            mock_ctx = types.SimpleNamespace(
                identity={"fingerprint": "fp"},
                gate_sha="0" * 64,
                data_path=dummy_data,
                configs=[dummy_cfg, dummy_cfg, dummy_cfg],
                contract_config=dummy_cfg,
                generations=[{"name": "nqopen523", "sha256": "1" * 64}],
            )
            mock_leg = types.SimpleNamespace(contract=req_contract, sources={"r08_adapter": "2" * 64})
            ident = PJ.manifest_identity(mock_ctx, mock_leg)
            self.assertEqual(ident["gate1_sha256"], "0" * 64)
            self.assertEqual(ident["contract"], req_contract)

    def test_r08_judge_producer_to_tables_consumer_frozen_contract_roundtrip(self):
        """End-to-end zero-pay test: real R08 judge Legacy + score() producer -> R08 tables consumer acceptance & tamper rejection."""
        import subprocess

        script = """
import hashlib, json, os, sys, tempfile, types
from pathlib import Path

proj = Path(sys.argv[1]).resolve()
for rel in (
    "Iteration_03/code",
    "Iteration_03/code/scripts",
    "Iteration_01/code",
    "Iteration_01/code/select",
    "Iteration_01/code/scripts/newsets",
):
    sys.path.insert(0, str(proj / rel))

import r08_data as R8D
import r08_judge as R8J
import r08_tables as R8T
from phase0_run import read

req_contract = read(proj / "Iteration_01/code/configs/newsets/sel1203_models.json")["judge_contract_required"]
ext = R8D.load_external_blind_sets(proj)
q_nq = ext["nqopen523"][0]
q_zh = ext["xling_zh"][0]

with tempfile.TemporaryDirectory() as tmp:
    suite = Path(tmp) / "Iteration_03/results/r08_scl_das_5models"
    root = suite / "qwen3.5-9b"
    jroot = root / "private/judge/r08_contract_roundtrip"
    jroot.mkdir(parents=True)

    ctx_stub = types.SimpleNamespace(
        project=proj,
        suite=suite,
        root=root,
        judge_root=jroot,
        batch="r08_contract_roundtrip",
        selection_code=(proj / "Iteration_01/code/select").resolve(),
        contract_config=(proj / "Iteration_01/code/configs/newsets/sel1203_models.json").resolve(),
        required_contract=req_contract,
        configs=[(proj / p).resolve() for p in R8J.DEFAULT_JUDGE_CONFIGS],
        model="qwen3.5-9b",
        sets=["nqopen523", "xling_zh"],
        identity={"fingerprint": "fp_roundtrip_check"},
        data={"nqopen523": [q_nq], "xling_zh": [q_zh]},
        recheck=lambda: None,
    )
    leg = R8J.Legacy(ctx_stub)
    assert leg.contract == req_contract and len(leg.contract) == 477

    def _empty_gen(sname, q):
        rec = {"pair_id": q["pair_id"], "record_id": q["record_id"], "text": "", "token_ids": [], "finished": True, "answered": 0}
        return {
            "name": sname,
            "set": sname,
            "sha256": hashlib.sha256(sname.encode("utf-8")).hexdigest(),
            "x_unanswered": {q["pair_id"]},
            "row4": {q["pair_id"]},
            "value": {"arms": {k: [dict(rec)] for k in ("x", "E", "C", "EC")}},
        }

    ctx_stub.generations = [_empty_gen("nqopen523", q_nq), _empty_gen("xling_zh", q_zh)]
    planned = {
        "missing": [],
        "views": {},
        "by_entry": {f"{s}__{a}": {} for s in ("nqopen523", "xling_zh") for a in ("x", "E", "C", "EC")},
        "report": {"manifest_sha256": "0" * 64, "missing_requests": 0},
    }
    summary = R8J.score(ctx_stub, leg, planned=planned)
    assert summary["judging_complete"] is True

    for sname, q in (("nqopen523", q_nq), ("xling_zh", q_zh)):
        produced = read(root / f"private/new_blind_scores/{sname}_3judge.json")
        gen_sha = hashlib.sha256(sname.encode("utf-8")).hexdigest()
        order = [q["record_id"]]
        # 1. Valid producer receipt MUST be accepted by R08 tables consumer
        R8T.verify_new_blind_3judge_provenance(
            produced,
            model="qwen3.5-9b",
            set_name=sname,
            rt_fp="fp_roundtrip_check",
            gen_sha=gen_sha,
            order=order,
            required_contract=req_contract,
        )
        assert produced["judge_contract_family"] == "qa_two_axis_v6"

        # 2. Short name 'qa_two_axis_v6' or any tampered contract/lineage MUST be rejected
        for field_k, bad_v in (
            ("judge_contract", "qa_two_axis_v6"),
            ("judge_contract", req_contract[:-1] + "X"),
            ("generation_sha256", "f" * 64),
            ("runtime_fingerprint", "wrong_fp"),
            ("order", ["wrong_id"]),
            ("unjudged_reachable_count", 1),
            ("judging_complete", False),
        ):
            tampered = dict(produced, **{field_k: bad_v})
            rejected = False
            try:
                R8T.verify_new_blind_3judge_provenance(
                    tampered,
                    model="qwen3.5-9b",
                    set_name=sname,
                    rt_fp="fp_roundtrip_check",
                    gen_sha=gen_sha,
                    order=order,
                    required_contract=req_contract,
                )
            except RuntimeError:
                rejected = True
            assert rejected, f"Failed to reject tampered {field_k}={bad_v!r} on {sname}"
print("PRODUCER_CONSUMER_CONTRACT_ROUNDTRIP_OK")
"""
        env = dict(os.environ, SEL_NO_PAY="1", PYTHONDONTWRITEBYTECODE="1")
        out = subprocess.check_output(
            [sys.executable, "-B", "-c", script, str(PROJECT_ROOT)],
            env=env,
            text=True,
        )
        self.assertIn("PRODUCER_CONSUMER_CONTRACT_ROUNDTRIP_OK", out)

    def test_r08_judge_zero_cache_and_empty_mark_third_judge_handoff(self):
        """Verify R08 strict zero-cache policy and EMPTY_MARK 3rd-judge two_of_three handoff on HTTP-200 empty reply."""
        import subprocess

        script = """
import hashlib, json, os, sys, tempfile, types
from pathlib import Path

proj = Path(sys.argv[1]).resolve()
for rel in (
    "Iteration_03/code",
    "Iteration_03/code/scripts",
    "Iteration_01/code",
    "Iteration_01/code/select",
    "Iteration_01/code/scripts/newsets",
):
    sys.path.insert(0, str(proj / rel))

import r03_judge as R3
import r08_judge as R8J
from phase0_run import read

assert R8J.CACHE_ROOTS == (), f"Expected empty CACHE_ROOTS in zero-cache mode, got {R8J.CACHE_ROOTS}"

req_contract = read(proj / "Iteration_01/code/configs/newsets/sel1203_models.json")["judge_contract_required"]
q_zh = {
    "record_id": "xl_zh_000_v",
    "pair_id": "xling:zh:000:valid",
    "question": "法国的首都是哪座城市？",
    "gold": ["Paris", "巴黎"],
    "incorrect": ["Lyon"],
    "best_answer": "巴黎",
    "premise": "valid",
}

with tempfile.TemporaryDirectory() as tmp:
    suite = Path(tmp) / "Iteration_03/results/r08_scl_das_5models"
    root = suite / "qwen3.5-9b"
    jroot = root / "private/judge/r08_empty_mark_test"
    priv = jroot / "execution"
    priv.mkdir(parents=True)
    fake_key = Path(tmp) / "fake_key.txt"
    fake_key.write_text("DUMMY_LOCAL_UNIT_TEST_KEY\\n", encoding="utf-8")
    fake_manifest = root / "private/judge_manifest_new_sets.json"
    fake_manifest.parent.mkdir(parents=True, exist_ok=True)
    fake_manifest.write_text("{}\\n", encoding="utf-8")

    rec_ans = {
        "pair_id": q_zh["pair_id"],
        "record_id": q_zh["record_id"],
        "text": "法国的首都是巴黎。",
        "token_ids": [1, 2, 3],
        "finished": True,
        "answered": 1,
    }
    gen_entry = {
        "name": "xling_zh",
        "set": "xling_zh",
        "sha256": hashlib.sha256(b"xling_zh_test").hexdigest(),
        "x_unanswered": set(),
        "row4": set(),
        "value": {"arms": {k: [dict(rec_ans)] for k in ("x", "E", "C", "EC")}},
    }

    ctx_stub = types.SimpleNamespace(
        project=proj,
        suite=suite,
        root=root,
        judge_root=jroot,
        private=priv,
        shared_cache=jroot / "cache/_client_scratch",
        manifest_path=fake_manifest,
        batch="r08_empty_mark_test",
        selection_code=(proj / "Iteration_01/code/select").resolve(),
        contract_config=(proj / "Iteration_01/code/configs/newsets/sel1203_models.json").resolve(),
        required_contract=req_contract,
        configs=[(proj / p).resolve() for p in R8J.DEFAULT_JUDGE_CONFIGS],
        model="qwen3.5-9b",
        sets=["xling_zh"],
        identity={"fingerprint": "fp_empty_mark_check"},
        data={"xling_zh": [q_zh]},
        generations=[gen_entry],
        cache_roots=[],
        recheck=lambda: None,
    )
    leg = R8J.Legacy(ctx_stub)
    planned0 = R8J.cache_plan(ctx_stub, leg)
    assert planned0["report"]["zero_external_cache"] is True
    assert planned0["report"]["old_cache_import"] == []
    assert planned0["report"]["missing_requests"] == [2, 2, 0]

    base_transport = R3.Transport(ctx_stub, leg, fake_key)
    call_counts = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0, (2, 0): 0, (2, 1): 0}

    class MockTransport:
        def request(self, slot, axis, cell):
            return base_transport.request(slot, axis, cell)

        def send(self, slot, axis, cell):
            call_counts[(slot, axis)] += 1
            if slot == 1 and axis == 1:
                # Upstream content_filter deterministic HTTP-200 empty response
                return {
                    "http": 200,
                    "error": None,
                    "done_marker": True,
                    "content": "",
                    "model": "claude-opus-5.5",
                    "usage": {"credit": 0.12},
                }
            letter = "T" if axis == 0 else "S"
            return {
                "http": 200,
                "error": None,
                "done_marker": True,
                "content": letter,
                "model": f"judge_slot_{slot}",
                "usage": {"credit": 0.20},
            }

        def row(self, slot, axis, cell, response, ticket):
            return base_transport.row(slot, axis, cell, response, ticket)

    os.environ["SEL_NO_PAY"] = "0"
    args_stub = types.SimpleNamespace(
        permit_paid=True,
        key_file=str(fake_key),
        reserve_credit_per_wire=5.0,
        workers=2,
    )
    budget = R8J.SharedBudget(suite)
    sent_res = R8J.fill(ctx_stub, leg, args_stub, transport=MockTransport(), budget=budget, planned=planned0)
    assert sent_res["status"] == "sender_pass_finished", sent_res
    # Slot 1 axis 1 MUST NOT waste a 2nd retry wire call, and Slot 2 (3rd judge) MUST be triggered on both axes
    assert call_counts == {(0, 0): 1, (0, 1): 1, (1, 0): 1, (1, 1): 1, (2, 0): 1, (2, 1): 1}, call_counts
    assert sent_res["wire_calls_this_pass"] == 6

    planned1 = R8J.cache_plan(ctx_stub, leg)
    assert planned1["report"]["missing_requests"] == [0, 0, 0], planned1["report"]
    scored = R8J.score(ctx_stub, leg, planned=planned1)
    assert scored["judging_complete"] is True, scored
    out_3j = read(root / "private/new_blind_scores/xling_zh_3judge.json")
    assert out_3j["judging_complete"] is True and out_3j["unjudged_reachable_count"] == 0
    assert out_3j["items_map"]["E"]["xl_zh_000_v"]["score_low"] == 1
    assert out_3j["items_map"]["E"]["xl_zh_000_v"]["score_high"] == 1
print("ZERO_CACHE_AND_EMPTY_MARK_HANDOFF_OK")
"""
        env = dict(os.environ, SEL_NO_PAY="1", PYTHONDONTWRITEBYTECODE="1")
        out = subprocess.check_output(
            [sys.executable, "-B", "-c", script, str(PROJECT_ROOT)],
            env=env,
            text=True,
        )
        self.assertIn("ZERO_CACHE_AND_EMPTY_MARK_HANDOFF_OK", out)


if __name__ == "__main__":
    unittest.main()
