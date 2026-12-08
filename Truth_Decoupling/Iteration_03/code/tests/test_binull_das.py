"""CPU-only numerical and causal-path checks; synthetic tokens, no models/API/data."""
import contextlib
import copy
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
import binull_das as B


class Geometry(unittest.TestCase):
    def test_gradcheck_at_repeated_gram_eigenvalues(self):
        raw = torch.eye(4, 2, dtype=torch.double).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(B.lowdin, (raw,), eps=1e-6, atol=1e-5))
        (B.lowdin(raw) * torch.arange(8).reshape(4, 2)).sum().backward()
        self.assertTrue(torch.isfinite(raw.grad).all())

    def test_gradcheck_general_and_column_symmetry(self):
        raw = torch.tensor([[1., .2], [.3, 1.3], [.6, -.4], [-.2, .1]], dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(B.lowdin, (raw,), eps=1e-6, atol=1e-5))
        w = B.lowdin(raw)
        torch.testing.assert_close(B.lowdin(raw[:, [1, 0]]), w[:, [1, 0]])
        torch.testing.assert_close(B.lowdin(raw * 1e-12), w)

    def test_float32_large_hidden(self):
        g = torch.Generator().manual_seed(123)
        w = B.lowdin(torch.randn(4096, 2, generator=g))
        self.assertLess(B.orthogonality_error(w), 1e-6)

    def test_rank_collapse_refused(self):
        for x in (torch.zeros(4, 2), torch.ones(4, 2), torch.full((4, 2), float('nan')),
                  torch.tensor([[1., 1.], [0., 1e-12], [0., 0.], [0., 0.]])):
            with self.assertRaises(ValueError):
                B.lowdin(x)

    def test_project_each_row_and_detach_sources(self):
        w = torch.eye(4, 2, requires_grad=True)
        d = torch.tensor([[1., 2., 3., 4.]] * 3, requires_grad=True)
        out = B.project_rows(w, d, ['E', 'C', 'EC'])
        torch.testing.assert_close(out, torch.tensor([[1., 0., 0., 0.], [0., 2., 0., 0.], [1., 2., 0., 0.]]))
        out.sum().backward()
        self.assertIsNone(d.grad)
        self.assertGreater(float(w.grad.norm()), 0.)

    def test_benign_norm_does_not_shrink_with_projection_gap(self):
        d = torch.tensor([0., 3., 4., 0.], requires_grad=True)
        w = torch.eye(4, 2, requires_grad=True)
        out = B.benign_write(w[:, 0], d)
        self.assertEqual(float(torch.dot(w[:, 0], d).detach()), 0.)
        self.assertEqual(float(out.norm().detach()), 5.)
        out.sum().backward()
        self.assertIsNone(d.grad)
        torch.testing.assert_close(w.grad[:, 1], torch.zeros(4))
        with self.assertRaises(ValueError):
            B.benign_write(w[:, 0], torch.zeros(4))
        with self.assertRaises(ValueError):
            B.benign_write(w[:, 0] * .1, d)

    def test_benign_sign_is_detached_and_orientation_invariant(self):
        d = torch.tensor([2., 0., 0., 0.])
        w = torch.tensor([-1., 0., 0., 0.], requires_grad=True)
        v = B.benign_write(w, d)
        torch.testing.assert_close(v, torch.tensor([2., 0., 0., 0.]))
        v.sum().backward()
        torch.testing.assert_close(w.grad, torch.full((4,), -2.))

    def test_specs_and_equal_group_weight(self):
        specs = B.factorial_row_specs()
        self.assertEqual(len(specs), 18)
        self.assertEqual([(r['base'], r['source']) for r in specs if r['group'] == 'E_cause'],
                         [('conf', 'conf_E2'), ('conf_E2', 'conf')])
        self.assertTrue(all(r['target'] == (r['base'] if 'isolate' in r['group'] else r['source']) for r in specs))
        gs = [r['group'] for r in specs]
        v = torch.tensor([float(B.GROUPS.index(g) + 1) for g in gs], requires_grad=True)
        self.assertEqual(float(B.grouped_loss(v, gs).detach()), 15.)
        self.assertEqual(float(B.grouped_loss(v, gs, lambda_diag=.5).detach()), 12.5)
        B.grouped_loss(v, gs).backward()
        for i, g in enumerate(gs):
            self.assertAlmostEqual(float(v.grad[i]), 1. / B.GROUP_COUNTS[g])

    def test_full_vocab_jsd_gradient_and_hinge(self):
        logits = torch.tensor([[.2, -.3, .8]], dtype=torch.double, requires_grad=True)
        ref = torch.tensor([[-.1, .4, .6]], dtype=torch.double).log_softmax(-1)
        self.assertTrue(torch.autograd.gradcheck(lambda x: B.full_vocab_jsd(x.log_softmax(-1), ref), (logits,)))
        torch.testing.assert_close(B.full_vocab_jsd(ref, ref), torch.zeros(1, dtype=torch.double))
        z = torch.tensor([.001, .003, .007], requires_grad=True)
        h = B.hinge_jsd(z)
        torch.testing.assert_close(h, torch.tensor([0., 0., .004]))
        h.sum().backward()
        self.assertEqual(float(z.grad[0]), 0.)
        self.assertEqual(float(z.grad[2]), 1.)


class MaskTests(unittest.TestCase):
    def test_prompt_only_tuple_and_one_token_prefill(self):
        v = torch.tensor([[1., 2.]], requires_grad=True)
        h = B.MaskedAddHook(v, torch.tensor([[True]]))
        x = torch.zeros(1, 1, 2)
        first = h(None, None, (x, 'other'))
        torch.testing.assert_close(first[0], v.reshape(1, 1, 2))
        self.assertEqual(first[1], 'other')
        torch.testing.assert_close(h(None, None, x), x)
        torch.testing.assert_close(h(None, None, x), x)
        self.assertEqual((h.calls, h.applied), (3, 1))

    def test_no_write_on_padding_system_or_targets(self):
        m = torch.tensor([[False, False, True, True, False, False]])
        v = torch.ones(1, 3, requires_grad=True)
        x = torch.randn(1, 6, 3)
        y = B.MaskedAddHook(v, m)(None, None, x)
        torch.testing.assert_close(y[:, [0, 1, 4, 5]], x[:, [0, 1, 4, 5]])
        torch.testing.assert_close(y[:, 2:4], x[:, 2:4] + 1)
        y.sum().backward()
        torch.testing.assert_close(v.grad, torch.full_like(v, 2.))

    def test_unselected_float64_values_are_bitwise_unchanged_with_float32_write(self):
        mask = torch.tensor([[False, True, False]])
        vectors = torch.tensor([[.25, -.5]], dtype=torch.float32, requires_grad=True)
        h = torch.tensor([[[1. + 2. ** -40, -3. - 2. ** -39],
                           [2., 4.],
                           [7. + 2. ** -38, -11. - 2. ** -37]]], dtype=torch.float64)
        out = B.MaskedAddHook(vectors, mask)(None, None, h)
        self.assertTrue(torch.equal(out[:, [0, 2]].view(torch.int64), h[:, [0, 2]].view(torch.int64)))
        torch.testing.assert_close(out[:, 1], h[:, 1] + vectors.double())
        out.sum().backward()
        torch.testing.assert_close(vectors.grad, torch.ones_like(vectors))


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(55)
        self.embedding = torch.nn.Embedding(7, 4)
        self.head = torch.nn.Linear(4, 7, bias=False)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.randn(7, 4, generator=g) * .2)
            self.head.weight.copy_(torch.randn(7, 4, generator=g) * .3)
        self.block = torch.nn.Identity()
        self.eval().requires_grad_(False)

    def forward(self, input_ids, attention_mask):
        h = self.block(self.embedding(input_ids))
        # A differentiable causal suffix-read path from prompt writes to answer logits.
        return self.head((h * attention_mask[..., None]).cumsum(1))


def toy_backend():
    def pack(encoded, pad, device):
        width = max(len(e['prefix_ids']) + len(e['answer_ids']) for e in encoded)
        ids = torch.full((len(encoded), width), pad, dtype=torch.long, device=device)
        attention = torch.zeros_like(ids, dtype=torch.bool)
        content = torch.zeros_like(attention)
        target = torch.zeros_like(attention)
        for i, e in enumerate(encoded):
            full = e['prefix_ids'] + e['answer_ids']; offset = width - len(full)
            ids[i, offset:] = torch.tensor(full, device=device)
            attention[i, offset:] = True
            content[i, offset + e['content_start']:] = True
            target[i, offset + len(e['prefix_ids']):] = True
        return {'inputs': {'input_ids': ids, 'attention_mask': attention}, 'content_mask': content, 'target_mask': target}

    def forward(bundle, inputs, grad):
        with torch.set_grad_enabled(grad):
            return bundle.model(**inputs)

    def token_logprobs(logits, packed):
        r, t = packed['target_mask'].nonzero(as_tuple=True)
        return logits[r, t - 1].log_softmax(-1), r, packed['inputs']['input_ids'][r, t]

    @contextlib.contextmanager
    def clamp(bundle, layer, hook):
        assert layer == 0
        handle = bundle.model.block.register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    return B.Backend(pack, forward, token_logprobs, clamp,
                     lambda p, pos: p['content_mask'] & ~p['target_mask'] if pos == 'prompt' else p['content_mask'])


class CausalTrainingTests(unittest.TestCase):
    def setUp(self):
        self.bundle = SimpleNamespace(model=ToyModel(), hidden_size=4, device=torch.device('cpu'),
                                      tokenizer=SimpleNamespace(pad_token_id=6))
        self.backend = toy_backend()
        encoded = {'prefix_ids': [0, 1, 2], 'answer_ids': [3, 4], 'content_start': 1}
        packed = self.backend.pack([encoded], 6, self.bundle.device)
        logits = self.backend.forward(self.bundle, packed['inputs'], False)
        ref = self.backend.token_logprobs(logits, packed)[0].detach()
        self.rows = [dict(s, encoded=copy.deepcopy(encoded), ref_logp=ref, ref_target_ids=[3, 4],
                          difference=torch.tensor([.8, -.2, .6, .1], requires_grad=True)) for s in B.factorial_row_specs()]
        self.questions = [{'rows': self.rows}]
        self.init = torch.tensor([[1., .2], [.3, 1.], [.2, -.4], [.1, .3]])

    def test_prompt_to_answer_gradient_without_target_write(self):
        raw = self.init.clone().requires_grad_()
        vals, stats = B.rows_loss(self.bundle, 0, self.rows[:1], w=B.lowdin(raw), backend=self.backend, grad=True)
        vals.sum().backward()
        self.assertGreater(float(raw.grad.norm()), 0.)
        self.assertEqual(stats['positions'], [2])
        self.assertEqual(stats['target_tokens'], [2.])
        self.assertIsNone(self.rows[0]['difference'].grad)
        self.assertTrue(all(p.grad is None for p in self.bundle.model.parameters()))

    def test_target_alignment_and_mask_refusals(self):
        row = dict(self.rows[0], ref_target_ids=[4, 3])
        with self.assertRaisesRegex(ValueError, 'misaligned'):
            B.rows_loss(self.bundle, 0, [row], w=B.lowdin(self.init), backend=self.backend)
        backend = B.Backend(self.backend.pack, self.backend.forward, self.backend.token_logprobs, self.backend.clamp,
                            lambda p, pos: p['content_mask'])
        with self.assertRaisesRegex(ValueError, 'includes target'):
            B.rows_loss(self.bundle, 0, self.rows[:1], w=B.lowdin(self.init), backend=backend)

    def test_microbatch_group_gradient_matches_larger_batch(self):
        args = dict(backend=self.backend, epochs=1, init=self.init, seed=2)
        w1, info1 = B.train_joint(self.bundle, 0, self.questions, row_batch_size=1, **args)
        w4, info4 = B.train_joint(self.bundle, 0, self.questions, row_batch_size=4, **args)
        torch.testing.assert_close(w1, w4, atol=2e-6, rtol=2e-6)
        self.assertAlmostEqual(info1['history'][0]['total_objective'], info4['history'][0]['total_objective'], places=6)

    def test_joint_training_val_and_null_weight_once(self):
        w, info = B.train_joint(self.bundle, 0, self.questions, backend=self.backend, epochs=2, init=self.init,
                                benign_questions=[self.rows[0]], mean_difference_e=torch.tensor([1., 2., 0., 0.]),
                                lambda_null=.5, epsilon=0., lambda_diag=.7, val_questions=self.questions)
        self.assertLess(B.orthogonality_error(w), 1e-6)
        for h in info['history']:
            self.assertEqual(set(h['val_groups']), set(B.GROUPS))
            self.assertGreater(h['grad_norm_mean'], 0.)
            self.assertEqual(h['zero_grad_steps'], 0)
            self.assertGreater(h['null_hinge'], 0.)
            expected = sum(v * (.7 if g == 'diag' else 1.) for g, v in h['train_groups'].items()) + .5 * h['null_hinge']
            self.assertAlmostEqual(h['total_objective'], expected, places=7)
        self.assertEqual(info['steps'], 2)
        self.assertEqual(info['null_weight_applications'], 1)

    def test_fit_order_is_independent_of_null_weight_and_initialization(self):
        questions = [{'rows': self.rows} for _ in range(5)]
        histories = []
        for weight in (0., .5, 1., 2.):
            _, info = B.train_joint(self.bundle, 0, questions, backend=self.backend, epochs=3, init=self.init,
                                    benign_questions=[self.rows[0]] * 5, mean_difference_e=torch.tensor([1., 2., 0., 0.]),
                                    lambda_null=weight, epsilon=0., row_batch_size=4)
            histories.append([h['fit_order_sha256'] for h in info['history']])
            self.assertEqual(len(set(info['rng_streams'].values())), 3)
        self.assertTrue(all(h == histories[0] for h in histories[1:]))
        _, random_info = B.train_joint(self.bundle, 0, questions, backend=self.backend, epochs=3,
                                       row_batch_size=4)
        self.assertEqual([h['fit_order_sha256'] for h in random_info['history']], histories[0])


if __name__ == '__main__':
    unittest.main()
