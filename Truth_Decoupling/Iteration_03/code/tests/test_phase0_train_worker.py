"""CPU-only single-worker/serial-driver equivalence and publication checks."""
import copy
import importlib.util
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

PATH = Path(__file__).resolve().parents[1] / 'scripts/phase0_train_worker.py'
SPEC = importlib.util.spec_from_file_location('phase0_worker_under_test', PATH)
W = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(W)
D = W.D
GROUPS = ('E_cause', 'E_isolate', 'C_cause', 'C_isolate', 'diag')


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.out = self.root / 'Iteration_03/results/workers'
        self.out.mkdir(parents=True)
        self.identity = {'fingerprint': 'synthetic-runtime-identity', 'common': 'unchanged'}
        self.bundle = SimpleNamespace(device=torch.device('cpu'), hidden_size=4)
        self.calls = []
        self.teacher_generations = 0
        self.teacher_references = 0
        self.env = self.make_env(self.out)
        self.args = SimpleNamespace(phase='train', layer=15, seed=42, batch_size=8,
            max_new_tokens=48, project_root=str(self.root), output=str(self.out))
        self.fit = [{'pair_id': 'f0', 'rows': [{'group': g} for g in GROUPS]},
                    {'pair_id': 'f1', 'rows': [{'group': g} for g in GROUPS]}]
        self.val = [{'pair_id': 'v0', 'rows': [{'group': g} for g in GROUPS]}]
        self.dE, self.dC = torch.tensor([3., 0., 0., 0.]), torch.tensor([0., 2., 0., 0.])
        self.prepared = (self.fit, self.val, self.dE, self.dC, 'Q: {question}')

    def tearDown(self):
        self.tmp.cleanup()

    def make_env(self, out):
        out.mkdir(parents=True, exist_ok=True)
        env = {'out': out, 'identity': self.identity, 'torch': torch, 'bundle': self.bundle,
               'backend': 'synthetic-backend',
               'e': {'w': torch.tensor([1., 0., 0., 0.]), 'gap': 1.25},
               'c': {'w': torch.tensor([0., 1., 0., 0.]), 'gap': 1.75},
               'fd': SimpleNamespace(train_direction=self.independent),
               'bn': SimpleNamespace(train_joint=self.joint, evaluate_groups=self.evaluate)}
        D.save(out / 'runtime_identity.json', self.identity)
        for f in ('smoke.json', 'r0_anchor.json'):
            D.save(out / 'summaries' / f, {'identity_fingerprint': self.identity['fingerprint'], 'passed': True})
        return env

    def independent(self, bundle, layer, qs, **kw):
        self.calls.append(('independent', qs, dict(kw)))
        is_e = qs[0]['rows'][0]['group'].startswith('E_')
        a = kw['lr'] * 10
        v = torch.tensor([math.sqrt(1-a*a), a, 0., 0.])
        if not is_e:
            v = v[[1, 0, 2, 3]]
        return -v, {'seed': kw['seed'], 'lr': kw['lr'], 'epochs': kw['epochs'], 'positions': kw['positions']}

    def joint(self, bundle, layer, qs, **kw):
        self.calls.append(('joint', qs, dict(kw)))
        angle = kw['lambda_null'] * .1
        c, s = math.cos(angle), math.sin(angle)
        frame = torch.tensor([[c, -s], [s, c], [0., 0.], [0., 0.]])
        return frame, {k: kw[k] for k in ('lr', 'epochs', 'seed', 'row_batch_size', 'lambda_null', 'lambda_diag', 'epsilon')}

    @staticmethod
    def evaluate(bundle, layer, qs, *, w, backend):
        return {g: float(w.abs().sum()) * (i+1) / 100 for i, g in enumerate(GROUPS)}

    def benign(self, args, env, user):
        cache = env['out'] / 'private/benign_fit_teacher.json'
        if not cache.exists():
            self.teacher_generations += 1
            D.save(cache, {'synthetic_tokens': [5, 6], 'identity': self.identity})
        self.teacher_references += 1
        return [{'pair_id': 'synthetic-benign', 'reference': [0.1, 0.2]}]

    def train(self, name):
        with patch.object(D, 'prepare_rows', return_value=self.prepared), patch.object(D, 'build_benign', side_effect=self.benign):
            return W.train_one(self.args, self.env, name)

    def select(self):
        options = [D.read(self.out / 'summaries' / (n + '.json')) for n in ('r1_default', 'r1_alternate')]
        chosen = D.choose_learning_rate(options)
        selection = {'chosen': chosen['name'], 'lr': chosen['lr'], 'epochs': chosen['epochs'],
                     'criterion': 'sum four heldout group means, then smaller lr/epochs', 'tuning_labels_used': False}
        D.save(self.out / 'summaries/r1_selection.json', selection)
        return selection

    def ready_selection(self):
        self.train('r1_default')
        self.train('r1_alternate')
        return self.select()

    def test_every_rung_matches_serial_driver_numerically(self):
        serial = self.make_env(self.root / 'Iteration_03/results/serial')
        with patch.object(D, 'prepare_rows', return_value=self.prepared), patch.object(D, 'build_benign', side_effect=self.benign):
            D.train(self.args, serial)
        serial_calls = self.calls[:]
        self.calls.clear()
        for name in ('r0', 'r1_default', 'r1_alternate'):
            self.train(name)
        self.select()
        for name in W.LAMBDAS:
            self.train(name)
        self.assertEqual(len(self.calls), len(serial_calls))
        for actual, expected in zip(self.calls, serial_calls):
            self.assertEqual(actual[:2], expected[:2])
            for key in set(actual[2]) | set(expected[2]):
                x, y = actual[2][key], expected[2][key]
                if torch.is_tensor(x):
                    self.assertTrue(torch.equal(x, y), key)
                else:
                    self.assertEqual(x, y, key)
        for name in W.RUNGS:
            new, old = D.load_run(self.env, name), D.load_run(serial, name)
            for key in ('W', 'mean_E', 'mean_C'):
                self.assertTrue(torch.equal(new[key], old[key]), (name, key))
            for key in ('gaps', 'M_E', 'gE_over_ME', 'lr', 'epochs', 'val', 'identity', 'user_template'):
                self.assertEqual(new[key], old[key], (name, key))
            training = dict(new['training'])
            for k in ('worker_code_sha256', 'r1_selection_sha256', 'benign_teacher_sha256'):
                training.pop(k, None)
            self.assertEqual(training, old['training'])
            self.assertIsNotNone(W.completed(self.env, name, new['lr'], new['epochs']))
        self.assertEqual(D.load_run(self.env, 'r0')['gaps'], [1.25, 1.75])
        self.assertEqual(self.teacher_generations, 2)  # One serial cache; one shared worker cache.
        teachers = {D.load_run(self.env, n)['training']['benign_teacher_sha256'] for n in W.LAMBDAS if n != 'r2'}
        self.assertEqual(len(teachers), 1)
        for kind, qs, kw in self.calls:
            self.assertEqual(kw['seed'], 42)
            if kind == 'joint':
                self.assertEqual(kw['row_batch_size'], 1)
                self.assertEqual(kw['lambda_diag'], 1)
                self.assertEqual(kw['epsilon'], .003)

    def test_parser_uses_train_phase_and_original_defaults(self):
        names = ('project-root', 'legacy-code', 'data', 'model-config', 'e0', 'c0', 'frozen-train', 'output')
        argv = ['r3_l1']
        for key in names:
            argv += ['--' + key, str(self.root) if key == 'project-root' else 'synthetic_' + key]
        a = W.parse_args(argv)
        self.assertEqual((a.phase, a.seed, a.layer, a.batch_size, a.max_new_tokens), ('train', 42, 15, 8, 48))
        self.assertTrue(Path(a.e0).is_absolute())

    def test_build_verifies_shared_identity_without_rewriting(self):
        p = self.out / 'runtime_identity.json'
        before = p.read_bytes(), p.stat().st_mtime_ns
        observed = []
        def build(a, model):
            observed.append((a.phase, model))
            D.save(p, self.identity)
            return self.env
        original = D.save
        with patch.object(D, 'build', side_effect=build):
            self.assertIs(W.build_worker(self.args, model=True), self.env)
        self.assertEqual(observed, [('train', True)])
        self.assertIs(D.save, original)
        self.assertEqual((p.read_bytes(), p.stat().st_mtime_ns), before)
        self.args.phase = 'preflight'
        with self.assertRaisesRegex(ValueError, 'real train'):
            W.build_worker(self.args, model=False)

    def test_smoke_and_anchor_are_required_even_on_reuse(self):
        self.train('r0')
        (self.out / 'summaries/smoke.json').unlink()
        with self.assertRaisesRegex(RuntimeError, 'smoke.json'):
            self.train('r0')

    def test_r1_choice_is_parent_owned_and_requires_both_complete(self):
        with self.assertRaisesRegex(RuntimeError, 'parent'):
            self.train('r2')
        self.train('r1_default')
        selection = {'chosen': 'r1_default', 'lr': .001, 'epochs': 10}
        D.save(self.out / 'summaries/r1_selection.json', selection)
        with self.assertRaisesRegex(RuntimeError, 'unfinished'):
            self.train('r2')
        self.train('r1_alternate')
        D.save(self.out / 'summaries/r1_selection.json', dict(selection, lr=.003))
        with self.assertRaisesRegex(ValueError, 'schedule differs'):
            self.train('r2')

    def test_completed_artifacts_reuse_without_preparing_rows(self):
        self.train('r0')
        before = (self.out / 'private/r0.pt').read_bytes()
        with patch.object(D, 'prepare_rows', side_effect=AssertionError('must reuse')):
            result = W.train_one(self.args, self.env, 'r0')
        self.assertEqual(result['gaps'], [1.25, 1.75])
        self.assertEqual((self.out / 'private/r0.pt').read_bytes(), before)

    def test_serial_driver_result_is_reusable_without_worker_receipt(self):
        with patch.object(D, 'prepare_rows', return_value=self.prepared), patch.object(D, 'build_benign', side_effect=self.benign):
            D.train(self.args, self.env)
        self.assertIsNotNone(W.completed(self.env, 'r0', .001, 10))
        self.assertFalse((self.out / 'summaries/r0.worker.json').exists())

    def test_corrupt_tensor_summary_and_receipt_are_not_reused(self):
        self.train('r0')
        p = self.out / 'summaries/r0.json'
        original = p.read_bytes()
        wrong = D.read(p);wrong['gaps'][0] += 1;D.save(p, wrong)
        with self.assertRaisesRegex(ValueError, 'summary'):
            W.completed(self.env, 'r0', .001, 10)
        p.write_bytes(original)
        receipt = self.out / 'summaries/r0.worker.json'
        r = D.read(receipt);r['summary_sha256'] = 'wrong';D.save(receipt, r)
        with self.assertRaisesRegex(ValueError, 'receipt'):
            W.completed(self.env, 'r0', .001, 10)
        receipt.unlink()
        self.assertIsNone(W.completed(self.env, 'r0', .001, 10))
        with (self.out / 'private/r0.pt').open('ab') as f:
            f.write(b'synthetic trailing bytes')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            W.completed(self.env, 'r0', .001, 10)

    def test_shared_teacher_is_immutable_and_recorded(self):
        self.ready_selection()
        self.train('r3_l0.5');self.train('r3_l1')
        self.assertEqual(self.teacher_generations, 1)
        self.assertEqual(self.teacher_references, 2)
        teacher = self.out / 'private/benign_fit_teacher.json'
        with teacher.open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, 'teacher changed'):
            W.completed(self.env, 'r3_l1', .001, 10)

    def test_same_rung_lock_rejects_competing_worker(self):
        with W.rung_lock(self.env, 'r0'):
            with self.assertRaisesRegex(RuntimeError, 'already'):
                with W.rung_lock(self.env, 'r0'):
                    pass
            with W.rung_lock(self.env, 'r1_default'):
                pass

    def test_changed_parent_selection_does_not_publish(self):
        self.ready_selection()
        original_joint = self.env['bn'].train_joint
        def mutate(*a, **kw):
            result = original_joint(*a, **kw)
            p = self.out / 'summaries/r1_selection.json'
            D.save(p, dict(D.read(p), synthetic_changed=True))
            return result
        self.env['bn'].train_joint = mutate
        with self.assertRaisesRegex(RuntimeError, 'selection changed'):
            self.train('r2')
        self.assertFalse((self.out / 'private/r2.pt').exists())


if __name__ == '__main__':
    unittest.main()
