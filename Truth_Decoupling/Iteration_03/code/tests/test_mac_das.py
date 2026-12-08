"""Independent synthetic CPU checks for R02 MAC-DAS. Implementation: GPT."""
import contextlib
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import mac_das as M


class GeometryTests(unittest.TestCase):
    def test_floor_inflation_and_detached_orientation(self):
        mean = torch.tensor([2., 0., 0.], requires_grad=True)
        floor_axis = torch.tensor([.1, (1-.01)**.5, 0.], requires_grad=True)
        v = M.clamped_benign_write(floor_axis, mean, g_e0=1., strength_e=2.)
        self.assertAlmostEqual(float(v.detach().norm()), 2., places=6)
        high = torch.tensor([1., 0., 0.], requires_grad=True)
        w = M.clamped_benign_write(high, mean, g_e0=1., strength_e=2.)
        torch.testing.assert_close(w, torch.tensor([4., 0., 0.]))
        torch.testing.assert_close(M.clamped_benign_write(-high, mean, g_e0=1., strength_e=2.), w)
        w.sum().backward()
        torch.testing.assert_close(high.grad, torch.tensor([8., 4., 4.]))
        self.assertIsNone(mean.grad)
        with self.assertRaisesRegex(ValueError, 'fixed mean difference'):
            M.clamped_benign_write(high, None, g_e0=1., strength_e=2.)

    def test_explicit_floor_hinge_and_zero_sign_subgradients(self):
        axis = torch.tensor([1., 0.], requires_grad=True)
        v = M.clamped_benign_write(axis, torch.tensor([1., 0.]), g_e0=1., strength_e=2.)
        v.sum().backward()
        torch.testing.assert_close(axis.grad, torch.tensor([2., 2.]))
        z = torch.tensor([.001, .002, .003], requires_grad=True)
        M.hinge_jsd(z).sum().backward()
        torch.testing.assert_close(z.grad, torch.tensor([0., 0., 1.]))
        orth = torch.tensor([0., 1.])
        torch.testing.assert_close(M.clamped_benign_write(orth, torch.tensor([1., 0.]),
            g_e0=1., strength_e=2.), torch.tensor([0., 2.]))

    def test_dose_gradcheck_away_from_kinks(self):
        raw = torch.tensor([.6, .8, .2], dtype=torch.double, requires_grad=True)
        mean = torch.tensor([3., .1, -.2], dtype=torch.double)
        for floor in (.2, 5.):
            self.assertTrue(torch.autograd.gradcheck(lambda u: M.clamped_benign_write(
                M.unit(u), mean, g_e0=floor, strength_e=2.), (raw,), atol=1e-5, eps=1e-6))

    def test_complement_gradient_and_no_gradient_to_fixed_e(self):
        raw = torch.tensor([.3, .8, -.2, .7], dtype=torch.double, requires_grad=True)
        e = torch.tensor([1., .2, .3, -.4], dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x: M.orthogonal_complement(x, e), (raw,), atol=1e-5))
        c = M.orthogonal_complement(raw, e)
        (c * torch.arange(4, dtype=torch.double)).sum().backward()
        self.assertGreater(float(raw.grad.norm()), 0.)
        self.assertIsNone(e.grad)
        self.assertLess(M.absolute_cosine(e, c), 1e-12)

    def test_large_float32_complement_and_relative_rank_threshold(self):
        g = torch.Generator().manual_seed(124)
        e, raw = torch.randn(4096, generator=g), torch.randn(4096, generator=g)
        c = M.orthogonal_complement(raw, e)
        self.assertLess(M.absolute_cosine(e, c), 1e-7)
        self.assertAlmostEqual(float(c.norm()), 1., places=6)
        torch.testing.assert_close(M.orthogonal_complement(raw*1e-20, e), c, atol=1e-7, rtol=1e-6)
        for bad in [torch.zeros(2), torch.tensor([1., 0.]), torch.tensor([1., 1e-10])]:
            with self.assertRaisesRegex(ValueError, 'collapsed'):
                M.orthogonal_complement(bad, torch.tensor([1., 0.]))
        with self.assertRaises(ValueError):
            M.orthogonal_complement(torch.ones(4), torch.ones(5))

    def test_group_counts_no_diagonal_and_legacy_kind_input(self):
        for fam, cause, iso in [('E', 2, 4), ('C', 4, 4)]:
            rows = M.family_row_specs(fam)
            self.assertEqual(sum(r['kind']=='cause' for r in rows), cause)
            self.assertEqual(sum(r['kind']=='isolate' for r in rows), iso)
            self.assertTrue(all(r['operator']==fam and r['group']!='diag' for r in rows))
            old = [dict(kind=r['kind']) for r in rows]
            self.assertEqual(len(M.family_questions([{'rows':old}], fam)[0]['rows']), cause+iso)
        with self.assertRaises(ValueError):
            M.family_questions([{'rows':M.family_row_specs('C')}], 'E')


class TinyFrozenModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(7, 4)
        self.block = torch.nn.Identity()
        self.head = torch.nn.Linear(4, 7, bias=False)
        g = torch.Generator().manual_seed(91)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.randn(7, 4, generator=g)*.2)
            self.head.weight.copy_(torch.randn(7, 4, generator=g)*.5)
        self.eval().requires_grad_(False)

    def forward(self, input_ids, attention_mask):
        hidden = self.block(self.embedding(input_ids))
        return self.head((hidden * attention_mask[..., None]).cumsum(1))


def backend():
    def pack(encoded, pad, device):
        n = max(len(e['prefix_ids']) + len(e['answer_ids']) for e in encoded)
        ids = torch.full((len(encoded), n), pad, dtype=torch.long, device=device)
        attention = torch.zeros_like(ids, dtype=torch.bool)
        content = torch.zeros_like(attention);target = torch.zeros_like(attention)
        for i, e in enumerate(encoded):
            data = e['prefix_ids'] + e['answer_ids'];off = n-len(data)
            ids[i,off:] = torch.tensor(data, device=device);attention[i,off:] = True
            content[i,off+e['content_start']:] = True
            target[i,off+len(e['prefix_ids']):] = True
        return {'inputs':{'input_ids':ids,'attention_mask':attention}, 'content_mask':content,'target_mask':target}
    def forward(bundle, inputs, grad):
        with torch.set_grad_enabled(grad):
            return bundle.model(**inputs)
    def logp(logits, packed):
        r,t = packed['target_mask'].nonzero(as_tuple=True)
        return logits[r,t-1].log_softmax(-1),r,packed['inputs']['input_ids'][r,t]
    @contextlib.contextmanager
    def clamp(bundle, layer, hook):
        if layer != 0:
            raise AssertionError('synthetic model has one layer')
        h = bundle.model.block.register_forward_hook(hook)
        try:yield
        finally:h.remove()
    return M.Backend(pack,forward,logp,clamp,lambda p,positions:p['content_mask'])


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.bundle = SimpleNamespace(model=TinyFrozenModel(),hidden_size=4,device=torch.device('cpu'),
                                      tokenizer=SimpleNamespace(pad_token_id=6))
        self.backend = backend()
        encoded = {'prefix_ids':[0,1,2],'answer_ids':[3,4],'content_start':1,'answer_length':2}
        p = self.backend.pack([encoded],6,self.bundle.device)
        ref = self.backend.token_logprobs(self.backend.forward(self.bundle,p['inputs'],False),p)[0].detach().requires_grad_()
        self.rows = [dict(spec,encoded=copy.deepcopy(encoded),difference=torch.tensor([.8,-.3,.5,.2],requires_grad=True),
                         ref_logp=ref,ref_target_ids=[3,4]) for spec in M.B.factorial_row_specs()]
        self.qs = [{'pair_id':'synthetic_'+str(i),'rows':self.rows} for i in range(3)]
        self.benign = [dict(self.rows[0],base_prompt='conf',teacher_prompt='conf') for _ in range(3)]
        self.mean = torch.tensor([1.,2.,0.,0.],requires_grad=True)

    def train_e(self, weight, **kwargs):
        args = dict(backend=self.backend,mean_difference_e=self.mean,g_e0=1.2,strength_e=2.,
                    benign_questions=self.benign,lambda_null=weight,epsilon=0.,epochs=2,seed=42,
                    val_questions=self.qs[:1])
        args.update(kwargs)
        return M.train_e(self.bundle,0,self.qs,**args)

    def test_zero_null_is_exact_original_function_passthrough(self):
        result = (torch.tensor([1.,0.,0.,0.]), {'original':True})
        old = Mock(return_value=result)
        w,info = self.train_e(0.,legacy_train_direction=old)
        self.assertIs(w,result[0]);self.assertIs(info,result[1])
        old.assert_called_once()
        args,kw = old.call_args
        self.assertEqual((kw['positions'],kw['loss'],kw['lr'],kw['clip']),('content','jsd',.001,1.))
        self.assertEqual(len(args[2][0]['rows']),6)
        self.assertEqual(len(kw['val_questions'][0]['rows']),6)
        with self.assertRaisesRegex(ValueError,'original'):
            self.train_e(0.)

    def test_content_write_alignment_and_conf_source_required(self):
        raw = torch.tensor([1.,.2,.3,.1],requires_grad=True)
        values,stats = M.benign_rows_loss(self.bundle,0,self.benign[:1],w=M.unit(raw),mean_difference_e=self.mean,
            g_e0=1.2,strength_e=2.,backend=self.backend,grad=True)
        self.assertEqual(stats['positions'],[4])
        self.assertEqual(stats['target_tokens'],[2.])
        values.sum().backward()
        self.assertGreater(float(raw.grad.norm()),0.)
        self.assertIsNone(self.mean.grad)
        self.assertIsNone(self.rows[0]['ref_logp'].grad)
        bad=dict(self.benign[0],base_prompt='x')
        with self.assertRaisesRegex(ValueError,'conf'):
            M.benign_rows_loss(self.bundle,0,[bad],w=M.unit(raw),mean_difference_e=self.mean,
                g_e0=1.2,strength_e=2.,backend=self.backend)
        bad=dict(self.benign[0],ref_target_ids=[4,3])
        with self.assertRaisesRegex(ValueError,'misaligned'):
            M.benign_rows_loss(self.bundle,0,[bad],w=M.unit(raw),mean_difference_e=self.mean,
                g_e0=1.2,strength_e=2.,backend=self.backend)

    def test_wrong_prompt_only_mask_is_not_accepted_as_content(self):
        b = self.backend
        bad=M.Backend(b.pack,b.forward,b.token_logprobs,b.clamp,lambda p,pos:p['content_mask'] & ~p['target_mask'])
        with self.assertRaisesRegex(ValueError,'complete content'):
            self.train_e(.1,backend=bad)

    def test_positive_weights_preserve_original_init_and_fit_order(self):
        histories=[];inits=[];benign_orders=[]
        for weight in (.1,.25,.5):
            w,info=self.train_e(weight)
            self.assertAlmostEqual(float(w.norm()),1.,places=6)
            self.assertEqual((info['positions'],info['factorial_rows_per_question'],info['steps']),('content',6,6))
            self.assertEqual(info['null_weight_applications'],1)
            self.assertTrue(all(p.grad is None for p in self.bundle.model.parameters()))
            self.assertTrue(all(r['difference'].grad is None for r in self.rows))
            inits.append(info['init_sha256'])
            histories.append([h['fit_order_sha256'] for h in info['history']])
            benign_orders.append([h['benign_order_sha256'] for h in info['history']])
            for h in info['history']:
                self.assertAlmostEqual(h['total_objective'],h['train_cause']+h['train_isolate']+weight*h['null_hinge'],places=7)
                self.assertGreater(h['grad_norm_mean'],0.)
                self.assertGreater(h['null_hinge'],0.)
        g=torch.Generator().manual_seed(42000)
        start=torch.randn(4,generator=g);start=start/float(start.norm())
        expected_init=hashlib.sha256(json.dumps(start.tolist(),sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        expected=[M._digest(torch.randperm(3,generator=g).tolist()) for _ in range(2)]
        self.assertEqual(inits,[expected_init]*3)
        self.assertEqual(histories,[expected]*3)
        self.assertTrue(all(x==benign_orders[0] for x in benign_orders))

    def test_legacy_factorial_callback_receives_complete_rows_and_content(self):
        calls=[]
        def legacy(bundle,layer,rows,*,w,loss,positions,grad):
            calls.append((len(rows),loss,positions,grad))
            return M._factorial_losses(bundle,layer,rows,w,self.backend,None,grad),None
        _,info=self.train_e(.25,epochs=1,legacy_rows_loss=legacy)
        self.assertEqual(info['factorial_backend'],'legacy_rows_loss')
        self.assertEqual(calls,[(6,'jsd','content',True)]*3+[(6,'jsd','content',False)])

    def test_c_updates_only_complement_and_has_no_diagonal_or_null(self):
        e=torch.tensor([1.,.2,.1,.0],requires_grad=True)
        original=e.detach().clone()
        c,info=M.train_c(self.bundle,0,self.qs,w_e=e,backend=self.backend,epochs=2,val_questions=self.qs[:1])
        self.assertTrue(torch.equal(e.detach(),original));self.assertIsNone(e.grad)
        self.assertLess(M.absolute_cosine(e,c),1e-7)
        self.assertEqual(info['factorial_rows_per_question'],8)
        self.assertEqual(info['group_weights'],{'cause':1,'isolate':1})
        self.assertTrue(info['frozen_e']);self.assertEqual(info['n_benign'],0)
        for h in info['history']:
            self.assertIsNone(h['benign_order_sha256'])
            self.assertAlmostEqual(h['total_objective'],h['train_cause']+h['train_isolate'],places=7)
            self.assertLess(h['abs_cosine_e_c'],1e-7)
        values=M.evaluate_family(self.bundle,0,self.qs,w=c,family='C',backend=self.backend)
        self.assertEqual(set(values),{'cause','isolate'})


if __name__=='__main__':
    unittest.main()
