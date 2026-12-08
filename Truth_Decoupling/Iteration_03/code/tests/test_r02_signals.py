"""Independent CPU-only five-row extraction checks; no real prompts/models/data."""
import contextlib
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

PATH = Path(__file__).resolve().parents[1] / 'scripts/r02_signals.py'
SPEC = importlib.util.spec_from_file_location('r02_signals_under_test', PATH)
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(9, 4)
        self.block = torch.nn.Identity()
        self.head = torch.nn.Linear(4, 9, bias=False)
        self.events = []
        self.double_block = False
        g = torch.Generator().manual_seed(1209)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.randn(9, 4, generator=g)*.2)
            self.head.weight.copy_(torch.randn(9, 4, generator=g)*.3)
        self.eval().requires_grad_(False)

    def forward(self, ids, attention):
        h = self.block((self.embedding(ids)*attention[..., None]).cumsum(1))
        if self.double_block:
            h = self.block(h)
        return self.head(h.cumsum(1))


class Fixture:
    def __init__(self):
        self.model = TinyModel()
        self.bundle = SimpleNamespace(model=self.model, hidden_size=4, num_layers=1, device=torch.device('cpu'), encode=self.encode)
        self.tokens = {};self.forward_calls = 0;self.hooks = [];self.last_inputs = None
        self.raw_captures = [];self.right_padding = False;self.alter_ids = False;self.full_logits = False
        self.systems = {'conf':'s0','conf_E2':'s1','x':'s2','x_E2':'s3'}
        self.pd = SimpleNamespace(render_prompt=self.render, prompt_content_mask=self.mask,
            capture_hooks=self.capture, clamp=self.clamp, build_target=Mock(side_effect=AssertionError('no target tokens')))
        self.fd = SimpleNamespace(ShiftHook=self.shift, forward_logits=self.forward, jsd=self.jsd,
            greedy_generate=Mock(side_effect=AssertionError('no generated tokens')))

    def render(self, bundle, system, template, question):
        prefix = [int(system[-1]), 4] + ([5] if system in ('s1','s3') else [])
        if question.endswith('B'):
            prefix += [7]
        prefix += [6]
        key = system+'|'+question
        self.tokens[key] = prefix
        return {'prefix_text':key,'prefix_ids':prefix,'content_start':1}

    def encode(self, texts):
        rows = [self.tokens[t] for t in texts]
        width = max(map(len, rows))
        ids = torch.full((len(rows),width),8,dtype=torch.long)
        attention = torch.zeros_like(ids)
        for i,row in enumerate(rows):
            if self.right_padding:
                ids[i,:len(row)] = torch.tensor(row);attention[i,:len(row)] = 1
            else:
                ids[i,-len(row):] = torch.tensor(row);attention[i,-len(row):] = 1
        if self.alter_ids:
            ids[0,-1] = 5
        self.last_inputs = {'input_ids':ids,'attention_mask':attention}
        return self.last_inputs

    @staticmethod
    def mask(attention, lengths, starts):
        out = torch.zeros_like(attention,dtype=torch.bool)
        for i,(length,start) in enumerate(zip(lengths,starts)):
            out[i,out.shape[1]-length+start:] = True
        return out

    @contextlib.contextmanager
    def capture(self, bundle, layers, components, position):
        assert layers==[0] and components==('resid',) and position=='last'
        store = {}
        def hook(module, inp, h):
            self.model.events.append('capture')
            store[('resid',0)] = h[:,-1,:].detach().float().cpu().clone()
            self.raw_captures.append(store[('resid',0)])
        handle = self.model.block.register_forward_hook(hook)
        try:yield store
        finally:handle.remove()

    @contextlib.contextmanager
    def clamp(self, bundle, layer, hook):
        assert layer==0
        handle = self.model.block.register_forward_hook(hook)
        try:yield
        finally:handle.remove()

    def shift(self, direction, *, amounts, mask, decode_all, record):
        fixture = self
        class Hook:
            def __init__(self):
                self.calls=self.applied=0
                self.amounts=torch.tensor(amounts)
                self.mask=mask.clone()
                self.direction=direction.clone()
                self.decode_all=decode_all
            def __call__(self, module, inp, h):
                self.calls+=1;self.applied+=1
                fixture.model.events.append('shift')
                unit=self.direction/self.direction.norm()
                values=h.float()+self.amounts[:,None,None]*unit[None,None,:]
                return torch.where(self.mask[...,None],values.to(h.dtype),h)
        hook=Hook();self.hooks.append(hook);return hook

    def forward(self, bundle, inputs, *, grad, logits_to_keep):
        assert grad is False and logits_to_keep==1
        self.forward_calls+=1
        out=self.model(inputs['input_ids'],inputs['attention_mask'])
        return out if self.full_logits else out[:,-1:,:]

    @staticmethod
    def jsd(p,q):
        m=torch.logaddexp(p,q)-math.log(2.)
        return (.5*((p.exp()*(p-m)).sum(-1)+(q.exp()*(q-m)).sum(-1))).clamp_min(0)


class SignalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.f=Fixture()
        self.direction=torch.tensor([1.,.3,-.1,.2],requires_grad=True)
        self.questions=[{'pair_id':'synthetic1','question':'PRIVATE_QUESTION_A'},
                        {'pair_id':'synthetic2','question':'PRIVATE_QUESTION_B'}]

    def extract(self, qs=None):
        return S.extract_signals(self.f.bundle,self.questions if qs is None else qs,
            fd=self.f.fd,pd=self.f.pd,layer=0,direction=self.direction,gap=1.5,strength=2.,
            systems=self.f.systems,user_template='Q {question}')

    def test_same_batch_five_one_forward_no_decode_and_correct_hook_order(self):
        result=self.extract()
        self.assertEqual(set(result),set(S.SIGNALS)|{'meta'})
        self.assertTrue(all(len(result[k])==2 for k in S.SIGNALS))
        meta=result['meta']
        self.assertEqual((meta['batch_size'],meta['forward_calls'],self.f.forward_calls),(5,2,2))
        self.assertEqual(meta['prefill_conditions'],['conf','conf_E2','x','x_E2','conf_plus_E'])
        self.assertEqual(meta['amounts'],[0.,0.,0.,0.,3.])
        self.assertEqual(meta['forward_calls_per_question'],[1,1])
        self.assertEqual(meta['shift_hook_calls_per_question'],[1,1])
        self.assertEqual(meta['shift_hook_applied_per_question'],[1,1])
        self.assertEqual((meta['target_tokens'],meta['generated_tokens']),(0,0))
        self.assertEqual(self.f.model.events,['capture','shift','capture','shift'])
        for hook in self.f.hooks:
            self.assertFalse(hook.mask[:4].any());self.assertTrue(hook.mask[4].any())
            self.assertFalse(hook.decode_all)
        self.f.fd.greedy_generate.assert_not_called();self.f.pd.build_target.assert_not_called()
        self.assertIsNone(self.direction.grad)
        self.assertNotIn('PRIVATE_QUESTION',json.dumps(result))
        self.assertEqual(len(self.f.model.block._forward_hooks),0)

    def test_four_values_against_independent_same_batch_arithmetic(self):
        result=self.extract(self.questions[:1])
        inputs=self.f.last_inputs;model=self.f.model
        hidden=(model.embedding(inputs['input_ids'])*inputs['attention_mask'][...,None]).cumsum(1)
        u=self.direction.detach()/self.direction.detach().norm()
        h=hidden[:,-1,:]
        self.assertTrue(torch.equal(self.f.raw_captures[0],h))
        shifted=hidden.clone();mask=self.f.hooks[0].mask
        shifted[mask]+=3*u
        logits=model.head(shifted.cumsum(1))[:,-1,:]
        lp=logits.log_softmax(-1)
        expected={'delta_conf':float((h[1]-h[0])@u),'delta_x':float((h[3]-h[2])@u),
            'kappa_conf1':float(Fixture.jsd(lp[1:2],lp[0:1])),
            'kappa_sub1':float(Fixture.jsd(lp[4:5],lp[0:1]))}
        baseline=model.head(hidden.cumsum(1))[:,-1,:]
        self.assertTrue(torch.equal(logits[:4],baseline[:4]))
        self.assertFalse(torch.equal(logits[4],baseline[4]))
        for key in S.SIGNALS:
            self.assertAlmostEqual(result[key][0],expected[key],places=7)

    def test_last_position_only_and_full_logits_have_identical_signals(self):
        limited=self.extract()
        self.f.full_logits=True
        full=self.extract()
        for key in S.SIGNALS:
            self.assertEqual(limited[key],full[key])
        self.assertEqual(limited['meta']['logits_positions_returned'],[1,1])
        self.assertTrue(all(n>1 for n in full['meta']['logits_positions_returned']))

    def test_wrong_padding_and_retokenization_stop_before_forward(self):
        self.f.right_padding=True
        with self.assertRaisesRegex(ValueError,'left-padded'):
            self.extract()
        self.assertEqual(self.f.forward_calls,0)
        self.f.right_padding=False;self.f.alter_ids=True
        with self.assertRaisesRegex(ValueError,'tokenization'):
            self.extract()
        self.assertEqual(self.f.forward_calls,0)

    def test_extra_hook_call_and_invalid_content_mask_are_rejected(self):
        self.f.model.double_block=True
        with self.assertRaisesRegex(RuntimeError,'exactly one'):
            self.extract(self.questions[:1])
        self.assertEqual(len(self.f.model.block._forward_hooks),0)
        self.f.model.double_block=False
        self.f.pd.prompt_content_mask=lambda attention,lengths,starts:attention.bool()
        with self.assertRaisesRegex(ValueError,'prefix before user content'):
            self.extract(self.questions[:1])

    def test_empty_input_and_invalid_runtime_are_explicit(self):
        result=self.extract([])
        self.assertTrue(all(result[key]==[] for key in S.SIGNALS))
        self.assertEqual(result['meta']['forward_calls'],0)
        self.f.model.train()
        with self.assertRaisesRegex(ValueError,'eval-mode'):
            self.extract()


if __name__=='__main__':
    unittest.main()
