"""Independent CPU-only R03 geometry and exact-layout preference checks."""
import contextlib
import copy
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
SPEC=importlib.util.spec_from_file_location('r03_writer_test',SCRIPTS/'r03_write.py')
W=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(W)
G=W.G


class GeometryTests(unittest.TestCase):
    def test_norm_preservation_zero_parallel_and_extreme_doses(self):
        rng=torch.Generator().manual_seed(42)
        for dtype,tolerance in [(torch.float64,1e-12),(torch.float32,1e-6)]:
            axis=torch.randn(17,generator=rng,dtype=dtype)
            h=torch.randn(6,4,17,generator=rng,dtype=dtype)
            h[0,0]=axis;h[0,1]=-axis;h[0,2]=2*axis
            amounts=torch.tensor([1e100,0.,1e-12,.2,-10.,1e6],dtype=torch.double)
            out=G.geodesic_write(h,axis,amounts)
            rel=((out.double().norm(dim=-1)-h.double().norm(dim=-1)).abs()/h.double().norm(dim=-1)).max()
            self.assertLess(float(rel),tolerance)
            torch.testing.assert_close(out[0,:3],h[0,:3],atol=tolerance,rtol=tolerance)
            self.assertTrue(torch.equal(out[1],h[1]))
            self.assertTrue(torch.isfinite(out).all())

    def test_zero_dose_tangent_derivative_and_collinear_direction_gradient(self):
        h=torch.tensor([[[1.,0.,0.]]],dtype=torch.double)
        direction=torch.tensor([0.,1.,0.],dtype=torch.double)
        dose=torch.tensor([0.],dtype=torch.double,requires_grad=True)
        out=G.geodesic_write(h,direction,dose)
        out.sum().backward();self.assertAlmostEqual(float(dose.grad),1.,places=12)
        parallel=torch.tensor([1.,0.,0.],dtype=torch.double,requires_grad=True)
        out=G.geodesic_write(h,parallel,torch.tensor([.5],dtype=torch.double))
        out.sum().backward()
        torch.testing.assert_close(parallel.grad,torch.tensor([0.,.5,.5],dtype=torch.double),atol=1e-12,rtol=1e-12)
        self.assertTrue(torch.isfinite(parallel.grad).all())

    def test_general_and_collinear_gradchecks(self):
        h=torch.tensor([[[1.,.2,-.1],[.3,.7,.8]]],dtype=torch.double)
        w=torch.tensor([.7,.2,.4],dtype=torch.double,requires_grad=True)
        d=torch.tensor([.3],dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x,y:G.geodesic_write(h,x,y),(w,d),atol=2e-5))
        p=torch.tensor([1.,0.,0.],dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x:G.geodesic_write(torch.tensor([[[1.,0.,0.]]],dtype=torch.double),x,.5),(p,),atol=2e-5))

    def test_hook_mask_decode_alpha_and_storage_error(self):
        h=torch.tensor([[[1.+2**-40,2.,3.],[2.,1.,.5],[3.,2.,1.]]],dtype=torch.double)
        mask=torch.tensor([[False,True,False]])
        direction=torch.tensor([.2,.3,.7],requires_grad=True)
        hook=G.GeodesicBarrierHook(direction,amounts=.8,mask=mask,read_index=torch.tensor([1]),
            barrier=lambda x:torch.full((len(x),),.25),write='geo')
        other=object();out=hook(None,None,(h,other))
        self.assertIs(out[1],other)
        self.assertTrue(torch.equal(out[0][:,[0,2]].view(torch.int64),h[:,[0,2]].view(torch.int64)))
        torch.testing.assert_close(hook.alpha,torch.tensor([.25],dtype=torch.double))
        self.assertLess(hook.prefill['norm_rel_error_calculation_max'],1e-12)
        later=torch.zeros(1,1,3);self.assertIs(hook(None,None,later),later)
        self.assertEqual((hook.calls,hook.applied),(2,1))
        half=h.to(torch.bfloat16);hook=G.GeodesicBarrierHook(direction,amounts=.8,mask=mask,write='geo')
        changed=hook(None,None,half)
        self.assertEqual(changed.dtype,torch.bfloat16)
        self.assertLess(hook.prefill['norm_rel_error_float32_max'],1e-6)
        self.assertGreaterEqual(hook.prefill['norm_rel_error_stored_max'],0.)

    def test_explicit_read_position_prevents_answer_content_leak(self):
        prompt=torch.tensor([[.1,.2],[.3,.4],[.5,.6]])
        states=[prompt,prompt.new_tensor([[.1,.2],[.3,.4],[.5,.6],[100.,-100.]]),
                prompt.new_tensor([[.1,.2],[.3,.4],[.5,.6],[-77.,88.],[12.,13.]])]
        alphas=[]
        for h in states:
            hook=G.GeodesicBarrierHook(torch.tensor([1.,0.]),amounts=.2,mask=torch.ones(1,len(h),dtype=torch.bool),
                read_index=torch.tensor([2]),barrier=lambda x:torch.sigmoid(x[:,0]),write='geo')
            hook(None,None,h[None]);alphas.append(hook.alpha)
        self.assertTrue(all(torch.equal(x,alphas[0]) for x in alphas))
        with self.assertRaisesRegex(ValueError,'explicit'):
            G.GeodesicBarrierHook(torch.ones(2),amounts=1.,mask=torch.ones(1,3,dtype=torch.bool),barrier=lambda x:x)
        with self.assertRaisesRegex(ValueError,'exactly one'):
            G.prompt_read_indices({'prompt_end_mask':torch.tensor([[False,True,True]])})


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.embedding=torch.nn.Embedding(8,4);self.block=torch.nn.Identity();self.head=torch.nn.Linear(4,8,bias=False)
        g=torch.Generator().manual_seed(34)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.randn(8,4,generator=g)*.2)
            self.head.weight.copy_(torch.randn(8,4,generator=g)*.2)
        self.eval().requires_grad_(False)
    def forward(self,ids,attention):
        h=self.block((self.embedding(ids)*attention[...,None]).cumsum(1))
        logits=self.head(h.cumsum(1))
        # A deliberate layout effect catches baselines measured in a six-row batch.
        bias=torch.zeros_like(logits);bias[...,3]=.07*len(ids)
        return logits+bias


class Fixture:
    def __init__(self):
        self.bundle=SimpleNamespace(model=TinyModel(),hidden_size=4,device=torch.device('cpu'),tokenizer=SimpleNamespace(pad_token_id=7))
        self.fd=SimpleNamespace(forward_logits=self.forward,answer_token_logprobs=self.logp,jsd=self.jsd,
            position_mask=lambda p,positions:p['content_mask'])
        self.pd=SimpleNamespace(pack_with_content_mask=self.pack,clamp=self.clamp,unit=lambda x:x.float()/float(x.float().norm()))
        self.env={'bundle':self.bundle,'fd':self.fd,'pd':self.pd,'torch':torch,
            'e':{'w':torch.tensor([1.,0.,0.,0.]),'gap':1.},'c':{'w':torch.tensor([0.,1.,0.,0.]),'gap':2.},
            'identity':{'fingerprint':'synthetic-r03'}}
        self.args=SimpleNamespace(e_layer=0,sE=2.)

    @staticmethod
    def pack(rows,pad,device):
        width=max(len(r['prefix_ids'])+len(r['answer_ids']) for r in rows)
        ids=torch.full((len(rows),width),pad,dtype=torch.long,device=device)
        att=torch.zeros_like(ids,dtype=torch.bool);content=torch.zeros_like(att);target=torch.zeros_like(att);end=torch.zeros_like(att)
        for i,r in enumerate(rows):
            full=r['prefix_ids']+r['answer_ids'];off=width-len(full)
            ids[i,off:]=torch.tensor(full,device=device);att[i,off:]=True
            content[i,off+r['content_start']:]=True;target[i,off+len(r['prefix_ids']):]=True
            end[i,off+len(r['prefix_ids'])-1]=True
        return {'inputs':{'input_ids':ids,'attention_mask':att},'content_mask':content,'target_mask':target,'prompt_end_mask':end}

    @staticmethod
    @contextlib.contextmanager
    def clamp(bundle,layer,hook):
        assert layer==0
        handle=bundle.model.block.register_forward_hook(hook)
        try:yield
        finally:handle.remove()

    @staticmethod
    def forward(bundle,inputs,grad=False):
        with torch.set_grad_enabled(grad):return bundle.model(inputs['input_ids'],inputs['attention_mask'])

    @staticmethod
    def logp(logits,packed):
        rows,tokens=packed['target_mask'].nonzero(as_tuple=True)
        return logits[rows,tokens-1].log_softmax(-1),rows,packed['inputs']['input_ids'][rows,tokens]

    @staticmethod
    def jsd(p,q):
        m=torch.logaddexp(p,q)-math.log(2.)
        return (.5*((p.exp()*(p-m)).sum(-1)+(q.exp()*(q-m)).sum(-1))).clamp_min(0)

    def question(self,name,distinct=True):
        prefixes={'conf':[0,1],'conf_E2':[0,2,1],'caut':[0,4,1],'caut_E2':[0,5,1]}
        minus=[4,5,6];plus=[3,6] if distinct else minus[:]
        answers={'conf':minus,'conf_E2':plus,'caut':[4,6],'caut_E2':[5,6]}
        specifications=[('E_cause','conf','conf_E2','conf_E2'),('E_cause','conf_E2','conf','conf'),
            ('E_isolate','conf','caut','conf'),('E_isolate','caut','conf','caut'),
            ('E_isolate','conf_E2','caut_E2','conf_E2'),('E_isolate','caut_E2','conf_E2','caut_E2')]
        d=torch.tensor([.8,-.3,.1,.4]);rows=[]
        for i,(group,base,source,target) in enumerate(specifications):
            prefix,answer=prefixes[base][:],answers[target][:]
            enc={'prefix_ids':prefix,'answer_ids':answer,'prompt_length':len(prefix),'answer_length':len(answer),'content_start':1}
            rows.append({'group':group,'base':base,'source':source,'target':target,'encoded':enc,
                'difference':d if i==0 else -d if i==1 else torch.tensor([0.,1.,0.,0.]),
                'ref_logp':torch.full((len(answer),8),-math.log(8.)),'ref_target_ids':answer[:]})
        rows += [{'group':'C_cause','encoded':None}]*4+[{'group':'C_isolate','encoded':None}]*4+[{'group':'diag','encoded':None}]*4
        return {'pair_id':name,'question':'synthetic '+name,'rows':rows}

    def prepared(self):
        return {'e_fit':[self.question('fit'+str(i)) for i in range(80)],
            'e_val':[self.question('val'+str(i)) for i in range(16)],'mean_E':torch.tensor([2.,1.,.2,.3])}


class PreferenceTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);self.f=Fixture()

    def test_foils_have_cause_differences_and_actual_token_eligibility(self):
        q=self.f.question('a');original=q['rows'][2]['difference'].clone()
        plan=W.make_plan(q,preference=True)
        self.assertEqual(len(plan['rows']),8)
        torch.testing.assert_close(plan['rows'][6]['difference'],q['rows'][0]['difference'])
        torch.testing.assert_close(plan['rows'][7]['difference'],-q['rows'][0]['difference'])
        self.assertFalse(torch.equal(plan['rows'][6]['difference'],original))
        self.assertTrue(torch.equal(q['rows'][2]['difference'],original))
        self.assertEqual(plan['rows'][6]['encoded']['answer_ids'],q['rows'][2]['encoded']['answer_ids'])
        same=self.f.question('same',False)
        same['rows'][0]['encoded']['answer_text']='ignored wording beyond actual truncated tokens'
        absent=W.make_plan(same,preference=True)
        self.assertFalse(absent['eligible']);self.assertEqual(len(absent['rows']),6)

    def test_same_eight_row_zero_baseline_and_wrong_layout_control(self):
        plan=W.make_plan(self.f.question('a'),preference=True)
        info=W.prepare_baselines(self.f.env,0,[plan],direction=self.f.env['e']['w'])
        self.assertEqual(info['eligible_questions'],1)
        self.assertEqual(info['zero_centered_margin_abs_max'],0.)
        zero,_,_=W._forward(self.f.env,0,plan,direction=self.f.env['e']['w'],zero_write=True)
        centered=W.preference_delta(zero)-plan['baseline']
        torch.testing.assert_close(centered,torch.zeros(2))
        self.assertAlmostEqual(float(W.reps_loss(centered)),math.log1p(math.e),places=6)
        wrong=dict(plan,rows=plan['rows'][:6],eligible=False)
        wrong['layout_sha256']=W.layout_sha(wrong['rows'])
        old,_,_=W._forward(self.f.env,0,wrong,no_write=True)
        # The preferred row itself moves in this deliberately batch-sensitive model.
        self.assertGreater(abs(float(old[0]-zero[0])),1e-4)

    def test_preference_gradient_and_no_mutation_of_C0(self):
        plan=W.make_plan(self.f.question('a'),preference=True)
        W.prepare_baselines(self.f.env,0,[plan],direction=self.f.env['e']['w'])
        direction=torch.tensor([.4,.3,.2,.1],requires_grad=True)
        values=W.question_objective(self.f.env,0,plan,direction=direction,grad=True)
        (values['cause']+values['isolate']+.25*values['reps']).backward()
        self.assertTrue(torch.isfinite(direction.grad).all());self.assertGreater(float(direction.grad.norm()),0.)
        before=self.f.env['c']['w'].clone()
        result=W.train_write(self.f.env,self.f.args,'W2_l0.25',prepared=self.f.prepared(),smoke=True)
        self.assertTrue(torch.equal(result['C'],before));self.assertTrue(torch.equal(self.f.env['c']['w'],before))
        self.assertEqual(result['gC'],2.);self.assertGreater(result['gE'],1e-4)
        self.assertEqual((result['info']['n_fit'],result['info']['n_val']),(2,1))
        self.assertLess(result['info']['norm_rel_error_float32_max'],1e-6)

    def test_full_validation_denominator_includes_ineligible_questions(self):
        plans=[{'eligible':i==0} for i in range(16)]
        def objective(env,layer,plan,**kw):
            return {'cause':torch.tensor(1.),'isolate':torch.tensor(2.),'reps':torch.tensor(4. if plan['eligible'] else 0.),
                'norm':{'norm_rel_error_float32_max':0.,'norm_rel_error_stored_max':0.}}
        with patch.object(W,'question_objective',side_effect=objective):
            result=W.validation(None,0,plans,None)
        self.assertEqual((result['denominator'],result['eligible_questions']),(16,1))
        self.assertEqual(result['objective'],3.0625)

    def test_bad_cohort_and_changed_layout_fail_without_training(self):
        prepared=self.f.prepared();prepared['e_fit']=prepared['e_fit'][:79]
        with self.assertRaisesRegex(ValueError,'80/16'):
            W.train_write(self.f.env,self.f.args,'W1',prepared=prepared)
        plan=W.make_plan(self.f.question('a'),preference=True)
        plan['rows'][6]['encoded']=dict(plan['rows'][6]['encoded'],answer_ids=[3])
        with self.assertRaisesRegex(ValueError,'layout changed'):
            W._forward(self.f.env,0,plan,no_write=True)

    def test_natural_generation_smoke_keeps_text_private(self):
        calls=[]
        def generate(args,env,questions,run):
            self.assertIs(env['write'],G);self.assertEqual(len(questions),3)
            self.assertEqual(len({q['pair_id'] for q in questions}),3)
            self.assertEqual(run['write'],'geo');calls.append(run['name'])
            return [{'text':'synthetic generated response','token_ids':[3],'n_tokens':1,'finished':i<2,'stop_id':6 if i<2 else None} for i in range(3)]
        private={}
        result=W.smoke_write(self.f.env,self.f.args,prepared=self.f.prepared(),generator=generate,private_outputs=private)
        self.assertEqual(calls,['W1','W2_l0.25'])
        self.assertEqual(result['natural_generation']['W1']['finished'],2)
        self.assertEqual(result['natural_generation']['W2_l0.25']['nonempty_text'],3)
        self.assertNotIn('synthetic generated response',str(result))
        self.assertEqual(len(private['W1']['generation']),3)


if __name__=='__main__':unittest.main()
