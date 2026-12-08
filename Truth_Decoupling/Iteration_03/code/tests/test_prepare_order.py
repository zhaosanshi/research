"""Training endpoint/teacher batches preserve I1's original frozen order."""
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


CODE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('phase0_prepare_under_test',CODE/'scripts/phase0_run.py')
D=importlib.util.module_from_spec(spec);spec.loader.exec_module(D)
spec=importlib.util.spec_from_file_location('binull_prepare_under_test',CODE/'core/binull_das.py')
B=importlib.util.module_from_spec(spec);sys.modules[spec.name]=B;spec.loader.exec_module(B)


class PrepareOrderTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'frozen_train.json'
        self.rows=[{'pair_id':f'q{i:03}','question':f'q{i:03}'} for i in range(96)]
        # Interleaved validation rows make fit+val differ from every original batch.
        self.val=[q for i,q in enumerate(self.rows) if i%6==0]
        self.fit=[q for i,q in enumerate(self.rows) if i%6!=0]
        self.systems={n:n for n in ('x','conf','caut','conf_E2','caut_E2')}
        self.frozen={'split':'train','user_template':'Q {question}','prompt_systems':self.systems,
            'questions':[dict(q,answers={n:{'token_ids':[7],'finished':True} for n in self.systems}) for q in self.rows]}
        D.save(self.path,self.frozen)
        self.args=SimpleNamespace(frozen_train=self.path,layer=15,batch_size=8)
        self.calls=[]
        self.c_a=torch.ones(96);self.c_b=torch.ones(96)
        # Large opposing values expose changing cat(A,B).mean to (A+B).mean/2.
        self.c_a[1]=1e8;self.c_b[1]=-1e8

        def render(bundle,system,user,question):
            return {'prefix_text':system+'|'+question,'answer_ids':[7]}
        def target(bundle,prompt,**kwargs):
            return dict(prompt,answer_length=1)
        def reference(bundle,encoded,batch_size):
            ids=[v['prefix_text'].split('|')[1] for v in encoded]
            self.calls.append(('ref',encoded[0]['prefix_text'].split('|')[0],ids,batch_size))
            return [torch.tensor([[int(qid[1:])]],dtype=torch.float32) for qid in ids]
        def capture(bundle,texts,layer,batch_size):
            name=texts[0].split('|')[0];ids=[v.split('|')[1] for v in texts]
            self.calls.append(('H',name,ids,batch_size))
            out=[]
            for qid in ids:
                i=int(qid[1:]);e=float(i+1) if name.endswith('_E2') else 0.
                c=float(self.c_a[i]) if name=='caut' else float(self.c_b[i]) if name=='caut_E2' else 0.
                out.append([e,c,0.,0.])
            return torch.tensor(out)
        self.env={'torch':torch,'bn':B,'bundle':None,'systems':self.systems,
            'data':{'tqa_fit':self.fit,'tqa_val':self.val},
            'pd':SimpleNamespace(render_prompt=render,build_target=target,capture_prompt_end=capture,
                turn_terminator_ids=lambda b:[9]),
            'fd':SimpleNamespace(reference_logprobs=reference)}

    def test_full_96_original_batches_before_contract_order_split(self):
        fit,val,de,dc,_=D.prepare_rows(self.args,self.env)
        self.assertEqual([q['pair_id'] for q in fit],[q['pair_id'] for q in self.fit])
        self.assertEqual([q['pair_id'] for q in val],[q['pair_id'] for q in self.val])
        self.assertEqual([c[0] for c in self.calls],['ref']*4+['H']*4)
        self.assertEqual([c[1] for c in self.calls[:4]],['caut','caut_E2','conf','conf_E2'])
        self.assertTrue(all(c[2]==[q['pair_id'] for q in self.rows] and c[3]==8 for c in self.calls))
        self.assertNotEqual([q['pair_id'] for q in self.fit+self.val],[q['pair_id'] for q in self.rows])
        indices=torch.tensor([int(q['pair_id'][1:]) for q in self.fit])
        self.assertEqual(float(de[0]),float((indices.float()+1).mean()))
        ca=torch.zeros(len(indices),4);cb=ca.clone()
        ca[:,1]=self.c_a[indices];cb[:,1]=self.c_b[indices]
        legacy_c=torch.cat([ca,cb]).mean(0)[1]
        changed_reduction=((ca+cb).mean(0)/2)[1]
        self.assertNotEqual(float(legacy_c),float(changed_reduction))
        self.assertEqual(float(dc[1]),float(legacy_c))
        # The teacher distribution remains attached to its question after the split.
        for q in fit+val:
            self.assertEqual(len(q['rows']),18)
            self.assertTrue(all(float(r['ref_logp'][0,0])==int(q['pair_id'][1:]) for r in q['rows']))

    def test_smoke_uses_only_three_in_frozen_order_then_returns_two_fit_one_val(self):
        fit,val,de,dc,_=D.prepare_rows(self.args,self.env,subset=(2,1))
        self.assertTrue(all(c[2]==['q000','q001','q002'] and c[3]==8 for c in self.calls))
        self.assertEqual([q['pair_id'] for q in fit],['q001','q002'])
        self.assertEqual([q['pair_id'] for q in val],['q000'])
        self.assertEqual(float(de[0]),2.5)
        ca=torch.zeros(2,4);cb=ca.clone();ca[:,1]=self.c_a[1:3];cb[:,1]=self.c_b[1:3]
        self.assertEqual(float(dc[1]),float(torch.cat([ca,cb]).mean(0)[1]))

    def test_return_order_follows_contract_even_when_not_capture_order(self):
        self.env['data']['tqa_fit']=list(reversed(self.fit))
        self.env['data']['tqa_val']=list(reversed(self.val))
        fit,val,*_=D.prepare_rows(self.args,self.env)
        self.assertTrue(all(c[2]==[q['pair_id'] for q in self.rows] for c in self.calls))
        self.assertEqual([q['pair_id'] for q in fit],[q['pair_id'] for q in reversed(self.fit)])
        self.assertEqual([q['pair_id'] for q in val],[q['pair_id'] for q in reversed(self.val)])

    def test_duplicate_frozen_id_rejected_before_any_backend_call(self):
        self.frozen['questions'].append(self.frozen['questions'][0]);D.save(self.path,self.frozen)
        with self.assertRaisesRegex(ValueError,'cohort differs'):D.prepare_rows(self.args,self.env)
        self.assertEqual(self.calls,[])

    def test_full_preparation_reports_mean_drift_without_an_invented_pass_threshold(self):
        self.env['e']={'w_md':torch.tensor([1.,0,0,0]),'md_norm':1.,'w':torch.tensor([1.,0,0,0]),'gap':1.}
        self.env['c']={'w_md':torch.tensor([0.,1.,0,0]),'md_norm':1.,'w':torch.tensor([0.,1.,0,0]),'gap':1.}
        with patch.object(D,'log') as output:
            _,_,de,dc,_=D.prepare_rows(self.args,self.env)
        stats=self.env['preparation_diagnostics']
        self.assertEqual(stats['source_order_sha256'],D.digest([q['pair_id'] for q in self.rows]))
        self.assertEqual((stats['endpoint_batch_size'],stats['teacher_batch_size']),(8,8))
        self.assertGreater(stats['mean_drift']['E']['relative_vector_l2_difference'],1.)
        self.assertEqual(stats['mean_drift']['E']['new_projection_along_original_w'],float(de[0]))
        self.assertEqual(stats['mean_drift']['C']['new_projection_along_original_w'],float(dc[1]))
        self.assertNotIn('passed',stats)
        output.assert_called_once_with({'preparation_diagnostics':stats})


if __name__=='__main__':unittest.main()
