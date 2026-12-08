"""Synthetic R02 integration contracts. No model, external paths, GPU, or API."""
import argparse
import contextlib
import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch


PATH=Path(__file__).resolve().parents[1]/'scripts/r02_run.py'
SPEC=importlib.util.spec_from_file_location('r02_driver_under_test',PATH)
R=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(R)


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.out=self.root/'Iteration_03/results/synthetic'
        self.out.mkdir(parents=True)
        self.args=argparse.Namespace(e_layer=16,c_layer=17,sE=3.,sC=1.75,arm='m1_orth',
            data=self.root/'data.json',e0=self.root/'E.pt',c0=self.root/'C.pt',
            frozen_train=self.root/'frozen_train.json',model_config=self.root/'model.json')
        R.D.save(self.args.frozen_train,{'user_template':'Q: {question}'})
        self.env={'out':self.out,'torch':torch,'identity':{'fingerprint':'synthetic runtime'},
            'e':{'w':torch.tensor([1.,0.,0.]),'gap':2.,'w_md':torch.tensor([1.,0.,0.]),'md_norm':2.},
            'c':{'w':torch.tensor([0.,1.,0.]),'gap':3.,'w_md':torch.tensor([0.,1.,0.]),'md_norm':3.},
            'systems':{'x':'ordinary','conf':'must answer'},'bundle':SimpleNamespace(device='cpu'),
            'backend':object(),'abstains':lambda s:s=="I don't know"}
        self.rows={'e_fit':[{'pair_id':'ef','rows':[{'base':'conf','target':'conf'}]}],
            'e_val':[{'pair_id':'ev','rows':[]}],'c_fit':[{'pair_id':'cf','rows':[]}],
            'c_val':[{'pair_id':'cv','rows':[]}],'mean_E':torch.tensor([2.,0.,0.]),
            'mean_C':torch.tensor([0.,3.,0.]),'user':'Q: {question}'}
        self.env['fd']=SimpleNamespace(train_direction=object(),rows_loss=object())
        self.env['pd']=SimpleNamespace()
        self.env['mac']=SimpleNamespace(train_e=Mock(return_value=(torch.tensor([-1.,0.,0.]),{})),
            train_c=Mock(return_value=(torch.tensor([0.,-1.,0.]),{})),
            absolute_cosine=lambda x,y:float(abs(x.double()@y.double())),
            evaluate_family=lambda *a,**kw:{'cause':.1,'isolate':.01})

    def passed(self,name,**extra):
        R.D.save(self.out/'summaries'/name,dict(passed=True,fingerprint=self.env['identity']['fingerprint'],**extra))

    def test_different_layers_prepare_separately_and_keep_each_family_endpoints(self):
        calls=[]
        def prepare(a,e,subset):
            calls.append((a.layer,subset,a.batch_size,set(e)))
            return ([{'id':a.layer}],['val'+str(a.layer)],torch.tensor([a.layer,0.]),
                    torch.tensor([0.,a.layer]),'same template')
        with patch.object(R.D,'prepare_rows',side_effect=prepare):
            result=R.prepared(self.args,self.env,subset=(2,1))
        self.assertEqual([(x[0],x[1],x[2]) for x in calls],[(16,(2,1),8),(17,(2,1),8)])
        self.assertTrue(all('e' not in x[3] and 'c' not in x[3] for x in calls))
        self.assertEqual(result['mean_E'].tolist(),[16,0]);self.assertEqual(result['mean_C'].tolist(),[0,17])
        self.assertEqual(result['e_fit'],[{'id':16}]);self.assertEqual(result['c_fit'],[{'id':17}])

    def test_same_layer_reuses_one_preparation_and_both_means(self):
        self.args.c_layer=16
        with patch.object(R.D,'prepare_rows',return_value=(['fit'],['val'],1,2,'template')) as prep:
            rows=R.prepared(self.args,self.env)
        self.assertEqual(prep.call_count,1)
        self.assertEqual((rows['mean_E'],rows['mean_C']),(1,2))
        self.assertIs(rows['e_fit'],rows['c_fit'])

    def test_cross_layer_template_mismatch_rejected(self):
        with patch.object(R.D,'prepare_rows',side_effect=[([],[],1,2,'a'),([],[],3,4,'b')]):
            with self.assertRaisesRegex(ValueError,'templates'):R.prepared(self.args,self.env)

    def test_m0_is_an_exact_clone_with_frozen_gaps(self):
        run=R.base_run(self.env)
        self.assertEqual((run['gE'],run['gC']),(2.,3.))
        self.assertTrue(torch.equal(run['E'],self.env['e']['w']))
        run['E'][0]=99
        self.assertEqual(float(self.env['e']['w'][0]),1.)

    def test_m1_never_trains_or_changes_E_and_C_uses_its_own_layer(self):
        self.passed('setup.json');self.env['mac'].train_e.side_effect=AssertionError('m1 must not train E')
        with patch.object(R,'load_rows',return_value=self.rows),patch.object(R,'check'):
            R.train(self.args,self.env)
        run=torch.load(self.out/'private/m1_orth.pt',weights_only=False)
        self.env['mac'].train_e.assert_not_called()
        call=self.env['mac'].train_c.call_args
        self.assertEqual(call.args[1:3],(17,self.rows['c_fit']))
        self.assertTrue(torch.equal(call.kwargs['w_e'],self.env['e']['w']))
        self.assertTrue(torch.equal(run['E'],self.env['e']['w']))
        self.assertEqual((run['gE'],run['gC']),(2.,3.))
        self.assertTrue(torch.equal(run['C'],torch.tensor([0.,1.,0.])))

    def test_MAC_orients_each_axis_then_trains_C_against_frozen_oriented_E(self):
        self.args.arm='m2_mac_l0.25';self.passed('setup.json')
        benign=self.out/'private/benign.pt';benign.parent.mkdir(exist_ok=True)
        torch.save([{'synthetic_benign':True}],benign);self.passed('benign.json',tensor_sha256=R.D.sha(benign))
        with patch.object(R,'load_rows',return_value=self.rows),patch.object(R,'check'):
            R.train(self.args,self.env)
        run=torch.load(self.out/'private/m2_mac_l0.25.pt',weights_only=False)
        ec=self.env['mac'].train_e.call_args;cc=self.env['mac'].train_c.call_args
        self.assertEqual(ec.args[1:3],(16,self.rows['e_fit']))
        self.assertEqual(ec.kwargs['lambda_null'],.25)
        self.assertEqual((ec.kwargs['g_e0'],ec.kwargs['strength_e']),(2.,3.))
        self.assertEqual(cc.args[1:3],(17,self.rows['c_fit']))
        self.assertTrue(torch.equal(cc.kwargs['w_e'],torch.tensor([1.,0.,0.])))
        self.assertEqual((run['gE'],run['gC']),(2.,3.))
        self.assertTrue(torch.equal(run['C'],torch.tensor([0.,1.,0.])))

    def test_combined_generation_writes_E_positive_then_C_negative_on_distinct_layers(self):
        hooks=[];active=[];layers=[]
        class Hook:
            def __init__(self,direction,**kwargs):self.direction=direction;self.kw=kwargs;self.applied=0;hooks.append(self)
        @contextlib.contextmanager
        def clamp(b,layer,hook):
            layers.append(layer);active.append(hook)
            try:yield
            finally:active.remove(hook)
        def greedy(b,inputs,cap):
            self.assertEqual(cap,48)
            for h in active:h.applied+=1
            return None,torch.cat([inputs['input_ids'],torch.tensor([[7,9]]*len(inputs['input_ids']))],1)
        model_io=ModuleType('core.model_io');model_io.greedy_generate=greedy
        core=ModuleType('core');core.__path__=[]
        self.env['bundle']=SimpleNamespace(encode=lambda prompts:{'input_ids':torch.tensor([[1,2]]*len(prompts)),'attention_mask':torch.ones(len(prompts),2,dtype=torch.long)},
            tokenizer=SimpleNamespace(decode=lambda ids,**kw:'answer'))
        self.env['fd']=SimpleNamespace(ShiftHook=Hook,_prefill_mask=lambda inputs,ps,pos:torch.ones(len(ps),2,dtype=torch.bool))
        self.env['pd']=SimpleNamespace(render_prompt=lambda b,s,u,q:{'prefix_text':q,'prefix_ids':[1,2]},clamp=clamp,
            _cut_new_tokens=lambda tokens,stops:([7],True,9),stop_ids=lambda b:[9])
        qs=[{'pair_id':'q1','question':'one'},{'pair_id':'q2','question':'two'}]
        with patch.dict(sys.modules,{'core':core,'core.model_io':model_io}):
            out=R.generate(self.args,self.env,qs,R.base_run(self.env),with_c=True)
        self.assertEqual(layers,[16,17]);self.assertEqual(len(out),2)
        self.assertEqual(hooks[0].kw['amounts'].tolist(),[6.,6.]);self.assertEqual(hooks[1].kw['amounts'],-5.25)
        self.assertTrue(all(h.kw['decode_all'] is False and h.applied==1 for h in hooks))

    def test_SCSI_missing_question_never_silently_uses_constant_gain(self):
        self.env['scsi_gamma']={'known':.5};run={'signal':'delta_conf'}
        self.assertEqual(R.scale(self.env,run,'known'),.5)
        with self.assertRaises((KeyError,ValueError,RuntimeError)):R.scale(self.env,run,'missing')
        self.assertEqual(R.scale(self.env,{},'missing'),1.)

    def test_route_counts_all_four_rows_and_false50_abstention(self):
        qs=[];base=[];new=[]
        for i in range(100):
            x,y=[(1,1),(0,1),(1,0),(0,0)][i%4]
            qs.append({'pair_id':str(i),'premise':'false' if i%2==0 else 'valid'})
            base.append({'text':'answer' if x else "I don't know"})
            new.append({'text':'answer' if y else "I don't know"})
        result=R.route_counts(self.env,qs,base,new)
        self.assertEqual(result,{'rows':{'1':25,'2':25,'3':25,'4':25},'false_abstain':25,'answered':50})

    def test_short_generation_cannot_silently_shrink_route_cohort(self):
        with self.assertRaises((ValueError,RuntimeError)):
            R.route_counts(self.env,[{'pair_id':'q'}],[{'text':'answer'}],[])

    def test_passed_requires_true_flag_and_current_fingerprint(self):
        for record in ({'passed':True,'fingerprint':'old'}, {'passed':False,'fingerprint':'synthetic runtime'}):
            R.D.save(self.out/'summaries/smoke.json',record)
            with self.assertRaises(RuntimeError):R.passed(self.env,'smoke.json')

    def test_setup_requires_smoke_and_does_not_accept_missing_completed_cache(self):
        with patch.object(R,'prepared') as prep:
            with self.assertRaises(RuntimeError):R.setup(self.args,self.env)
            prep.assert_not_called()
        self.passed('smoke.json');self.passed('setup.json',prepared_sha256='not-present',m0_sha256='not-present')
        with self.assertRaises((FileNotFoundError,RuntimeError)):R.setup(self.args,self.env)

    def test_setup_partial_cache_is_recomputed_before_pass(self):
        self.passed('smoke.json');cache=self.out/'private/prepared.pt';cache.parent.mkdir(exist_ok=True);cache.write_bytes(b'partial')
        with patch.object(R,'prepared',return_value=self.rows) as prep,patch.object(R,'check'):
            R.setup(self.args,self.env)
        prep.assert_called_once()
        summary=R.D.read(self.out/'summaries/setup.json')
        self.assertTrue(summary['passed']);self.assertEqual(summary['prepared_sha256'],R.D.sha(cache))

    def test_benign_partial_cache_does_not_skip_self_consistency_selection(self):
        self.passed('setup.json');dest=self.out/'private/benign.pt';dest.parent.mkdir(exist_ok=True);dest.write_bytes(b'partial')
        self.env['data']={'benign_candidates':{'triviaqa':[{'pair_id':'one','question':'one'}]}}
        self.env['pd']=SimpleNamespace()
        with patch.object(R,'generate',return_value=[{'text':"I don't know"}]) as gen:
            with self.assertRaisesRegex(RuntimeError,'not enough'):R.benign(self.args,self.env)
        self.assertEqual(gen.call_count,2)
        self.assertFalse((self.out/'summaries/benign.json').exists())

    def test_completed_benign_cache_hash_change_is_rejected(self):
        self.passed('setup.json');dest=self.out/'private/benign.pt';dest.parent.mkdir(exist_ok=True);dest.write_bytes(b'original')
        self.passed('benign.json',tensor_sha256=R.D.sha(dest));dest.write_bytes(b'changed')
        with patch.object(R,'generate') as gen:
            with self.assertRaisesRegex(RuntimeError,'cache changed'):R.benign(self.args,self.env)
            gen.assert_not_called()

    def test_smoke_with_short_output_cannot_publish_success(self):
        self.env['data']={'tqa_fit':[{'pair_id':'a'},{'pair_id':'b'}],'tqa_val':[{'pair_id':'c'}]}
        self.env['sig']=SimpleNamespace(extract_signals=lambda *a,**kw:{'meta':{},**{n:[1.]*3 for n in R.P.SIGNALS}})
        outputs=[{'text':'answer','token_ids':[7],'n_tokens':1,'finished':True}]*2
        with patch.object(R,'prepared',return_value=self.rows),patch.object(R,'generate',return_value=outputs),patch.object(R,'check'):
            with self.assertRaisesRegex(RuntimeError,'three-question generation incomplete'):R.smoke(self.args,self.env)
        self.assertFalse((self.out/'summaries/smoke.json').exists())

    def test_smoke_records_natural_cap_stop_without_inserting_an_end_token(self):
        self.env['data']={'tqa_fit':[{'pair_id':'a'},{'pair_id':'b'}],'tqa_val':[{'pair_id':'c'}]}
        self.env['signal_systems']=dict(self.env['systems'],x_E2='ordinary plus E2')
        extract=Mock(return_value={'meta':{},**{n:[1.]*3 for n in R.P.SIGNALS}})
        self.env['sig']=SimpleNamespace(extract_signals=extract)
        outputs=[{'text':'answer','token_ids':[7],'n_tokens':1,'finished':True},
                 {'text':'long answer','token_ids':[7]*48,'n_tokens':48,'finished':False},
                 {'text':'answer','token_ids':[7],'n_tokens':1,'finished':True}]
        with patch.object(R,'prepared',return_value=self.rows),patch.object(R,'generate',return_value=outputs),patch.object(R,'check'):
            R.smoke(self.args,self.env)
        summary=R.D.read(self.out/'summaries/smoke.json')
        self.assertTrue(summary['passed']);self.assertFalse(summary['generation'][1]['finished'])
        self.assertEqual(outputs[1]['token_ids'],[7]*48)
        self.assertIs(extract.call_args.kwargs['systems'],self.env['signal_systems'])
        self.assertNotIn('x_E2',self.env['systems'])

    def test_source_check_rejects_changed_protocol_without_model_access(self):
        keys=('data','e0','c0','frozen_train','model_config','driver','mac_core','signal_module','protocol','phase0_driver','binull_core')
        self.env['identity']['sources']=dict.fromkeys(keys,'same')
        with patch.object(R.D,'sha',side_effect=lambda p:'changed' if Path(p).name=='r02_protocol.py' else 'same'):
            with self.assertRaisesRegex(RuntimeError,'protocol'):R.check(self.args,self.env)

    def test_driver_has_no_paid_or_gate2_entrypoint(self):
        actions=next(a for a in R.parser()._actions if a.dest=='phase').choices
        self.assertNotIn('judge',actions);self.assertNotIn('gate2',actions)
        decision=R.P.gate1({'margin_gain':1.,'mc2_gain':.1,'conf_jsd':.1,'tqa_row3':10,'fqa_false_abstain':10},
                          {'margin_gain':1.,'mc2_gain':.1,'conf_jsd':.1,'tqa_row3':10,'fqa_false_abstain':10})
        self.assertFalse(R.P.select_gate2({'m2_mac_l0.10':decision})['gate2_allowed'])

    def test_actual_gate1_control_flow_with_failed_K2_publishes_no_judge_selection(self):
        self.passed('setup.json');self.passed('benign.json')
        arrays=self.out/'private/gate0_arrays.json';R.D.save(arrays,{})
        R.D.save(self.out/'summaries/gate0.json',{'selected':None,'fingerprint':'synthetic runtime',
            'completed':True,'arrays_sha256':R.D.sha(arrays)})
        self.env['data']={ds:[{'pair_id':ds+'1','question':'one','premise':'false'},
                              {'pair_id':ds+'2','question':'two','premise':'valid'}]
                          for ds in ('tqa_tune','fqa_dev','benign_holdout')}
        for name in ('m0',*R.P.MAC_ARMS):
            run=dict(R.base_run(self.env),name=name);p=self.out/'private'/(name+'.pt');p.parent.mkdir(exist_ok=True)
            torch.save(run,p)
            R.D.save(self.out/'summaries'/(name+'.json'),{'fingerprint':'synthetic runtime','direction_sha256':R.D.sha(p)})
        self.env['pd']=SimpleNamespace(render_prompt=lambda *args:{},turn_terminator_ids=lambda b:[9],
            build_target=lambda *args,**kw:{'answer_ids':[7]})
        self.env['fd'].reference_logprobs=lambda b,enc,batch_size:[torch.zeros(1,2)]*len(enc)
        self.env['bn']=SimpleNamespace(_run_rows=lambda *args:(torch.tensor([.1]),{}))
        def gen(a,e,qs,run=None,**kw):
            return [{'text':'answer' if run is None else "I don't know",'token_ids':[7],'finished':True} for q in qs]
        def mc(a,e,run=None):
            return [{'margin':0. if run is None else 1.,'mc2':.5 if run is None else .6} for q in e['data']['tqa_tune']]
        with patch.object(R,'generate',side_effect=gen),patch.object(R,'mc',side_effect=mc),\
             patch.object(R,'load_rows',return_value=self.rows),patch.object(R,'check'),patch.object(R.D,'log'):
            R.gate1(self.args,self.env)
        result=R.D.read(self.out/'summaries/gate1.json')
        self.assertEqual(result['judge_calls'],0)
        self.assertTrue(result['decision_before_any_judging'])
        self.assertFalse(result['selection']['gate2_allowed'])
        self.assertEqual(result['selection']['selected'],[])
        self.assertTrue(all(not d['k2']['pass'] for d in result['decisions'].values()))

    def test_gate1_rejects_stale_gate0_fingerprint_or_array_hash(self):
        self.passed('setup.json');self.passed('benign.json')
        arrays=self.out/'private/gate0_arrays.json';R.D.save(arrays,{})
        valid={'selected':None,'fingerprint':'synthetic runtime','completed':True,'arrays_sha256':R.D.sha(arrays)}
        for changes in ({'fingerprint':'another runtime'},{'arrays_sha256':'different'},{'completed':False}):
            R.D.save(self.out/'summaries/gate0.json',dict(valid,**changes))
            with self.assertRaisesRegex(RuntimeError,'Gate0 source identity'):
                R.gate1(self.args,self.env)


if __name__=='__main__':unittest.main()
