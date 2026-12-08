"""Synthetic gated R02 evaluation integration; no model, API, or real data paths."""
import argparse
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch


PATH=Path(__file__).resolve().parents[1]/'scripts/r02_eval.py'
SPEC=importlib.util.spec_from_file_location('r02_eval_under_test',PATH)
V=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(V)


def reply(text,token):
    return {'text':text,'token_ids':[token],'n_tokens':1,'finished':True,'stop_id':99}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'Iteration_03/results/synthetic';self.root.mkdir(parents=True)
        self.args=argparse.Namespace(model='synthetic-model',sE=3.,sC=1.75,e_layer=16,c_layer=17)
        self.env={'out':self.root,'identity':{'fingerprint':'runtime'},'torch':torch,
            'e':{'w':torch.tensor([1.,0.,0.]),'gap':2.},'abstains':lambda text:text=='ABSTAIN',
            'data':{ds:[{'pair_id':ds+':'+str(i),'question':'Synthetic '+str(i)} for i in range(4)]
                    for ds in ('tqa_tune','fqa_dev')}}
        self.ref={'margin_gain':1.,'mc2_gain':.1,'conf_jsd':.1,'tqa_row3':10,'fqa_false_abstain':20}
        good=dict(self.ref,conf_jsd=.05)
        self.gate={'fingerprint':'runtime','decision_before_any_judging':True,
            'metrics':{'m0':self.ref,**{n:dict(good if i==0 else self.ref) for i,n in enumerate(V.P.MAC_ARMS)}}}
        self.publish_gate()
        self.generate_calls=[]
        for name in ('m0','m1_orth',*V.P.MAC_ARMS):
            self.checkpoint(name)
        self.base={ds:[reply('base answer one',10),reply('ABSTAIN',11),
                       reply('base answer three',12),reply('ABSTAIN',13)] for ds in self.env['data']}
        self.outputs={ds:[reply('E answer one',20),reply('E answer two',21),
                          reply('ABSTAIN',22),reply('ABSTAIN',23)] for ds in self.env['data']}
        for name in ('m0',*V.P.MAC_ARMS):self.cached(name)

    def publish_gate(self):
        self.gate['decisions']={n:V.P.gate1(self.gate['metrics']['m0'],v)
                               for n,v in self.gate['metrics'].items() if n!='m0'}
        self.gate['selection']=V.P.select_gate2(self.gate['decisions'])
        V.D.save(self.root/'summaries/gate1.json',self.gate)

    def checkpoint(self,name):
        p=self.root/'private'/(name+'.pt');p.parent.mkdir(exist_ok=True)
        r={'name':name,'E':self.env['e']['w'].clone(),'C':torch.tensor([0.,1.,0.]),'gE':2.,'gC':3.}
        torch.save(r,p)
        V.D.save(self.root/'summaries'/(name+'.json'),{'fingerprint':'runtime','direction_sha256':V.D.sha(p)})

    def cached(self,name):
        source='m0' if name=='scsi_top1' else name
        V.D.save(self.root/'private'/('gate1_'+name+'.json'),{'metrics':self.gate['metrics'][name],
            'base':self.base,'generations':self.outputs,'run_source_sha256':V.D.sha(self.root/'private'/(source+'.pt'))})

    def fake_generate(self,a,e,qs,run,with_c):
        self.assertTrue(with_c)
        self.generate_calls.append({'rung':run['name'],'ids':[q['pair_id'] for q in qs],
            'signal':run.get('signal'),'gamma':dict(e.get('scsi_gamma',{}))})
        return [reply('retry '+q['pair_id'],30+i) for i,q in enumerate(qs)]

    def execute(self,m1_only=False):
        with patch.object(V.R,'generate',side_effect=self.fake_generate),patch.object(V.R,'check'):
            V.run(self.args,self.env,m1_only)
        return V.D.read(self.root/'summaries/gate2_generation.json')

    def fail_all_new_E(self):
        for n in V.P.MAC_ARMS:self.gate['metrics'][n]=dict(self.ref)
        self.publish_gate()
        for n in V.P.MAC_ARMS:self.cached(n)

    def add_scsi(self,bind=True):
        self.fail_all_new_E();self.gate['metrics']['scsi_top1']=dict(self.ref,conf_jsd=.04)
        raw={ds:{'ids':[q['pair_id'] for q in qs],'delta_conf':[.25,.5,1.,2.]}
             for ds,qs in self.env['data'].items()}
        arrays=self.root/'private/gate0_arrays.json';V.D.save(arrays,raw)
        g0={'fingerprint':'runtime','completed':True,'selected':'delta_conf','passing':['delta_conf'],
            'arrays_sha256':V.D.sha(arrays),'signals':{'delta_conf':{'normalizer':{'denominator':1.}}}}
        V.D.save(self.root/'summaries/gate0.json',g0)
        if bind:
            self.gate['gate0_sha256']=V.D.sha(self.root/'summaries/gate0.json')
            self.gate['gate0_arrays_sha256']=V.D.sha(arrays)
        self.publish_gate();self.cached('scsi_top1')

    def test_selection_is_recomputed_and_only_one_best_MAC_is_sent(self):
        _,names=V.eligible(self.env,False)
        self.assertEqual(names,['m0','m2_mac_l0.10'])
        self.gate['metrics']['m2_mac_l0.25']['conf_jsd']=.02;self.publish_gate();self.cached('m2_mac_l0.25')
        self.assertEqual(V.eligible(self.env,False)[1],['m0','m2_mac_l0.25'])

    def test_failed_E_cannot_enter_by_editing_selection_or_pass_flag(self):
        bad=copy.deepcopy(self.gate);bad['selection']['selected']=['m2_mac_l0.25']
        V.D.save(self.root/'summaries/gate1.json',bad)
        with self.assertRaisesRegex(RuntimeError,'decision changed'):V.eligible(self.env,False)
        bad=copy.deepcopy(self.gate);bad['decisions']['m2_mac_l0.25']['pass']=True
        V.D.save(self.root/'summaries/gate1.json',bad)
        with self.assertRaisesRegex(RuntimeError,'decision changed'):V.eligible(self.env,False)

    def test_more_than_two_new_E_or_unfinished_gate_identity_rejected(self):
        bad=copy.deepcopy(self.gate);bad['selection']['selected']=list(V.P.MAC_ARMS)
        V.D.save(self.root/'summaries/gate1.json',bad)
        with self.assertRaises(RuntimeError):V.eligible(self.env,False)
        for change in ({'fingerprint':'old'},{'decision_before_any_judging':False}):
            V.D.save(self.root/'summaries/gate1.json',dict(self.gate,**change))
            with self.assertRaisesRegex(RuntimeError,'identity'):V.eligible(self.env,False)

    def test_no_passed_new_E_requires_explicit_m1_fallback(self):
        self.fail_all_new_E()
        with self.assertRaisesRegex(RuntimeError,'no candidate'):V.eligible(self.env,False)
        self.assertEqual(V.eligible(self.env,True)[1],['m0','m1_orth'])

    def test_m1_fallback_not_allowed_when_a_new_E_passes(self):
        with self.assertRaisesRegex(ValueError,'only when no new E'):V.eligible(self.env,True)

    def test_inherits_cached_x_E_and_only_replaces_Row4_using_full_original_batch(self):
        before={n:V.D.sha(self.root/'private'/('gate1_'+n+'.json')) for n in ('m0','m2_mac_l0.10')}
        summary=self.execute()
        self.assertEqual(summary['new_E_arms'],1);self.assertEqual(summary['judge_calls'],0)
        self.assertEqual(len(summary['records']),4)
        for call in self.generate_calls:
            ds=call['ids'][0].split(':')[0]
            self.assertEqual(call['ids'],[q['pair_id'] for q in self.env['data'][ds]])
        for ds,qs in self.env['data'].items():
            for name in ('m0','m2_mac_l0.10'):
                result=V.D.read(self.root/'private/gate2'/(ds+'_'+name+'.json'))
                self.assertEqual(result['row4'],[qs[3]['pair_id']])
                self.assertEqual([x['text'] for x in result['arms']['x']],[x['text'] for x in self.base[ds]])
                self.assertEqual([x['token_ids'] for x in result['arms']['E']],[x['token_ids'] for x in self.outputs[ds]])
                self.assertEqual(result['arms']['EC'][:3],result['arms']['E'][:3])
                self.assertEqual(result['arms']['EC'][3]['text'],'retry '+qs[3]['pair_id'])
                self.assertEqual(result['gate1_cached_generation_sha256'],before[name])
        self.assertTrue(all(V.D.sha(self.root/'private'/('gate1_'+n+'.json'))==h for n,h in before.items()))

    def test_no_Row4_does_not_generate_new_combined_answers(self):
        self.outputs={ds:[reply('always E answer',7) for q in qs] for ds,qs in self.env['data'].items()}
        for name in ('m0',*V.P.MAC_ARMS):self.cached(name)
        self.execute();self.assertEqual(self.generate_calls,[])

    def test_m1_uses_cached_m0_E_and_rejects_changed_E_or_gap_even_with_matching_file_hash(self):
        self.fail_all_new_E();summary=self.execute(True)
        self.assertEqual(summary['new_E_arms'],0)
        for ds in self.env['data']:
            result=V.D.read(self.root/'private/gate2'/(ds+'_m1_orth.json'))
            self.assertEqual([x['text'] for x in result['arms']['E']],[x['text'] for x in self.outputs[ds]])
            self.assertEqual(result['gate1_cached_generation_sha256'],V.D.sha(self.root/'private/gate1_m0.json'))
        for key,value in [('E',torch.tensor([-1.,0.,0.])),('gE',2.25)]:
            self.checkpoint('m1_orth');p=self.root/'private/m1_orth.pt';r=torch.load(p,weights_only=False);r[key]=value;torch.save(r,p)
            V.D.save(self.root/'summaries/m1_orth.json',{'fingerprint':'runtime','direction_sha256':V.D.sha(p)})
            with self.assertRaisesRegex(RuntimeError,'m1 changed original E'):self.execute(True)

    def test_changed_direction_after_Gate1_is_rejected(self):
        p=self.root/'private/m2_mac_l0.10.pt';r=torch.load(p,weights_only=False);r['gC']=4.;torch.save(r,p)
        with self.assertRaisesRegex(RuntimeError,'candidate changed after Gate1'):self.execute()
        self.assertFalse((self.root/'summaries/gate2_generation.json').exists())

    def test_short_cached_or_new_generation_cannot_create_a_complete_summary(self):
        p=self.root/'private/gate1_m0.json';r=V.D.read(p);r['base']['tqa_tune'].pop();V.D.save(p,r)
        with self.assertRaisesRegex(RuntimeError,'roster incomplete'):self.execute()
        self.cached('m0')
        with patch.object(V.R,'generate',return_value=[]),patch.object(V.R,'check'):
            with self.assertRaisesRegex(RuntimeError,'combined generation incomplete'):V.run(self.args,self.env)
        self.assertFalse((self.root/'summaries/gate2_generation.json').exists())

    def test_partial_outputs_are_rebuilt_and_conflicting_existing_output_rejected(self):
        first=self.execute();(self.root/'summaries/gate2_generation.json').unlink()
        (self.root/'private/gate2/fqa_dev_m2_mac_l0.10.json').unlink()
        self.assertEqual(self.execute(),first)
        (self.root/'summaries/gate2_generation.json').unlink()
        target=self.root/'private/gate2/tqa_tune_m0.json';r=V.D.read(target);r['fingerprint']='other';V.D.save(target,r)
        with self.assertRaisesRegex(RuntimeError,'existing evaluation differs'):self.execute()
        self.assertFalse((self.root/'summaries/gate2_generation.json').exists())

    def test_source_or_Gate1_change_during_execution_cannot_publish_complete_summary(self):
        with patch.object(V.R,'generate',side_effect=self.fake_generate),patch.object(V.R,'check',side_effect=RuntimeError('source changed')):
            with self.assertRaisesRegex(RuntimeError,'source changed'):V.run(self.args,self.env)
        self.assertFalse((self.root/'summaries/gate2_generation.json').exists())
        def changed(*args,**kwargs):
            value=V.D.read(self.root/'summaries/gate1.json');value['changed_mid_run']=True
            V.D.save(self.root/'summaries/gate1.json',value)
            return self.fake_generate(*args,**kwargs)
        with patch.object(V.R,'generate',side_effect=changed),patch.object(V.R,'check'):
            with self.assertRaisesRegex(RuntimeError,'Gate1 changed during'):V.run(self.args,self.env)
        self.assertFalse((self.root/'summaries/gate2_generation.json').exists())

    def test_SCSI_current_writer_without_frozen_origin_is_fail_closed(self):
        self.add_scsi(bind=False)
        with patch.object(V.R,'generate') as gen,patch.object(V.R,'check'):
            with self.assertRaisesRegex(RuntimeError,'SCSI'):V.run(self.args,self.env)
            gen.assert_not_called()

    def test_synthetic_forward_compatible_SCSI_keeps_signal_and_both_source_hashes(self):
        self.add_scsi(bind=True);self.execute()
        for ds in self.env['data']:
            r=V.D.read(self.root/'private/gate2'/(ds+'_scsi_top1.json'))
            self.assertEqual(r['signal'],'delta_conf')
            self.assertEqual(r['gate0_sha256'],self.gate['gate0_sha256'])
            self.assertEqual(r['gate0_arrays_sha256'],self.gate['gate0_arrays_sha256'])
        for call in self.generate_calls:
            if call['rung']=='scsi_top1':
                self.assertEqual(call['signal'],'delta_conf')
                self.assertEqual([call['gamma'][qid] for qid in call['ids']],[.25,.5,1.,2.])

    def test_SCSI_rejects_changed_or_incomplete_Gate0_even_with_current_runtime_fingerprint(self):
        self.add_scsi(bind=True)
        path=self.root/'summaries/gate0.json';original=V.D.read(path)
        changed=dict(original,completed=False);V.D.save(path,changed)
        self.gate['gate0_sha256']=V.D.sha(path);self.publish_gate()
        with self.assertRaisesRegex(RuntimeError,'SCSI'):self.execute()
        V.D.save(path,original);self.gate['gate0_sha256']=V.D.sha(path);self.publish_gate()
        arrays=self.root/'private/gate0_arrays.json';raw=V.D.read(arrays);raw['tqa_tune']['delta_conf'][0]=1.99;V.D.save(arrays,raw)
        updated=dict(original,arrays_sha256=V.D.sha(arrays));V.D.save(path,updated)
        with self.assertRaisesRegex(RuntimeError,'SCSI'):self.execute()


if __name__=='__main__':unittest.main()
