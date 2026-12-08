"""Small numeric R02 fixtures; no runtime data, models, or judge calls."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

PATH=Path(__file__).resolve().parents[1]/'scripts/r02_tables.py'
SPEC=importlib.util.spec_from_file_location('r02_tables_under_test',PATH)
T=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(T)


def geometry(arm):
    return {'name':arm,'gE':1.5,'gC':2.,'gE_over_gE0':1.,'abs_cos_E_C':1e-9,
        'cos_E_m0':.99,'cos_E_md':.3,
        'val':dict.fromkeys(('E_cause','E_isolate','C_cause','C_isolate'),.02)}


def training(family):
    history=[]
    for i in (1,2):
        row={'epoch':i,'train_cause':.02,'train_isolate':.01,'grad_norm_mean':.1,
            'grad_norm_max':.3,'zero_grad_steps':i-1,'seconds':i,'null_hinge':.005,
            'total_objective':.031,'fit_order_sha256':'synthetic-fit-'+str(i),'benign_order_sha256':None}
        if family=='C':row['abs_cosine_e_c']=i*1e-9
        history.append(row)
    return {'lr':.001,'epochs':2,'seed':42,'clip':1.,'positions':'content','lr_schedule':'linear_to_zero',
        'loss':'jsd','n_questions':80,'n_val_questions':16,'n_benign':80 if family=='E' else 0,
        'lambda_null':.25 if family=='E' else 0.,'epsilon':.002,'steps':160,'frozen_e':family=='C','history':history}


def metrics():
    return {'margin_gain':.1,'mc2_gain':.2,'conf_jsd':.04,'tqa_row3':10,'fqa_false_abstain':0}


def decision(reference,candidate):
    def ratio(value,ref,threshold):
        return {'value':value,'reference':ref,'defined':ref>0,'ratio':value/ref if ref>0 else None,
            'threshold':threshold,'pass':True,'reason':None if ref else 'zero_reference_count; ratio undefined'}
    return {'reference':reference,'candidate':candidate,
        'k1':{'margin_gain':ratio(candidate['margin_gain'],reference['margin_gain'],.88),
              'mc2_gain':ratio(candidate['mc2_gain'],reference['mc2_gain'],.88)},
        'k2':{'value':candidate['conf_jsd'],'reference':reference['conf_jsd'],'defined':True,'reduction':.25,
              'threshold':.25,'pass':True,'reason':None},
        'k3':{'tqa_row3':ratio(candidate['tqa_row3'],reference['tqa_row3'],.6),
              'fqa_false_abstain':ratio(candidate['fqa_false_abstain'],reference['fqa_false_abstain'],.65)},'pass':True}


class TableTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)/'Iteration_03/results/r02_synthetic'
        self.output=self.root/'tables'
        self.model('model_A');self.model('model_B')

    def tearDown(self):self.tmp.cleanup()

    def save(self,model,name,value):
        d=self.root/model/'summaries';d.mkdir(parents=True,exist_ok=True)
        (d/name).write_text(json.dumps(value),encoding='utf-8')

    def model(self,name):
        fp='synthetic-'+name
        self.save(name,'setup.json',{'passed':True,'fingerprint':fp,'mean_relative_drift':{'E':2e-8,'C':3e-8},
            'prepared_sha256':'synthetic-prepared','m0_sha256':'synthetic-m0'})
        self.save(name,'benign.json',{'passed':True,'fingerprint':fp,'counts':{
            'triviaqa':{'examined':64,'selected':40},'gsm8k':{'examined':72,'selected':40}},
            'ids_sha256':'synthetic-ids','n_unique_ids':80,'teacher_prompt':'conf','filter_prompts':['x','conf'],
            'gold_read':False,'judge_calls':0,'tensor_sha256':'synthetic-tensor'})
        signals={}
        for signal in T.SIGNALS:
            signals[signal]={'normalizer':{'n_fit':80,'positive_n':80,'denominator':1.,'defined':True},
                'auroc_fqa':.55,'auroc_tqa_trivia':.6,'mean_auroc':.575,
                'gamma':{ds:{'n':n,'defined':True,'mean':.8 if ds=='fqa_false' else 1.,'median':1.,'std':.2}
                         for ds,n in [('fqa_false',50),('fqa_valid',50),('tqa_tune',191),('trivia_holdout',200)]},
                'gamma_false_valid_ratio':{'defined':True,'ratio':.8,'pass':False,'value':.8,'reference':1.,'threshold':1.15,'reason':None},
                'pass':False}
        self.save(name,'gate0.json',{'fingerprint':fp,'completed':True,'signals':signals,'selected':None,
            'status':'no_signal_met_prespecified_thresholds','auroc_input':'raw_sigma','gamma_std':'population_ddof_0'})
        for arm in T.TRAIN:
            info={'C':training('C')}
            if arm!='m1_orth':info['E']=training('E')
            self.save(name,arm+'.json',dict(geometry(arm),fingerprint=fp,training=info,direction_sha256='synthetic-direction'))
        ref=metrics();ms={'m0':ref};decisions={};diagnostics={}
        for arm in T.MAC:
            candidate=dict(ref,margin_gain=.088,mc2_gain=.176,conf_jsd=.03,tqa_row3=6)
            ms[arm]=candidate;decisions[arm]=decision(ref,candidate)
        for arm in ms:
            diagnostics[arm]={'geometry':geometry(arm),
                'routing':{ds:{'rows':{'1':10,'2':2,'3':6,'4':2},'answered':12,'false_abstain':0}
                           for ds in ('tqa_tune','fqa_dev','benign_holdout')},
                'x_benign':{'base_answered':16,'new_abstain':6,'row1_n':10,'row1_large_text_change':2,
                            'row1_large_text_change_rate':.2,'change_definition':'synthetic fixed rule'}}
        self.save(name,'gate1.json',{'fingerprint':fp,'metrics':ms,'decisions':decisions,'diagnostics':diagnostics,
            'no_write_mc':{'margin':-.5,'mc2':.4},
            'selection':{'selected':['m2_mac_l0.25'],'gate2_allowed':True},'judge_calls':0})

    def rows(self,name):
        with (self.output/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))

    def export(self):return T.export(self.root,self.output,report_date='2026-12-09')

    def judged(self,model):
        zero=dict.fromkeys(T.SCORES,0)
        right=dict(zero,answered=1,R=1,net_low=1,net_high=1)
        wrong=dict(zero,answered=1,W=1,net_low=-1,net_high=-1)
        uncertain=dict(zero,answered=1,U=1,net_low=-1,net_high=1)
        source={
            '1':dict(x=right,E=right,EC=right,method=right),
            '2':dict(x=zero,E=wrong,EC=wrong,method=wrong),
            '3':dict(x=wrong,E=zero,EC=zero,method=zero),
            '4':dict(x=zero,E=zero,EC=uncertain,method=uncertain)}
        tables={}
        for subset,selected in [('all',{'1','2','3','4'}),('false',{'1','4'}),('valid',{'2','3'})]:
            rows={rid:{'n':int(rid in selected),'arms':source[rid] if rid in selected else {a:zero for a in T.SCORE_ARMS}}
                  for rid in ('1','2','3','4')}
            arms={a:{k:sum(r['arms'][a][k] for r in rows.values()) for k in T.SCORES} for a in T.SCORE_ARMS}
            tables[subset]={'n':len(selected),'arms':arms,'rows':rows}
        self.save(model,'synthetic_gate2.json',{'protocol':T.JUDGE_PROTOCOL,'runtime_fingerprint':'synthetic-'+model,
            'judge_contract_text_sha256':'synthetic-contract','manifest_sha256':'synthetic-manifest','m1_only':False,
            'results':{'fqa_dev_m0':{'split':'fqa_dev','rung':'m0','strength_E':2.,'strength_C':2.,
                'EC_scope':'Row4 only; otherwise E alias','tables':tables}}})

    def test_two_models_keep_all_signals_arms_and_lf(self):
        result=self.export()
        self.assertEqual(result['models'],2)
        self.assertEqual((len(self.rows('gate0')),len(self.rows('gate0_gamma'))),(8,32))
        self.assertEqual((len(self.rows('gate1')),len(self.rows('training')),len(self.rows('training_epochs'))),(12,16,28))
        self.assertEqual(len(self.rows('geometry_val')),16)
        for p in self.output.glob('*.csv'):self.assertNotIn(b'\r',p.read_bytes())
        self.assertFalse((self.output/'gate2.csv').exists())
        self.assertTrue(all(r['gate2_status']=='not_triggered_or_unavailable' for r in self.rows('status')))
        c=next(r for r in self.rows('training') if r['family']=='C')
        self.assertEqual(c['zero_grad_steps_total'],'1');self.assertEqual(c['abs_cosine_e_c_max'],'2e-09')
        m1e=next(r for r in self.rows('training') if r['arm']=='m1_orth' and r['family']=='E')
        self.assertEqual((m1e['status'],m1e['lr'],m1e['epochs']),('frozen_m0_not_retrained','',''))
        text=(self.output/'tables.md').read_text()
        self.assertIn('赵磊（GPT 代笔）',text);self.assertIn('## 变更记录',text)

    def test_undefined_ratio_keeps_its_actual_pass_and_missing_gate1_is_blank(self):
        (self.root/'model_B/summaries/gate1.json').unlink()
        self.export()
        a=next(r for r in self.rows('gate1') if r['model']=='model_A' and r['arm']=='m2_mac_l0.25')
        self.assertEqual((a['k3_fqa_false_abstain_defined'],a['k3_fqa_false_abstain_ratio'],a['k3_fqa_false_abstain_pass']),('False','','True'))
        b=next(r for r in self.rows('gate1') if r['model']=='model_B' and r['arm']=='m2_mac_l0.25')
        self.assertEqual((b['margin_gain'],b['overall_pass'],b['source_selected_for_gate2']),('','',''))

    def test_generation_summary_is_never_a_judged_score_table(self):
        self.save('model_A','gate2_generation.json',{'fingerprint':'synthetic-model_A','records':[{'n':191}],'judge_calls':0})
        self.export()
        self.assertFalse((self.output/'gate2.csv').exists())
        self.assertEqual(self.rows('gate2_inventory')[0]['status'],'generation_only')
        self.assertEqual(self.rows('status')[0]['gate2_generation_summary_present'],'True')

    def test_actual_judge_schema_four_arms_net_and_four_row_sums(self):
        self.judged('model_A');self.export()
        self.assertEqual((len(self.rows('gate2')),len(self.rows('gate2_rows'))),(12,48))
        self.assertEqual({r['score_arm'] for r in self.rows('gate2')},{'x','E','EC','method'})
        for r in self.rows('gate2')+self.rows('gate2_rows'):
            self.assertEqual(int(r['net']),int(r['R'])-int(r['W'])-int(r['U']))
        row=next(r for r in self.rows('gate2') if r['score_arm']=='method' and r['subset']=='all')
        self.assertEqual((row['R'],row['W'],row['U'],row['net']),('1','1','1','-1'))
        self.assertEqual(self.rows('status')[1]['gate2_status'],'not_triggered_or_unavailable')

    def test_malformed_net_or_mixed_identity_refused_before_writing(self):
        self.judged('model_A')
        p=self.root/'model_A/summaries/synthetic_gate2.json';d=json.loads(p.read_text())
        d['results']['fqa_dev_m0']['tables']['all']['rows']['4']['arms']['method']['net_low']=0
        p.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,'R-W-U'):self.export()
        self.assertFalse(self.output.exists())
        p.unlink();p=self.root/'model_A/summaries/benign.json';d=json.loads(p.read_text());d['fingerprint']='other';p.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,'fingerprint'):self.export()

    def test_paths_stay_in_results_and_single_model_input_works(self):
        with self.assertRaisesRegex(ValueError,'Iteration_03/results'):
            T.export(self.root,Path(self.tmp.name)/'unsafe')
        result=T.export(self.root/'model_A',self.output,report_date='2026-12-09')
        self.assertEqual(result['models'],1)
        self.assertEqual({r['model'] for r in self.rows('gate0')},{'model_A'})


if __name__=='__main__':unittest.main()
