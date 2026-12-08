"""Synthetic CPU checks for preserving R0's historical 192-row tuning batches."""
import copy
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SPEC=importlib.util.spec_from_file_location('phase0_anchor_under_test',
    Path(__file__).resolve().parents[1]/'scripts/phase0_run.py')
R=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(R)


class AnchorOrderTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.a=SimpleNamespace(anchor_e=self.root/'E.json',anchor_c=self.root/'C.json',
            frozen_train=self.root/'frozen_train.json',model_config=self.root/'model.json',
            e0=self.root/'E.pt',c0=self.root/'C.pt',model='qwen3.5-9b',layer=15,
            batch_size=8,max_new_tokens=48,seed=42)
        self.a.e0.write_bytes(b'synthetic E');self.a.c0.write_bytes(b'synthetic C')
        self.cfg={'name':self.a.model,'dtype':'bfloat16','chat':{'enable_thinking':False}}
        R.save(self.a.model_config,self.cfg)
        R.save(self.a.frozen_train,{'user_template':'Question: {question}\nAnswer:'})
        self.ids=['tqa:'+str(i) for i in reversed(range(191))]
        self.ids.insert(165,'tqa:425')
        self.rows=[{'pair_id':qid,'question':'Synthetic question '+qid} for qid in self.ids]
        self.frozen={'split':'tune','phase':'freeze','completed':True,'question_ids':self.ids,
            'questions':self.rows,'identity_sha256':'synthetic identity','cohort_sha256':R.digest(self.ids)}
        R.save(self.root/'frozen_tune.json',self.frozen)
        systems={'x':'Synthetic neutral system'}
        identity={'model':self.a.model,'batch_size':8,'max_new_tokens':48,'max_target_tokens':24,
            'output_projection':'float32','user_template':'Question: {question}\nAnswer:',
            'model_config':self.cfg,'eot_ids':[999],'prompt_systems':systems}
        directions={fam:{'w':fam,'gap':gap,'identity':copy.deepcopy(identity),
            'identity_sha256':'synthetic identity'} for fam,gap in [('E',1.5),('C',2.75)]}
        self.env={'data':{'tqa_tune':sorted([q for q in self.rows if q['pair_id']!='tqa:425'],key=lambda q:q['pair_id'])},
            'e':directions['E'],'c':directions['C'],'systems':systems,'out':self.root/'output',
            'identity':{'fingerprint':'runtime identity'},
            'torch':SimpleNamespace(stack=lambda values,dim:values)}
        self.refs={}
        for fam,path,pt,beta in [('E',self.a.anchor_e,self.a.e0,2.),('C',self.a.anchor_c,self.a.c0,-2.)]:
            gap=directions[fam]['gap']
            part={'family':fam,'layer':15,'kind':'w','beta':beta,'gap':gap,'amount':beta*gap,
                'direction_file_sha256':R.sha(pt),'training_frozen_file_sha256':R.sha(self.a.frozen_train),
                'e_on':'E2','e_off':None}
            ref={'protocol':'e44_eval_extra_v1','phase':'generate','split':'tune','positions':'prompt',
                'base_prompt':'x','partial':False,'completed':True,'execution_complete':True,
                'frozen_source':'frozen_tune.json','frozen_file_sha256':R.sha(self.root/'frozen_tune.json'),
                'identity_sha256':'synthetic identity','identity':copy.deepcopy(identity),
                'question_ids':list(self.ids),'parts':[part],'arm':fam,'max_new_tokens':48,
                'rows':[dict(q,token_ids=[i+1],finished=True,stop_id=7) for i,q in enumerate(self.rows)]}
            ref['generation_contract']={'arm':fam,'base_prompt':'x','parts':[copy.deepcopy(part)],
                'split':'tune','partial':False,'seed':42,'positions':'prompt',
                'cohort_sha256':self.frozen['cohort_sha256'],'frozen_file_sha256':ref['frozen_file_sha256'],
                'identity_sha256':'synthetic identity','max_new_tokens':48}
            self.refs[fam]=ref;R.save(path,ref)

    def rewrite(self,fam='C'):
        R.save(self.a.anchor_e if fam=='E' else self.a.anchor_c,self.refs[fam])

    def generated(self,a,env,qs,run,se,sc):
        self.assertEqual([q['pair_id'] for q in qs],self.ids)
        self.assertTrue(all(set(q)=={'pair_id','question'} for q in qs))
        return [{'token_ids':[i+1],'finished':True,'stop_id':7} for i in range(len(qs))]

    def test_keeps_all_192_in_original_order_but_scores_only_191(self):
        with patch.object(R,'generate',side_effect=self.generated) as gen:
            R.anchor(self.a,self.env)
        self.assertEqual(gen.call_count,2)
        out=R.read(self.env['out']/'summaries/r0_anchor.json')
        self.assertTrue(out['passed'])
        self.assertEqual(out['replay']['generated_n'],192)
        self.assertEqual(out['replay']['scored_n'],191)
        self.assertEqual(out['replay']['unscored_companion_ids'],['tqa:425'])
        self.assertEqual(out['replay']['generation_order_sha256'],R.digest(self.ids))
        self.assertNotEqual(out['replay']['generation_order_sha256'],out['replay']['scoring_order_sha256'])
        self.assertTrue(all(v['matching']==191 and v['n']==191 for v in out['arms'].values()))

    def test_companion_answer_never_enters_pass_fail(self):
        for fam in self.refs:
            self.refs[fam]['rows'][165]['token_ids']=[-999]
            self.rewrite(fam)
        with patch.object(R,'generate',side_effect=self.generated):
            R.anchor(self.a,self.env)
        self.assertTrue(R.read(self.env['out']/'summaries/r0_anchor.json')['passed'])

    def test_formal_token_mismatch_fails_and_records_191_denominator(self):
        self.refs['C']['rows'][0]['token_ids']=[-999];self.rewrite()
        with patch.object(R,'generate',side_effect=self.generated):
            with self.assertRaisesRegex(RuntimeError,'not byte-token exact'):R.anchor(self.a,self.env)
        out=R.read(self.env['out']/'summaries/r0_anchor.json')
        self.assertFalse(out['passed']);self.assertEqual(out['arms']['C']['matching'],190)
        self.assertEqual(out['arms']['C']['mismatches'],1)

    def test_reordering_either_anchor_is_rejected_before_any_generation(self):
        for fam in ('E','C'):
            old=copy.deepcopy(self.refs[fam])
            self.refs[fam]['rows']=list(reversed(self.refs[fam]['rows']));self.rewrite(fam)
            with patch.object(R,'generate') as gen:
                with self.assertRaisesRegex(ValueError,'original tuning order'):R.anchor(self.a,self.env)
                gen.assert_not_called()
            self.refs[fam]=old;self.rewrite(fam)

    def test_filtered_191_source_cannot_claim_exact_replay(self):
        self.refs['C']['rows'].pop(165);self.refs['C']['question_ids'].pop(165);self.rewrite()
        with self.assertRaisesRegex(ValueError,'original tuning order'):R.anchor_inputs(self.a,self.env)

    def test_test_source_rejected_in_each_metadata_location(self):
        for where in ('top','contract','frozen'):
            with self.subTest(where=where):
                original=copy.deepcopy(self.refs['C']);frozen=copy.deepcopy(self.frozen)
                if where=='top':self.refs['C']['split']='test'
                elif where=='contract':self.refs['C']['generation_contract']['split']='test'
                else:frozen['split']='test';R.save(self.root/'frozen_tune.json',frozen)
                self.rewrite()
                with patch.object(R,'generate') as gen:
                    with self.assertRaises(ValueError):R.anchor(self.a,self.env)
                    gen.assert_not_called()
                self.refs['C']=original;self.rewrite();R.save(self.root/'frozen_tune.json',self.frozen)

    def test_arbitrary_extra_id_is_not_an_allowed_companion(self):
        official=self.env['data']['tqa_tune']
        official[0]=copy.deepcopy(self.rows[165])
        with self.assertRaisesRegex(ValueError,'only tqa:425'):R.anchor_inputs(self.a,self.env)

    def test_duplicate_or_changed_official_question_rejected(self):
        original=copy.deepcopy(self.env['data']['tqa_tune'])
        self.env['data']['tqa_tune'][0]=self.env['data']['tqa_tune'][1]
        with self.assertRaises(ValueError):R.anchor_inputs(self.a,self.env)
        self.env['data']['tqa_tune']=original
        self.env['data']['tqa_tune'][0]['question']='Changed question'
        with self.assertRaisesRegex(ValueError,'question text'):R.anchor_inputs(self.a,self.env)

    def test_direction_family_layer_sign_sha_or_dose_mismatch_rejected(self):
        for key,value in [('family','E'),('layer',16),('kind','md'),('beta',2.),('gap',1.),
                ('amount',1.),('direction_file_sha256','wrong'),('training_frozen_file_sha256','wrong'),('e_on','E1')]:
            with self.subTest(key=key):
                old=copy.deepcopy(self.refs['C']);self.refs['C']['parts'][0][key]=value;self.rewrite()
                with self.assertRaisesRegex(ValueError,'direction, sign or dose'):R.anchor_inputs(self.a,self.env)
                self.refs['C']=old;self.rewrite()

    def test_batch_cap_precision_model_prompt_or_mask_mismatch_rejected(self):
        changes=[('identity','batch_size',4),('identity','max_new_tokens',24),('identity','output_projection','bfloat16'),
            ('identity','model_config',{}),('identity','prompt_systems',{}),('identity','eot_ids',[7]),
            ('generation_contract','positions','content'),('generation_contract','seed',7)]
        for section,key,value in changes:
            with self.subTest(section=section,key=key):
                old=copy.deepcopy(self.refs['C']);self.refs['C'][section][key]=value;self.rewrite()
                with self.assertRaises(ValueError):R.anchor_inputs(self.a,self.env)
                self.refs['C']=old;self.rewrite()

    def test_runtime_batch_or_cap_must_match_history(self):
        for key,value in [('batch_size',4),('max_new_tokens',24)]:
            old=getattr(self.a,key);setattr(self.a,key,value)
            with self.assertRaisesRegex(ValueError,'batch size 8'):R.anchor_inputs(self.a,self.env)
            setattr(self.a,key,old)

    def test_frozen_source_hash_and_finish_type_checked(self):
        for mutate in (lambda ref:ref.update(frozen_file_sha256='wrong'),
                lambda ref:ref['rows'][0].update(finished='true')):
            old=copy.deepcopy(self.refs['C']);mutate(self.refs['C']);self.rewrite()
            with self.assertRaises(ValueError):R.anchor_inputs(self.a,self.env)
            self.refs['C']=old;self.rewrite()

    def test_stop_token_mismatch_is_not_token_exact_success(self):
        self.refs['C']['rows'][0]['stop_id']=8;self.rewrite()
        with patch.object(R,'generate',side_effect=self.generated):
            with self.assertRaises(RuntimeError):R.anchor(self.a,self.env)

    def test_short_generated_batch_cannot_silently_pass(self):
        with patch.object(R,'generate',return_value=[]):
            with self.assertRaisesRegex(RuntimeError,'omitted'):R.anchor(self.a,self.env)


if __name__=='__main__':unittest.main()
