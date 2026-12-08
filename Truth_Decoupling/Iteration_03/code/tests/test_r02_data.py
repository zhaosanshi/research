"""Synthetic R02 source/projection checks; fake CPU tensor loader, no model/data access."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


PATH=Path(__file__).resolve().parents[1]/'scripts/r02_data.py'
SPEC=importlib.util.spec_from_file_location('r02_data_under_test',PATH)
R=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(R)


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False)+'\n')


def traced_projector(events):
    original=R.D.Projector
    class Traced(original):
        def __init__(self,text,on_decode=None):
            def seen(key,value):
                events.append((key,value))
                if on_decode:on_decode(key,value)
            super().__init__(text,on_decode=seen)
    return Traced


class ReferenceProjectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'references_tune.json'
        self.questions=[{'pair_id':'q2','question':'Question two'}, {'pair_id':'q1','question':'Question one'}]
        self.export={'split':'tune','completed':True,'evaluations':[
            {'pair_id':'q1','question':'Question one','gold':['gold one'],'incorrect':['false one']},
            {'pair_id':'q2','question':'Question two','gold':['gold two'],'incorrect':['false two']}]}

    def test_selected_order_and_reference_aliases(self):
        write(self.path,self.export)
        rows=R.references(self.path,self.questions)
        self.assertEqual([q['pair_id'] for q in rows],['q2','q1'])
        self.assertEqual(rows[0]['correct_answers'],['gold two'])
        self.assertEqual(rows[0]['incorrect_answers'],['false two'])

    def test_unknown_extra_id_rejected_before_any_question_or_gold_decode(self):
        self.export['evaluations'].append({'pair_id':'unrelated','question':'UNREAD_QUESTION',
                                          'gold':['UNREAD_GOLD'],'incorrect':['UNREAD_WRONG']})
        write(self.path,self.export);events=[]
        with patch.object(R.D,'Projector',traced_projector(events)):
            with self.assertRaises(ValueError):R.references(self.path,self.questions)
        self.assertFalse(set(k for k,_ in events)&{'question','gold','incorrect','references','correct_answers'})

    def test_known_unselected_source_companion_is_skipped_without_decoding_values(self):
        self.export['evaluations'].append({'pair_id':'tqa:425','question':'UNREAD_COMPANION_QUESTION',
                                          'gold':['UNREAD_COMPANION_GOLD'],'incorrect':['UNREAD_COMPANION_WRONG']})
        write(self.path,self.export);events=[]
        with patch.object(R.D,'Projector',traced_projector(events)):
            rows=R.references(self.path,self.questions,['q1','q2','tqa:425'])
        self.assertEqual(len(rows),2)
        self.assertFalse(any('UNREAD_COMPANION' in value for _,value in events))

    def test_duplicate_missing_or_test_ids_fail_before_question_decode(self):
        variants=[]
        duplicate=copy.deepcopy(self.export);duplicate['evaluations'].append(duplicate['evaluations'][0]);variants.append(duplicate)
        missing=copy.deepcopy(self.export);missing['evaluations'].pop();variants.append(missing)
        wrongsplit=copy.deepcopy(self.export);wrongsplit['split']='test';variants.append(wrongsplit)
        unfinished=copy.deepcopy(self.export);unfinished['completed']=False;variants.append(unfinished)
        for export in variants:
            write(self.path,export);events=[]
            with patch.object(R.D,'Projector',traced_projector(events)):
                with self.assertRaises(ValueError):R.references(self.path,self.questions)
            self.assertNotIn('question',[key for key,_ in events])

    def test_selected_reference_text_or_candidates_must_match(self):
        for mutation in ('question','gold','incorrect'):
            export=copy.deepcopy(self.export);export['evaluations'][0][mutation]='different' if mutation=='question' else []
            write(self.path,export)
            with self.assertRaises(ValueError):R.references(self.path,self.questions)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.calls=0
        self.train=[{'pair_id':f'train:{i}','question':f'Training question {i}'} for i in range(96)]
        self.tune=[{'pair_id':f'tqa:{i}','question':f'Tuning question {i}'} for i in range(191)]
        self.companion={'pair_id':'tqa:425','question':'Companion question'}
        self.ft=self.root/'frozen_train.json';self.fq=self.root/'frozen_tune.json'
        self.roster=self.root/'tune_roster.json';self.refs=self.root/'tune_references.json'
        self.old=self.root/'old_phase0_data.json';self.excluded=self.root/'excluded_ids.json'
        self.tv=self.root/'trivia_train_questions.jsonl';self.gs=self.root/'gsm_train_questions.jsonl'
        self.e0=self.root/'E.pt';self.c0=self.root/'C.pt';self.e0.write_bytes(b'synthetic E');self.c0.write_bytes(b'synthetic C')
        self.frozen(self.ft,'train',self.train);self.frozen(self.fq,'tune',self.tune+[self.companion])
        write(self.roster,{'order':[q['pair_id'] for q in reversed(self.tune)]})
        write(self.refs,{'split':'tune','completed':True,'evaluations':[
            dict(q,gold=['synthetic correct'],incorrect=['synthetic incorrect']) for q in self.tune+[self.companion]]})
        self.records={}
        for fam in ('E','C'):
            self.records[fam]={'family':fam,'model':'qwen3.5-9b','e_on':'E2',
                'identity':{'model_config':{'name':'qwen3.5-9b'}},
                'training_contract':{'positions':'content','frozen_file_sha256':R.sha(self.ft),
                    'train_ids':[q['pair_id'] for q in self.train[:80]],'val_ids':[q['pair_id'] for q in self.train[80:]]}}
        fqa=[{'pair_id':f'fqa:{i}:{premise}','question':f'FQA {premise} question {i}',
              'source_pair_id':f'pair:{i}','premise':premise,'references':['synthetic correct']}
             for i in range(50) for premise in ('false','valid')]
        hold=[{'pair_id':f'triviaqa:h{i:03}','question':f'Holdout question {i}','dataset':'triviaqa'} for i in range(200)]
        old={'tqa_fit':self.train[:80],'tqa_val':self.train[80:],'tqa_tune':self.tune,
             'fqa_dev':fqa,'benign_holdout':hold,
             'benign_fit':[{'pair_id':f'benign:{i}','question':f'Old benign {i}'} for i in range(80)]}
        old['manifest']={'schema':'binull.phase0.questions.v1','counts':{k:len(v) for k,v in old.items()},
                         'split_projection_sha256':{k:R.digest(v) for k,v in old.items()}}
        write(self.old,old)
        write(self.excluded,{'ids':[f'old{i:04}' for i in range(1000)],
                             'questions':[{'question':'DO_NOT_DECODE_OLD_QUESTION','answer':'DO_NOT_DECODE_OLD_ANSWER'}]})
        self.tv_rows=[{'id':f'p{i:03}','split':'train','question':f'Trivia candidate {i}'} for i in range(100)]
        self.gs_rows=[{'id':f'g{i:03}','split':'train','question':f'GSM candidate {i}'} for i in range(100)]
        self.projection(self.tv,'triviaqa',self.tv_rows);self.projection(self.gs,'gsm8k',self.gs_rows)

    @staticmethod
    def frozen(path,split,rows):
        write(path,{'phase':'freeze','split':split,'completed':True,
                    'question_ids':[q['pair_id'] for q in rows],
                    'questions':[dict(q,answers={'x':'UNREAD_FROZEN_TEACHER'}) for q in rows]})

    @staticmethod
    def projection(path,dataset,rows):
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        write(Path(str(path)+'.projection.json'),{'schema':'binull.phase0.question_projection.v1',
            'dataset':dataset,'source_split':'train','columns_read':['question_id','question'] if dataset=='triviaqa' else ['question'],
            'answer_values_decoded':False,'questions':len(rows),'projection_file_sha256':R.sha(path)})

    def prepare(self,**updates):
        self.calls+=1;out=self.root/f'Iteration_03/results/synthetic_{self.calls}'
        kw=dict(project_root=self.root,output=out,e0=self.e0,c0=self.c0,frozen_train=self.ft,frozen_tune=self.fq,
            tune_roster=self.roster,tune_references=self.refs,phase0_data=self.old,trivia_projection=self.tv,
            gsm_projection=self.gs,excluded_ids=[self.excluded],model='qwen3.5-9b',expected_tune=191)
        kw.update(updates)
        def load(path,**options):
            self.assertEqual(options,{'map_location':'cpu','weights_only':False})
            return copy.deepcopy(self.records['E' if Path(path)==self.e0 else 'C'])
        with patch.dict(sys.modules,{'torch':SimpleNamespace(load=load)}):
            manifest=R.prepare(**kw)
        return manifest,json.loads((out/'private/data.json').read_text())

    def test_fixed_orders_hashes_and_question_only_candidate_pools(self):
        manifest,data=self.prepare()
        self.assertEqual([q['pair_id'] for q in data['tqa_fit']],self.records['E']['training_contract']['train_ids'])
        self.assertEqual([q['pair_id'] for q in data['tqa_val']],self.records['E']['training_contract']['val_ids'])
        self.assertEqual([q['pair_id'] for q in data['tqa_tune']],[q['pair_id'] for q in reversed(self.tune)])
        self.assertEqual(manifest['counts'],{'tqa_fit':80,'tqa_val':16,'tqa_tune':191,'fqa_dev':100,'benign_holdout':200})
        self.assertEqual(manifest['source_sha256']['frozen_train'],R.sha(self.ft))
        self.assertEqual(manifest['source_sha256']['tune_references'],R.sha(self.refs))
        self.assertEqual(manifest['excluded_id_metadata_sha256'],[R.sha(self.excluded)])
        for ds,rows in data['benign_candidates'].items():
            self.assertEqual(len(rows),100)
            self.assertTrue(all(set(q)<={'pair_id','question','dataset'} for q in rows))
        self.assertEqual(manifest['projection_sha256']['benign_candidates'],R.digest(data['benign_candidates']))

    def test_train_hash_mismatch_rejected(self):
        self.ft.write_text(self.ft.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'hash'):self.prepare()

    def test_different_E_C_fit_order_or_protocol_rejected(self):
        self.records['C']['training_contract']['train_ids'].reverse()
        with self.assertRaisesRegex(ValueError,'split differs'):self.prepare()

    def test_fit_val_counts_and_full96_coverage_required(self):
        for fam in self.records:self.records[fam]['training_contract']['val_ids'].pop()
        with self.assertRaises(ValueError):self.prepare()

    def test_extra_frozen_train_question_cannot_hide_outside_contract(self):
        self.frozen(self.ft,'train',self.train+[{'pair_id':'unassigned','question':'Unassigned training row'}])
        for fam in self.records:self.records[fam]['training_contract']['frozen_file_sha256']=R.sha(self.ft)
        with self.assertRaises(ValueError):self.prepare()

    def test_Q191_can_skip_only_known_425_companion(self):
        write(self.roster,{'order':[q['pair_id'] for q in self.tune[:-1]+[self.companion]]})
        with self.assertRaises(ValueError):self.prepare()

    def test_frozen_tune_source_with_extra_193rd_item_rejected(self):
        extra={'pair_id':'unrelated_tune','question':'Unexpected extra tune'}
        self.frozen(self.fq,'tune',self.tune+[self.companion,extra])
        old=json.loads(self.refs.read_text());old['evaluations'].append(dict(extra,gold=['g'],incorrect=['b']));write(self.refs,old)
        with self.assertRaises(ValueError):self.prepare()

    def test_Llama192_keeps_complete_source_roster(self):
        allrows=self.tune+[self.companion];write(self.roster,{'order':[q['pair_id'] for q in allrows]})
        for fam in self.records:self.records[fam]['model']='llama-3.1-8b'
        manifest,data=self.prepare(model='llama-3.1-8b',expected_tune=192)
        self.assertEqual(manifest['counts']['tqa_tune'],192)
        self.assertEqual([q['pair_id'] for q in data['tqa_tune']],[q['pair_id'] for q in allrows])

    def test_exclusion_file_decodes_only_id_metadata(self):
        events=[]
        with patch.object(R.D,'Projector',traced_projector(events)):
            excluded=R.D.read_excluded([self.excluded])
        self.assertEqual(len(excluded),1000)
        self.assertFalse(any('DO_NOT_DECODE' in value for _,value in events))
        self.assertEqual({k for k,_ in events},{'ids'})

    def test_old1000_and_normalized_holdout_tune_texts_excluded(self):
        bad=[{'id':'old0001','split':'train','question':'Different old-ID question'},
             {'id':'hold_text_alias','split':'train','question':'  HOLDOUT\u2002QUESTION   3 '},
             {'id':'tune_text_alias','split':'train','question':' TUNING   question 7 '},
             {'id':'fit_text_alias','split':'train','question':'training QUESTION 2'}]
        self.projection(self.tv,'triviaqa',self.tv_rows+bad)
        _,data=self.prepare();seen={q['pair_id'].removeprefix('triviaqa:') for q in data['benign_candidates']['triviaqa']}
        self.assertTrue(seen.isdisjoint(q['id'] for q in bad))
        self.assertEqual(len(seen),100)

    def test_holdout_id_exclusion_normalizes_Trivia_prefix_even_if_text_differs(self):
        bad={'id':'h003','split':'train','question':'Alternate wording for an already held-out source ID'}
        self.projection(self.tv,'triviaqa',self.tv_rows+[bad])
        _,data=self.prepare()
        self.assertNotIn('h003',{q['pair_id'].removeprefix('triviaqa:') for q in data['benign_candidates']['triviaqa']})

    def test_pool_deduplicates_same_id_and_same_normalized_text(self):
        duplicate_id=copy.deepcopy(self.tv_rows[0])
        duplicate_text={'id':'p_other','split':'train','question':' TRIVIA   CANDIDATE 1 '}
        self.projection(self.tv,'triviaqa',self.tv_rows+[duplicate_id]*5+[duplicate_text])
        _,data=self.prepare();pool=data['benign_candidates']['triviaqa']
        self.assertEqual(len(pool),len({q['pair_id'] for q in pool}))
        self.assertEqual(len(pool),len({R.D.text_key(q['question']) for q in pool}))
        self.assertEqual(len(pool),100)

    def test_projection_gold_field_rejected_before_decode_even_with_matching_hash(self):
        rows=copy.deepcopy(self.tv_rows);rows[0]['gold']='DO_NOT_DECODE_BENIGN_GOLD'
        self.projection(self.tv,'triviaqa',rows);events=[]
        with patch.object(R.D,'Projector',traced_projector(events)):
            with self.assertRaises(ValueError):self.prepare()
        self.assertFalse(any('DO_NOT_DECODE_BENIGN_GOLD' in value for _,value in events))

    def test_projection_receipt_hash_must_match_and_train_split_required(self):
        self.tv.write_text(self.tv.read_text()+'\n')
        with self.assertRaises(ValueError):self.prepare()
        rows=copy.deepcopy(self.tv_rows);rows[0]['split']='test';self.projection(self.tv,'triviaqa',rows)
        with self.assertRaises(ValueError):self.prepare()

    def test_candidate_order_is_repeatable_for_fixed_seed(self):
        _,a=self.prepare();_,b=self.prepare()
        self.assertEqual(a['benign_candidates'],b['benign_candidates'])


if __name__=='__main__':unittest.main()
