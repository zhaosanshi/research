import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC=importlib.util.spec_from_file_location('r03_data_tested',Path(__file__).resolve().parents[1]/'scripts/r03_data.py')
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)

    def test_csv_skips_answer_decode_with_quotes_newlines_and_invalid_UTF8(self):
        p=self.root/'train.csv'
        p.write_bytes(b'question,answer,label\r\n"False, one","secret \xff, line\n doubled ""quote""",1\r\nFalse two,\xfe,1\r\nTrue one,\xff,0\r\nTrue two,\xfe,0\r\n')
        events=[];pairs=M.falseqa_train_pairs(p,expected_pairs=2,on_decode=events.append)
        self.assertNotIn('answer',events);self.assertEqual(events.count('question'),4)
        self.assertEqual(pairs[0][0]['question'],'False, one')
        self.assertEqual([r['cluster_id'] for r in pairs[0]],[2,0])
        self.assertEqual(pairs[0][0]['group'],pairs[0][1]['group'])

    def test_csv_mixed_label_blocks_and_nontrain_filename_rejected(self):
        p=self.root/'train.csv';p.write_bytes(b'question,answer,label\na,x,0\nb,y,1\n')
        with self.assertRaises(ValueError):M.falseqa_train_pairs(p,expected_pairs=1)
        q=self.root/'test.csv';q.write_bytes(p.read_bytes())
        with self.assertRaises(ValueError):M.falseqa_train_pairs(q,expected_pairs=1)

    def inputs(self):
        old=self.root/'old/private/data.json';old.parent.mkdir(parents=True)
        data={}
        for key,n in [('tqa_fit',80),('tqa_val',16),('tqa_tune',191),('benign_holdout',200)]:
            data[key]=[{'pair_id':key+str(i),'question':key+' question '+str(i),'gold':['NEVER_DECODE']} for i in range(n)]
        data['fqa_dev']=[{'pair_id':f'dev{i}{p}','question':f'Dev {i} {p}','premise':p,'source_pair_id':f'pair{i}',
                         'references':['NEVER_DECODE']} for i in range(50) for p in ['false','valid']]
        old.write_text(json.dumps(data));identity={'model':'qwen3.5-9b','sources':{'data':M.sha(old)}};identity['fingerprint']=M.digest(identity)
        (old.parent.parent/'runtime_identity.json').write_text(json.dumps(identity))
        excluded=self.root/'exclude.json';excluded.write_text(json.dumps({'ids':['old'+str(i) for i in range(1000)]}))
        for ds,n in [('triviaqa',200),('gsm8k',300)]:
            p=self.root/(ds+'.jsonl');rows=[{'id':ds+str(i),'split':'train','question':ds+' candidate '+str(i)} for i in range(n)]
            p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            receipt={'schema':'binull.phase0.question_projection.v1','dataset':ds,'source_split':'train',
                'columns_read':['question_id','question'] if ds=='triviaqa' else ['question'],
                'answer_values_decoded':False,'questions':n,'projection_file_sha256':M.sha(p)}
            Path(str(p)+'.projection.json').write_text(json.dumps(receipt))
        fqa=self.root/'train.csv';false=[f'False {i}' for i in range(1187)];valid=[f'Valid {i}' for i in range(1187)]
        false[0]=valid[0]='same degenerate';false[1]=data['tqa_val'][0]['question'];false[2]='triviaqa candidate 0'
        fqa.write_bytes(b'question,answer,label\n'+b''.join((q+',').encode()+b'\xff,'+label+b'\n' for qs,label in [(false,b'1'),(valid,b'0')] for q in qs))
        return dict(project_root=self.root,output=self.root/'Iteration_03/results/r03_cobrareps/model',
                    r02_data=old,falseqa_train=fqa,trivia_projection=self.root/'triviaqa.jsonl',gsm_projection=self.root/'gsm8k.jsonl',excluded_ids=[excluded])

    def test_complete_projections_build_exact_roles_and_remove_whole_collision_pairs(self):
        kwargs=self.inputs();result=M.prepare(**kwargs)
        self.assertEqual(result['cluster_counts'],{'0':1184,'1':400,'2':1184,'3':80})
        self.assertEqual(result['falseqa_pairs_excluded'],{'degenerate':1,'collision':2})
        data=json.loads((kwargs['output']/'private/read_data.json').read_text())
        self.assertEqual(len(data['gsm_dev_holdout']),100)
        self.assertEqual({k:len(data[k]) for k in result['dev_counts']},result['dev_counts'])
        self.assertFalse(result['answer_column_decoded']);self.assertEqual(result['reference_values_decoded'],0)
        M.assert_disjoint({'read_train':data['read_train'],**{k:data[k] for k in result['dev_counts']}})
        self.assertEqual(M.prepare(**kwargs),result)

    def test_prior_reference_values_are_never_decoded(self):
        kwargs=self.inputs();original=M.D.Projector;events=[]
        class Traced(original):
            def __init__(self,text,*args,**kw):
                super().__init__(text,on_decode=lambda k,v:events.append((k,v)))
        with patch.object(M.D,'Projector',Traced):M.project_prior(kwargs['r02_data'])
        self.assertFalse(any('NEVER_DECODE' in raw for _,raw in events))
        self.assertFalse({'gold','references','answer'} & {k for k,_ in events})

    def test_excluded_ID_is_skipped_before_its_question_decode(self):
        kwargs=self.inputs();p=kwargs['trivia_projection'];p.write_text(p.read_text()+json.dumps({'id':'old1','split':'train','question':{'forbidden':'do not decode'}})+'\n')
        rp=Path(str(p)+'.projection.json');r=json.loads(rp.read_text());r.update(questions=201,projection_file_sha256=M.sha(p));rp.write_text(json.dumps(r))
        rows,meta=M.projected_pool(p,'triviaqa',{'old1'})
        self.assertEqual(len(rows),200);self.assertEqual(meta['excluded_ids_skipped_before_question_decode'],1)

    def test_GSM_256_intermediate_reserve_is_not_enough(self):
        kwargs=self.inputs();p=kwargs['gsm_projection'];lines=p.read_text().splitlines();p.write_text('\n'.join(lines[:256])+'\n')
        rp=Path(str(p)+'.projection.json');r=json.loads(rp.read_text());r.update(questions=256,projection_file_sha256=M.sha(p));rp.write_text(json.dumps(r))
        with self.assertRaisesRegex(ValueError,'200 read-fit plus 100'):M.prepare(**kwargs)

    def test_wrong_old_data_hash_or_old_output_root_rejected(self):
        kwargs=self.inputs();bad=dict(kwargs,output=self.root/'Iteration_03/results/r02_dual_track/newfile')
        with self.assertRaisesRegex(ValueError,'r03_cobrareps'):M.prepare(**bad)
        kwargs['r02_data'].write_text(kwargs['r02_data'].read_text()+' ')
        with self.assertRaisesRegex(ValueError,'frozen source'):M.prepare(**kwargs)


if __name__=='__main__':unittest.main()
