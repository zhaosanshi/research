"""Synthetic settlement routing; old inputs stay unchanged and no model loads."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('r03_settlement_under_test',HERE.parent/'scripts/r03_settle_r02.py')
S=importlib.util.module_from_spec(spec);sys.modules[spec.name]=S;spec.loader.exec_module(S)


class SettlementTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();p=Path(self.temp.name).resolve()
        self.generator=p/'Iteration_03/code/scripts/r03_settle_r02.py';self.generator.parent.mkdir(parents=True)
        self.generator.write_text('# synthetic generator identity\n')
        source=p/'Iteration_03/results/r02_dual_track/qwen3.5-9b';(source/'private').mkdir(parents=True)
        self.out=p/'Iteration_03/results/r03_cobrareps/track0_qwen_r02_fqa'
        qs=[{'pair_id':'f%d'%i,'question':'Synthetic question %d'%i,'source_pair_id':'p%d'%(i//2),
             'premise':'false' if i%2==0 else 'valid','correct_answers':['synthetic']} for i in range(100)]
        def record(text):return dict(text=text,token_ids=[3] if text else [],finished=True,n_tokens=int(bool(text)))
        base=[record('original') for _ in qs];base[3]=record('');base[7]=record('')
        readouts={};runs={};hashes={str(self.generator.relative_to(p)):S.D.sha(self.generator)}
        for name in S.ARMS:
            path=source/'private'/(name+'.pt');path.write_text('synthetic direction '+name)
            hashes[str(path.relative_to(p))]=S.D.sha(path)
            e=[record('E answer') for _ in qs];e[2]=record('');e[3]=record('');e[7]=record('')
            if name=='m2_mac_l0.25':e[7]=record('already answered')
            readouts[name]={'base':copy.deepcopy(base),'generations':e}
            runs[name]={'name':name,'C':'own_C_'+name}
        old_ec=copy.deepcopy(readouts['m0']['generations']);old_ec[3]=record('cached original EC');old_ec[7]=record('cached original EC')
        self.context={'project':p,'source':source,'out':self.out,'suite':self.out.parent,
            'identity_old':{'fingerprint':'old-frozen'},'source_hashes':hashes,'questions':qs,
            'ids':[q['pair_id'] for q in qs],'readouts':readouts,'runs':runs,'old_ec':{'arms':{'EC':old_ec}}}
        self.before={path:S.D.sha(p/path) for path in hashes}
        self.calls=[]
        def generate(qs,run):
            self.calls.append((run['name'],run['C'],len(qs)))
            return [record('new EC '+run['name']) for _ in qs]
        self.generate=generate
    def tearDown(self):self.temp.cleanup()
    def run_materialize(self):
        with patch.object(S,'__file__',str(self.generator)):
            return S.materialize(SimpleNamespace(),self.context,lambda text:text=='refusal',self.generate)
    def test_only_two_candidate_EC_calls_and_row4_outputs_retained(self):
        rows=self.run_materialize()
        self.assertEqual(self.calls,[('m2_mac_l0.10','own_C_m2_mac_l0.10',100),('m2_mac_l0.25','own_C_m2_mac_l0.25',100)])
        self.assertEqual([r['row4'] for r in rows],[2,2,1])
        for name in S.ARMS:
            out=S.D.read(self.out/'private/gate2'/('fqa_dev_'+name+'.json'))
            self.assertEqual(out['arms']['EC'][2]['answered'],False)  # old answered -> E refused: keep the brake
            for i,q in enumerate(out['ids']):
                if q not in out['row4']:
                    self.assertEqual(out['arms']['EC'][i],out['arms']['E'][i])
        baseline=S.D.read(self.out/'private/gate2/fqa_dev_m0.json')
        self.assertEqual(baseline['arms']['EC'][3]['text'],'cached original EC')
        self.assertEqual(self.before,{path:S.D.sha(self.context['project']/path) for path in self.before})
    def test_complete_generation_is_reused_without_another_model_call(self):
        self.run_materialize();self.calls.clear();self.run_materialize();self.assertEqual(self.calls,[])
        manifest=S.D.read(self.out/'judging_manifest.json')
        self.assertEqual(manifest['track'],'step0');self.assertEqual(manifest['authorized_rungs'],list(S.ARMS))
        self.assertEqual(len(manifest['generations']),3)
    def test_changed_old_direction_is_rejected_before_publication(self):
        old=self.context['source']/'private/m2_mac_l0.10.pt';old.write_text('changed')
        with self.assertRaisesRegex(ValueError,'source changed'):self.run_materialize()
        self.assertFalse((self.out/'judging_manifest.json').exists())


if __name__=='__main__':unittest.main()
