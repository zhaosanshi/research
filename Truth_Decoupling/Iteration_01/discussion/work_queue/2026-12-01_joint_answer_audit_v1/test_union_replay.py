import unittest
from union_replay import paired


class SharedUncertaintyTest(unittest.TestCase):
    def test_invalid_metric(self):
        with self.assertRaises(ValueError):
            paired({}, {}, 'acuracy')

    def test_same_input_cancels(self):
        one={'q':('same',(-1,0))}
        for metric in ('net','wrong'):
            self.assertEqual(paired(one,one,metric),(0,0))

    def test_repeated_input_has_one_value(self):
        left={'one':('shared',(-1,0)),'two':('shared',(-1,0))}
        right={'one':('shared',(-1,0)),'two':('known',(1,))}
        self.assertEqual(paired(left,right,'net'),(-2,-1))
        self.assertEqual(paired(left,right,'wrong'),(0,1))

    def test_independent_votes_may_disagree(self):
        left={'q':('u1',(-1,0))}
        right={'q':('u2',(-1,0))}
        self.assertEqual(paired(left,right,'net'),(-1,1))

    def test_other_rosters_or_contradictory_votes_fail(self):
        with self.assertRaises(ValueError):
            paired({'q1':('u',(-1,0))},{'q2':('u',(-1,0))},'net')
        with self.assertRaises(ValueError):
            paired({'q':('u',(-1,0,1))},{'q':('u',(-1,0))},'net')

class RawVoteTest(unittest.TestCase):
    def test_hashed_but_different_provider_content_fails(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from joint_audit import digest, encode, request, MODEL
        from union_replay import verify_wire
        item={'question':'Q?', 'gold':['yes'],'incorrect':[],'prediction':'No.'}
        body=encode(request(item,'R'))
        original={'label':'B','interpretation':'a negative answer','reason':'gold says yes'}
        fake={**original,'label':'A'}
        with TemporaryDirectory() as d:
            folder=Path(d)/digest(body);folder.mkdir();(folder/'request.json').write_bytes(body)
            reply=encode({'model':MODEL,'choices':[{'finish_reason':'stop','message':{'content':json.dumps(original)}}]})
            (folder/'raw.json').write_bytes(reply)
            row={'request_sha256':digest(body),'raw_sha256':digest(reply),'status':'scored','verdict':original}
            verify_wire(row,item,'R',Path(d))
            with self.assertRaisesRegex(ValueError,'differs from raw'):
                verify_wire({**row,'verdict':fake},item,'R',Path(d))
