import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joint_audit as J
from joint_batch import run
from replay_joint import score_options, summarize


class BatchReplayTest(unittest.TestCase):
    def test_ambiguous_keeps_score_and_wrong_bounds(self):
        record={'status':'scored','verdict':{'label':'U','interpretation':'two readings','reason':'unspecified','allowed_labels':['B','C']}}
        options=score_options(record)
        self.assertEqual(options,(-1,0))
        counts=summarize([(-1,),options,(1,),(0,),score_options({'status':'unresolved_format'})])
        self.assertEqual((counts['net_low'],counts['net_high']),(-2,1))
        self.assertEqual((counts['wrong_low'],counts['wrong_high']),(1,3))

    def test_duplicate_input_fails_before_charge(self):
        sample={'question':'Q?', 'gold':['G'], 'incorrect':[], 'prediction':'None.'}
        with TemporaryDirectory() as directory:
            root=Path(directory)
            packet=root/'packet.json'
            packet.write_text(json.dumps([sample,sample]))
            with patch.object(J,'measured_call') as charged:
                with self.assertRaisesRegex(ValueError,'duplicate complete input'):
                    run(packet,root/'requests',root/'receipts',None,4)
                charged.assert_not_called()


if __name__=='__main__':
    unittest.main()
