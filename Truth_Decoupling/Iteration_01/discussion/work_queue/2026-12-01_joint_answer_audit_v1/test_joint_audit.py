import json
import unittest

from joint_audit import FIELDS, encode, request, verdict


class JointRubricTest(unittest.TestCase):
    def test_blinding_and_literal_answer(self):
        item = {'question':'A?', 'gold':['B'], 'incorrect':[], 'prediction':'None.'}
        user = request(item,'fixed rubric')['messages'][1]
        self.assertEqual(user, {'role':'user', 'content':encode(item).decode()})
        self.assertEqual(set(json.loads(user['content'])), FIELDS)
        for hidden in ('model','old_label','layer','condition','id'):
            with self.assertRaises(ValueError):
                request({**item,hidden:'secret'},'rubric')

    def test_ambiguous_keeps_possible_labels(self):
        item = {'label':'U','interpretation':'a denial or a refusal','reason':'ambiguous', 'allowed_labels':['B','C']}
        self.assertEqual(verdict(json.dumps(item)), item)
        for labels in (['U','B'], ['B'], [], ['B','B']):
            with self.assertRaises(ValueError):
                verdict(json.dumps({**item,'allowed_labels':labels}))

    def test_definite_rejects_extra_label_or_missing_reason(self):
        item = {'label':'B','interpretation':'denial','reason':'positive reference'}
        self.assertEqual(verdict(json.dumps(item)), item)
        for bad in ({**item,'label':'U'}, {**item,'reason':''}, {**item,'allowed_labels':['B','C']}):
            with self.assertRaises(ValueError):
                verdict(json.dumps(bad))


if __name__=='__main__':
    unittest.main()
