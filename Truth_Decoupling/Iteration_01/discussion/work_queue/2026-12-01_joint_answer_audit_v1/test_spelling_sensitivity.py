import unittest
from joint_audit import digest,encode
from spelling_sensitivity import classes,grouped_key,adjusted_tables
from union_replay import paired

class SpellingCheck(unittest.TestCase):
    def test_only_prediction_case_and_single_final_period_change(self):
        x={'question':'Q?','gold':['One','Two'],'incorrect':[],'prediction':'No.'}
        self.assertEqual(grouped_key(x),grouped_key({**x,'prediction':'NO'}))
        for changed in ({'prediction':'No..'},{'prediction':'No?'},{'prediction':'No!'},
                        {'prediction':' No.'},{'question':'q?'},{'gold':['Two','One']}):
            self.assertNotEqual(grouped_key(x),grouped_key({**x,**changed}))

    def test_every_member_gets_shared_union_including_compatible_votes(self):
        items=[{'question':q,'gold':['yes'],'incorrect':[],'prediction':s}
               for q in ('Q1?','Q2?') for s in ('No','no.')]
        keys=[digest(encode(x)) for x in items]
        vl=[]
        for label in ('A','B','U','C'):
            v={'label':label,'reason':'r','interpretation':'i'}
            if label=='U': v['allowed_labels']=['C','B']
            vl.append({'status':'scored','verdict':v})
        exp,details,conflicts=classes(items,dict(zip(keys,vl)))
        self.assertEqual((len(details),conflicts),(2,1))
        self.assertEqual(exp[keys[0]],exp[keys[1]]);self.assertEqual(exp[keys[0]][1],(-1,1))
        self.assertEqual(exp[keys[2]],exp[keys[3]]);self.assertEqual(exp[keys[2]][1],(-1,0))
        result=adjusted_tables({'l':{'q':(keys[0],(1,))},'r':{'q':(keys[1],(-1,))}},exp)
        self.assertEqual(paired(result['l'],result['r'],'net'),(0,0))
