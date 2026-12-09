"""Selected-row equivalence on valid synthetic JSONL; no network or real data."""
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('r03_fast_cache_under_test',HERE.parent/'scripts/r03_fast_cache.py')
F=importlib.util.module_from_spec(spec);sys.modules[spec.name]=F;spec.loader.exec_module(F)
ORIGINAL=F.J.matching_cache_rows
A='a'*64;B='b'*64;C='c'*64


class FastCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name)/'cache.jsonl';F.stats(reset=True)
    def tearDown(self):self.temp.cleanup()
    def compare(self,raw,keys={A}):
        self.path.write_bytes(raw)
        old=list(ORIGINAL(self.path,keys));new=list(F.matching_cache_rows(self.path,keys))
        self.assertEqual(old,new);return new
    def test_key_first_and_last_preserve_all_conflicting_observations(self):
        rows=[{'key':A,'answer':'A','observation_id':'one'},
              {'answer':'B','meta':{'number':1},'key':A,'observation_id':'two'},
              {'key':B,'answer':'unselected'}]
        got=self.compare(''.join(json.dumps(r)+'\n' for r in rows).encode())
        self.assertEqual(got,rows[:2]);self.assertEqual(F.stats()['canonical_misses_skipped'],1)
    def test_nested_wanted_key_never_selects_a_different_top_level_key(self):
        rows=[{'key':B,'metadata':{'key':A},'answer':'not selected'},
              {'metadata':{'key':B},'answer':'A','key':A},
              {'metadata':{'key':A},'answer':'no top key'}]
        self.assertEqual(self.compare(''.join(json.dumps(r)+'\n' for r in rows).encode()),rows[1:2])
    def test_escaped_key_names_and_hash_values_fall_back(self):
        raw=('{'+'"\\u006b\\u0065\\u0079":"'+A+'","answer":"A"}\n'+
             '{"key":"'+'\\u0061'*64+'","answer":"B"}\n'+
             '{"k\\u0065y":"'+A+'","answer":"C"}\n').encode()
        self.assertEqual([r['answer'] for r in self.compare(raw)],['A','B','C'])
        self.assertEqual(F.stats()['projected_lines'],3)
    def test_fake_key_in_answer_and_escaped_member_suffix_are_not_top_key(self):
        rows=[{'key':B,'answer':json.dumps({'key':A})},
              {'prefix"key':A,'key':B,'answer':'not selected'},
              {'prefix"key':A,'answer':'no top-level key'},
              {'prefix"key':B,'answer':'no top-level key either'}]
        self.assertEqual(self.compare(''.join(json.dumps(r)+'\n' for r in rows).encode()),[])
    def test_repeated_top_level_key_is_still_rejected_even_on_a_miss(self):
        for values in ((A,B),(B,C)):
            raw=('{"key":"'+values[0]+'","answer":"A","\\u006bey":"'+values[1]+'"}\n').encode()
            self.path.write_bytes(raw)
            for reader in (ORIGINAL,F.matching_cache_rows):
                with self.assertRaisesRegex(ValueError,'duplicate JSON key'):list(reader(self.path,{A}))
    def test_matching_malformed_reply_and_trailing_content_are_not_skipped(self):
        for raw in (('{"key":"'+A+'","answer":1}\n').encode(),
                    ('{"key":"'+A+'","answer":"A"} {}\n').encode()):
            self.path.write_bytes(raw)
            for reader in (ORIGINAL,F.matching_cache_rows):
                with self.assertRaises(ValueError):list(reader(self.path,{A}))
    def test_blank_crlf_and_partial_tail(self):
        good=json.dumps({'key':A,'answer':'A'}).encode()
        raw=b' \n\t\r\n'+good+b'\r\n'+good
        self.assertEqual(len(self.compare(raw)),1)
        self.assertEqual(F.stats()['partial_tail_ignored'],1)
    def test_noncanonical_targets_use_the_original_projection(self):
        raw=(json.dumps({'answer':'A','key':'needed'})+'\n'+json.dumps({'answer':'B','key':'other'})+'\n').encode()
        self.assertEqual(self.compare(raw,{'needed'}),[{'answer':'A','key':'needed'}])
    def test_large_unmatched_response_never_reaches_json_projection_fast_path(self):
        raw=(json.dumps({'key':B,'answer':('huge unrelated \\" '+A)*50000})+'\n').encode()
        self.path.write_bytes(raw)
        with patch.object(F,'projected_row',side_effect=AssertionError('canonical miss must not be projected')):
            self.assertEqual(list(F.matching_cache_rows(self.path,{A})),[])
        self.assertEqual(F.stats()['canonical_misses_skipped'],1)
    def test_on_decode_diagnostics_keep_old_events_without_unmatched_reply_values(self):
        raw=(json.dumps({'key':B,'answer':'UNRELATED_SENTINEL'*10000})+'\n'+json.dumps({'key':A,'answer':'A'})+'\n').encode()
        self.path.write_bytes(raw);events_old=[];events_new=[]
        x=list(ORIGINAL(self.path,{A},on_decode=lambda k,v:events_old.append((k,v))))
        y=list(F.matching_cache_rows(self.path,{A},on_decode=lambda k,v:events_new.append((k,v))))
        self.assertEqual(x,y);self.assertEqual(events_old,events_new)
        self.assertNotIn('UNRELATED_SENTINEL',str(events_new))
    def test_randomized_valid_objects_have_identical_selected_rows(self):
        rng=random.Random(13);lines=[]
        for i in range(1000):
            key=rng.choice([A,B,C]);row={'metadata':{'values':[None,True,{'key':rng.choice([A,B,C])}]},
                                      'answer':'synthetic escaped " and \\ '+str(i),'key':key,'observation_id':str(i)}
            if i%3:row.pop('metadata')
            if i%5==0:row={'key':row.pop('key'),**row}
            text=json.dumps(row,ensure_ascii=False)
            if i%7==0:text=text.replace('"key":','"\\u006bey":')
            lines.append(text+'\n')
        self.compare(''.join(lines).encode(),{A,C})


if __name__=='__main__':unittest.main()
