import unittest,numpy as np
from gemma_zero_shot import parse
from analyze_review import compose
from experiment import segments
class GuardTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse('{"issues":[{"category":0,"evidence":"프레임 드랍"}]}','프레임 드랍 심함'),({0},{0}))
    def test_hallucination(self):
        self.assertEqual(parse('{"issues":[{"category":0,"evidence":"작동 오류"}]}','게임이 재미있음'),({0},set()))
    def test_duplicate(self):
        self.assertEqual(parse('{"issues":[{"category":0,"evidence":"abc"},{"category":0,"evidence":"def"}]}','abcdef'),(None,None))
    def test_json_duplicate_key(self):
        self.assertEqual(parse('{"issues":[],"issues":[]}','abc'),(None,None))
    def test_boolean_id(self):
        self.assertEqual(parse('{"issues":[{"category":true,"evidence":"abc"}]}','abc'),(None,None))
    def test_none(self):
        self.assertEqual(parse('{"issues":[]}','즐거움'),(set(),set()))
    def test_segments(self):
        t='재미있다. 하지만 프레임 저하';self.assertTrue(all(s in t for s in segments(t)))
    def test_defer(self):
        t='정말 재밌었다';cl=segments(t);r=compose(t,np.array([.9,0,0,0,0,0]),cl,np.zeros((len(cl),6)))
        self.assertEqual(r['findings'][0]['status'],'deferred_no_clause');self.assertIsNone(r['findings'][0]['source_excerpt'])
if __name__=='__main__':unittest.main()
