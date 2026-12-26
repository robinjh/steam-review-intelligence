import unittest,numpy as np
from triage2 import route
C={'beta':0.,'t_fusion':.9}
class TestTriage(unittest.TestCase):
 def rr(self,p,r):
  t='합성 예문입니다';return route(t,np.array(p),np.array(r),[t],np.array([p]),C)
 def test_priority(self):
  z=self.rr([.95,0,0,0,0,0],[0]*6);self.assertEqual(z['findings'][0]['tier'],'priority_review')
 def test_broad(self):
  z=self.rr([.65,0,0,0,0,0],[0]*6);self.assertEqual(z['findings'][0]['tier'],'additional_review')
 def test_rule_only(self):
  z=self.rr([0]*6,[1,0,0,0,0,0]);self.assertEqual(z['findings'][0]['tier'],'additional_review')
 def test_no_candidate_no_claim(self):
  z=self.rr([0]*6,[0]*6);self.assertEqual(z['status'],'no_candidate_not_proven_absent')
 def test_no_semantic_claim(self):
  z=self.rr([.99,0,0,0,0,0],[0]*6);self.assertTrue(z['findings'][0]['requires_semantic_review'])
 def test_invalid_quote(self):
  with self.assertRaises(AssertionError):route('원문',np.zeros(6),np.zeros(6),['다른 문장'],np.zeros((1,6)),C)
if __name__=='__main__':unittest.main()
