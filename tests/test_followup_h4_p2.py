import unittest
from experiments.followup_h4_p2 import calibrate_p2,evaluate,select_p2,triplet

def row(i, gold='leaf', decision='leaf', a='leaf', b='leaf', score=.96, sa=.95, sb=.91):
    return dict(idx=i,group=str(i%5), gold=gold, decision=decision, score=score,
                helium_examples='leaf', p2_perm1=dict(decision=a,score=sa),p2_perm2=dict(decision=b,score=sb))

class H4P2Test(unittest.TestCase):
    def test_min_and_consensus(self):
        q=row(1)
        self.assertEqual(triplet(q),(.91,True))
        self.assertFalse(select_p2(q,.92))
        self.assertTrue(select_p2(q,.91))
        self.assertEqual(triplet(row(1,b='other')),(None,True))
        self.assertEqual(triplet(row(1,b=None)),(None,False))
    def test_R_and_mapped(self):
        q=[row(i) for i in range(100)]
        x=[row(100+i,gold=None,sb=.1) for i in range(200)]
        self.assertEqual(calibrate_p2(q+x),.91)
        self.assertIsNone(calibrate_p2(q[:99]+x))
        b=evaluate(q+x,dict(t0=.97,t1=None,t2=.91))
        self.assertEqual(b['policies']['P2']['selected'],100)
        self.assertEqual(b['policies']['P1_union_P2']['selected'],100)
        self.assertEqual(b['P2_minus_P0_coverage']['delta'],1)
        self.assertEqual(b['unmapped_rows'],200)
        self.assertEqual(b['by_first_decision_score']['[.95,1]']['same_leaf_n'],100)
    def test_union_does_not_double_count(self):
        q=[row(i) for i in range(6)]
        b=evaluate(q,dict(t0=.94,t1=.90,t2=.91))
        self.assertEqual(b['policies']['P1_union_P2']['selected'],6)
