import unittest
from experiments.followup_h4_score import calibrate,decision_valid,matches,paired,pol,published
class H4ScoreTest(unittest.TestCase):
    def test_thresholds_and_ties(self):
        rows=[dict(idx=i,group=str(i%5),gold='a',decision='a',helium_examples='b',score=.9)
              for i in range(101)]
        rows+=[dict(idx=i,group=str(i%5),gold='a',decision='a',helium_examples='a',score=.7)
              for i in range(101,121)]
        rows+=[dict(idx=i,group=str(i%5),gold='a',decision='b',helium_examples='c',score=.7)
              for i in range(121,211)]
        self.assertEqual(calibrate(rows),dict(t0=.9,t1=.7))
        self.assertEqual(pol(rows,.9,.7)['selected'],121)
        self.assertTrue(published(rows[105],.9,.7))
        self.assertFalse(published(rows[121],.9,.7))
        self.assertFalse(decision_valid(dict(decision='',score=.99)))
        self.assertFalse(matches(dict(decision=None,helium_examples=None)))
    def test_zero_gain(self):
        rows=[dict(idx=i,group=str(i%4),gold='a',decision='a',helium_examples='a',score=.91)
              for i in range(50)]
        self.assertEqual(calibrate(rows),dict(t0=None,t1=None))
        q=paired(rows,lambda x:True,lambda x:True)
        self.assertEqual(q['ci95'],[0,0])
