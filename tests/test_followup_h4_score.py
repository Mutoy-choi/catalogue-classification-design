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

    def test_unmapped_excluded_from_every_denominator(self):
        from experiments.followup_h4_score import scores
        core=[dict(idx=i,group=str(i%5),gold='root > a',decision='root > a',
                   helium_examples='root > a',helium_text='root > a',score=.9)
              for i in range(105)]
        no=[dict(idx=i+200,group=str(i%10),gold=None,decision='root > b',
                 helium_examples='root > b',helium_text=None,score=.95)
            for i in range(12)]
        mixed=core+no
        thresholds=calibrate(mixed)
        self.assertEqual(thresholds,calibrate(core))
        r=scores(mixed,thresholds,mixed)
        self.assertEqual((r['rows'],r['groups'],r['N_unmapped'],r['N_total']), (105,5,12,117))
        self.assertEqual((r['p0']['n'],r['p1']['n'],r['h4b']['n']), (105,105,105))
        self.assertEqual((r['h1_descriptive']['n'],r['h2_descriptive']['n']), (105,105))
        self.assertEqual(r['accuracy_correct_counts'],dict(decision=105,c1=105,e3=105,c3=105))
