
import unittest
from experiments.followup_stats import enum_choice, exact_greater, leave_one_group_out, wilson

class FollowupStatisticsTests(unittest.TestCase):
 def test_strict_and_fenced_enum(self):
    q='{"choice":"fixture valid path"}'
    f=chr(96)*3
    self.assertEqual(enum_choice(q,{'fixture valid path'}),'fixture valid path')
    self.assertEqual(enum_choice(f+'json\n'+q+'\n'+f,{'fixture valid path'}),'fixture valid path')
    for invalid in (f+'json\n'+q,f+'json\n'+q+'\n'+f+' trailing',
                    '{"choice":"fixture valid path","choice":"other"}',
                    '{"choice":"fixture valid path","extra":1}','{"choice":["fixture valid path"]}'):
        self.assertIsNone(enum_choice(invalid,{'fixture valid path'}))
    self.assertIsNone(enum_choice(q,{'a different path'}))
 def test_exact(self):
    self.assertAlmostEqual(exact_greater(3,1),5/16)
    self.assertIsNone(wilson(0,0))
    self.assertAlmostEqual(wilson(265,288)[0],.88299,places=4)
 def test_logo_and_keep_failed_rows(self):
    rows=[(g,False,True,True,True) for g in ('1','2','3') for _ in range(3)]
    rows += [('3',False,False,False,False)]
    r=leave_one_group_out(rows,draws=100)
    self.assertEqual(r['full']['n'],10)
    self.assertEqual(r['full']['h1'],.9)
    self.assertEqual(r['full']['precision'],1.)
    self.assertEqual([x['omitted_count'] for x in r['omissions']],[3,3,4])
    self.assertTrue(r['all_h2_lower_above_minus_1pp'])
 def test_no_auto_publish(self):
    r=leave_one_group_out([(g,False,False,False,False) for g in ('1','2','3')],draws=60)
    self.assertIsNone(r['full']['precision'])
    self.assertIsNone(r['diagnostics']['group_jackknife_95']['precision'])

class DecisionAgreementTests(unittest.TestCase):
 def test_r_ties_and_bound(self):
    from experiments.followup_stats import calibrated_threshold
    high=[(i,.90,True) for i in range(100)]
    low=[(i,.8,False) for i in range(100,130)]
    self.assertEqual(calibrated_threshold(high+low),.9)
    self.assertIsNone(calibrated_threshold(high[:99]))
 def test_union_and_no_double_count(self):
    from experiments.followup_stats import agreements, calibrated_threshold
    fixed=[(i,True) for i in range(95)]
    added=[(i,.7,True) for i in range(90,100)]
    self.assertEqual(calibrated_threshold(added,fixed=fixed),.7)
    self.assertTrue(agreements('fixture','fixture',decision_ok=True,helium_ok=True))
    self.assertFalse(agreements(None,None,decision_ok=True,helium_ok=True))
    self.assertFalse(agreements('fixture','fixture',decision_ok=False,helium_ok=True))
