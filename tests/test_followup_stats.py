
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
