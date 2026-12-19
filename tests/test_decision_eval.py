import unittest

from experiments.decision_eval import OTHER, evaluate, group_split, normalize, parse, prepare


def fixture(i, group):
    return {"id":str(i),"group":str(group),"text":"Blue silicone cover, charger not included",
            "send_safe":True,"gold":"leaf3" if i%3==0 else "leaf0","baseline_leaf":"leaf0",
            "candidates":[{"id":"leaf"+str(j),"path":"Accessories > Type "+str(j)} for j in range(55)]}


def receipt(row,w):
    chosen = "leaf0"
    keys = [c["id"] for c in reversed(row["candidates"][:w])] + list(OTHER)
    probs = {k:.1/(len(keys)-1) for k in keys}
    probs[chosen] = .9
    return {"id":row["id"],"width":w,"response":{"answers":{
        "category":{"choice":chosen,"probabilities":probs,"confidence":.9},
        "in_scope":{"noul":.9 if row["gold"] in keys else .1}}}}


class DecisionTest(unittest.TestCase):
    def test_prepare_is_gold_free_and_prefix_nested(self):
        row=fixture(1,1)
        row["gold"]="reference_not_to_send"
        p=prepare(row,20,True)
        self.assertNotIn(row["gold"],repr(p))
        self.assertEqual(len(p["questions"]["category"]["criteria"]),22)
        self.assertTrue(set(p["questions"]["category"]["criteria"]) <=
                        set(prepare(row,55,False)["questions"]["category"]["criteria"]))
        self.assertIn("candidate_paths",p["input"])
        self.assertIn("in_scope",p["questions"])

    def test_bad_inputs_and_responses_fail(self):
        row=fixture(1,1)
        row["send_safe"]=False
        with self.assertRaises(ValueError):normalize([row],(55,),require_text=True)
        with self.assertRaises(ValueError):normalize([row],(56,))
        with self.assertRaises(ValueError):parse({"answers":{}},{"leaf0"})

    def test_reject_unreviewed_image_before_file_access(self):
        row=fixture(1,1)
        with self.assertRaisesRegex(ValueError,"independent local review"):
            prepare(row,40,True,"not-accessed")

    def test_split_and_evaluation(self):
        rows=[fixture(i,i//2) for i in range(100)]
        cal,test=group_split({r["id"]:r for r in rows},"test")
        for i in range(0,len(rows),2):
            self.assertEqual(str(i) in cal,str(i+1) in cal)
        self.assertFalse(cal & test)
        receipts=[receipt(r,w) for r in rows for w in (2,20,40,55)]
        receipts[-1]={"id":rows[-1]["id"],"width":55,"error":"rate limited"}
        out=evaluate(rows,receipts,(2,20,40,55),"test",.55)
        self.assertEqual(out["complete_pairs"],99)
        self.assertEqual(out["widths"][55]["explicit_failures"],1)
        self.assertEqual(out["widths"][2]["baseline_policy"]["in_scope_auc"],1)
        self.assertEqual(out["widths"][55]["locked_cutoff"],0)
        with self.assertRaises(ValueError):
            evaluate(rows,receipts+[receipts[0]],(2,20,40,55),"test",.55)


if __name__=="__main__":
    unittest.main()
