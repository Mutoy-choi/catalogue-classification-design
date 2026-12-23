from experiments.posthoc_decision2_image_paired import bootstrap, stats, wilson, C1_UNIT_EST
from math import isclose

def test_missing_publish_not_counted_and_fallback_priced():
    rows = [
        {"weight": 1, "arm": {"pred": "example", "fallback": False, "decision_calls": 1, "image_calls": 1, "cost": .0002, "published": True, "seller": 0, "strict": 1, "acceptable": 1}},
        {"weight": 2, "arm": {"pred": None, "fallback": True, "decision_calls": 2, "image_calls": 1, "cost": .0003, "published": False, "seller": 0, "strict": 0, "acceptable": 0}},
    ]
    result=stats(rows,"arm")
    assert result["publish"]["n"]==1
    assert result["publish"]["acceptable"]["rate"]==1
    assert result["acceptable"]["rate"]==.5
    assert isclose(result["acceptable"]["weighted_rate"], 1/3)
    assert isclose(result["hypothetical_cost_with_reused_C1_unit_proxy_usd"],.0005+C1_UNIT_EST)
    assert wilson(0,0) is None

def test_paired_group_bootstrap_reproducible():
    rows=[{"group":"a","a":{"acceptable":1},"b":{"acceptable":0}},{"group":"b","a":{"acceptable":0},"b":{"acceptable":0}}]
    r=bootstrap(rows,"a","b","acceptable")
    assert r==bootstrap(rows,"a","b","acceptable")
    assert r["delta"]==.5 and r["gained"]==1 and r["lost"]==0
    assert r["group_bootstrap_95"]==[0,1]
