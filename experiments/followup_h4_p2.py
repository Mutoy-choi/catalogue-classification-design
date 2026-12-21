"""Prespecified P2 agreement calibration and mapped-only evaluation."""
from collections import Counter
from .followup_h4_score import decision_valid, mapped, paired, published
from .followup_stats import calibrated_threshold, wilson

BINS=("[0,.65)", "[.65,.90)", "[.90,.95)", "[.95,1]", "original_score_unavailable")

def score_bin(x):
    if not decision_valid(x):return BINS[4]
    p=x['score']
    return BINS[0 if p<.65 else 1 if p<.90 else 2 if p<.95 else 3]

def triplet(x):
    one=x.get('p2_perm1');two=x.get('p2_perm2')
    if not decision_valid(x) or not isinstance(one,dict) or not isinstance(two,dict):
        return None,False
    if not all(decision_valid(v) for v in (one,two)):
        return None,False
    if x['decision']!=one['decision'] or x['decision']!=two['decision']:
        return None,True
    return min(x['score'],one['score'],two['score']),True

def select_p2(x,t2):
    s,_=triplet(x)
    return t2 is not None and s is not None and s>=t2

def calibrate_p2(rows):
    valid=[]
    for x in mapped(rows):
        s,_=triplet(x)
        if s is not None:valid.append((x['idx'],s,x['decision']==x['gold']))
    return calibrated_threshold(valid,minimum=100,target=.90)

def proportions(n,choose):
    sel=[x for x in n if choose(x)]
    ok=sum(x['decision']==x['gold'] for x in sel)
    return dict(n=len(n),selected=len(sel),correct=ok,coverage=len(sel)/len(n),
        precision=ok/len(sel) if sel else None,wilson95=wilson(ok,len(sel)) if sel else None)

def evaluate(rows,thresholds):
    n=mapped(rows)
    if not n:raise ValueError('no mapped N rows')
    t0=thresholds['t0'];t1=thresholds['t1'];t2=thresholds['t2']
    is0=lambda x:published(x,t0)
    is1=lambda x:published(x,t0,t1)
    is2=lambda x:select_p2(x,t2)
    policies={k:proportions(n,f) for k,f in
              [('P0',is0),('P1',is1),('P2',is2),('P1_union_P2',lambda x:is1(x) or is2(x))]}
    groups={k:Counter({'mapped_n':0,'all_three_valid_leaf_n':0,'same_leaf_n':0}) for k in ('overall',*BINS)}
    for x in n:
        v,all_valid=triplet(x)
        for k in ('overall',score_bin(x)):
            c=groups[k];c['mapped_n']+=1;c['all_three_valid_leaf_n']+=all_valid;c['same_leaf_n']+=v is not None
    for c in groups.values():
        c['same_leaf_fraction_mapped']=c['same_leaf_n']/c['mapped_n'] if c['mapped_n'] else None
        c['same_leaf_fraction_given_all_three_valid']=c['same_leaf_n']/c['all_three_valid_leaf_n'] if c['all_three_valid_leaf_n'] else None
    return dict(policies=policies,P2_minus_P0_coverage=paired(n,is0,is2),
        by_first_decision_score=groups,total_rows=len(rows),unmapped_rows=len(rows)-len(n))
