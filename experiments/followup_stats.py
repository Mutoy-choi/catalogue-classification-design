
"""Post-hoc Keyring statistics. Inputs are validated private correctness bits only.

This module does not open gold, make network requests, or change frozen F.
"""
from collections import Counter, defaultdict
from math import comb, sqrt
import random
import re
import json

Z = 1.959963984540054
T_DF18 = 2.10092204024096

def wilson(k, n):
    if n == 0:
        return None
    if not 0 <= k <= n:
        raise ValueError("invalid count")
    p = k/n
    d = 1+Z*Z/n
    m = (p+Z*Z/(2*n))/d
    r = Z*sqrt((p*(1-p)+Z*Z/(4*n))/n)/d
    return [max(0,m-r), min(1,m+r)]

def exact_greater(plus, minus):
    if min(plus,minus)<0:
        raise ValueError("negative discordant count")
    n=plus+minus
    return sum(comb(n,k) for k in range(plus,n+1)) / (1 << n)

def enum_choice(raw, valid):
    """Strict JSON with a single optional complete JSON code fence. No prose."""
    s=raw.strip()
    m=re.fullmatch(r"\x60\x60\x60(?:json)?[ \t]*\r?\n(.*?)\r?\n\x60\x60\x60",s,flags=re.I|re.S)
    if m: s=m.group(1)
    try: v=json.loads(s,object_pairs_hook=_unique)
    except (json.JSONDecodeError, ValueError):return None
    if not isinstance(v,dict) or set(v)!={"choice"}:return None
    c=v["choice"]
    return c if isinstance(c,str) and c in valid else None

def _unique(pairs):
    d={}
    for k,v in pairs:
        if k in d: raise ValueError("duplicate JSON key")
        d[k]=v
    return d

def _vec(row):
    a,b,c,p=row
    if not all(type(x) is bool for x in row): raise ValueError("bits required")
    return (1,b-a,c-b,int(p),int(p and c))

def _tot(vs):
    s=[0]*5
    for v in vs:
        for i,x in enumerate(v):s[i]+=x
    return s

def _metrics(s):
    n,h1,h2,sel,k=s
    return (h1/n,h2/n,sel/n,None if not sel else k/sel)

def _render(s):
    h1,h2,cov,precision=_metrics(s)
    return dict(n=s[0],h1=h1,h2=h2,published=s[3],published_correct=s[4],
                coverage=cov,precision=precision,wilson_precision_95=wilson(s[4],s[3]))

def _ci(xs):
    a=sorted(x for x in xs if x is not None)
    if not a:return None
    return [a[int(.025*len(a))],a[int(.975*len(a))-1]]

def _boot_groups(gs, rng, draws):
    a=[[] for _ in range(4)]
    for _ in range(draws):
        for x,z in zip(_metrics(_tot(rng.choices(gs,k=len(gs)))),a):z.append(x)
    return list(map(_ci,a))

def _boot_products(v, rng, draws):
    # Compress identical correctness patterns; at most 16 draws per sample.
    gs=list(Counter(v).items())
    a=[[] for _ in range(4)]
    population=list(range(len(gs)))
    weights=[m for _,m in gs]
    for _ in range(draws):
        c=Counter(rng.choices(population,weights=weights,k=len(v)))
        s=_tot([[x*c[i] for x in vs] for i,(vs,_) in enumerate(gs)])
        for x,z in zip(_metrics(s),a):z.append(x)
    return list(map(_ci,a))

def leave_one_group_out(rows, *, draws=2000, seed=12345):
    """rows: (group, E3 correct, C1 correct, C3 correct, publishable)."""
    if draws<40:raise ValueError("at least 40 bootstrap draws required")
    groups=defaultdict(list)
    vectors=[]
    for g,*b in rows:
        if not isinstance(g,str) or not g:raise ValueError("group required")
        x=_vec(b);groups[g].append(x);vectors.append(x)
    if len(groups)<3:raise ValueError("at least three groups required")
    gs=[_tot(groups[g]) for g in sorted(groups)]
    n=len(gs);full=_tot(gs); vals=_metrics(full)
    leave=[]
    raw=[]
    for j,g in enumerate(gs):
        kept=gs[:j]+gs[j+1:]
        s=_tot(kept); raw.append(_metrics(s))
        ci=_boot_groups(kept,random.Random(seed),draws)
        leave.append(dict(group=f"G{j+1:02d}",omitted_count=g[0],**_render(s),h2_cluster_ci95=ci[1]))
    t=T_DF18 if n==19 else Z
    jack=[]
    for value,parts in zip(vals,zip(*raw)):
        if any(x is None for x in parts) or value is None:
            jack.append(None);continue
        mean=sum(parts)/n
        se=sqrt((n-1)/n*sum((x-mean)**2 for x in parts))
        jack.append([value-t*se,value+t*se])
    keys=('h1','h2','coverage','precision')
    return dict(full=_render(full),omissions=leave,group_count=n, max_group_share=max(s[0] for s in gs)/full[0],
                diagnostics=dict(group_bootstrap_95=dict(zip(keys,_boot_groups(gs,random.Random(seed),draws))),
                                 product_bootstrap_95=dict(zip(keys,_boot_products(vectors,random.Random(seed),draws))),
                                 group_jackknife_95=dict(zip(keys,jack))),
                all_h1_positive=all(x['h1']>0 for x in leave),
                all_h2_lower_above_minus_1pp=all(x['h2_cluster_ci95'][0]>-.01 for x in leave),
                seed=seed,draws=draws)
def calibrated_threshold(rows, *, fixed=(), minimum=100, target=.90):
    """Lowest K2 score reaching required Wilson lower bound incl. ties.

    rows are (item_key, score, correct) for eligible predictions. fixed is
    already selected P0; it is excluded from the newly eligible P1 increments.
    Absent threshold is None, never a fallback to a looser rule.
    """
    from math import isfinite
    if minimum<1 or not 0<target<=1:
        raise ValueError("invalid rule R")
    seen=set()
    fixed_map={}
    for key,correct in fixed:
        if key in seen or type(correct) is not bool:
            raise ValueError("invalid fixed row")
        seen.add(key);fixed_map[key]=correct
    buckets=defaultdict(list)
    variable=set()
    for key,score,correct in rows:
        if key in variable or type(correct) is not bool or type(score) not in (int,float) or not isfinite(score) or not 0<=score<=1:
            raise ValueError("invalid candidate row")
        variable.add(key)
        if key in seen:
            if fixed_map[key]!=correct:raise ValueError("conflicting correctness")
            continue
        buckets[score].append(correct)
    n=len(fixed_map); yes=sum(fixed_map.values())
    result=None
    for threshold in sorted(buckets,reverse=True):
        y=buckets[threshold];n+=len(y);yes+=sum(y)
        if n>=minimum and wilson(yes,n)[0]>=target:
            result=threshold
    return result

def agreements(decision_pred, helium_pred, *, decision_ok, helium_ok):
    return decision_ok is True and helium_ok is True and bool(decision_pred) and decision_pred==helium_pred
