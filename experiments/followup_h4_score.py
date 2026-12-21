"""T4 H4 locked-threshold scorer. Pure calculations, no input file or gold reads."""
from collections import defaultdict
import random
from .followup_stats import calibrated_threshold, wilson, exact_greater
SEED=12345
DRAWS=2000

def matches(x):
    return bool(x.get('decision') and x['decision']==x.get('helium_examples'))

def decision_valid(x):
    from math import isfinite
    return bool(x.get('decision') and type(x.get('score')) in (int,float)
                and isfinite(x['score']) and 0<=x['score']<=1)

def published(x,t0,t1=None):
    return decision_valid(x) and ((t0 is not None and x['score']>=t0)
      or (t1 is not None and x['score']>=t1 and matches(x)))

def mapped(rows):
    return [x for x in rows if isinstance(x.get('gold'), str) and bool(x['gold'])]

def calibrate(rows):
    rows=mapped(rows)
    candidates=[(x['idx'],x['score'],x['decision']==x['gold']) for x in rows if decision_valid(x)]
    t0=calibrated_threshold(candidates,minimum=100,target=.90)
    fixed=[(x['idx'],x['decision']==x['gold']) for x in rows if published(x,t0)]
    agree=[(x['idx'],x['score'],x['decision']==x['gold']) for x in rows if decision_valid(x) and matches(x)]
    t1=calibrated_threshold(agree,fixed=fixed,minimum=100,target=.90)
    return {'t0':t0,'t1':t1}

def paired(rows,first,second):
    by=defaultdict(lambda:[0,0])
    fix=regress=0
    for row in rows:
        d=int(second(row))-int(first(row))
        by[row['group']][0]+=d;by[row['group']][1]+=1
        fix+=d==1;regress+=d==-1
    vals=[by[k] for k in sorted(by)];rnd=random.Random(SEED)
    if len(vals)<2:raise ValueError('cluster bootstrap needs distinct groups')
    boot=[]
    for _ in range(DRAWS):
        y=rnd.choices(vals,k=len(vals));boot.append(sum(v[0] for v in y)/sum(v[1] for v in y))
    boot.sort()
    return dict(fixes=fix,regressions=regress,n=len(rows),groups=len(vals),delta=(fix-regress)/len(rows),
      ci95=[boot[int(DRAWS*.025)],boot[int(DRAWS*.975)-1]],draws=DRAWS,seed=SEED)

def pol(rows,t0,t1=None):
    m=[v for v in rows if published(v,t0,t1)]
    ok=sum(x['decision']==x['gold'] for x in m)
    return dict(n=len(rows),selected=len(m),correct=ok,coverage=len(m)/len(rows),
                precision=ok/len(m) if m else None,wilson95=list(wilson(ok,len(m))) if m else None)

def ece(rows):
    b=[[0,0,0.] for _ in range(10)]
    for p,y in rows:
        c=b[min(int(10*p),9)]
        c[0]+=1;c[1]+=y;c[2]+=p
    n=sum(x[0] for x in b)
    return dict(n=n,bins=b,ece=sum(abs(x[1]-x[2]) for x in b)/n if n else None)

def scores(n,thresholds,k):
    total_n=len(n); total_k=len(k)
    n=mapped(n); k=mapped(k)
    if not n: raise ValueError('no N references map to the frozen taxonomy')
    t0=thresholds['t0'];t1=thresholds['t1']
    a=pol(n,t0);b=pol(n,t0,t1)
    h4b=paired(n,lambda x:published(x,t0),lambda x:published(x,t0,t1))
    def routed(x):
        return x['decision'] if decision_valid(x) and x['score']>=.65 else x.get('helium_examples')
    preds=dict(decision=lambda x:x.get('decision'),c1=lambda x:x.get('helium_examples'),
               e3=lambda x:x.get('helium_text'),c3=routed)
    def correct(value,row): return row['gold'] is not None and value==row['gold']
    ok={m:sum(correct(p(x),x) for x in n) for m,p in preds.items()}
    p1=paired(n,lambda x:correct(preds['e3'](x),x),lambda x:correct(preds['c1'](x),x))
    p1["mcnemar_one_sided_p"]=exact_greater(p1["fixes"],p1["regressions"])
    p2=paired(n,lambda x:correct(preds['c1'](x),x),lambda x:correct(routed(x),x))
    avoid=sum(decision_valid(x) and x['score']>=.65 for x in n)
    raw=[(x['score'],x['decision']==x['gold']) for x in n if decision_valid(x)]
    fit=[(x['score'],x['decision']==x['gold']) for x in k if decision_valid(x)]
    adjusted=None
    if raw and len(set(p for p,_ in fit))>=2:
        from sklearn.isotonic import IsotonicRegression
        model=IsotonicRegression(out_of_bounds='clip').fit([p for p,_ in fit],[int(y) for _,y in fit])
        adjusted=ece(zip(model.predict([p for p,_ in raw]),[y for _,y in raw]))
    # Descriptive policy replay: agreement must be bought even if it does not occur.
    added=[x for x in n if not published(x,t0) and published(x,t0,t1)]
    checked=[x for x in n if t1 is not None and decision_valid(x) and x['score']>=t1
             and not published(x,t0)]
    extra_helium=sum(x['score']>=.65 for x in checked)
    leftovers=[x for x in n if not published(x,t0,t1)]
    def parent(p,g,d):
        if not p or not g:return False
        a=p.split(' > ');b=g.split(' > ')
        return len(a)>=d and len(b)>=d and a[:d]==b[:d]
    hierarchy=[sum(parent(routed(x),x['gold'],d) for x in leftovers) for d in (1,2)]
    return dict(rows=len(n), N_total=total_n, N_unmapped=total_n-len(n),
      K2_total=total_k, K2_unmapped=total_k-len(k),groups=len({x['group'] for x in n}),p0=a,p1=b,
      h4a=bool(b['wilson95'] and b['wilson95'][0]>=.90),h4b=h4b,h4b_pass=h4b['ci95'][0]>0,
      accuracy_correct_counts=ok,h1_descriptive=p1,h2_descriptive=p2,h2_helium_avoided=avoid,
      marginal_p1_selected=len(added),marginal_p1_correct=sum(x['decision']==x['gold'] for x in added),
      agreement_attempts_descriptive=len(checked), incremental_helium_vs_c3_descriptive=extra_helium,
      h2_pass=p2['ci95'][0]>-.01 and avoid/len(n)>=.40,decision_ece_raw=ece(raw),
      decision_ece_isotonic=adjusted,unpublished_n=len(leftovers),
      unpublished_parent1_correct=hierarchy[0],unpublished_parent2_correct=hierarchy[1])
