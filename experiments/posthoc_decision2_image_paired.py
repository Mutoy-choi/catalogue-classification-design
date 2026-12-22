"""Post-hoc aggregate of the frozen 200 item Decision 2 paired experiment.
Reads local-only predictions and pseudo-reference, never sends or writes individual rows.
"""
import argparse,collections,hashlib,json,math,random
from pathlib import Path
from statistics import NormalDist,median

ROUTE=.65
PUBLISH=.9505365010820377
SEED=20261222
BOOT=2000
RATE=.10
WEIGHTS=(721/116,362/58,163/26)
C1_UNIT_EST=.00226032 # existing plan proxy, not a new measured request
PIN='bbc174d66f3d3354976460029140f1b9db3dcfa16940fb6938feb0d14cdb3ed9'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def need(x,msg):
 if not x:raise ValueError(msg)
def ratio(k,n):return k/n if n else None
def wilson(k,n):
 if not n:return None
 z=NormalDist().inv_cdf(.975);p=k/n;d=1+z*z/n
 m=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return [max(0.,m-h),min(1.,m+h)]
def bootstrap(rows,a,b,field):
 groups=collections.defaultdict(lambda:[0,0]);fix=reg=0
 for r in rows:
  d=r[a][field]-r[b][field];fix+=d==1;reg+=d==-1
  groups[r['group']][0]+=1;groups[r['group']][1]+=d
 v=[groups[k] for k in sorted(groups)];rng=random.Random(SEED);draw=[]
 for _ in range(BOOT):
  x=[rng.choice(v) for _ in v];draw.append(sum(r[1] for r in x)/sum(r[0] for r in x))
 draw.sort()
 return {'delta':(fix-reg)/len(rows),'gained':fix,'lost':reg,'group_bootstrap_95':[draw[50],draw[1949]],'n':len(rows)}
def stats(rows,arm):
 r=[x[arm] for x in rows];n=len(r);w=sum(z['weight'] for z in rows)
 o={'n':n,'answered':sum(x['pred'] is not None for x in r),'abstained_or_failed':sum(x['pred'] is None for x in r),'fallback_n':sum(x['fallback'] for x in r),'decision_calls':sum(x['decision_calls'] for x in r),'image_calls':sum(x['image_calls'] for x in r),'decision_cost_usd':sum(x['cost'] for x in r)}
 for k in ['seller','strict','acceptable']:
  count=sum(x[k] for x in r);o[k]={'count':count,'rate':ratio(count,n),'wilson95':wilson(count,n),'weighted_rate':sum(z['weight']*z[arm][k] for z in rows)/w}
 sel=[x for x in r if x['published']];o['publish']={'n':len(sel),'coverage':ratio(len(sel),n)}
 for k in ['seller','strict','acceptable']:
  kn=sum(x[k] for x in sel);o['publish'][k]={'count':kn,'rate':ratio(kn,len(sel)),'wilson95':wilson(kn,len(sel))}
 o['hypothetical_cost_with_reused_C1_unit_proxy_usd']=o['decision_cost_usd']+o['fallback_n']*C1_UNIT_EST
 o['hypothetical_cost_scaled_5m_usd']=o['hypothetical_cost_with_reused_C1_unit_proxy_usd']/n*5000000
 return o
def run(local):
 p=local/'gold200_decision_image_paired_20261222'
 receipt=read(p/'receipt.private.json')
 need(receipt.get('complete') is True and receipt.get('settled_predictions')==400 and receipt.get('held_usd')==0,'incomplete run; no full cohort scores')
 raw=(p/'blind_inputs.private.json').read_bytes();need(hashlib.sha256(raw).hexdigest()==PIN,'blind input mismatch')
 inp={r['case']:r for r in json.loads(raw)};need(len(inp)==200,'input size')
 pred=lines(p/'predictions.private.jsonl');need(len(pred)==400,'prediction count')
 predmap={(r['case'],r['mode']):r for r in pred};need(set(predmap)=={(k,m) for k in inp for m in ['text','image']},'incomplete or duplicate pairs')
 d=read(local/'gold200_stage3_inputs.private.json');taxonomy=d['taxonomy'];ids={k:i for i,k in enumerate(taxonomy)}
 rows={x['case']:x for x in d['rows']};g={r[0]:r for r in read(local/'gold200_author_review_decoded.private.json')['rows']}
 need(set(inp)==set(rows)==set(g),'frozen roster mismatch')
 res=[];tokens=collections.defaultdict(list);imtok=[]
 for case,q in inp.items():
  x=rows[case];y=g[case];c=x['cands'];criteria=q['questions']['leaf']['criteria']
  need(list(criteria.values())[:20]==c and q['idx']==x['idx'] and q['group']==x['group'],'candidate/identity mismatch')
  st=0 if x['pred']['C1v2']==x['pred']['seller'] else 1 if x['pred']['seller'] in c else 2
  weight=WEIGHTS[st]
  def arm(path,score=None,cost=0.,fallback=False,ncalls=0,nimages=0):
   return dict(pred=path,score=score,published=path is not None and score is not None and score>=PUBLISH,
    seller=int(path is not None and path==x['pred']['seller']),strict=int(path is not None and ids[path]==y[1]),
    acceptable=int(path is not None and ids[path] in y[2]),cost=cost,fallback=fallback,decision_calls=ncalls,image_calls=nimages)
  z={'group':x['group'],'weight':weight}
  a={}
  for mode in ['text','image']:
   r=predmap[(case,mode)];code=r['choice'];score=r['score']
   need(r['status'] in ('ok','abstain','parse_error'),'unexpected status')
   path=criteria.get(code) if r['status']=='ok' else None
   need(path is None or path in c,'invalid code')
   need(type(r['input_tokens'])==int and math.isclose(r['cost_micro'],r['input_tokens']*RATE),'cost mismatch')
   tokens[mode].append(r['input_tokens'])
   if mode=='image':
    m=r.get('input_tokens_by_modality') or []
    imtok.extend([v['tokens'] for v in m if v['modality']=='image' and isinstance(v['tokens'],int)])
   a[mode]=arm(path,score if path is not None else None,r['cost_micro']/1e6,False,1,int(mode=='image'))
   z['Decision_'+mode]=a[mode]
  def can(v):return v['pred'] is not None and v['score'] is not None and v['score']>=ROUTE
  h=x['pred']['C1v2']
  for mode in ('text','image'):
   v=a[mode]; z['Cascade_'+mode]=v if can(v) else arm(h,None,v['cost'],True,1,int(mode=='image'))
  t,i=a['text'],a['image']
  if can(t):z['Cascade_text_then_image']=t
  elif can(i):z['Cascade_text_then_image']=arm(i['pred'],i['score'],t['cost']+i['cost'],False,2,1)
  else:z['Cascade_text_then_image']=arm(h,None,t['cost']+i['cost'],True,2,1)
  res.append(z)
 names=['Decision_text','Decision_image','Cascade_text','Cascade_image','Cascade_text_then_image']
 metrics={a:stats(res,a) for a in names}
 cost=metrics['Decision_text']['decision_cost_usd']+metrics['Decision_image']['decision_cost_usd']
 need(math.isclose(cost,receipt['usd_est'],abs_tol=1e-9),'run metering mismatch')
 compares={}
 for a,b in [('Decision_image','Decision_text'),('Cascade_image','Cascade_text'),('Cascade_text_then_image','Cascade_text')]:
  compares[a+'_minus_'+b]={k:bootstrap(res,a,b,k) for k in ['seller','strict','acceptable']}
 return {'reference_provenance':'Gemini Helium-produced image/web reference; agreement, not human truth. Seller labels also noisy. F unchanged.',
  'scope':'Post-hoc paired 200; threshold frozen from prior K text condition, not calibrated for image. Offline cascade uses original C1v2 answer only when route gate fails, no new Helium calls. Same-family/pooling bias.',
  'n':len(res),'n_groups':len({r['group'] for r in res}),'bootstrap_seed':SEED,'bootstrap_draws':BOOT,'route_min':ROUTE,'publish_min':PUBLISH,
  'metrics':metrics,'paired':compares,'metering':receipt,'tokens':{k:{'mean':sum(v)/len(v),'median':median(v),'min':min(v),'max':max(v)} for k,v in {**tokens,'image_only':imtok}.items() if v},'C1_fallback_unit_usd_plan_proxy':C1_UNIT_EST}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--local',type=Path,default=Path(__file__).parent/'local');a=ap.parse_args()
 print(json.dumps(run(a.local),indent=2,ensure_ascii=True,allow_nan=False))
if __name__=='__main__':main()
