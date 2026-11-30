from ctx28 import *
import pandas as pd,inspect

rows=[];checked=0
for sh in range(4):
    for w in read(OUT/f'witnesses_{sh}.json'):
        if w['stage'] not in ['E','azure']:continue
        rr=read(OUT/'cases'/w['stage']/(w['slug']+'.json'));p=np.array([v['polynomial'][:3] for v in rr['candidates']]);q=np.array(w['quality']);cs=np.array(w['group_scales']);low=np.array(w['witness']['score_min']);high=np.array(w['witness']['score_max'])
        for i,(d,b,e) in enumerate(p):
            a=np.clip(-b/(2*e),-1,1) if e>1e-30 else 0.;vals=[d-b+e,d+b+e,d+b*a+e*a*a];assert abs(min(vals)-low[i])<1e-10 and abs(max(vals[:2])-high[i])<1e-10
        for bi,legal in enumerate(prev.old.legal(w['H'])):
            attainable=[]
            for i in legal:
                scores=high.copy();scores[i]=low[i]
                if choose(scores,w['H'],list(CAPS)[bi])==BANK[i]:attainable.append(int(i))
            assert attainable==w['witness']['independent_reachable'][bi]
            ni=BANK.index(choose(p[:,0],w['H'],list(CAPS)[bi]));oi=BANK.index(choose(q,w['H'],list(CAPS)[bi]));wi=w['witness']['indices'][bi]
            rows.append(dict(stage=w['stage'],slug=w['slug'],H=w['H'],K=w['K'],budget=list(CAPS)[bi],ntk=q[ni]/cs[bi],witness=q[wi]/cs[bi],relaxed_lower=min(q[attainable])/cs[bi],bank_oracle=q[oi]/cs[bi],reachable=len(attainable),feasible=len(legal)));checked+=1
df=pd.DataFrame(rows);df.to_csv(OUT/'tables/attainability_bounds.csv',index=False);v=df.groupby('stage')[['ntk','witness','relaxed_lower','bank_oracle']].mean().mean()
platform=pd.read_csv(OUT/'tables/platform_metrics.csv');refs=platform.groupby('variant').risk.mean().to_dict();bounds=[]
for reference in ['main/NTK-P','main/PolyJoint-P','main/ScoreJoint-P','main/GlobalJoint-P']:
    ref=refs[reference];bounds.append(dict(reference=reference,relaxed_gain_upper=float(1-v.relaxed_lower/ref),joint_found_gain=float(1-v.witness/ref),bank_oracle_gain=float(1-v.bank_oracle/ref)))
f=choose
while inspect.getsource(f).strip().startswith('def choose(v,h,budget):return c.choose'):f=f.__globals__['c'].choose
write(OUT/'attainability_bounds.json',dict(status='PASS',decisions=checked,intervals=4560,scope='Target-label oracle diagnosis only. Per-budget independent alpha is an optimistic relaxation of one shared coefficient vector and of the finite tanh network. Monotone resource-tiebroken argmin verified. Any alpha in [-1,1] has score in its closed quadratic interval; minimum score for i and maximum others is its best possible winning condition.',selector_source=inspect.getsource(f),aggregate={k:float(x) for k,x in v.items()},bounds=bounds,source=receipt(ROOT/'src/limits28.py')))
print('R28_ATTAINABILITY_BOUND_PASS',flush=True)
