"""Recalculate S5 paired replay from the per-deployment audit table. Requires NumPy 2.2.6."""
import csv
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
with (here/'policy_events.csv').open(newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
assert len(rows)==720
assert len({(r['center'],r['H'],r['K'],r['budget']) for r in rows})==720
for r in rows:
    for method in ['history','short']:
        score=float(r[method+'_mse'])/float(r['normscale'])
        r[method]=score
    r['preset']=r['history'] if r['H']=='1' else r['short']
    r['reverse']=r['short'] if r['H']=='1' else r['history']
for h in ['1','4','pooled']:
    sub=[r for r in rows if r['H']==h or h=='pooled']
    print(h, {k:round(float(np.mean([r[k] for r in sub])),7) for k in ['history','short','preset','reverse']})
for arm in ['history','short']:
    rng=np.random.default_rng(20261123)
    estimates=[];means=[]
    for stage in ['E','azure']:
        ids=sorted(set(r['center'] for r in rows if r['stage']==stage))
        a=np.array([[np.mean([r[k] for r in rows if r['center']==i])for k in ['preset',arm]]for i in ids])
        assert a.shape==(30,2)
        estimates.append(a[rng.integers(30,size=(4000,30))].mean(1))
        means.append(a.mean(0))
    p,q=np.mean(means,0)
    a,b=np.mean(estimates,0).T
    stats=np.r_[100*(1-p/q),np.percentile(100*(1-a/b),[2.5,97.5])].round(2)
    assert np.array_equal(stats,[.32,.01,.68] if arm=='history' else [.91,-.22,2.04])
    print('Risk reduction (%) vs',arm,'and 95% interval',stats)
