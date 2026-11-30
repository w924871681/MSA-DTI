from audit_learning28 import numpy_score
from learn28 import load_rows,constants
from ctx28 import *
import argparse,pandas as pd


def run(sh):
    tic=time.time();w={(x['stage'],x['slug']):x for x in read(OUT/f'witnesses_{sh}.json')};rows={s:load_rows(sh,s) for s in ['E','azure']};yy={s:np.array([w[s,r['slug']]['quality'] for r in rows[s]]) for s in rows};cs={s:constants(yy[s],rows[s],HK[sh][0]) for s in rows};data={s:{key:np.array([r[key] for r in rows[s]]) for key in ['x','poly','qpoly','scale']} for s in rows};out=[]
    for rec in read(OUT/f'training_{sh}.json'):
        states=load(rec['all_states']);best=rec['best_epoch']
        for ep,state in enumerate(states):
            for stage in rows:
                d=numpy_score(state,rec['kind'],**data[stage]);ix=np.array([[BANK.index(choose(v,HK[sh][0],b)) for b in CAPS] for v in d]);q=np.take_along_axis(yy[stage],ix,1)
                out.append(dict(shard=sh,method=rec['kind'],seed=rec['seed'],epoch=ep,selected=ep==best,stage=stage,risk=float((q/cs[stage][None,:]).mean()),MSE=float(q.mean()),D_risk=rec['trace'][ep]['D']['risk'],C_risk=rec['trace'][ep]['C']['risk']))
    pd.DataFrame(out).to_csv(OUT/'tables'/f'target_trajectories_{sh}.csv',index=False);write(OUT/f'trajectory_{sh}.json',dict(status='PASS',rows=len(out),seconds=time.time()-tic,scope='post-selection target-label diagnosis; no target checkpoint selection used in main methods'));print('R28_TRAJECTORY_PASS',sh,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--shard',type=int,required=True);run(a.parse_args().shard)
