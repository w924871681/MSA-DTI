"""Package-relative readers for the original nested calibration implementation."""
from common import *
from functools import lru_cache
from itertools import product
FULL_OUT=OUT
ROOT=FULL_OUT/'calibration'
OUT=ROOT/'outputs'
CFG=read(Path(__file__).with_name('calibration_protocol.json'))
BANK=FROZEN['candidate_bank'];HK=[(1,10),(1,20),(4,10),(4,20)];CAPS=['tight','medium','loose']
LAMBDAS=CFG['grid']['pair_lambda']
FAMILIES=['JointPair','IsotropicPair','PairKNNPair','DirectBiasPair','AmplitudeOnly','TargetBlindPair']
SIMPLE_ORDER=['Response','IsotropicPair','PairKNNPair','DirectBiasPair'];FULL_ORDER=SIMPLE_ORDER+['JointPair']
sha=file_hash
def receipt(p):return dict(path=str(p),sha256=sha(p),bytes=Path(p).stat().st_size)
def log(event,**kw):print(json.dumps(dict(event=event,time=time.time(),**kw)),flush=True)
def key(ids):return '_'.join(map(str,sorted(ids)))
def choose(v,h,budget):
    cap=FROZEN['deployment_budgets'][budget]
    ids=[i for i in BANK if PROFILE[h,i][0]<=cap['max_parameters'] and PROFILE[h,i][1]<=cap['max_operations']]
    return min(ids,key=lambda i:(float(v[BANK.index(i)]),*PROFILE[h,i],i))
def legal(h):
    return [np.asarray([j for j,i in enumerate(BANK) if PROFILE[h,i][0]<=FROZEN['deployment_budgets'][b]['max_parameters'] and PROFILE[h,i][1]<=FROZEN['deployment_budgets'][b]['max_operations']],dtype=int) for b in CAPS]
def anchor(b,h,bi):return BANK.index(choose(b,h,CAPS[bi]))
def load_rows(sh,stage):
    result=[]
    for ca in cases(stage):
        if (ca['H'],ca['K'])!=HK[sh]:continue
        p=FULL_OUT/'responses'/stage/ca['slug']
        assert (p/'complete.json').exists()
        with np.load(p/'prefix_features.npz') as z:
            row={k:z[k].copy() for k in ('x','poly','qpoly','qold','scale','feat')}
        row.update(slug=ca['slug'],VM=ca['VM'],case=ca,stage=stage,receipt=receipt(p/'prefix_features.npz'))
        row['b']=row['poly'][:,0]+row['poly'][:,1]+row['poly'][:,2]
        result.append(row)
    return result
def quality_C(rows):
    assert all(r['stage']=='C' for r in rows)
    result=[]
    for r in rows:
        d=read(FULL_OUT/'responses/C'/r['slug']/'complete.json')
        assert [v['arch'] for v in d['records']]==BANK
        result.append([v['assessment_mse'] for v in d['records']])
    return np.asarray(result)
def constants(q,rows):
    h=rows[0]['case']['H']
    ids=np.array([[BANK.index(choose(r['qold'],h,b)) for b in CAPS] for r in rows])
    return np.maximum(1e-8,np.take_along_axis(q,ids,1).mean(0))
