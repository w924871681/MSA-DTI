"""Frozen input adapters only. Every numerical caller runs on the VM."""
import os,sys,json,time,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs';P=ROOT.parent
R28=P/'r28_20261117';R30=P/'r30_20261117';R33=P/'r33_20261117'
sys.path.insert(0,str(R28/'src'))
import learn28 as source
import numpy as np
CFG=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8-sig'))
BANK=source.BANK;HK=source.HK;CAPS=list(source.CAPS)
LAMBDAS=CFG['grid']['pair_lambda'];choose=source.choose
FAMILIES=['JointPair','IsotropicPair','PairKNNPair','DirectBiasPair','AmplitudeOnly','TargetBlindPair']
SIMPLE_ORDER=['Response','IsotropicPair','PairKNNPair','DirectBiasPair'];FULL_ORDER=SIMPLE_ORDER+['JointPair']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def receipt(p):return dict(path=str(p),sha256=sha(p),bytes=Path(p).stat().st_size)
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    def cv(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,Path):return str(v)
        raise TypeError(type(v).__name__)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=cv,allow_nan=False));os.replace(t,p)
def log(event,**kw):print(json.dumps(dict(event=event,time=time.time(),**kw)),flush=True)
def load_rows(sh,stage):
    rows=source.load_rows(sh,stage)
    for r in rows:r['b']=r['poly'][:,0]+r['poly'][:,1]+r['poly'][:,2]
    return rows
def quality_C(rows):
    assert all(r['stage']=='C' for r in rows);hist=source.c.hist()['C']
    return np.array([[hist[r['slug']][str(m)]['assessment_mse'] for m in BANK] for r in rows])
def legal(h):return [np.asarray(v,dtype=int) for v in source.prev.old.legal(h)]
def constants(q,rows):return source.constants(q,rows,rows[0]['case']['H'])
def anchor(b,h,bi):return BANK.index(choose(b,h,CAPS[bi]))
def key(ids):return '_'.join(map(str,sorted(ids)))
