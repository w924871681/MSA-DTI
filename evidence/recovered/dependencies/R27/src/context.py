"""Import frozen R26 code read-only; every R27 write stays in its own directory."""
import os,sys,json,time,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs';P=ROOT.parent
R26=P/'r26_20261117';R24=P/'r24_20261116'
sys.path.insert(0,str(R26/'src'))
import run as old
np=old.np;torch=old.torch;u=old.u;base=old.base;c=old.c
DEV=old.DEV;BANK=old.BANK;HK=old.HK;CAPS=old.CAPS;BO=old.BO
CFG=json.loads((ROOT/'protocol.json').read_text())
read=old.read;load=old.load;sha=old.sha;choose=old.choose

def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(q,p)

def log(event,**kw):print(json.dumps(dict(event=event,time=time.time(),**kw)),flush=True)

def source_receipt(p):
    p=Path(p);return dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)

def prepare(sh,stage):
    cas,rows=old.prepare(sh,stage)
    zs=[np.load(R26/'outputs/decomposition'/f'{stage}_{sh}_{s}.npz') for s in range(3)]
    recs=read(R24/'outputs'/f'quality_receipts_{stage}_{sh}.json')
    lookup={(v['slug'],v['arch']):v for v in recs}
    return cas,rows,zs,lookup
