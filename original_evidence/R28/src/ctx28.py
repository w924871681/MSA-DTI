import os,sys,json,time,hashlib,importlib.util
from pathlib import Path
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs';P=ROOT.parent
sys.path.insert(0,str(P/'r27_20261117/src'))
import context as prev
from directional import directions,jvp_many
sys.path.insert(0,str(ROOT/'src'))
np=prev.np;torch=prev.torch;DEV=prev.DEV;c=prev.c;u=prev.u;base=prev.base
BANK=prev.BANK;HK=prev.HK;CAPS=prev.CAPS;BO=prev.BO
read=prev.read;sha=prev.sha;load=prev.load;choose=prev.choose
CFG=read(ROOT/'protocol.json')
R25=P/'r25_20261117';R26=P/'r26_20261117';R27=P/'r27_20261117';R24=P/'r24_20261116'
torch.set_num_threads(1)

def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');os.replace(q,p)

def receipt(p):return dict(path=str(p),sha256=sha(p),bytes=Path(p).stat().st_size)
def log(event,**kw):print(json.dumps(dict(event=event,time=time.time(),**kw)),flush=True)
def cases(sh,stage):return [v for v in prev.old.cases(stage) if (v['H'],v['K'])==HK[sh]]
def row(ca,stage):return prev.old.enrich(prev.old.read_cache(stage,ca),ca['H'])
def source_model(ca,i):return u.build(i,ca['H'],c.state(ca['H'],i),ca['seed'])
def prefix_path(stage,ca):return (BO if stage in ['E','azure'] else base.OLD/'inputs')/'prefixes'/stage/(ca['slug']+'.bin')
def save_npz(p,**arrays):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    with p.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**arrays)
    os.replace(p.with_suffix('.tmp'),p)

