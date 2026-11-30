"""Read-only R16 functions. All new outputs belong to R22."""
import os,sys,json,time,hashlib,importlib.util
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs';P=ROOT.parent
sys.path.insert(0,str(P/'r20_20261116/src'))
spec=importlib.util.spec_from_file_location('r20_readonly_bootstrap',P/'r20_20261116/src/bootstrap.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
c=old.c;t=old.t;np=old.np;torch=old.torch;DEV=c.DEV
BANK=c.BANK;HK=c.HK;CAPS=c.CAPS;BO=c.BO;u=c.u
cases=c.cases;state=c.state;hist=c.hist;load=c.load;choose=c.choose
read_cache=c.read_cache;enrich=t.enrich;pack=t.pack;response=c.response;scores=c.scores
CFG=json.loads((ROOT/'protocol.json').read_text(encoding='utf8'))
O=OUT;R=ROOT;base=old.base;seed=c.seed
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(q,p)
def log(event,**kw):print(json.dumps(dict(event=event,time=time.time(),**kw)),flush=True)
def seal(p,x):write(p,x);write(Path(p).with_suffix('.sha256.json'),dict(sha256=sha(p)))
def verify(p):assert sha(p)==read(Path(p).with_suffix('.sha256.json'))['sha256']
def legal(h):return [np.array([BANK.index(i) for i in c.c.feasible(h,b)],dtype=int) for b in CAPS]
def quality(d,y,rows,h):
    ix=np.array([[BANK.index(choose(s,h,b)) for b in CAPS] for s in d]);oracle=np.array([[BANK.index(choose(v,h,b)) for b in CAPS] for v in y])
    q=np.take_along_axis(y,ix,axis=1);s=np.array([float(r['scale']) for r in rows])
    return dict(risk=float((q/s[:,None]).mean()),quality=float(q.mean()),hits=int((ix==oracle).sum()),choices=ix.tolist(),per_task_risk=(q/s[:,None]).mean(1).tolist(),ndcg=float(np.mean([c.c.ndcg(a,b) for a,b in zip(d,y)])))
