import os,sys,json,time,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs';P=ROOT.parent
R28=P/'r28_20261117';R29=P/'r29_20261117'
sys.path.insert(0,str(R28/'src'))
import learn28 as old
np=old.np;torch=old.torch;BANK=old.BANK;HK=old.HK;CAPS=old.CAPS;DEV=old.DEV
choose=old.choose;read=old.read;sha=old.sha
CFG=read(ROOT/'protocol.json');torch.set_num_threads(1)
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    def cv(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,Path):return str(v)
        raise TypeError(type(v).__name__)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False,default=cv),encoding='utf-8');os.replace(tmp,p)
def log(event,**kw):print(json.dumps(dict(event=event,time=time.time(),**kw)),flush=True)
def receipt(p):return dict(path=str(p),sha256=sha(p),bytes=Path(p).stat().st_size)
def load_data(sh,stage):
    rows=old.load_rows(sh,stage)
    for r in rows:r['dR']=r['poly'][:,0]+r['poly'][:,1]+r['poly'][:,2]
    return rows
def quality(sh,stage,rows):
    assert stage in ['C','D'],'Training interface forbids target outcome reads'
    hist=old.c.hist()[stage]
    return np.asarray([[hist[r['slug']][str(i)]['assessment_mse'] for i in BANK] for r in rows])
def legal(h):return [np.asarray(x,dtype=int) for x in old.prev.old.legal(h)]
def norm(rows):
    x=np.stack([r['x'] for r in rows]);return x.mean((0,1)),np.maximum(x.std((0,1)),1e-8)
def constants(y,rows,h):return old.constants(y,rows,h)
def actual(scores,y,h,cs):
    ix=np.asarray([[BANK.index(choose(scores[t,bi],h,b)) for bi,b in enumerate(CAPS)] for t in range(len(scores))])
    return dict(risk=float(np.mean(np.take_along_axis(y,ix,axis=1)/np.asarray(cs))),indices=ix.tolist())
def load_checkpoint(path):
    path=Path(path).resolve();assert path.is_relative_to((OUT/'fits').resolve())
    meta=read(path.with_suffix('.json'));assert sha(path)==meta['checkpoint_sha256']
    return torch.load(path,map_location='cpu',weights_only=False)
class Data:
    def __init__(self,rows,mu,sd):
        self.rows=rows;self.vm=np.asarray([str(r['VM']) for r in rows]);self.h=rows[0]['case']['H']
        self.x=torch.as_tensor(np.clip((np.stack([r['x'] for r in rows])-mu)/sd,-5,5),dtype=torch.float64,device=DEV)
        self.b=torch.as_tensor(np.stack([r['dR'] for r in rows]),dtype=torch.float64,device=DEV)
        bn=self.b.detach().cpu().numpy()
        self.anchors={bi:torch.as_tensor([BANK.index(choose(s,self.h,budget)) for s in bn],device=DEV) for bi,budget in enumerate(CAPS)}
def softcost(s,q,ids,c,tau):
    r=(q[:,ids]-q[:,ids].min(1,keepdim=True).values)/c
    return ((-s[:,ids]/(tau*c)).softmax(1)*r).sum(1).mean()

