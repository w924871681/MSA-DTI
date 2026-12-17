"""Fresh-input compatibility surface for the original T-NAS/H-Meta-NAS/LEAD code."""
from common import *
from types import SimpleNamespace
from torch.func import functional_call
import zipfile
BASE=OUT
R=BASE/'baselines/nas';O=R/'outputs';O.mkdir(parents=True,exist_ok=True)
I=BASE/'baselines/inputs'
BANK=FROZEN['candidate_bank'];ARCH=rt.ARCH
CAPS={k:(v['max_parameters'],v['max_operations']) for k,v in FROZEN['deployment_budgets'].items()}
NORM=read(CODE/'protocol/E/normalization.json');HK=[(1,10),(1,20),(4,10),(4,20)]
def log(event,**kw):print(json.dumps(dict(event=event,time=time.time(),**kw)),flush=True)
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def source(h,i):return source_model(dict(H=h,seed=20261115),i)
def quality(stage,c):
    assert stage in ('C','D')
    return np.asarray([r['assessment_mse'] for r in read(BASE/'responses'/stage/c['slug']/'complete.json')['records']])
def seal(path,value):
    write(path,value);write(Path(path).with_suffix('.sha256.json'),dict(sha256=file_hash(path)))
def ndcg(d,y):
    order=np.argsort(y,kind='stable');rel=np.empty(len(y));rel[order]=np.arange(len(y)-1,-1,-1)/(len(y)-1)
    dc=np.log2(np.arange(2,7));rr=np.argsort(d,kind='stable')[:5]
    return float(((2**rel[rr]-1)/dc).sum()/((2**np.sort(rel)[::-1][:5]-1)/dc).sum())
b=SimpleNamespace(u=rt,DEV=DEV,BANK=BANK,CAPS=CAPS,HK=HK,CODE=CODE,I=I,NORM=NORM,
    cases=cases,prefix=lambda s,c:prefix(s,c)[0],model=source,infer=infer,quality=quality,
    read=read,write=write,log=log,file_hash=file_hash,load=load,ndcg=ndcg,seal=seal)
def prepare_raw():
    records=read(CODE/'native/protocol/source_development.json')['machines']
    dest=I/'source_raw';dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(RAW) as z:
        for rec in records:
            if rec['group']!='source':continue
            data=z.read(rec['member']);assert hashlib.sha256(data).hexdigest()==rec['member_sha256']
            p=dest/Path(rec['member']).name
            if p.exists():assert p.read_bytes()==data
            else:p.write_bytes(data)


def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');torch.save(obj,q);os.replace(q,p)


def state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}


def feasible(h,tier,ids=range(66)):
    return [i for i in ids if all(a<=v for a,v in zip(b.u.profile_arch(ARCH[i],96,25,h),b.CAPS[tier]))]


def adapt(m,x,y,steps=50,lr=.01):
    m.train();opt=torch.optim.SGD(m.parameters(),lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True);loss=(m(x)-y).square().mean();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    return m


def prepare():
    records=read(b.CODE/'native/protocol/source_development.json')['machines'];out=[]
    for cid,r in enumerate(x for x in records if x['group']=='source'):
        p=b.I/'source_raw'/Path(r['member']).name
        assert b.file_hash(p)==r['member_sha256']
        raw=np.genfromtxt(p,delimiter=';',skip_header=1)
        raw=raw[(raw[:,0]>=r['source_first_seconds'])&(raw[:,0]<r['source_end_exclusive_seconds'])]
        t=raw[:,0].astype(np.int64);v=raw[:,1:]
        for h in [1,4]:
            for k in [10,20]:
                cut=96+h+k-1;si=b.u.data.complete_origins(v[:cut],h)[:k];qi=b.u.data.complete_origins(v[cut:],h)
                xs,ys=b.u.data.windows(t[:cut],v[:cut],b.NORM,h,si)
                xq,yq=b.u.data.windows(t[cut:],v[cut:],b.NORM,h,qi)
                p=O/'source_tasks'/f's{cid}_h{h}_k{k}.npz';p.parent.mkdir(exist_ok=True,parents=True)
                np.savez_compressed(p,Xs=xs,ys=ys,Xq=xq,yq=yq)
                out.append(dict(cid=cid,VM=r['vm_id'],H=h,K=k,raw_sha256=r['member_sha256'],sha256=b.file_hash(p),support=len(xs),query=len(xq)))
    write(O/'source_tasks.json',out)


def tasks(h):
    out={}
    for cid in range(20):
        for k in [10,20]:
            with np.load(O/'source_tasks'/f's{cid}_h{h}_k{k}.npz') as z:
                out[cid,k]=tuple(torch.tensor(z[q],device=DEV) for q in ['Xs','ys','Xq','yq'])
    return out
