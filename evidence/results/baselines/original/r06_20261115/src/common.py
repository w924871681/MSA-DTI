"""R06 VM-only numerical code; previous rounds and native inputs are read-only."""
import os,sys,json,time,hashlib,importlib.util
from pathlib import Path
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1];O=R/'outputs';BASE=R.parent
PRE=BASE/'r02_20261115';P4=BASE/'r04_20261115';P5=BASE/'r05_20261115'
sys.path[:0]=[str(P4/'deps'),str(PRE/'src')]
s=importlib.util.spec_from_file_location('r02worker',PRE/'src/worker.py')
b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
import torch,numpy as np
from torch.func import functional_call
DEV=b.DEV;BANK=b.BANK;ARCH=b.u.ARCH;write=b.write;read=b.read;log=b.log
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
def old_state(stage,c,i):
    for root in [b.BO,PRE/'outputs',P4/'outputs',P5/'outputs']:
        p=root/'adapted'/stage/c['slug']/f'A{i}.pt'
        if p.exists():return p
    return O/'adapted'/stage/c['slug']/f'A{i}.pt'
