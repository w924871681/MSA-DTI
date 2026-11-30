"""R14 shared read-only source access. Import only on the VM."""
import os,sys,json,time,hashlib
from pathlib import Path
from functools import lru_cache
sys.dont_write_bytecode=True
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
R=Path(__file__).resolve().parents[1]; O=R/'outputs'; P=R.parent
sys.path.insert(0,str(P/'r08_20261115/src'))
import importlib.util
sp=importlib.util.spec_from_file_location('r08_common',P/'r08_20261115/src/common.py'); c=importlib.util.module_from_spec(sp);sp.loader.exec_module(c)
np=c.np;torch=c.torch;u=c.u;DEV=c.DEV;BANK=c.BANK;HK=c.HK;CAPS=c.CAPS;BO=c.BO;OLD=c.OLD
CFG=json.loads((R/'protocol.json').read_text());read=c.read;write=c.write;sha=c.file_hash;cases=c.cases
def log(event,**kw):print(json.dumps(dict(time=time.time(),event=event,**kw)),flush=True)
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def seed(s):u.seed(s)
def cachepath(stage,slug):return O/'cache'/stage/(slug+'.npz')
def spec(stage,slug):
    with np.load(OLD/'inputs/specs'/stage/(slug+'.npz')) as z:return {k:z[k] for k in z.files}
def state(h,i):return load(BO/f'weights/H{h}_A{i}.pt')['state_dict']
@lru_cache(maxsize=1)
def hist():return read(BO/'historical_experience.json')
def weights_query(a,h):return np.repeat(a['beta'].astype(np.float64)/h,h)
def extract_groups(model):
    groups={}
    for name,p in model.named_parameters():
        if name.startswith('net.'):key='.'.join(name.split('.')[:2])
        elif name.startswith('blocks.'):key='.'.join(name.split('.')[:2])
        elif name.startswith('rnn.'):key='rnn.'+name.rsplit('_l',1)[-1].split('_')[0]
        else:key=name.split('.')[0]
        groups.setdefault(key,[]).append((name,p))
    assert len(groups)<=5
    return list(groups.items())
def response(Kss,Kqs,rs,a,steps=50):
    """Batched block PSD kernel, exact clipped recurrence in frozen features."""
    ss=torch.einsum('...g,...gij->...ij',a,Kss)
    qs=torch.einsum('...g,...gij->...ij',a,Kqs)
    n=rs.shape[-1];v=torch.zeros_like(rs);clips=[]
    for _ in range(steps):
        q=torch.matmul(ss,v.unsqueeze(-1)).squeeze(-1)-rs
        norm=(2./n)*torch.sqrt(torch.clamp((q*torch.matmul(ss,q.unsqueeze(-1)).squeeze(-1)).sum(-1),min=1e-24))
        clip=torch.clamp(1./(norm+1e-6),max=1.)
        v=v-(.02/n)*clip.unsqueeze(-1)*q;clips.append(clip)
    return torch.matmul(qs,v.unsqueeze(-1)).squeeze(-1),torch.stack(clips,-1)
def scores(rq,delta,w):return ((rq-delta).square()*w).sum(-1)
def choose(v,h,budget):return c.choose(v,h,budget)
def seal(p,x):c.seal(p,x)
def verify(p):c.verify_seal(p)
def read_cache(stage,ca,device=DEV):
    with np.load(cachepath(stage,ca['slug'])) as z:a={k:z[k] for k in z.files}
    return {k:torch.as_tensor(v,device=device,dtype=torch.float64) for k,v in a.items() if v.dtype.kind in 'fiu'}
def features(kss,kqs,kqq,rs,ys,fs,fq,params,mask):
    # NO Q labels; all features pre-adaptation and model IDs excluded.
    g=mask.shape[-1];n=rs.shape[-1];q=kqs.shape[-2]
    tr=np.diagonal(kss,axis1=-2,axis2=-1).mean(-1)
    qtr=kqq.mean(-1)
    ctx=[np.mean(rs),np.std(rs),np.mean(np.abs(rs)),np.max(np.abs(rs)),np.mean(ys),np.std(ys),np.mean(fs),np.std(fs),np.mean(fq),np.std(fq)]
    dep=np.arange(g)/max(1,int(mask.sum())-1)
    return np.column_stack([dep,np.arange(g)==int(mask.sum())-1,np.log1p(params),np.log1p(np.maximum(tr,0)),np.log1p(np.maximum(qtr,0)),np.log1p(np.mean(kqs*kqs,axis=(-2,-1))),* [np.full(g,v) for v in ctx]])
class Calibrator(torch.nn.Module):
    def __init__(self,kind,dim=16):
        super().__init__();self.kind=kind
        self.net=torch.nn.Sequential(torch.nn.Linear(dim,16),torch.nn.Tanh(),torch.nn.Linear(16,1)).double().to(DEV)
        torch.nn.init.zeros_(self.net[-1].weight);torch.nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,mask):
        if self.kind=='Scalar-response':
            z=(x*mask.unsqueeze(-1)).sum(-2)/mask.sum(-1,keepdim=True)
            a=torch.exp(np.log(4)*torch.tanh(self.net(z).squeeze(-1))).unsqueeze(-1)*mask
        else:a=torch.exp(np.log(4)*torch.tanh(self.net(x).squeeze(-1)))*mask
        return a
