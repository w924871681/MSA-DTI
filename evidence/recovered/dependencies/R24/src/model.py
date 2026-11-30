"""Unchanged R21 response/score architectures and geometry; renamed variants only."""
from bootstrap import *

def geometry(row):
    mask=row['mask'];z=torch.zeros_like(mask)
    def f(v):return response(row['kss'],row['kqs'],row['rs'],v.exp()*mask)[0]
    us=[]
    for g in range(mask.shape[-1]):
        v=torch.zeros_like(mask);v[:,g]=mask[:,g]
        _,j=torch.autograd.functional.jvp(f,z,v,create_graph=False,strict=False);us.append(j)
    U=torch.stack(us,-1);e=row['rq']-row['delta0'];w=row['w'];s=row['scale']
    bv=torch.einsum('mqg,mq,mq->mg',U,w,e)/s
    cv=torch.einsum('mqg,mq,mqh->mgh',U,w,U)/s
    feat=torch.cat([row['feat'],torch.asinh(bv)[...,None],torch.asinh(cv)],-1)
    # Local finite differences independently verify the score sensitivity.
    eps=1e-4;v=mask.clone();dp=scores(row['rq'],f(eps*v),w);dm=scores(row['rq'],f(-eps*v),w)
    numeric=(dp-dm)/(2*eps*s);analytic=-2*bv.sum(-1)
    rel=float(((numeric-analytic).abs()/(1+numeric.abs()+analytic.abs())).max())
    assert rel<2e-4,('direction derivative mismatch',rel)
    return feat.detach(),dict(relative_error=rel,b=bv.cpu().tolist(),C=cv.cpu().tolist())

class Net(torch.nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        dim=22 if kind.startswith('Response') else 5*22+5+2
        self.net=torch.nn.Sequential(torch.nn.Linear(dim,16),torch.nn.Tanh(),torch.nn.Linear(16,1)).double().to(DEV)
        torch.nn.init.zeros_(self.net[-1].weight);torch.nn.init.zeros_(self.net[-1].bias)
    def forward(self,b,mu,sd):
        x=((b['feature21']-mu)/sd).clamp(-5,5)
        if self.kind.endswith('old'):x=x.clone();x[...,16:]=0
        x=x*b['mask'][...,None]
        if self.kind.startswith('Response'):
            a=(np.log(4)*torch.tanh(self.net(x).squeeze(-1))).exp()*b['mask']
            de,_=response(b['kss'],b['kqs'],b['rs'],a)
            return scores(b['rq'],de,b['w']),de,a
        x=torch.cat([x.flatten(-2),b['mask'],torch.log1p(b['pre_q'])[...,None],torch.log1p(b['d0'])[...,None]],-1)
        v=self.net(x).squeeze(-1);return b['d0']+b['scale'][:,None]*v,None,v

def pack21(rows):
    b=pack(rows);b['feature21']=torch.stack([r['feature21'] for r in rows]);return b

def norm(rows):
    x=torch.cat([r['feature21'][r['mask'].bool()] for r in rows]);return x.mean(0),x.std(0,unbiased=False).clamp_min(1e-4)

def predict(net,rows,mu,sd):
    ans=[];net.eval()
    with torch.no_grad():
        for j in range(0,len(rows),4):ans.append(net(pack21(rows[j:j+4]),mu,sd)[0].cpu().numpy())
    return np.concatenate(ans)
