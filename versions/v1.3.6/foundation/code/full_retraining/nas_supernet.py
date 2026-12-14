"""Family-wise width/depth/kernel-sharing over the native 66 temporal networks.

Every subnet is exactly a native model. GRU gates are sliced separately; MLP
depth changes retain a common output head; kernel changes use centered crops.
These are search-space adaptations, not proposed new algorithm contributions.
"""
from nas_runtime import *
from collections import OrderedDict
class Supernet(torch.nn.Module):
    def __init__(self,h,seed=20261115):
        super().__init__();self.h=h;self.templates={};self.maximum={};self.params=torch.nn.ParameterDict()
        for fam in ['MLP','TCN','GRU']:
            ids=[i for i,a in enumerate(ARCH) if a.family==fam]
            i=max(ids,key=lambda j:(b.u.profile_arch(ARCH[j],96,25,h)[0],j));self.maximum[fam]=i
            m=b.u.build(i,h,None,seed+i)
            for name,p in m.named_parameters():self.params[self.key(fam,name)]=torch.nn.Parameter(p.detach().clone())
    @staticmethod
    def key(fam,name):return fam+'___'+name.replace('.','__')
    def template(self,i):
        if i not in self.templates:self.templates[i]=b.u.build(i,self.h,None,9123+i)
        return self.templates[i]
    def weights(self,i,p=None):
        p=self.params if p is None else p;spec=ARCH[i];fam=spec.family;hp=spec.hparams;mx=ARCH[self.maximum[fam]];out={}
        small=self.template(i);large=self.template(self.maximum[fam]);srcnames=list(dict(large.named_parameters()))
        for name,t in small.named_parameters():
            src=name
            if fam=='MLP':
                # Align by semantic linear-layer position, not dropout-dependent module index.
                linears=[n for n,q in small.named_modules() if isinstance(q,torch.nn.Linear)]
                large_linears=[n for n,q in large.named_modules() if isinstance(q,torch.nn.Linear)]
                owner,suffix=name.rsplit('.',1);position=linears.index(owner)
                src=(large_linears[-1] if position==len(linears)-1 else large_linears[position])+'.'+suffix
            v=p[self.key(fam,src)]
            if fam=='GRU' and name.startswith('rnn.'):
                width=int(hp['hidden_dim']);maximum=int(mx.hparams['hidden_dim'])
                rows=torch.cat([torch.arange(g*maximum,g*maximum+width,device=v.device) for g in range(3)])
                v=v.index_select(0,rows)
                if v.ndim==2:v=v[:,:t.shape[1]]
            else:
                sl=[slice(0,n) for n in t.shape]
                if fam=='TCN' and v.ndim==3 and t.shape[-1]!=v.shape[-1]:
                    start=(v.shape[-1]-t.shape[-1])//2;sl[-1]=slice(start,start+t.shape[-1])
                v=v[tuple(sl)]
            out[name]=v.contiguous()
        return out
    def forward_one(self,x,i,p=None,train=True):
        m=self.template(i);m.train(train)
        return functional_call(m,self.weights(i,p),(x,))
    def forward_mix(self,x,alpha,p=None,ids=BANK,train=True):
        probs=alpha.softmax(0);out=None
        for j,i in enumerate(ids):
            term=probs[j]*self.forward_one(x,i,p,train)
            out=term if out is None else out+term
        return out
    def extract(self,i):return {k:v.detach().cpu().clone() for k,v in self.weights(i).items()}

def inner(sn,x,y,ids,steps=5,alpha=None):
    p={k:v.detach().clone().requires_grad_() for k,v in sn.params.items()}
    a=None if alpha is None else alpha.detach().clone().requires_grad_()
    for _ in range(steps):
        z=sn.forward_one(x,ids[0],p) if a is None else sn.forward_mix(x,a,p,ids)
        loss=(z-y).square().mean();values=list(p.values())+([] if a is None else [a])
        gg=torch.autograd.grad(loss,values,allow_unused=True)
        # First-order approximation, as in the released T-NAS implementation.
        gp=gg[:len(p)];norm=torch.sqrt(sum(g.square().sum() for g in gp if g is not None)).clamp_min(1)
        p={k:(v if g is None else v-.01*g/norm).detach().requires_grad_() for (k,v),g in zip(p.items(),gp)}
        if a is not None:a=(a-.003*gg[-1]).detach().requires_grad_()
    return p,a
