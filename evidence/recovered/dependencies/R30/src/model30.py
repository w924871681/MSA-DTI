from common30 import *
def context(query,mem,qmem,bi,c,indices=None):
    ii=np.arange(len(query.rows)) if indices is None else np.asarray(indices)
    x=query.x[ii];b=query.b[ii];a=query.anchors[bi][ii];n=len(ii)
    allowed=torch.as_tensor(query.vm[ii,None]!=mem.vm[None,:],device=DEV)
    assert allowed.any(1).all()
    xa=x[torch.arange(n,device=DEV),a][:,None];ba=b.gather(1,a[:,None])
    uq=torch.cat(((x+xa)/2,x-xa,(b-ba)[:,:,None]/c),-1)
    hx=mem.x[None].expand(n,-1,-1,-1)
    hxa=mem.x[:,a,:].permute(1,0,2)[:,:,None,:]
    hb=mem.b[None].expand(n,-1,-1)
    hba=mem.b[:,a].T[:,:,None]
    uh=torch.cat(((hx+hxa)/2,hx-hxa,(hb-hba)[:,:,:,None]/c),-1)
    e=qmem-mem.b
    delta=e[None]-e[:,a].T[:,:,None]
    return dict(ii=ii,x=x,b=b,a=a,allowed=allowed,uq=uq,uh=uh,delta=delta,e=e)
class Model(torch.nn.Module):
    def __init__(self,kind,amplitude):
        super().__init__();self.kind=kind;self.amplitude=float(amplitude)
        if kind=='PairDirect':
            self.net=torch.nn.Sequential(torch.nn.Linear(35,16),torch.nn.Tanh(),torch.nn.Linear(16,1)).double().to(DEV)
            torch.nn.init.zeros_(self.net[-1].weight);torch.nn.init.zeros_(self.net[-1].bias)
        else:self.encoder=torch.nn.Sequential(torch.nn.Linear(35,16),torch.nn.Tanh(),torch.nn.Linear(16,8),torch.nn.Tanh()).double().to(DEV)
    def forward(self,query,mem,qmem,bi,c,indices=None,override=None,perm=None):
        d=context(query,mem,qmem,bi,c,indices);b=d['b'];ids=legal(query.h)[bi]
        if self.kind=='PairDirect':
            v=self.net(d['uq']).squeeze(-1);v=v-v.gather(1,d['a'][:,None])
            corr=c*v;d.update(correction=corr,weights=None)
        else:
            if self.kind=='PairBias':
                tq=self.encoder(d['uq']);th=self.encoder(d['uh'])
                logits=-(tq[:,None]-th).square().mean(-1)
                logits=logits.masked_fill(~d['allowed'][:,:,None],-torch.inf);w=logits.softmax(1)
                if override=='uniform':w=d['allowed'].double()[:,:,None].expand_as(w);w=w/w.sum(1,keepdim=True)
                delta=d['delta'] if perm is None else d['delta'][:,perm]
                corr=(w*delta).sum(1)
            else:
                qx=torch.cat((d['x'],d['x']-d['x'][:,ids].mean(1,keepdim=True),torch.zeros_like(b)[:,:,None]),-1)
                hx=torch.cat((mem.x,mem.x-mem.x[:,ids].mean(1,keepdim=True),torch.zeros_like(mem.b)[:,:,None]),-1)
                dist=(self.encoder(qx)[:,None]-self.encoder(hx)[None]).square().mean(-1)
                e=d['e']-d['e'][:,ids].mean(1,keepdim=True)
                if self.kind=='SharedBias':
                    logits=-dist[:,:,ids].mean(-1);logits=logits.masked_fill(~d['allowed'],-torch.inf)
                    w=logits.softmax(1);corr=w@e
                else:
                    assert self.kind=='IndependentBias'
                    logits=(-dist).masked_fill(~d['allowed'][:,:,None],-torch.inf)
                    w=logits.softmax(1);corr=torch.einsum('bhm,hm->bm',w,e)
            d.update(correction=corr,weights=w,logits=logits)
        return b+self.amplitude*corr,d
def predict(net,query,mem,qmem,cs,override=None,perm=None):
    net.eval();scores=[]
    with torch.no_grad():
        for bi in range(len(CAPS)):
            s,_=net(query,mem,qmem,bi,float(cs[bi]),override=override,perm=perm);scores.append(s.cpu().numpy())
    return np.stack(scores,1)
def ordinary(query,mem,qmem,cs,kind,k,amp):
    result=[]
    with torch.no_grad():
        for bi,ids in enumerate(legal(query.h)):
            d=context(query,mem,qmem,bi,float(cs[bi]));n=len(query.rows)
            if kind in ['PairKNN','UniformPair']:
                dist=(d['uq'][:,None]-d['uh']).square().mean(-1)
                values=d['delta']
            else:
                qx=torch.cat((query.x,query.x-query.x[:,ids].mean(1,keepdim=True)),-1)
                hx=torch.cat((mem.x,mem.x-mem.x[:,ids].mean(1,keepdim=True)),-1)
                dist=(qx[:,None]-hx[None]).square().mean(-1)
                if kind!='IndependentKNN':dist=dist[:,:,ids].mean(-1)[:,:,None].expand(-1,-1,len(BANK))
                e=qmem if kind=='KNNQuality' else d['e'];e=e-e[:,ids].mean(1,keepdim=True);values=e[None].expand(n,-1,-1)
            dist=dist.masked_fill(~d['allowed'][:,:,None],torch.inf)
            if k=='all' or kind=='UniformPair':w=d['allowed'].double()[:,:,None].expand_as(dist);w=w/w.sum(1,keepdim=True)
            else:
                count=min(int(k),int(d['allowed'].sum(1).min()));order=torch.argsort(dist,dim=1,stable=True)[:,:count]
                w=torch.zeros_like(dist).scatter(1,order,1./count)
            corr=(w*values).sum(1)
            s=(1-amp)*d['b']+amp*corr if kind=='KNNQuality' else d['b']+amp*corr
            result.append(s.cpu().numpy())
    return np.stack(result,1)

