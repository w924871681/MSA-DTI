"""Original R14/R27/R28/R78 numerical kernels with fresh-input path adapters.

Function bodies below are copied verbatim; source/AST identities are recorded.
"""
from common import *
from types import SimpleNamespace
u=rt
BANK=FROZEN['candidate_bank']
base=SimpleNamespace(infer=infer)
R27=OUT/'unused_frozen_prior'
sha=file_hash
def receipt(p):return dict(path=str(p),sha256=sha(p))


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


def jacobian_blocks(model,X,groups,chunk=8):
    model.eval();params=[p for _,p in model.named_parameters()];names=[n for n,_ in model.named_parameters()]
    pieces={n:[] for n in names};vals=[]
    # jacrev over a batched forward; no vmap through a GRU forward is needed.
    for start in range(0,len(X),8):
        xx=X[start:start+8];out=model(xx);vals.append(out.detach());flat=out.reshape(-1);eye=torch.eye(flat.numel(),device=DEV,dtype=flat.dtype)
        grads=[[] for _ in params]
        for j in range(0,len(eye),chunk):
            gg=torch.autograd.grad(flat,params,grad_outputs=eye[j:j+chunk],is_grads_batched=True,retain_graph=j+chunk<len(eye),allow_unused=False)
            for p,g in zip(grads,gg):p.append(g.detach().reshape(len(eye[j:j+chunk]),-1))
        for n,gg in zip(names,grads):pieces[n].append(torch.cat(gg))
    joined={n:torch.cat(v) for n,v in pieces.items()}
    blocks=[torch.cat([joined[n] for n,_ in members],dim=1) for _,members in groups]
    return torch.cat(vals).detach(),blocks


def dual(kss,rs,a):
    ss=torch.einsum('bg,gij->bij',a,kss)
    v=torch.zeros((len(a),len(rs)),device=DEV,dtype=torch.float64);clips=[]
    for _ in range(50):
        q=torch.einsum('bij,bj->bi',ss,v)-rs
        norm=(2./len(rs))*torch.sqrt((q*torch.einsum('bij,bj->bi',ss,q)).sum(-1).clamp_min(1e-24))
        cl=(1./(norm+1e-6)).clamp(max=1)
        v=v-(.02/len(rs))*cl[:,None]*q;clips.append(cl)
    return v,torch.stack(clips,-1)


def directions(model,xs,rs,kss,coeff,adapted):
    model.eval();named=list(model.named_parameters());params=[v for _,v in named]
    groups=c.extract_groups(model);group_index={name:gi for gi,(_,members) in enumerate(groups) for name,_ in members}
    vs,clips=dual(kss,rs,coeff)
    out=model(xs).reshape(-1)
    grads=torch.autograd.grad(out,params,grad_outputs=vs.to(out.dtype),is_grads_batched=True)
    dirs=[]
    for (name,p),g in zip(named,grads):
        # Directions0..3 reproduce frozen support-kernel recurrence with given block weights.
        shape=[len(coeff)]+[1]*p.ndim
        v=g*coeff[:,group_index[name]].to(g.dtype).reshape(shape)
        true=(adapted[name].to(device=DEV,dtype=p.dtype)-p.detach()).unsqueeze(0)
        dirs.append(torch.cat([v,true],0).detach())
    return dirs,vs.detach(),clips.detach()


def jvp_many(model,xx,dirs):
    """Reverse-over-reverse batched JVP; no materialized full-prefix Jacobian."""
    params=list(model.parameters());out=model(xx);dummy=torch.zeros_like(out,requires_grad=True)
    gs=torch.autograd.grad(out,params,grad_outputs=dummy,create_graph=True)
    products=sum((g.unsqueeze(0)*v).flatten(1).sum(1) for g,v in zip(gs,dirs))
    eye=torch.eye(len(products),device=DEV,dtype=products.dtype)
    value=torch.autograd.grad(products,dummy,grad_outputs=eye,is_grads_batched=True)[0]
    return out.detach(),value.detach()


def explicit_check(model,xx,dirs):
    params=list(model.parameters());out=model(xx);eye=torch.eye(out.numel(),device=DEV,dtype=out.dtype)
    gs=torch.autograd.grad(out.reshape(-1),params,grad_outputs=eye,is_grads_batched=True)
    exact=sum(g.reshape(out.numel(),-1)@v.reshape(len(v),-1).T for g,v in zip(gs,dirs)).T.reshape(len(dirs[0]),*out.shape)
    f,j=jvp_many(model,xx,dirs)
    error=float((j-exact).abs().max());relative=float(((j-exact).abs()/(1+exact.abs())).max())
    assert relative<5e-5,(error,relative)
    # Central differences validate actual-parameter tangent on a small epsilon grid.
    original={n:p.detach().clone() for n,p in model.named_parameters()};fd=[]
    try:
        for eps in [.03,.01,.003]:
            with torch.no_grad():
                for (n,p),v in zip(model.named_parameters(),dirs):p.copy_(original[n]+eps*v[-1])
                fp=model(xx).detach()
                for (n,p),v in zip(model.named_parameters(),dirs):p.copy_(original[n]-eps*v[-1])
                fm=model(xx).detach()
                num=(fp-fm)/(2*eps);err=float(((num-j[-1]).abs()/(1+j[-1].abs())).max());fd.append(dict(epsilon=eps,relative_error=err))
        assert min(x['relative_error'] for x in fd)<.003,fd
    finally:
        with torch.no_grad():
            for n,p in model.named_parameters():p.copy_(original[n])
    return dict(explicit_error=error,relative_error=relative,finite_difference=fd)


def virtual_block(model,x,y,steps):
    model.train();params=list(model.parameters());f=model(x).reshape(-1);n=f.numel()
    eye=torch.eye(n,device=DEV,dtype=f.dtype)
    jac=torch.autograd.grad(f,params,grad_outputs=eye,is_grads_batched=True)
    j=torch.cat([g.reshape(n,-1) for g in jac],1).double();k=j@j.T
    r=y.reshape(-1).double()-f.detach().double();v=torch.zeros_like(r);clips=[]
    for _ in range(steps):
        e=k@v-r;norm=(2./n)*torch.sqrt((e@(k@e)).clamp_min(1e-24))
        cl=torch.minimum(torch.ones_like(norm),1/(norm+1e-6));v=v-(.02/n)*cl*e;clips.append(float(cl))
    delta=j.T@v;pos=0
    with torch.no_grad():
        for par in params:
            size=par.numel();par.add_(delta[pos:pos+size].reshape_as(par).to(par.dtype));pos+=size
    assert pos==len(delta) and torch.isfinite(delta).all()
    return dict(clips=clips,kernel_trace=float(k.diag().mean()),delta_norm=float(delta.norm()),support_source_mse=float(r.square().mean()))


def joint_path(ca,i,pre,block=10):
    m=source_model(ca,i);x=torch.as_tensor(pre['Xs'],device=DEV);y=torch.as_tensor(pre['ys'],device=DEV);trace=[]
    with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
        for st in range(0,50,block):trace.append(virtual_block(m,x,y,min(block,50-st)))
    f=base.infer(m,pre['Xv'],i).astype(float)
    return m,f,trace


def ntk_parts(ca,i,ai,r,pre,stage=None):
    m=source_model(ca,i);m.eval();xs=torch.as_tensor(pre['Xs'],device=DEV)
    with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
        coeff=r['mask'][ai].unsqueeze(0);dirs,vs,clips=directions(m,xs,r['rs'][ai],r['kss'][ai],coeff,m.state_dict())
        dirs=[v[:1] for v in dirs]
        # Reuse already audited full-P N endpoints for exposed target tasks.
        prior=R27/'outputs/responses'/str(stage)/ca['slug']/f'A{i}.npz'
        used=None
        if stage in ['E','azure'] and prior.exists():
            meta=read(prior.with_suffix('.json'));assert sha(prior)==meta['sha256']
            with np.load(prior) as z:f0=z['source'];n=z['ntk']
            used=receipt(prior)
        else:
            fs=[];ns=[]
            for start in range(0,len(pre['Xv']),128):
                f,j=jvp_many(m,torch.as_tensor(pre['Xv'][start:start+128],device=DEV),dirs)
                fs.append(f.cpu().numpy());ns.append(j[0].cpu().numpy())
            f0=np.concatenate(fs).astype(float);n=np.concatenate(ns).astype(float)
        with torch.no_grad():
            for p,d in zip(m.parameters(),dirs):p.add_(d[0])
    finite=base.infer(m,pre['Xv'],i).astype(float)-f0
    return dict(source=f0,ntk=n,end=finite,prior=used,ntk_clips=clips[0].cpu().numpy())


def candidate(ca,i,ai,r,pre,stage):
    tic=time.time();z=ntk_parts(ca,i,ai,r,pre,stage);m,f,tr=joint_path(ca,i,pre)
    z['joint']=f-z['source'];z['trace']=tr;z['seconds']=time.time()-tic
    z['parameters']=sum(p.numel() for p in m.parameters());return z


def stats(ca,ai,r,pre,sp,z):
    y=pre['yv'].astype(float);res=y-z['source']-z['ntk'];dj=z['joint']-z['ntk'];de=z['end']-z['ntk']
    vals=np.array([np.mean(res**2),-2*np.mean(res*dj),np.mean(dj**2),-2*np.mean(res*de),np.mean(de**2)])
    ix=sp['indices'];w=np.repeat(sp['beta'].astype(float)/ca['H'],ca['H'])
    rq=res[ix].reshape(-1);jq=dj[ix].reshape(-1);eq=de[ix].reshape(-1)
    qvals=np.array([np.sum(w*rq**2),-2*np.sum(w*rq*jq),np.sum(w*jq**2),-2*np.sum(w*rq*eq),np.sum(w*eq**2)])
    rs=r['rs'][ai].cpu().numpy();ys=pre['ys'].astype(float);rr=y-z['source'];src=z['source'];s=float(r['scale'])
    rms=lambda a:float(np.sqrt(np.mean(a*a)))
    desc=[float(rs.mean()),float(rs.std()),rms(rs),float(ys.mean()),float(ys.std()),float(rr.mean()),float(rr.std()),rms(rr),float(src.mean()),float(src.std()),float(np.log1p(z['parameters'])),float(np.log1p(r['kss'][ai].sum(0).diag().mean().item()))]
    feat=np.r_[desc,np.arcsinh(vals/s)]
    assert len(feat)==17 and np.isfinite(feat).all()
    for a in [-1.,-.37,0.,.42,1.]:
        actual=float(np.mean((res-a*dj)**2));expected=vals[0]+a*vals[1]+a*a*vals[2];assert abs(actual-expected)<1e-10
        aq=float(np.sum(w*(rq-a*jq)**2));eq=qvals[0]+a*qvals[1]+a*a*qvals[2];assert abs(aq-eq)<1e-10
    return dict(feature=feat.tolist(),polynomial=vals.tolist(),q_polynomial=qvals.tolist(),scale=s)


def spec_weights(x,y,seed):
    from sklearn.cluster import MiniBatchKMeans
    flat=x.reshape(len(x),-1).astype(np.float32)
    km=MiniBatchKMeans(n_clusters=50,random_state=seed,n_init=3,batch_size=256,max_iter=50)
    labels=km.fit_predict(flat);idx=[];beta=[]
    for j in range(50):
        hit=np.flatnonzero(labels==j)
        if len(hit):
            d=np.square(flat[hit]-km.cluster_centers_[j]).sum(1)
            idx.append(int(hit[np.argmin(d)]));beta.append(len(hit)/len(flat))
    idx=np.asarray(idx,dtype=np.int64)
    return dict(indices=idx,beta=np.asarray(beta,dtype=np.float32),y=y[idx])


def kernels(ca,pre,sp,mod):
    h=ca['H'];rows=[]
    X=torch.as_tensor(np.concatenate([pre['Xs'],pre['Xv'][sp['indices']]]),device=r.DEV)
    n=len(pre['Xs'])*h;nq=len(sp['indices'])*h
    for i in r.BANK:
        m=r.source_model(ca,i);groups=r.c.extract_groups(m)
        with r.u.candidate_backend_context(r.u.ARCH[i],r.DEV,'gru-native'):
            f,parts=mod.jacobian_blocks(m,X,groups)
        kss=np.zeros((5,n,n),np.float32);kqs=np.zeros((5,nq,n),np.float32);mask=np.zeros(5,np.float64)
        for g,b in enumerate(parts):
            js=b[:n].double();jq=b[n:].double()
            kss[g]=(js@js.T).cpu().float().numpy()
            kqs[g]=(jq@js.T).cpu().float().numpy()
            mask[g]=1.
        f=f.cpu().numpy()
        rs=pre['ys'].reshape(-1)-f[:len(pre['Xs'])].reshape(-1)
        rq=sp['y'].reshape(-1)-f[len(pre['Xs']):].reshape(-1)
        rows.append((kss,kqs,mask,rs,rq,r.c.weights_query(sp,h)))
        del m,parts
    arr=[torch.as_tensor(np.stack(z),device=r.DEV,dtype=torch.float64) for z in zip(*rows)]
    kss,kqs,mask,rs,rq,w=arr
    delta,_=r.c.response(kss,kqs,rs,mask)
    return dict(rs=rs,kss=kss,mask=mask,scale=r.c.scores(rq,delta,w).median().clamp_min(1e-8))

def capture_kernel_scores(*args):
    global LAST_KERNEL_Q
    value=scores(*args)
    LAST_KERNEL_Q=value.detach().cpu().numpy().copy()
    return value
c=SimpleNamespace(extract_groups=extract_groups,weights_query=weights_query,response=response,scores=capture_kernel_scores)
r=sys.modules[__name__]
