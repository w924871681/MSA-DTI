from context import *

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

def compute_candidate(ca,row,ai,coeff,pre,receipt,check=False):
    i=BANK[ai];h=ca['H'];path=BO/f'weights/H{h}_A{i}.pt'
    assert sha(receipt['state'])==receipt['state_sha256']
    adapted=load(receipt['state']);model=u.build(i,h,old.state(h,i),ca['seed']);model.eval()
    xs=torch.as_tensor(pre['Xs'],device=DEV);xx=pre['Xv'];results=[];js=[];audit=None
    with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
        dirs,vs,clips=directions(model,xs,row['rs'][ai],row['kss'][ai],coeff,adapted)
        if check:audit=explicit_check(model,torch.as_tensor(xx[:2],device=DEV),dirs)
        for st in range(0,len(xx),128):
            f,j=jvp_many(model,torch.as_tensor(xx[st:st+128],device=DEV),dirs)
            results.append(f.cpu().numpy());js.append(j.cpu().numpy())
    f0=np.concatenate(results).astype(float);tangents=np.concatenate(js,axis=1).astype(float)
    model.load_state_dict(adapted);fu=base.infer(model,xx,i).astype(float)
    return dict(source=f0,actual=fu-f0,ntk=tangents[0],calibrated=tangents[1:4],linear=tangents[4],clips=clips.cpu().numpy(),audit=audit,source_receipt=source_receipt(path),adapted_receipt=source_receipt(receipt['state']))
