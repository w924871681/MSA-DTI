from ctx28 import *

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

