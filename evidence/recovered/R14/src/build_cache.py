"""Exact target Jacobian blocks; original-U response labels on C/D only."""
from common import *
import argparse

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

def known_prediction(stage,ca,i):
    if stage=='C':
        p=BO/'new_C_experience'/ca['slug']/f'A{i}.npz'
        if p.exists():
            with np.load(p) as z:return z['validation'],str(p)
    return None,None

def actual_response(stage,ca,i,pre,Xq):
    pred,origin=known_prediction(stage,ca,i)
    if pred is not None:return pred,origin,0.
    tic=time.time();m=u.build(i,ca['H'],state(ca['H'],i),ca['seed'])
    xs=torch.as_tensor(pre['Xs'],device=DEV);ys=torch.as_tensor(pre['ys'],device=DEV)
    with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
        seed(ca['seed']);opt=torch.optim.SGD(m.parameters(),lr=.01)
        for _ in range(50):
            m.train();opt.zero_grad(set_to_none=True);((m(xs)-ys)**2).mean().backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    pred=c.infer(m,pre['Xv'],i)
    return pred,'fresh:missing pointwise response, same original U',time.time()-tic

def build(stage,ca,pilot=False):
    dest=cachepath(stage,ca['slug']);receipt=dest.with_suffix('.json')
    if dest.exists() and receipt.exists():assert sha(dest)==read(receipt)['sha256'];return read(receipt)
    tic=time.time();pre=c.prefix(stage,ca);s=spec(stage,ca['slug']);ix=s['indices'];h=ca['H'];n=len(pre['Xs'])*h;nq=len(ix)*h
    assert np.array_equal(pre['Xv'][ix].reshape(len(ix),-1),s['Z'])
    assert np.array_equal(pre['yv'][ix],s['y'])
    X=torch.as_tensor(np.concatenate([pre['Xs'],pre['Xv'][ix]]),device=DEV)
    allv={k:[] for k in ['kss','kqs','kqq_diag','rs','rq','w','feat','mask','delta','post_q','pre_q','params']};records=[]
    ids=BANK if not pilot else [0,32,57]
    for i in ids:
        ts=time.time();m=u.build(i,h,state(h,i),ca['seed']);groups=extract_groups(m)
        with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
            f,blocks=jacobian_blocks(m,X,groups)
        torch.cuda.synchronize();seconds=time.time()-ts
        fs=f[:len(pre['Xs'])].cpu().numpy().reshape(-1);fq=f[len(pre['Xs']):].cpu().numpy().reshape(-1)
        kss=np.zeros((5,n,n),np.float32);kqs=np.zeros((5,nq,n),np.float32);kqq=np.zeros((5,nq),np.float32);params=np.zeros(5,np.float64);mask=np.zeros(5,np.float64)
        for g,J in enumerate(blocks):
            js=J[:n].double();jq=J[n:].double()
            kss[g]=(js@js.T).cpu().float().numpy();kqs[g]=(jq@js.T).cpu().float().numpy();kqq[g]=jq.square().sum(1).cpu().float().numpy()
            params[g]=J.shape[1];mask[g]=1
        rs=pre['ys'].reshape(-1)-fs;rq=s['y'].reshape(-1)-fq;w=weights_query(s,h)
        delta=np.zeros(nq,np.float32);post_q=0.;adapt_seconds=0.;origin='not accessed for target'
        if stage in ['C','D']:
            p,origin,adapt_seconds=actual_response(stage,ca,i,pre,X[n:]);actual=float(np.square(p.astype(np.float64)-pre['yv'].astype(np.float64)).mean())
            old=hist()[stage][ca['slug']][str(i)]['validation_mse'];drift=abs(actual-old)
            assert drift<1e-6+abs(old)*1e-4,(stage,ca['slug'],i,actual,old)
            delta=p[ix].reshape(-1)-fq;post_q=float(np.sum(w*(rq-delta)**2))
        feats=features(kss,kqs,kqq,rs,pre['ys'],fs,fq,params,mask)
        for k,v in dict(kss=kss,kqs=kqs,kqq_diag=kqq,rs=rs,rq=rq,w=w,feat=feats,mask=mask,delta=delta,post_q=post_q,pre_q=float(np.sum(w*rq**2)),params=params).items():allv[k].append(v)
        records.append(dict(arch=i,blocks=[k for k,_ in groups],jacobian_seconds=seconds,adapt_seconds=adapt_seconds,response_source=origin,source_sha256=sha(BO/f'weights/H{h}_A{i}.pt')))
        del m,blocks;torch.cuda.empty_cache()
    arrays={k:np.array(v) for k,v in allv.items()};arrays['bank']=np.array(ids)
    if pilot:
        dest=O/'pilot'/f"{stage}_{ca['slug']}.npz";receipt=dest.with_suffix('.json')
    dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**arrays)
    ans=dict(stage=stage,slug=ca['slug'],H=h,K=ca['K'],n=n,q=nq,seconds=time.time()-tic,sha256=sha(dest),records=records,source_spec_sha256=sha(OLD/'inputs/specs'/stage/(ca['slug']+'.npz')))
    write(receipt,ans);log('cache',**{k:v for k,v in ans.items() if k!='records'});return ans

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,default=0);ap.add_argument('--worker',type=int);ap.add_argument('--pilot',action='store_true');a=ap.parse_args();hk=HK[a.shard]
    if a.worker is not None:
        todo=[(stage,ca) for stage in ['C','D','E','azure'] for ca in cases(stage)]
        rng=np.random.default_rng(20261116);rng.shuffle(todo);rows=[]
        for stage,ca in todo[a.worker::8]:rows.append(build(stage,ca))
        write(O/f'cache_worker_{a.worker}.json',dict(status='PASS',cases=len(rows),seconds=sum(r['seconds'] for r in rows)));sys.exit(0)
    stages=['C'] if a.pilot else ['C','D','E','azure'];rows=[]
    for stage in stages:
        cc=[ca for ca in cases(stage) if (ca['H'],ca['K'])==hk]
        for ca in (cc[:1] if a.pilot else cc):rows.append(build(stage,ca,a.pilot))
    write(O/f"{'pilot' if a.pilot else 'cache'}_{a.shard}.json",dict(status='PASS',cases=len(rows),seconds=sum(r['seconds'] for r in rows)))
