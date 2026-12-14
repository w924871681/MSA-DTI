from nas_runtime import *
from nas_supernet import Supernet,inner
import argparse,random,math,copy

def assess(sn,kind,alpha,h):
    vals=[]
    # C development only; never E/Azure or their future carriers.
    for c in [c for c in b.cases('C') if c['H']==h][::10]:
        d=b.prefix('C',c);x,y=[torch.tensor(d[q],device=DEV) for q in ['Xs','ys']]
        xq,yq=[torch.tensor(d[q][::32],device=DEV) for q in ['Xv','yv']]
        ids=BANK if kind=='tnas' else [BANK[len(vals)%len(BANK)]]
        p,a=inner(sn,x,y,ids,5,alpha if kind=='tnas' else None)
        with torch.no_grad():
            z=sn.forward_mix(xq,a,p,ids,False) if kind=='tnas' else sn.forward_one(xq,ids[0],p,False)
            vals.append(float((z-yq).square().mean()))
    return float(np.mean(vals))

def train_shared(kind,h):
    dest=O/'source_models'/f'{kind}_H{h}.pt'
    if dest.exists():
        record=O/'training'/f'{kind}_H{h}.json'
        if record.exists() and read(record)['trace'][-1]['step']==400:return
        raise RuntimeError('Source training is incomplete; a selected checkpoint is not a completed run: '+str(dest))
    data=tasks(h);rng=random.Random(20261115+100*h);b.u.seed(20261115+100*h)
    sn=Supernet(h);alpha=torch.nn.Parameter(torch.zeros(len(BANK),device=DEV))
    opt=torch.optim.Adam(sn.params.parameters(),lr=.001)
    oa=torch.optim.Adam([alpha],lr=.0003,betas=(.5,.999),weight_decay=.001)
    trace=[];best=float('inf');start=time.time();coverage={i:0 for i in range(66)}
    for it in range(400):
        sums={k:torch.zeros_like(v) for k,v in sn.params.items()};ag=torch.zeros_like(alpha);losses=[]
        largest_prob=1. if it<40 else math.exp(-5*(it-40)/360)
        for _ in range(4):
            cid=rng.randrange(20);k=rng.choice([10,20]);x,y,xq,yq=data[cid,k]
            if kind=='tnas':ids=BANK
            else:
                fam=rng.choice(['MLP','TCN','GRU'])
                i=sn.maximum[fam] if rng.random()<largest_prob else rng.choice([i for i,a in enumerate(ARCH) if a.family==fam]);ids=[i];coverage[i]+=1
            p,a=inner(sn,x,y,ids,5,alpha if kind=='tnas' else None)
            z=sn.forward_mix(xq,a,p,ids) if kind=='tnas' else sn.forward_one(xq,ids[0],p)
            loss=(z-yq).square().mean();assert torch.isfinite(loss)
            gs=torch.autograd.grad(loss,list(p.values())+([] if a is None else [a]),allow_unused=True)
            for (name,_),g in zip(p.items(),gs):
                if g is not None:sums[name].add_(g.detach()/4)
            if a is not None:ag.add_(gs[-1].detach()/4)
            losses.append(float(loss.detach()))
        opt.zero_grad(set_to_none=True)
        for k,v in sn.params.items():v.grad=sums[k]
        torch.nn.utils.clip_grad_norm_(sn.params.parameters(),1.,error_if_nonfinite=True);opt.step()
        if kind=='tnas':oa.zero_grad(set_to_none=True);alpha.grad=ag;oa.step()
        if (it+1)%10==0:log('meta',kind=kind,H=h,step=it+1,query_loss=float(np.mean(losses)),elapsed=time.time()-start)
        if it+1 in [100,200,400]:
            value=assess(sn,kind,alpha,h);rec=dict(step=it+1,C_validation=value,elapsed=time.time()-start,largest_probability=largest_prob,alpha=alpha.detach().cpu().tolist());trace.append(rec)
            cp=O/'source_models'/f'{kind}_H{h}_step{it+1}.pt'
            obj=dict(supernet=state(sn),alpha=alpha.detach().cpu(),H=h,kind=kind,step=it+1,source_only_training=True,C_checkpoint_selection=True)
            save(cp,obj)
            if value<best:best=value;save(dest,obj)
            write(O/'training'/f'{kind}_H{h}.json',dict(trace=trace,architecture_visits=coverage,selected_value=best,elapsed=time.time()-start))

def train_final(shard,selection_file='nas_selections.json',workers=4):
    # Re-training from scratch as required by T-NAS and H-Meta-NAS, cached only
    # when architecture/horizon, source inputs and the complete recipe coincide.
    selected=read(O/selection_file);wanted=sorted({(r['H'],r['arch']) for r in selected})
    for pos,(h,i) in enumerate(wanted):
        if pos%workers!=shard:continue
        p=O/'final_source'/f'H{h}_A{i}.pt'
        if p.exists():continue
        start=time.time();data=tasks(h);seed=20261115+1000*h+i;rng=random.Random(seed);m=b.u.build(i,h,None,seed)
        opt=torch.optim.Adam(m.parameters(),lr=.001);trace=[]
        for it in range(400):
            sums=[torch.zeros_like(v) for v in m.parameters()];ls=[]
            for cid in rng.sample(range(20),4):
                x,y,xq,yq=data[cid,rng.choice([10,20])];fast=copy.deepcopy(m);adapt(fast,x,y,5)
                loss=(fast(xq)-yq).square().mean();gs=torch.autograd.grad(loss,tuple(fast.parameters()))
                for a,g in zip(sums,gs):a.add_(g.detach()/4)
                ls.append(float(loss.detach()))
            opt.zero_grad(set_to_none=True)
            for v,g in zip(m.parameters(),sums):v.grad=g
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            if (it+1)%100==0:trace.append(dict(step=it+1,query_loss=float(np.mean(ls))));log('final_meta',H=h,arch=i,step=it+1,elapsed=time.time()-start)
        save(p,dict(state_dict=state(m),H=h,arch=i,source_only=True,iterations=400,seed=seed))
        write(p.with_suffix('.json'),dict(H=h,arch=i,steps=400,meta_batch=4,inner_steps=5,trace=trace,seconds=time.time()-start,sha256=b.file_hash(p)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind');p.add_argument('--h',type=int,default=1);p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.kind=='final':train_final(a.shard,workers=a.workers)
    elif a.kind=='prefinal':train_final(a.shard,'hmeta_prefetch_selections.json',a.workers)
    else:train_shared(a.kind,a.h)
