from nas_runtime import *
from nas_supernet import Supernet,inner
import argparse,random
TIME_GRID=[0.,1e-6,1e-5,1e-4,1e-3,.01,.1,1.]

def nas(shard):
    h,k=b.HK[shard];shared={}
    for kind in ['tnas','hmeta']:
        ck=b.load(O/'source_models'/f'{kind}_H{h}.pt');sn=Supernet(h);sn.load_state_dict(ck['supernet']);shared[kind]=(sn,ck['alpha'].to(DEV))
    for stage in ['E','azure']:
        for c in [c for c in b.cases(stage) if (c['H'],c['K'])==(h,k)]:
            dest=O/'nas_cases'/stage/(c['slug']+'.json')
            if dest.exists():continue
            start=time.time();d=b.prefix(stage,c);x,y=[torch.tensor(d[q],device=DEV) for q in ['Xs','ys']];out=[];fitness={}
            hp=O/'hmeta_prefetch'/stage/(c['slug']+'.json');pre=read(hp) if hp.exists() else None
            if pre is not None:fitness={int(i):v for i,v in pre['shared_fitness'].items()}
            # T-NAS has no hardware-filtering mechanism: adapt/decode once over
            # its complete declared search space, then report deployment feasibility.
            tids=BANK;sn,ta=shared['tnas'];b.u.seed(c['seed']);tp,ta=inner(sn,x,y,tids,10,ta)
            tj=min(range(len(tids)),key=lambda j:(-float(ta[j]),*b.u.profile_arch(ARCH[tids[j]],96,25,h),tids[j]));ti=tids[tj]
            for tier in b.CAPS:
                out.append(dict(stage=stage,slug=c['slug'],VM=c['VM'],H=h,K=k,budget=tier,method='T-NAS-style',arch=ti,architecture_logits=ta.detach().cpu().tolist(),candidate_ids=tids,feasible=ti in feasible(h,tier,tids),resource_filter=False))
                sn,_=shared['hmeta'];ids=feasible(h,tier);rng=random.Random(c['seed']+len(ids));pop=rng.sample(ids,min(6,len(ids)));history=[]
                def loss(i):
                    if i not in fitness:
                        b.u.seed(c['seed']);m=b.u.build(i,h,sn.extract(i),c['seed']);adapt(m,x,y,5)
                        pred=b.infer(m,d['Xv'],i);fitness[i]=float(np.square(pred.astype(float)-d['yv'].astype(float)).mean())
                    return fitness[i]
                for generation in range(4):
                    ranked=sorted(pop,key=lambda j:(loss(j),*b.u.profile_arch(ARCH[j],96,25,h),j));parents=ranked[:3]
                    history.append(dict(generation=generation,population=pop,losses=[loss(j) for j in pop],parents=parents))
                    if generation==3:break
                    children=[]
                    for _ in range(6):
                        parent=rng.choice(parents);a=ARCH[parent]
                        near=[j for j in ids if ARCH[j].family==a.family and sum(ARCH[j].hparams[q]!=v for q,v in a.hparams.items())==1]
                        children.append(rng.choice(near if near else ids))
                    pop=list(dict.fromkeys(parents+children))
                i=min(pop,key=lambda j:(loss(j),*b.u.profile_arch(ARCH[j],96,25,h),j))
                out.append(dict(stage=stage,slug=c['slug'],VM=c['VM'],H=h,K=k,budget=tier,method='H-Meta-NAS-shared',arch=i,search_loss=loss(i),history=history,candidate_ids=ids,feasible=True,resource_filter=True))
            if pre is not None:
                assert [r for r in out if r['method']=='H-Meta-NAS-shared']==pre['rows'],'Prefetch changed original genetic-search result'
            write(dest,dict(rows=out,shared_fitness={str(i):v for i,v in fitness.items()},seconds=time.time()-start+(pre['seconds'] if pre else 0),prefetch_equivalent=pre is not None));log('nas_case',stage=stage,slug=c['slug'],seconds=time.time()-start)

def representation(m,x,i):
    fam=ARCH[i].family
    if fam=='MLP':return m.net[:-1](x.flatten(1))
    if fam=='TCN':return m.blocks(x.transpose(1,2))[:,:,-1]
    return m.rnn(x)[0][:,-1]

def lead_full(m,x,y,i,seed):
    from sklearn.svm import SVR
    from sklearn.preprocessing import StandardScaler
    m.eval()
    with torch.no_grad():z=representation(m,x,i)
    zz=StandardScaler().fit_transform(z.cpu().numpy());yn=y.cpu().numpy()
    initial=np.column_stack([SVR(C=1.,epsilon=.01,gamma='scale').fit(zz,yn[:,j]).predict(zz) for j in range(yn.shape[1])])
    b.u.seed(seed);head=torch.nn.Sequential(torch.nn.Linear(z.shape[1],64),torch.nn.ReLU(),torch.nn.Linear(64,128),torch.nn.ReLU(),torch.nn.Linear(128,y.shape[1])).to(DEV)
    # Stratified exact NTK diagonal: all backbone parameters + attached head.
    # At most 8 deterministic evenly spaced points per quantile group per output.
    groups=[];sets=[]
    for j in range(yn.shape[1]):
        edges=np.unique(np.quantile(yn[:,j],np.linspace(0,1,11)));g=np.searchsorted(edges[1:-1],yn[:,j],side='right');groups.append(g)
        for v in np.unique(g):
            ix=np.flatnonzero(g==v);sets.extend(ix[np.linspace(0,len(ix)-1,min(8,len(ix))).astype(int)].tolist())
    unique=sorted(set(sets));diag={};head_only={}
    parameters=tuple(m.parameters())+tuple(head.parameters());nback=len(tuple(m.parameters()))
    if ARCH[i].family=='GRU':
        # Batched VJPs compute the same per-example exact gradients. VM check
        # ntk_batch_check.py compares against scalar gradients, including both gates/layers.
        with torch.backends.cudnn.flags(enabled=False):
            n=len(unique)
            for lo in range(0,n,8):
                # Networks contain no batch-dependent normalization; separate
                # microbatches therefore have exactly the same sample Jacobians.
                ix=unique[lo:lo+8];f=head(representation(m,x[ix],i)).sum(1);eye=torch.eye(len(ix),device=DEV)
                gg=torch.autograd.grad(f,parameters,grad_outputs=eye,is_grads_batched=True,allow_unused=True)
                vv=[torch.zeros(len(eye),device=DEV,dtype=torch.float64) if g is None else g.double().flatten(1).square().sum(1) for g in gg]
                total=sum(vv).cpu().tolist();head_values=sum(vv[nback:]).cpu().tolist()
                for at,value,hv in zip(unique[lo:lo+8],total,head_values):diag[at]=value;head_only[at]=hv
    else:
        from ntk_exact import exact_diagonal
        total,hv=exact_diagonal(m,head,x[unique],lambda model,xx:representation(model,xx,i))
        for n,tv,v in zip(unique,total,hv):diag[n]=float(tv);head_only[n]=float(v)
    rates=np.empty_like(yn)
    for j,g in enumerate(groups):
        for v in np.unique(g):
            ix=np.flatnonzero(g==v);used=ix[np.linspace(0,len(ix)-1,min(8,len(ix))).astype(int)]
            rates[g==v,j]=np.mean([diag[int(n)] for n in used])
    errors=(initial-yn)**2
    return [float((errors*np.exp(-2*t*rates)).mean()) for t in TIME_GRID],dict(initial_mse=float(errors.mean()),rate_min=float(rates.min()),rate_max=float(rates.max()),NTK_points=len(unique),backbone_trace=float(sum(diag[n]-head_only[n] for n in unique)),head_trace=float(sum(head_only.values())))

def lead_work(shard):
    h,k=b.HK[shard]
    for stage in ['D','E','azure']:
        for c in [c for c in b.cases(stage) if (c['H'],c['K'])==(h,k)]:
            dest=O/'lead_cases'/stage/(c['slug']+'.json')
            if dest.exists():continue
            t=time.time();d=b.prefix(stage,c);ix=np.linspace(0,len(d['Xv'])-1,min(256,len(d['Xv']))).astype(int)
            x,y=[torch.tensor(d[q][ix],device=DEV) for q in ['Xv','yv']];scores=[];details=[]
            for i in BANK:
                v,a=lead_full(b.model(h,i),x,y,i,c['seed']+i);scores.append(v);details.append(dict(arch=i,**a))
            write(dest,{q:c[q] for q in ['slug','VM','H','K']}|dict(stage=stage,scores=scores,details=details,seconds=time.time()-t));log('lead_case',stage=stage,slug=c['slug'],seconds=time.time()-t)

def lead(shard):
    import fcntl
    # Multiple orchestration paths may resume the same shard. Serialize them;
    # completed case files are reused and are never recomputed or overwritten.
    with (O/f'lead_shard_{shard}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);lead_work(shard)

def seal():
    nr=[]
    for p in sorted((O/'nas_cases').rglob('*.json')):nr.extend(read(p)['rows'])
    assert len(nr)==1440;b.seal(O/'nas_selections.json',nr)
    lr=[];tuning=[]
    for h,k in b.HK:
        rows=[read(p) for p in (O/'lead_cases').rglob('*.json')];rows=[r for r in rows if (r['H'],r['K'])==(h,k)];dev=[r for r in rows if r['stage']=='D']
        assert len(dev)==20
        vals=[float(np.mean([b.ndcg(np.asarray(r['scores'])[:,j],b.quality('D',r)) for r in dev])) for j in range(len(TIME_GRID))];j=int(np.argmax(vals))
        tuning.append(dict(H=h,K=k,grid=TIME_GRID,ndcg=vals,chosen=TIME_GRID[j]))
        for r in rows:
            if r['stage']=='D':continue
            for tier in b.CAPS:
                ids=feasible(h,tier,BANK);i=min(ids,key=lambda q:(r['scores'][BANK.index(q)][j],*b.u.profile_arch(ARCH[q],96,25,h),q))
                lr.append({q:r[q] for q in ['slug','VM','H','K','stage']}|dict(method='LEAD-full-NTK',budget=tier,arch=i))
    assert len(lr)==720;write(O/'lead_tuning.json',tuning);b.seal(O/'selections.json',nr+lr)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('--shard',type=int,default=0);a=p.parse_args()
    if a.mode=='seal':seal()
    else:globals()[a.mode](a.shard)
