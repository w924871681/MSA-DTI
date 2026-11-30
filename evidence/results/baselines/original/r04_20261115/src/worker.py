"""VM-only LEAD/ITM/IBFS scenario ports. Frozen U and no future at selection."""
import os,sys,json,argparse,importlib.util,time
from pathlib import Path
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1];O=R/'outputs';PRE=R.parent/'r02_20261115'
sys.path.insert(0,str(R/'deps'))
sys.path.insert(0,str(PRE/'src'))
sp=importlib.util.spec_from_file_location('previous_worker',PRE/'src/worker.py');b=importlib.util.module_from_spec(sp);sp.loader.exec_module(b)
import numpy as np,torch
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from author_dva import DVA
DEV=b.DEV;BANK=b.BANK;HK=b.HK;read=b.read;write=b.write;log=b.log
OLD2=PRE/'outputs';b.O=O
TIME_GRID=[0.,1e-6,1e-5,1e-4,1e-3,.01,.1,1.]
STEPS=100

def statepath(stage,c,i):
    for root in [b.BO,OLD2,O]:
        p=root/'adapted'/stage/c['slug']/f'A{i}.pt'
        if p.exists():return p
    return p
b.statepath=statepath

def head_diag(z,h,seed):
    """Exact diag of sum-output head NTK; mean eigenvalue = trace / N."""
    b.u.seed(seed);net=torch.nn.Sequential(torch.nn.Linear(z.shape[1],64),torch.nn.ReLU(),torch.nn.Linear(64,128),torch.nn.ReLU(),torch.nn.Linear(128,h)).to(DEV)
    with torch.no_grad():
        v1=net[0](z);a1=v1.relu();v2=net[2](a1);a2=v2.relu()
        g2=net[4].weight.sum(0)[None]*(v2>0);g1=(g2@net[2].weight)*(v1>0)
        diagonal=h*(a2.square().sum(1)+1)+g2.square().sum(1)*(a1.square().sum(1)+1)+g1.square().sum(1)*(z.square().sum(1)+1)
    return diagonal,net

def lead_components(z,y,seed):
    zz=StandardScaler().fit_transform(z.cpu().numpy()).astype('float32');yn=y.cpu().numpy()
    # SVM -> SVR; preserve feature-based initial observation and finite-time NTK interpolation.
    init=np.column_stack([SVR(C=1.,epsilon=.01,gamma='scale').fit(zz,yn[:,j]).predict(zz) for j in range(yn.shape[1])])
    diag,_=head_diag(z,y.shape[1],seed);diag=diag.cpu().numpy();rates=np.empty_like(yn)
    for j in range(yn.shape[1]):
        edges=np.unique(np.quantile(yn[:,j],np.linspace(0,1,11)));groups=np.searchsorted(edges[1:-1],yn[:,j],side='right')
        for group in np.unique(groups):
            mask=groups==group;rates[mask,j]=diag[mask].mean()
    errors=(init-yn)**2
    return [float((errors*np.exp(-2*t*rates)).mean()) for t in TIME_GRID],dict(initial_mse=float(errors.mean()),rate_min=float(rates.min()),rate_max=float(rates.max()))

def prototype(y,anchors,width):
    v=torch.exp(-.5*((y[:,:,None]-anchors[None])/width[None,:,None]).square()).flatten(1)
    return torch.nn.functional.normalize(v,p=2,dim=1)

def itm_score(z,y,seed):
    b.u.seed(seed);gen=torch.Generator(device=DEV).manual_seed(seed);ids=torch.randperm(len(z),generator=gen,device=DEV);nt=int(.8*len(z));tr,va=ids[:nt],ids[nt:]
    mean=z[tr].mean(0);std=z[tr].std(0).clamp_min(1e-6);z=(z-mean)/std
    anchors=torch.quantile(y[tr],torch.linspace(0,1,10,device=DEV),dim=0).T
    width=((anchors[:,-1]-anchors[:,0])/9).clamp_min(.01);target=prototype(y,anchors,width)
    c=target.shape[1];net=DVA(C=c,D=z.shape[1],m=1,coeff=.5).to(DEV);net.lp=torch.nn.Linear(c,y.shape[1]).to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.01);sch=torch.optim.lr_scheduler.PolynomialLR(opt,total_iters=10000,power=1.)
    trace=[]
    for it in range(STEPS):
        idx=tr[torch.randperm(len(tr),generator=gen,device=DEV)[:64]];net.train();_,pred=net(z[idx],target[idx]);loss=((pred-y[idx])**2).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sch.step()
        if (it+1)%20==0:
            net.eval()
            with torch.no_grad():_,p=net(z[va],target[va]);value=float(((p-y[va])**2).mean())
            trace.append(dict(step=it+1,validation_mse=value))
    assert np.isfinite([t['validation_mse'] for t in trace]).all()
    return min(t['validation_mse'] for t in trace),trace

def ibfs_score(x,h,i,seed):
    # Architecture is probed at random initialization; deployed weights stay the common bank.
    m=b.u.build(i,h,None,seed);m.eval();q=x[:64].detach().clone().requires_grad_(True)
    with b.u.candidate_backend_context(b.u.ARCH[i],DEV,'gru-native'):
        pred=m(q);jac=torch.autograd.grad(pred.sum(),q)[0].flatten(1).double()
    gram=jac@jac.T;eig=torch.linalg.eigvalsh(gram).clamp_min(0);mass=eig.sum()
    prob=eig/mass.clamp_min(1e-30);pos=prob>0
    entropy=float(-(prob[pos]*prob[pos].log()).sum()) if mass>1e-30 else 0.
    return -entropy,dict(entropy=entropy,trace=float(mass),rank=int((eig>mass*1e-10).sum()),zero_jacobian=bool(mass<=1e-30))

def score():
    h,k=HK[A.shard];rows=[]
    for stage in ['D','E','azure']:
        cc=[c for c in b.cases(stage) if (c['H'],c['K'])==(h,k)]
        for pos,c in enumerate(cc):
            checkpoint=O/'score_cases'/stage/(c['slug']+'.json')
            if checkpoint.exists():rows.append(read(checkpoint));continue
            d=b.prefix(stage,c);ix=np.linspace(0,len(d['Xv'])-1,min(256,len(d['Xv']))).astype(int)
            x=torch.tensor(d['Xv'][ix],device=DEV);y=torch.tensor(d['yv'][ix],device=DEV)
            entry={q:c[q] for q in ['slug','VM','H','K']};entry.update(stage=stage,lead=[],itm=[],ibfs=[],details=[])
            for i in BANK:
                m=b.model(h,i);_,z,_=b.features(m,x,i);z=z.detach();seed=c['seed']+i
                lv,ld=lead_components(z,y,seed);entry['lead'].append(lv)
                detail=dict(arch=i,lead=ld)
                if stage!='D':
                    iv,it=itm_score(z,y,seed);bv,bd=ibfs_score(x,h,i,20261115+h*100+i)
                    entry['itm'].append(iv);entry['ibfs'].append(bv);detail.update(itm_trace=it,ibfs=bd)
                entry['details'].append(detail)
            write(checkpoint,entry);rows.append(entry);log('scored',stage=stage,H=h,K=k,done=pos+1,total=len(cc))
    write(O/f'raw_scores_{A.shard}.json',rows)

def select():
    allrows=[];tuning=[]
    for shard in range(4):
        rows=read(O/f'raw_scores_{shard}.json');dev=[r for r in rows if r['stage']=='D']
        values=[float(np.mean([b.ndcg(np.asarray(r['lead'])[:,j],b.quality('D',r)) for r in dev])) for j in range(len(TIME_GRID))]
        winner=int(np.argmax(values));tuning.append(dict(H=HK[shard][0],K=HK[shard][1],times=TIME_GRID,dev_ndcg=values,chosen=TIME_GRID[winner]))
        for r in rows:
            if r['stage']=='D':continue
            p={i:tuple(b.u.profile_arch(b.u.ARCH[i],96,25,r['H'])) for i in BANK}
            for tier,cap in b.CAPS.items():
                ids=[i for i in BANK if all(a<=v for a,v in zip(p[i],cap))]
                for name,vector in [('LEAD-style',np.asarray(r['lead'])[:,winner]),('ITM-style',r['itm']),('IBFS-style',r['ibfs'])]:
                    v=np.asarray(vector);assert np.isfinite(v).all();i=min(ids,key=lambda i:(float(v[BANK.index(i)]),*p[i],i))
                    allrows.append({k:r[k] for k in ['stage','slug','VM','H','K']}|dict(budget=tier,method=name,arch=i,score=float(v[BANK.index(i)])))
    write(O/'lead_tuning.json',tuning);b.seal(O/'selections.json',allrows);log('all_new_choices_sealed',n=len(allrows))

def smoke():
    b.u.seed(20261115);z=torch.randn(4,9,device=DEV);diag,m=head_diag(z,4,20261115);observed=[]
    for q in z:
        grads=torch.autograd.grad(m(q[None]).sum(),tuple(m.parameters()));observed.append(sum(g.square().sum() for g in grads))
    error=float((diag-torch.stack(observed)).abs().max());assert error<1e-4
    net=DVA(C=10,D=9,m=3,coeff=.5).to(DEV);y=torch.randn(4,10,device=DEV);ym,p=net(z,y)
    q=torch.nn.functional.normalize(net.tmodel(z),p=2,dim=1);B=.5*q.detach()@q.detach().T/4;direct=q
    for _ in range(3):direct=direct-B@(direct-y)
    diff=float((direct-ym).abs().max());assert diff<1e-5
    a=torch.randn(8,20,device=DEV,dtype=torch.float64);e=torch.linalg.eigvalsh(a@a.T).clamp_min(0);v=torch.linalg.svdvals(a).square();assert torch.allclose(e.flip(0),v,atol=1e-10)
    c=b.cases('E')[0];d=b.prefix('E',c);x=torch.tensor(d['Xv'][:32],device=DEV);yy=torch.tensor(d['yv'][:32],device=DEV)
    _,last,_=b.features(b.model(c['H'],57),x,57);lead,_=lead_components(last,yy,c['seed']);itm,tr=itm_score(last,yy,c['seed']);ib,detail=ibfs_score(x,c['H'],57,c['seed'])
    write(O/'smoke.json',dict(status='PASS',head_NTK_diagonal_error=error,DVA_evolution_error=diff,gram_singular_equivalence=True,LEAD=lead,ITM=itm,IBFS=ib,case=c['slug']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('--shard',type=int,default=0);A=p.parse_args();b.A=A;O.mkdir(exist_ok=True)
    log('started',mode=A.mode,shard=A.shard,torch=torch.__version__,gpu=torch.cuda.get_device_name())
    if A.mode in ['adapt','evaluate']:getattr(b,A.mode)()
    else:globals()[A.mode]()
