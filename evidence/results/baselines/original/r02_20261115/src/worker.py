"""R02: conventional matching controls and faithfully identified literature ports.
All learning/selection reads source/C/D/prefix only. Evaluation requires a seal.
"""
import os,sys,json,time,hashlib,argparse,copy
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs';I=R/'inputs'
B=R.parent/'r01_20261115_0412';BO=B/'outputs';CODE=B/'code'
sys.path[:0]=[str(CODE),str(CODE/'native/src')]
import torch,numpy as np
from inputs import cases,read,file_hash,metrics,truth
from msa_dti import runtime as u
from msa_dti.prefix import prefix_selection,DTYPE
from msa_dti.features import causal_features
from vendor.encoder import Encoder
from vendor.configs import EncoderConfig
from vendor.ranking import ListMLELoss
from functools import lru_cache
CFG=read(BO/'config.json');BANK=CFG['bank'];CAPS=CFG['caps'];NORM=read(CODE/'protocol/E/normalization.json');DEV=u.DEVICE
HK=[(1,10),(1,20),(4,10),(4,20)]

def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(x,indent=2,allow_nan=False));os.replace(q,p)
def log(event,**kw):print(json.dumps(dict(time=time.time(),event=event,**kw)),flush=True)
def seal(p,x):write(p,x);write(p.with_suffix('.sha256.json'),dict(sha256=file_hash(p)))
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def prefix(stage,c):return prefix_selection(c,(I if stage in ['C','D'] else BO)/'prefixes'/stage/(c['slug']+'.bin'),NORM)
def infer(m,x,i):
    m.eval();out=[]
    with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'),torch.no_grad():
        for j in range(0,len(x),256):out.append(m(torch.as_tensor(x[j:j+256],device=DEV)).cpu().numpy())
    return np.concatenate(out)
def model(h,i):return u.build(i,h,load(BO/f'weights/H{h}_A{i}.pt')['state_dict'],20261115)
@lru_cache(maxsize=450)
def spec(stage,slug):
    p=I/f'specs/source_H{slug}.npz' if stage=='source' else I/'specs'/stage/(slug+'.npz')
    with np.load(p) as z:return {k:torch.as_tensor(z[k],device=DEV) for k in ['Z','beta','y']+(['model_y'] if stage=='source' else [])}
@lru_cache(maxsize=1)
def hist():return read(BO/'historical_experience.json')
def quality(stage,c):return np.array([hist()[stage][c['slug']][str(i)]['assessment_mse'] for i in BANK])
def ndcg(d,y):
    order=np.argsort(y,kind='stable');rel=np.empty(len(y));rel[order]=np.arange(len(y)-1,-1,-1)/(len(y)-1)
    dc=np.log2(np.arange(2,7));rr=np.argsort(d,kind='stable')[:5]
    return float(((2**rel[rr]-1)/dc).sum()/((2**np.sort(rel)[::-1][:5]-1)/dc).sum())
def encoder(h,k):
    u.seed(20261115+h*100+k)
    return Encoder(EncoderConfig(d_main=64,n_features=2400,n_num_features=2400,numerical_embedding_config=None,
        normalization='BatchNorm1d',n_blocks=2,dropout0=.1,dropout1=.1)).to(DEV)

def dist(q,s,net,gamma=.1,mode='original'):
    zq,zs=net(q['Z']),net(s['Z']);bq,bs=q['beta'],s['beta']
    qq=torch.exp(-gamma*torch.cdist(zq,zq).square());ss=torch.exp(-gamma*torch.cdist(zs,zs).square());qs=torch.exp(-gamma*torch.cdist(zq,zs).square())
    mar=bq@qq@bq+bs@ss@bs-2*bq@qs@bs
    parts=[]
    for h in range(q['y'].shape[1]):
        yq=q['y'][:,h];ys=s['model_y'][:,:,h]
        if mode=='joint':
            # Conventional product kernel k_x k_y; output bandwidth uses source values only.
            vals=ys.flatten();v=torch.pdist(vals[:,None]).square();g=1/torch.clamp(v[v>0].median(),min=1e-8)
            lqq=torch.exp(-g*(yq[:,None]-yq[None,:]).square())
            lss=torch.exp(-g*(ys[:,:,None]-ys[:,None,:]).square())
            lqs=torch.exp(-g*(yq[None,:,None]-ys[:,None,:]).square())
            parts.append(torch.einsum('i,ij,j->',bq,qq*lqq,bq)+torch.einsum('i,bij,j->b',bs,ss*lss,bs)-2*torch.einsum('i,bij,j->b',bq,qs*lqs,bs))
            continue
        edges=torch.quantile(torch.cat([yq[None].expand(len(BANK),-1),ys],1),torch.linspace(0,1,11,device=DEV),dim=1).T
        lo,hi=edges[:,:-1].clone(),edges[:,1:].clone();hi[:,-1]+=1e-6
        mq=(yq[None,None,:]>=lo[:,:,None])&(yq[None,None,:]<hi[:,:,None]);ms=(ys[:,None,:]>=lo[:,:,None])&(ys[:,None,:]<hi[:,:,None])
        wq,ws=mq*bq,ms*bs
        d=torch.einsum('bik,kl,bil->bi',wq,qq,wq)+torch.einsum('bik,kl,bil->bi',ws,ss,ws)-2*torch.einsum('bik,kl,bil->bi',wq,qs,ws)
        if mode=='original':d=d*(mq.any(-1)&ms.any(-1))
        parts.append(d.sum(1))
    result=torch.stack(parts).mean(0)
    return result if mode=='joint' else mar+result

def source():
    records=read(CODE/'native/protocol/source_development.json')['machines']
    for h in [1,4]:
        xs=[];ys=[]
        for m in records:
            if m['group']!='source':continue
            raw=np.genfromtxt(I/'source_raw'/Path(m['member']).name,delimiter=';',skip_header=1)
            raw=raw[(raw[:,0]>=m['source_first_seconds'])&(raw[:,0]<m['source_end_exclusive_seconds'])]
            f=causal_features(raw[:,0].astype(np.int64),raw[:,1:],NORM);orig=np.arange(95,len(raw)-h)
            y=raw[orig[:,None]+np.arange(1,h+1),4];valid=np.isfinite(y).all(1)&(y>=0).all(1)
            xs.append(np.stack([f[o-95:o+1] for o in orig[valid]]));ys.append((y[valid]/100).astype(np.float32))
        x,y=np.concatenate(xs),np.concatenate(ys);pred=np.stack([infer(model(h,i),x,i) for i in BANK])
        with np.load(I/f'specs/source_H{h}.npz') as z:
            assert np.array_equal(x[z['indices']].reshape(len(z['indices']),-1),z['Z'])
            drift=float(np.max(np.abs(pred[:,z['indices']]-z['model_y'])));assert drift<1e-5,drift
        np.savez_compressed(O/f'source_full_H{h}.npz',x=x,y=y,model_y=pred)
        log('source_full',H=h,n=len(x),representative_output_drift=drift)
    write(O/'source.done.json',dict(status='PASS'))

def train_one(h,k,mode,gamma):
    name=f'H{h}_K{k}_{mode}_{gamma}';path=O/'checkpoints'/(name+'.pt');path.parent.mkdir(exist_ok=True)
    net=encoder(h,k);s=spec('source',h);tr=[c for c in cases('C') if (c['H'],c['K'])==(h,k)];dv=[c for c in cases('D') if (c['H'],c['K'])==(h,k)]
    opt=torch.optim.AdamW([dict(params=[p for p in net.parameters() if p.ndim>1],weight_decay=1e-4),dict(params=[p for p in net.parameters() if p.ndim<=1],weight_decay=0)],lr=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=5e-6);criterion=ListMLELoss(top_k=5,higher_is_better=True)
    rng=np.random.default_rng(20261115+h*100+k);best=-1;bestep=0;trace=[]
    for ep in range(51):
        losses=[]
        if ep:
            net.train();order=rng.permutation(len(tr))
            for start in range(0,len(order),4):
                opt.zero_grad(set_to_none=True);batch=order[start:start+4]
                for j in batch:
                    c=tr[j];loss=criterion(-dist(spec('C',c['slug']),s,net,gamma,mode)[None],-torch.tensor(quality('C',c),device=DEV,dtype=torch.float32)[None]);(loss/len(batch)).backward();losses.append(float(loss.detach()))
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            value=float(np.mean([ndcg(dist(spec('D',c['slug']),s,net,gamma,mode).cpu().numpy(),quality('D',c)) for c in dv]))
        trace.append(dict(epoch=ep,dev_ndcg=value,loss=float(np.mean(losses)) if losses else None))
        if value>best+1e-10:best=value;bestep=ep;torch.save(net.state_dict(),path)
        if ep-bestep>=15:break
    rec=dict(name=name,H=h,K=k,mode=mode,gamma=gamma,best_epoch=bestep,dev_ndcg=best,trace=trace,path=str(path),sha256=file_hash(path));write(path.with_suffix('.json'),rec)
    log('metric_trained',name=name,best_epoch=bestep,dev_ndcg=best)
    return rec
def train():
    h,k=HK[A.shard];records=[]
    for mode in ['original','complete']:
        for gamma in [.001,.01,.1,1.]:records.append(train_one(h,k,mode,gamma))
    write(O/f'train_{A.shard}.json',records)

class Probe(torch.nn.Module):
    def __init__(self,h):super().__init__();self.net=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(2400,64),torch.nn.ReLU(),torch.nn.Linear(64,h))
    def forward(self,x):return self.net(x)
def fit_probe(base,x,y,h,steps,seed):
    u.seed(seed);m=Probe(h).to(DEV)
    if base is not None:m.load_state_dict(base)
    xx=torch.as_tensor(x,device=DEV);yy=torch.as_tensor(y,device=DEV);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=0)
    gen=torch.Generator(device=DEV).manual_seed(seed)
    for j in range(steps):
        ids=torch.randint(len(xx),(min(128,len(xx)),),generator=gen,device=DEV);opt.zero_grad(set_to_none=True)
        loss=((m(xx[ids])-yy[ids])**2).mean();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    with torch.no_grad():error=float(((m(xx)-yy)**2).mean())
    state={n:p.detach().clone() for n,p in m.state_dict().items()}
    delta=None if base is None else torch.cat([(state[n]-base[n]).flatten() for n in state])
    return state,delta,error
def pave_source():
    for h in [1,4]:
        with np.load(O/f'source_full_H{h}.npz') as z:x,y,pred=z['x'],z['y'],z['model_y']
        base,_,err=fit_probe(None,x,y,h,600,20261115+h)
        vs=[];errs=[]
        for j,i in enumerate(BANK):
            _,v,e=fit_probe(base,x,pred[j],h,200,20261115+h);vs.append(v);errs.append(e)
        torch.save(dict(base=base,vectors=torch.stack(vs)),O/f'pave_source_H{h}.pt')
        write(O/f'pave_source_H{h}.json',dict(base_pretrain_mse=err,model_fit_mse=errs,vector_norms=[float(v.norm()) for v in vs],steps=200,base_steps=600))
        log('pave_source',H=h,fit_mse_max=max(errs))

def features(m,x,i):
    """First/last encoder representations, exactly before the output head.
    Multi-layer GRU is manually unrolled with its original gates for first-layer access.
    """
    m.eval()
    with torch.no_grad():
        fam=u.ARCH[i].family
        if fam=='MLP':
            a=x.flatten(1);ff=None
            for layer in list(m.net.children())[:-1]:
                a=layer(a)
                if isinstance(layer,torch.nn.ReLU) and ff is None:ff=a
            return ff,a,m(x)
        if fam=='TCN':
            a=x.transpose(1,2);ff=None
            for layer in m.blocks:
                a=layer(a)
                if ff is None:ff=a[:,:,-1]
            return ff,a[:,:,-1],m(x)
        a=x;ff=None
        for layer in range(m.rnn.num_layers):
            h=torch.zeros(len(x),m.rnn.hidden_size,device=DEV);seq=[]
            wi=getattr(m.rnn,f'weight_ih_l{layer}');wh=getattr(m.rnn,f'weight_hh_l{layer}')
            bi=getattr(m.rnn,f'bias_ih_l{layer}');bh=getattr(m.rnn,f'bias_hh_l{layer}')
            for t in range(x.shape[1]):
                ir,iz,inn=torch.nn.functional.linear(a[:,t],wi,bi).chunk(3,1);hr,hz,hn=torch.nn.functional.linear(h,wh,bh).chunk(3,1)
                rr=torch.sigmoid(ir+hr);zz=torch.sigmoid(iz+hz);nn=torch.tanh(inn+rr*hn);h=(1-zz)*nn+zz*h;seq.append(h)
            a=torch.stack(seq,1)
            if ff is None:ff=h
        p=m(x);assert torch.allclose(m.head(h),p,atol=2e-6,rtol=1e-5)
        return ff,h,p

def overlap(a,b):
    result=[]
    for h in range(a.shape[-1]):
        edges=np.quantile(np.concatenate([a[:,h],b[:,h]]),np.linspace(0,1,11));hi=edges[1:].copy();hi[-1]+=1e-6
        ma=((a[:,h,None]>=edges[:-1])&(a[:,h,None]<hi)).any(0);mb=((b[:,h,None]>=edges[:-1])&(b[:,h,None]<hi)).any(0)
        result.append(int((ma&mb).sum()))
    return result

def stable_cka(a,b):
    """Same RBF CKA in float64; explicit zero-information extension is logged."""
    kernels=[]
    for z in [a,b]:
        z=z.double();d=torch.cdist(z,z).square();positive=d[d>0]
        if not len(positive):return 0.,'constant_representation_zero_information_extension'
        kernel=torch.exp(-.5*d/positive.median());kernel=kernel-kernel.mean(0)-kernel.mean(1)[:,None]+kernel.mean();kernels.append(kernel)
    a,b=kernels;den=torch.sqrt((a*a).sum()*(b*b).sum())
    if den<=1e-24:return 0.,'zero_centered_kernel_zero_information_extension'
    return float((a*b).sum()/den),'float64_equivalent_formula'

def score():
    from template_core import DL_score,PL_score,TA_score
    h,k=HK[A.shard];s=spec('source',h)
    trained=read(O/f'train_{A.shard}.json');nets={};chosen={}
    for mode in ['original','complete']:
        best=max([r for r in trained if r['mode']==mode],key=lambda r:r['dev_ndcg']);net=encoder(h,k);net.load_state_dict(load(best['path']));net.eval();nets[mode]=net;chosen[mode]=best
    original=encoder(h,k);original.load_state_dict(load(I/'checkpoints'/f'H{h}_K{k}.pt'));original.eval()
    pv=load(O/f'pave_source_H{h}.pt');base={n:v.to(DEV) for n,v in pv['base'].items()};mv=pv['vectors'].to(DEV)
    with np.load(O/f'source_full_H{h}.npz') as z:full_y=z['model_y']
    scores=[];supports=[];fits=[];feataud=[];undefined=[]
    for stage in ['C','D','E','azure']:
        cc=[c for c in cases(stage) if (c['H'],c['K'])==(h,k)]
        for pos,c in enumerate(cc):
            checkpoint=O/'score_cases'/stage/(c['slug']+'.json')
            if checkpoint.exists():
                done=read(checkpoint);scores.append(done['score']);supports.extend(done['support']);fits.extend(done['fit']);feataud.extend(done['features']);undefined.extend(done['undefined']);continue
            starts=[len(v) for v in [supports,fits,feataud,undefined]]
            q=spec(stage,c['slug']);d=prefix(stage,c);methods={}
            with torch.no_grad():
                methods['RA-bandwidth']=dist(q,s,nets['original'],chosen['original']['gamma']).cpu().tolist()
                methods['RA-completebins']=dist(q,s,original,.1,'complete').cpu().tolist()
                methods['RA-complete-trained']=dist(q,s,nets['complete'],chosen['complete']['gamma'],'complete').cpu().tolist()
                methods['Joint-MMD']=dist(q,s,original,.1,'joint').cpu().tolist()
            if stage in ['C','D']:
                # No PAVE/TEMPLATE parameter is selected from C/D. Their extra
                # diagnostic evaluations are not needed for target comparison.
                for j,i in enumerate(BANK):supports.append(dict(stage=stage,slug=c['slug'],arch=i,compressed=overlap(q['y'].cpu().numpy(),s['model_y'][j].cpu().numpy()),full_source=overlap(q['y'].cpu().numpy(),full_y[j]),full_both=overlap(d['yv'],full_y[j])))
                row=dict(stage=stage,slug=c['slug'],VM=c['VM'],H=h,K=k,scores=methods,template_code=None,template_paper=None)
                scores.append(row);write(checkpoint,dict(score=row,support=supports[starts[0]:],fit=[],features=[],undefined=[]));continue
            _,tv,loss=fit_probe(base,d['Xv'],d['yv'],h,200,c['seed'])
            cosine=torch.nn.functional.cosine_similarity(mv,tv[None],dim=1,eps=1e-12)
            methods['PAVE-formula']=(-cosine).cpu().tolist();fits.append(dict(stage=stage,slug=c['slug'],fit_mse=loss,vector_norm=float(tv.norm())))
            # 256 evenly spaced prefix observations, no future labels. Mean pool window 25 fixed.
            ix=np.linspace(0,len(d['Xv'])-1,min(256,len(d['Xv']))).astype(int);x=torch.tensor(d['Xv'][ix],device=DEV)
            trend=torch.nn.functional.avg_pool1d(torch.nn.functional.pad(x.transpose(1,2),(12,12),mode='replicate'),25,stride=1).transpose(1,2)
            terms=[];paperterms=[]
            for j,i in enumerate(BANK):
                m=model(h,i);first,last,p=features(m,x,i);_,tr,_=features(m,trend,i)
                u.seed(c['seed']+i)
                dl=DL_score(last.cpu().numpy(),tr.cpu().numpy());pl=PL_score(last.cpu().numpy());caught=None
                try:ta=TA_score(last.cpu().numpy(),first.cpu().numpy())
                except ValueError as exc:
                    if 'math domain error' not in str(exc):raise
                    ta=float('nan');caught='author_CKA_negative_distance_roundoff_math_domain_error'
                values=[dl,pl,ta]
                values=np.asarray(values,dtype=float);pt=values.copy();pt[1]=PL_score(tr.cpu().numpy())
                if not np.isfinite(values).all() or not np.isfinite(pt).all():
                    reasons=[caught] if caught else [];raw=[float(v) if np.isfinite(v) else None for v in values]
                    if not np.isfinite(values[2]):
                        values[2],reason=stable_cka(first,last);pt[2]=values[2];reasons.append(reason)
                    if not np.isfinite(values[0]):values[0]=pt[0]=0.;reasons.append('undefined_Pearson_zero_information_extension')
                    if not np.isfinite(values[1]):values[1]=0.;reasons.append('undefined_PL_zero_information_extension')
                    if not np.isfinite(pt[1]):pt[1]=0.;reasons.append('undefined_trend_PL_zero_information_extension')
                    undefined.append(dict(stage=stage,slug=c['slug'],arch=i,raw=raw,reasons=reasons))
                terms.append(values.tolist());paperterms.append(pt.tolist())
                # Same prefix, frozen candidate predictions: conventional zero-step validation control.
                if j==0:methods['Zero-step-validation']=[]
                methods['Zero-step-validation'].append(float(np.square(p.cpu().numpy().astype(float)-d['yv'][ix]).mean()))
                if pos==0:feataud.append(dict(stage=stage,arch=i,family=u.ARCH[i].family,first_shape=list(first.shape),last_shape=list(last.shape)))
                redq=q['y'].cpu().numpy();reds=s['model_y'][j].cpu().numpy()
                supports.append(dict(stage=stage,slug=c['slug'],arch=i,compressed=overlap(redq,reds),full_source=overlap(redq,full_y[j]),full_both=overlap(d['yv'],full_y[j])))
            # Normalize only within each deployment-feasible bank, below.
            scores.append(dict(stage=stage,slug=c['slug'],VM=c['VM'],H=h,K=k,scores=methods,template_code=terms,template_paper=paperterms))
            write(checkpoint,dict(score=scores[-1],support=supports[starts[0]:],fit=fits[starts[1]:],features=feataud[starts[2]:],undefined=undefined[starts[3]:]))
            if (pos+1)%5==0:log('scored',setting=f'H{h}K{k}',stage=stage,done=pos+1,total=len(cc))
    write(O/f'raw_scores_{A.shard}.json',scores);write(O/f'full_support_{A.shard}.json',supports);write(O/f'pave_fit_{A.shard}.json',fits)
    write(O/f'feature_audit_{A.shard}.json',feataud);write(O/f'train_choice_{A.shard}.json',chosen)
    write(O/f'template_undefined_{A.shard}.json',undefined)

def select():
    rows=[]
    for shard in range(4):
        for r in read(O/f'raw_scores_{shard}.json'):
            if r['stage'] not in ['E','azure']:continue
            p={i:tuple(u.profile_arch(u.ARCH[i],96,25,r['H'])) for i in BANK}
            for tier,cap in CAPS.items():
                ids=[i for i in BANK if all(a<=b for a,b in zip(p[i],cap))];ix=[BANK.index(i) for i in ids]
                methods={key:np.asarray(v)[ix] for key,v in r['scores'].items()}
                for field,key in [('template_code','TEMPLATE-code-ext'),('template_paper','TEMPLATE-paper-ext')]:
                    t=np.array(r[field])[ix];span=t.max(0)-t.min(0);scaled=np.divide(t-t.min(0),span,out=np.zeros_like(t),where=span>0)
                    methods[key]=-scaled.sum(1)
                for method,v in methods.items():
                    j=min(range(len(ids)),key=lambda j:(float(v[j]),*p[ids[j]],ids[j]))
                    rows.append({key:r[key] for key in ['stage','slug','VM','H','K']}|dict(budget=tier,method=method,arch=ids[j],score=float(v[j])))
    seal(O/'selections.json',rows);log('all_new_choices_sealed',n=len(rows))

def statepath(stage,c,i):
    p=BO/'adapted'/stage/c['slug']/f'A{i}.pt'
    return p if p.exists() else O/'adapted'/stage/c['slug']/f'A{i}.pt'
def adapt():
    rows=read(O/'selections.json');new=[]
    for pos,(stage,c) in enumerate([(s,c) for s in ['E','azure'] for c in cases(s)]):
        if pos%4!=A.shard:continue
        ids=sorted({r['arch'] for r in rows if r['stage']==stage and r['slug']==c['slug']})
        for i in ids:
            p=statepath(stage,c,i)
            if p.exists():continue
            d=prefix(stage,c);xs,ys=[torch.tensor(d[t],device=DEV) for t in ['Xs','ys']];m=u.build(i,c['H'],load(BO/f"weights/H{c['H']}_A{i}.pt")['state_dict'],c['seed'])
            with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
                u.seed(c['seed']);opt=torch.optim.SGD(m.parameters(),lr=.01)
                for _ in range(50):
                    m.train();opt.zero_grad(set_to_none=True);((m(xs)-ys)**2).mean().backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            val=infer(m,d['Xv'],i);loss=float(np.square(val.astype(float)-d['yv'].astype(float)).mean())
            p.parent.mkdir(exist_ok=True,parents=True);torch.save({n:v.detach().cpu() for n,v in m.state_dict().items()},p)
            rec=dict(stage=stage,slug=c['slug'],arch=i,validation_mse=loss,validation_abs_drift=abs(loss-hist()[stage][c['slug']][str(i)]['validation_mse']),sha256=file_hash(p))
            write(p.with_suffix('.json'),rec);new.append(rec)
        if pos%20 in range(4):log('adapt_progress',case_index=pos,new_models=len(new))
    write(O/f'adapt_{A.shard}.json',new)

def evaluate():
    rows=read(O/'selections.json');assert file_hash(O/'selections.json')==read(O/'selections.sha256.json')['sha256']
    log('evaluation_after_seal',sha256=file_hash(O/'selections.json'));out=[]
    for pos,(stage,c) in enumerate([(s,c) for s in ['E','azure'] for c in cases(s)]):
        if pos%4!=A.shard:continue
        rr=[r for r in rows if r['stage']==stage and r['slug']==c['slug']]
        raw=(BO/'future_carriers'/stage/(c['slug']+'.bin')).read_bytes();assert hashlib.sha256(raw).hexdigest()==c['future_hash']
        y,valid=truth(c,raw);a=np.frombuffer(raw,dtype=DTYPE);f=causal_features(a['timestamp'],a['raw'],NORM);orig=np.arange(c['T'],c['T']+c['B']);x=np.stack([f[o-95:o+1] for o in orig]);cache={}
        for r in rr:
            i=r['arch']
            if i not in cache:
                path=statepath(stage,c,i);m=u.build(i,c['H'],load(path),c['seed']);pred=infer(m,x,i)[valid];cache[i]=metrics(pred,y)
                dest=O/'predictions'/stage/c['slug']/f'A{i}.npz';dest.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest,prediction=pred,truth=y)
            out.append(r|cache[i])
    write(O/f'scores_{A.shard}.json',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('--shard',type=int,default=0);A=p.parse_args();O.mkdir(exist_ok=True)
    log('started',mode=A.mode,shard=A.shard,torch=torch.__version__,gpu=torch.cuda.get_device_name());globals()[A.mode]()
