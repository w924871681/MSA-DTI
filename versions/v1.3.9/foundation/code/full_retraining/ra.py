"""Original RA numerical implementation with freshly trained inputs."""
from common import *
from inputs import bit_rows
from functools import lru_cache
from vendor.configs import EncoderConfig
from vendor.encoder import Encoder
from vendor.data import StatSpec
from vendor.distance import MMDDistance
from vendor.ranking import ListMLELoss
import zipfile
import representatives
u=rt;DEVICE=DEV;BASE=OUT;OUT=BASE/'baselines/ra'
BANK=FROZEN['candidate_bank'];NORM=read(CODE/'protocol/E/normalization.json')
HK=[(1,10),(1,20),(4,10),(4,20)]
CAPS={k:(v['max_parameters'],v['max_operations']) for k,v in FROZEN['deployment_budgets'].items()}
def source_state(h,i):return torch.load(source_path(h,i),map_location='cpu',weights_only=False)['state_dict']
def log(event,**kw):print(json.dumps(dict(event=event,time=time.time(),**kw)),flush=True)
def prefix(stage,c):
    from common import prefix as fresh_prefix
    return fresh_prefix(stage,c)[0]
def prepare_fresh():
    for sub in ['specs','checkpoints','logs','source_raw']:(OUT/sub).mkdir(exist_ok=True,parents=True)
    history={}
    for stage in ['C','D']:
        history[stage]={}
        for c in cases(stage):
            rec=read(BASE/'responses'/stage/c['slug']/'complete.json')
            history[stage][c['slug']]={str(r['arch']):dict(assessment_mse=r['assessment_mse']) for r in rec['records']}
    write(OUT/'historical_experience.json',history)
    with zipfile.ZipFile(RAW) as z:
        for r in read(CODE/'native/protocol/source_development.json')['machines']:
            if r['group']!='source':continue
            data=z.read(r['member']);assert hashlib.sha256(data).hexdigest()==r['member_sha256']
            dest=OUT/'source_raw'/Path(r['member']).name
            if dest.exists():assert dest.read_bytes()==data
            else:dest.write_bytes(data)
    seal('preparation_complete.json',dict(historical_sha256=file_hash(OUT/'historical_experience.json'),mode='fresh source and C/D fits',sampling_protocol_sha256=file_hash(CODE/'protocol/representative_inputs.json')))

def seal(name, payload):
    path=OUT/name; write(path,payload)
    write(path.with_suffix('.sha256.json'),dict(file=path.name,sha256=file_hash(path)))

def verify_seal(name):
    path=OUT/name
    assert file_hash(path)==read(path.with_suffix('.sha256.json'))['sha256'], name
    return read(path)

def profile(h):
    return {i:tuple(u.profile_arch(u.ARCH[i],96,25,h)) for i in BANK}

def feasible(h,tier):
    return [i for i,p in profile(h).items() if all(x<=y for x,y in zip(p,CAPS[tier]))]

def key(c): return c['slug']

def reduce_spec(x,y,seed):
    from sklearn.cluster import MiniBatchKMeans
    flat=x.reshape(len(x),-1).astype(np.float32)
    km=MiniBatchKMeans(n_clusters=50,random_state=seed,n_init=3,batch_size=256,max_iter=50)
    labels=km.fit_predict(flat)
    indices=[]; weights=[]
    for j in range(50):
        ix=np.flatnonzero(labels==j)
        if not len(ix):continue
        ds=np.square(flat[ix]-km.cluster_centers_[j]).sum(1)
        indices.append(int(ix[np.argmin(ds)])); weights.append(len(ix)/len(flat))
    ix=np.array(indices,dtype=np.int64)
    return dict(Z=flat[ix],beta=np.array(weights,dtype=np.float32),y=y[ix].astype(np.float32),
                indices=ix,n_full=np.array(len(flat)))

def source_specs():
    for h in [1,4]:
        path=OUT/f'specs/source_H{h}.npz'
        if path.exists():continue
        xs=[];ys=[];machines=[]
        for m in read(CODE/'native/protocol/source_development.json')['machines']:
            if m['group']!='source':continue
            r=bit_rows(RAW,m['member'],'float')
            r=r[(r['timestamp']>=m['source_first_seconds'])&(r['timestamp']<m['source_end_exclusive_seconds'])]
            f=causal_features(r['timestamp'],r['raw'],NORM)
            origins=np.arange(95,len(r)-h)
            y=r['raw'][origins[:,None]+np.arange(1,h+1),3]
            valid=np.isfinite(y).all(1)&(y>=0).all(1)
            xs.append(np.stack([f[o-95:o+1] for o in origins[valid]]));ys.append((y[valid]/100).astype(np.float32))
            machines.append(m['vm_id'])
        x=np.concatenate(xs);y=np.concatenate(ys)
        reduced=representatives.source(h,x,y)
        z=torch.tensor(reduced['Z'].reshape(-1,96,25),device=DEVICE)
        predictions=[]
        for i in BANK:
            m=u.build(i,h,source_state(h,i),20261115);m.eval()
            with u.candidate_backend_context(u.ARCH[i],DEVICE,'gru-native'),torch.no_grad():predictions.append(m(z).cpu().numpy())
        np.savez_compressed(path,**reduced,model_y=np.stack(predictions))
        log('source_spec',h=h,full_windows=len(x),representatives=len(z),source_vms=machines)

def spec(stage,slug):
    p=OUT/f'specs/source_H{slug}.npz' if stage=='source' else OUT/'specs'/stage/(slug+'.npz')
    with np.load(p) as f:return {k:torch.tensor(f[k],device=DEVICE) for k in f.files if k in ['Z','beta','y','model_y']}

def distance(q,s,encoder=None,raw_gamma=None,return_parts=False):
    """Kernel-reuse optimization of author's regression conditional MMD.

    All candidates have the same source-window Z/beta. Conditional weights vary
    by their predictions. Comparison with unmodified author distance is audited.
    """
    zq,zs=q['Z'],s['Z'];gamma=.1 if raw_gamma is None else raw_gamma
    if encoder is not None:zq,zs=encoder(zq),encoder(zs)
    kqq=torch.exp(-gamma*torch.cdist(zq,zq).square())
    kss=torch.exp(-gamma*torch.cdist(zs,zs).square())
    kqs=torch.exp(-gamma*torch.cdist(zq,zs).square())
    bq,bs=q['beta'],s['beta']
    marginal=bq@kqq@bq+bs@kss@bs-2*bq@kqs@bs
    cond=[]
    for h in range(q['y'].shape[1]):
        yq=q['y'][:,h];ys=s['model_y'][:,:,h]
        combined=torch.cat([yq.unsqueeze(0).expand(len(BANK),-1),ys],1)
        quantiles=torch.nanquantile(combined,torch.linspace(0,1,11,device=DEVICE),dim=1).T
        lower=quantiles[:,:-1].clone();upper=quantiles[:,1:].clone();upper[:,-1]+=1e-6
        mq=(yq[None,None,:]>=lower[:,:,None])&(yq[None,None,:]<upper[:,:,None])
        ms=(ys[:,None,:]>=lower[:,:,None])&(ys[:,None,:]<upper[:,:,None])
        wq=mq*bq;ws=ms*bs
        cm=(torch.einsum('bik,kl,bil->bi',wq,kqq,wq)+torch.einsum('bik,kl,bil->bi',ws,kss,ws)
            -2*torch.einsum('bik,kl,bil->bi',wq,kqs,ws))
        cond.append((cm*(mq.any(-1)&ms.any(-1))).sum(1))
    conditional=torch.stack(cond).mean(0)
    result=marginal+conditional
    if not torch.isfinite(result).all():raise RuntimeError('Nonfinite distance')
    return (result,marginal,conditional) if return_parts else result

def encoder_new(seed):
    u.seed(seed)
    return Encoder(EncoderConfig(d_main=64,n_features=2400,n_num_features=2400,numerical_embedding_config=None,
        normalization='BatchNorm1d',n_blocks=2,dropout0=.1,dropout1=.1)).to(DEVICE)

def quality(stage,c):
    a=experience()[stage][key(c)]
    return np.array([a[str(i)]['assessment_mse'] for i in BANK])

def experience():return read(OUT/'historical_experience.json')

def prefetch():
    # CPU-only preprocessing of independent query tasks while C fitting runs.
    for stage in ['C','D','E','azure']:
        for n,c in enumerate(cases(stage)):
            path=OUT/'specs'/stage/(key(c)+'.npz')
            if not path.exists():
                d=prefix(stage,c);s=representatives.query(stage,c,d)
                path.parent.mkdir(exist_ok=True);np.savez_compressed(path,**s)
            if (n+1)%20==0:log('prefetch',stage=stage,completed=n+1,total=len(cases(stage)))

def ndcg(d,loss):
    # Ordinal relevance avoids giving raw negative MSE to exponential-gain NDCG.
    order=np.argsort(loss,kind='stable'); rel=np.empty(len(loss));rel[order]=np.arange(len(loss)-1,-1,-1)/(len(loss)-1)
    rank=np.argsort(d,kind='stable')[:5];discount=np.log2(np.arange(2,7))
    return float(((2**rel[rank]-1)/discount).sum()/((2**np.sort(rel)[::-1][:5]-1)/discount).sum())

def vendor_audit():
    q=spec('C',key(cases('C')[0]));s=spec('source',1);net=encoder_new(20261115);net.eval()
    calc=MMDDistance(.1,device=DEVICE,task_type='regression')
    with torch.no_grad():
        zq,zs=net(q['Z']),net(s['Z'])
        user=StatSpec(zq,q['beta'],q['y'][:,0])
        cand=[StatSpec(zs,s['beta'],s['model_y'][j,:,0]) for j in range(len(BANK))]
        original=calc.total_mmd(user,cand,batch=True);fast=distance(q,s,net)
        max_abs=float((original-fast).abs().max())
    assert max_abs<5e-5,max_abs
    # Preserve gradient as well as scalar distances on a separate identical encoder.
    a=encoder_new(20261115);b=encoder_new(20261115);a.eval();b.eval()
    za,sa=a(q['Z']),a(s['Z'])
    calc.total_mmd(StatSpec(za,q['beta'],q['y'][:,0]),
        [StatSpec(sa,s['beta'],s['model_y'][j,:,0]) for j in range(len(BANK))],batch=True).sum().backward()
    distance(q,s,b).sum().backward()
    gd=max(float((p.grad-r.grad).abs().max()) for p,r in zip(a.parameters(),b.parameters()))
    assert gd<2e-4,gd
    write(OUT/'vendor_math_audit.json',dict(max_distance_error=max_abs,max_gradient_error=gd,status='PASS'))

def train():
    prep=verify_seal('preparation_complete.json')
    assert file_hash(OUT/'historical_experience.json')==prep['historical_sha256']
    if not (OUT/'vendor_math_audit.json').exists():vendor_audit()
    assert read(OUT/'vendor_math_audit.json')['status']=='PASS'
    history={}
    for h,k in HK:
        ident=f'H{h}_K{k}';done=OUT/'checkpoints'/(ident+'.json')
        if done.exists():history[ident]=read(done);continue
        traincases=[c for c in cases('C') if (c['H'],c['K'])==(h,k)]
        devcases=[c for c in cases('D') if (c['H'],c['K'])==(h,k)]
        net=encoder_new(20261115+h*100+k);s=spec('source',h)
        groups=[{'params':[p for n,p in net.named_parameters() if p.ndim>1], 'weight_decay':1e-4},
                {'params':[p for n,p in net.named_parameters() if p.ndim<=1], 'weight_decay':0.}]
        opt=torch.optim.AdamW(groups,lr=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=5e-6)
        criterion=ListMLELoss(top_k=5,higher_is_better=True)
        best=-1;bestepoch=0;trace=[];rng=np.random.default_rng(20261115+h*100+k)
        for epoch in range(51):
            tic=time.perf_counter();losses=[]
            if epoch:
                net.train();order=rng.permutation(len(traincases))
                for start in range(0,len(order),4):
                    opt.zero_grad(set_to_none=True);batch=order[start:start+4]
                    for j in batch:
                        c=traincases[j];q=spec('C',key(c))
                        loss=criterion(-distance(q,s,net).unsqueeze(0),-torch.tensor(quality('C',c),device=DEVICE).float().unsqueeze(0))
                        (loss/len(batch)).backward();losses.append(float(loss.detach()))
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
                sched.step()
            net.eval()
            with torch.no_grad():
                val=np.mean([ndcg(distance(spec('D',key(c)),s,net).cpu().numpy(),quality('D',c)) for c in devcases])
                tr=np.mean([ndcg(distance(spec('C',key(c)),s,net).cpu().numpy(),quality('C',c)) for c in traincases])
            trace.append(dict(epoch=epoch,loss=float(np.mean(losses)) if losses else None,train_ndcg5=float(tr),dev_ndcg5=float(val),seconds=time.perf_counter()-tic))
            if val>best+1e-10:
                best=val;bestepoch=epoch;torch.save({n:p.detach().cpu() for n,p in net.state_dict().items()},OUT/'checkpoints'/(ident+'.pt'))
            log('metric_training',setting=ident,**trace[-1],best_epoch=bestepoch)
            if epoch-bestepoch>=15:break
        p=dict(best_epoch=bestepoch,best_dev_ndcg5=float(best),trace=trace,
            sha256=file_hash(OUT/'checkpoints'/(ident+'.pt')))
        write(done,p);history[ident]=p
    seal('training_complete.json',history)

def trained(h,k):
    net=encoder_new(20261115+h*100+k)
    net.load_state_dict(torch.load(OUT/'checkpoints'/f'H{h}_K{k}.pt',map_location=DEVICE,weights_only=True));net.eval()
    return net
