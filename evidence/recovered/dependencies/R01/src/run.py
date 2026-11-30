"""R01: fixed-bank Reuse-Aware migration; no novel mechanism is claimed.

Stages are resumable and never train on E/Azure outcomes. Future scoring requires
the global selection seal. Original MSA-DTI assets are accessed read-only.
"""
import sys
sys.dont_write_bytecode = True
import os, json, hashlib, io, zipfile, tarfile, time, traceback, platform, argparse
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
CODE = Path('E:/MSA-DTI/code')
WORK = CODE.parent / 'work'
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / 'native/src'))
from inputs import cases, carrier, digest, file_hash, bit_rows, read, truth, metrics
from msa_dti import runtime as u
from msa_dti.prefix import prefix_selection, DTYPE
from msa_dti.features import causal_features
from vendor.configs import EncoderConfig
from vendor.encoder import Encoder
from vendor.data import StatSpec
from vendor.distance import MMDDistance
from vendor.ranking import ListMLELoss

RAW = WORK / 'downloads/fastStorage.zip'
WEIGHT_ZIP = WORK / 'assets/model-weights.zip'
SUPPLEMENT = WORK / 'assets/supplement-evidence.zip'
BIT = WORK / 'original-evidence-review-v1/bitbrains-s50-original.tar'
AZURE = WORK / 'original-evidence-review-v1/azure-s50-original.tar'
PLAN = read(CODE / 'verification/pipeline_plan.json')
BANK = PLAN['bank']
CAPS = PLAN['caps']
NORM = read(CODE / 'protocol/E/normalization.json')
REF, TAU = 57, .2
DEVICE = u.DEVICE
HK = [(1,10),(1,20),(4,10),(4,20)]
CFG = dict(round='R01', status='exploratory migration, not a novel algorithm',
    bank=BANK, caps=CAPS, hk=HK, train='C: 20 VMs x 4 HK', validation='D: 20 VMs x 4 HK',
    evaluation=['E: 30 VMs x 4 HK', 'azure: 30 VMs x 4 HK'],
    historical_outcomes='C/D actual SGD50 assessment MSE; E/Azure prefix validation MSE only before seal',
    spec=dict(type='weighted actual-window medoids after MiniBatchKMeans', size=50,
        query='validation-prefix windows and observed labels', source='20 source VMs, first 24 hours only',
        input='original 96 x 25 windows flattened without dropping channels',
        output='source candidate predictions; mean of per-horizon conditional MMD'),
    encoder=dict(d_main=64,n_blocks=2,d_multiplier=2,dropout=.1,normalization='BatchNorm1d',plr=False),
    train_settings=dict(seed=20261115,epochs=50,patience=15,batch=4,lr=.001,weight_decay=.0001,
        gamma=.1,top_k_loss=5,checkpoint='D mean ordinal NDCG@5; checkpoint zero eligible',
        optimizer='AdamW; zero decay on normalization and bias; cosine lr to 5e-6'),
    adaptation=dict(steps=50,optimizer='SGD',lr=.01,grad_clip=1,seed='original task seed',backend='gru-native'),
    selection=dict(top_k=1,reference=REF,margin=TAU,
        methods=['RA-direct','RA-guard','Raw-MMD','Source-prior','MSA-original','Full-validation','Reference']),
    limitations=['19 candidates, not a large-library scalability result',
        'VM trajectories stand in for center modeling tasks; no physical multi-center deployment',
        'source weights and complete offline adaptation experience reused, not retrained this round',
        'E/Azure were used in the original paper, not a pristine new external holdout',
        'scalar author interface extended to H outputs; historical center tasks replace model-LOO pseudo tasks',
        'weighted real-window medoids replace optimized synthetic RKME; not an exact author-paper reproduction',
        'validation window labels are additional observed data beyond K adaptation samples'])

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)

def log(event, **kw):
    row=dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),event=event,**kw)
    with (OUT/'logs/events.jsonl').open('a',encoding='utf-8') as fp: fp.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(row,ensure_ascii=True),flush=True)

def seal(name, payload):
    path=OUT/name; write(path,payload)
    write(path.with_suffix('.sha256.json'),dict(file=path.name,sha256=file_hash(path)))

def verify_seal(name):
    path=OUT/name
    assert file_hash(path)==read(path.with_suffix('.sha256.json'))['sha256'], name
    return read(path)

@lru_cache(maxsize=38)
def source_state(h,i):
    return torch.load(OUT/f'weights/H{h}_A{i}.pt',map_location='cpu',weights_only=True)['state_dict']

def profile(h):
    return {i:tuple(u.profile_arch(u.ARCH[i],96,25,h)) for i in BANK}

def feasible(h,tier):
    return [i for i,p in profile(h).items() if all(x<=y for x,y in zip(p,CAPS[tier]))]

def key(c): return c['slug']

def prefix(stage,c):
    path=OUT/'prefixes'/stage/(key(c)+'.bin')
    if not path.exists():
        data=carrier(stage,c,RAW,prefix=True)
        assert digest(data)==c.get('prefix_hash',c.get('prefix_sha256'))
        path.parent.mkdir(exist_ok=True,parents=True);path.write_bytes(data)
    assert file_hash(path)==c.get('prefix_hash',c.get('prefix_sha256'))
    return prefix_selection(c,path,NORM)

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

def collect_archives():
    """Extract only reuse scores and prefix selection evidence, never E future scores."""
    experience_path=OUT/'historical_experience.json'
    if experience_path.exists():return read(experience_path)
    records={s:{} for s in ['C','D','E','azure']}; members=[]
    def get(tf,name):
        raw=tf.extractfile(name).read();members.append(dict(archive=str(tf.name),member=name,sha256=digest(raw)))
        return json.loads(raw)
    with tarfile.open(BIT) as tf:
        names=set(tf.getnames())
        for h in [1,4]:
            for i in BANK:
                name=f'timing_s50_flow_20261104/C_real/fresh_msa/jobs/msa_A{i}_H{h}/scores.json'
                if name not in names:continue
                p=get(tf,name)
                assert p['source_sha256']==file_hash(OUT/f'weights/H{h}_A{i}.pt')
                for r in p['rows']:
                    records['C'].setdefault(r['slug'],{})[str(i)]={k:r[k] for k in ['validation_mse','assessment_mse']}
        for c in cases('E'):
            name=f'timing_s50_flow_20261104/C_real/fresh_E_stage/results/{key(c)}/loose/actions.json'
            p=get(tf,name)
            records['E'][key(c)]={str(r['arch']):dict(validation_mse=r['validation']) for r in p['rows']}
    with zipfile.ZipFile(SUPPLEMENT) as z:
        data=z.read('pipeline_results.tar')
        members.append(dict(archive=str(SUPPLEMENT),member='pipeline_results.tar',sha256=digest(data)))
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        for c in cases('D'):
            p=get(tf,f'panels/n20_s2904/D/{key(c)}.json')
            records['D'][key(c)]={str(i):dict(validation_mse=p['validation']['sgd50'][str(i)],
                assessment_mse=p['assessment']['sgd50'][str(i)]) for i in BANK}
    with tarfile.open(AZURE) as tf:
        for c in cases('azure'):
            p=get(tf,f'azure_s50_19_20261104/E/results/{key(c)}/loose/actions.json')
            records['azure'][key(c)]={str(r['arch']):dict(validation_mse=r['validation']) for r in p['rows']}
    # Nine candidates were never adapted on C in the original archive.
    # Complete the fixed 19-candidate training matrix with actual original-U fits.
    for n,c in enumerate(cases('C')):
        existing=records['C'][key(c)];missing=[i for i in BANK if str(i) not in existing]
        if not missing:continue
        d=prefix('C',c);xs,ys,xv=[torch.tensor(d[t],device=DEVICE) for t in ['Xs','ys','Xv']]
        raw=carrier('C',c,RAW);pre=carrier('C',c,RAW,prefix=True)
        assert digest(raw[len(pre):])==c['post_sha256']
        r=np.frombuffer(raw,dtype=DTYPE);f=causal_features(r['timestamp'],r['raw'],NORM)
        origins=np.arange(c['T'],c['T']+c['B'])
        y=r['raw'][origins[:,None]+np.arange(1,c['H']+1),3]
        mask=np.isfinite(y).all(1)&(y>=0).all(1);y=(y[mask]/100).astype(np.float32)
        x=torch.tensor(np.stack([f[o-95:o+1] for o in origins]),device=DEVICE)
        for i in missing:
            dest=OUT/'new_C_experience'/key(c)/f'A{i}.json';dest.parent.mkdir(exist_ok=True,parents=True)
            if dest.exists():existing[str(i)]=read(dest);continue
            tic=time.perf_counter();model=u.build(i,c['H'],source_state(c['H'],i),c['seed'])
            with u.candidate_backend_context(u.ARCH[i],DEVICE,'gru-native'):
                u.seed(c['seed']);opt=torch.optim.SGD(model.parameters(),lr=.01)
                for _ in range(50):
                    model.train();opt.zero_grad(set_to_none=True)
                    ((model(xs)-ys)**2).mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            vp=infer(model,xv,i);ap=infer(model,x,i)[mask]
            row=dict(validation_mse=float(np.square(vp.astype(np.float64)-d['yv'].astype(np.float64)).mean()),
                assessment_mse=float(metrics(ap,y)['MSE']),provenance='fresh C completion',seconds=time.perf_counter()-tic,
                source_sha256=file_hash(OUT/f"weights/H{c['H']}_A{i}.pt"))
            write(dest,row);np.savez_compressed(dest.with_suffix('.npz'),validation=vp,assessment=ap,assessment_truth=y)
            existing[str(i)]=row
        log('C_experience_completion',completed=n+1,total=80,new_models=len(missing))
    for stage, tasks in records.items():
        assert set(tasks)=={key(c) for c in cases(stage)}, stage
        assert all(set(v)==set(map(str,BANK)) for v in tasks.values()), stage
    write(experience_path,records); write(OUT/'archive_members.json',members)
    return records

def prepare():
    if (OUT/'config.json').exists():assert read(OUT/'config.json')==json.loads(json.dumps(CFG))
    else:seal('config.json',CFG)
    manifest=[]
    for p in [RAW,WEIGHT_ZIP,SUPPLEMENT,BIT,AZURE]:
        manifest.append(dict(path=str(p),bytes=p.stat().st_size,sha256=file_hash(p)))
    with zipfile.ZipFile(WEIGHT_ZIP) as z:
        for h in [1,4]:
            for i in BANK:
                member=f'weights/msa/strong_H{h}_A{i}.pt';b=z.read(member)
                expected=PLAN['original_weights'][f'{h}/{i}']
                if isinstance(expected,dict):expected=expected['sha256']
                assert digest(b)==expected,(h,i)
                (OUT/f'weights/H{h}_A{i}.pt').write_bytes(b)
    manifest += [dict(path=str(p),bytes=p.stat().st_size,sha256=file_hash(p)) for p in
        [CODE/'inputs.py',CODE/'native/src/msa_dti/runtime.py',CODE/'native/src/msa_dti/features.py',
         CODE/'native/src/msa_dti/prefix.py',CODE/'protocol/E/normalization.json',CODE/'verification/pipeline_plan.json']]
    write(OUT/'input_manifest.json',manifest)
    write(OUT/'environment.json',dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,
        numpy=np.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),device=str(DEVICE)))
    collect_archives()
    source_specs()
    for stage in ['C','D','E','azure']:
        for n,c in enumerate(cases(stage)):
            path=OUT/'specs'/stage/(key(c)+'.npz')
            if not path.exists():
                d=prefix(stage,c);s=reduce_spec(d['Xv'],d['yv'],c['seed'])
                path.parent.mkdir(exist_ok=True);np.savez_compressed(path,**s)
            if (n+1)%20==0:log('query_specs',stage=stage,completed=n+1,total=len(cases(stage)))
    seal('preparation_complete.json',dict(specifications=400,bank_weights=38,total_experience_pairs=7600,
        new_C_adaptations=720,historical_pairs=6880,
        config_sha256=file_hash(OUT/'config.json'),historical_sha256=file_hash(OUT/'historical_experience.json')))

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
        reduced=reduce_spec(x,y,20261115+h)
        z=torch.tensor(reduced['Z'].reshape(-1,96,25),device=DEVICE)
        predictions=[]
        for i in BANK:
            m=u.build(i,h,source_state(h,i),20261115);m.eval()
            with u.candidate_backend_context(u.ARCH[i],DEVICE,'gru-native'),torch.no_grad():predictions.append(m(z).cpu().numpy())
        np.savez_compressed(path,**reduced,model_y=np.stack(predictions))
        log('source_spec',h=h,full_windows=len(x),representatives=len(z),source_vms=machines)

@lru_cache(maxsize=450)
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

@lru_cache(maxsize=1)
def experience():return read(OUT/'historical_experience.json')

def prefetch():
    # CPU-only preprocessing of independent query tasks while C fitting runs.
    for stage in ['C','D','E','azure']:
        for n,c in enumerate(cases(stage)):
            path=OUT/'specs'/stage/(key(c)+'.npz')
            if not path.exists():
                d=prefix(stage,c);s=reduce_spec(d['Xv'],d['yv'],c['seed'])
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

@lru_cache(maxsize=4)
def trained(h,k):
    net=encoder_new(20261115+h*100+k)
    net.load_state_dict(torch.load(OUT/'checkpoints'/f'H{h}_K{k}.pt',map_location=DEVICE,weights_only=True));net.eval()
    return net

def bin_coverage(q,s):
    counts=[]
    for h in range(q['y'].shape[1]):
        yq=q['y'][:,h];ys=s['model_y'][:,:,h]
        edges=torch.nanquantile(torch.cat([yq[None,:].expand(len(BANK),-1),ys],1),
            torch.linspace(0,1,11,device=DEVICE),dim=1).T
        lo=edges[:,:-1].clone();hi=edges[:,1:].clone();hi[:,-1]+=1e-6
        a=((yq[None,None,:]>=lo[:,:,None])&(yq[None,None,:]<hi[:,:,None])).any(-1)
        b=((ys[:,None,:]>=lo[:,:,None])&(ys[:,None,:]<hi[:,:,None])).any(-1)
        counts.append((a&b).sum(1))
    return torch.stack(counts).T.cpu().tolist()

def select():
    verify_seal('training_complete.json');hist=read(OUT/'historical_experience.json');rows=[]
    diagnostics=[]
    for stage in ['C','D','E','azure']:
        for c in cases(stage):
            h,k=c['H'],c['K'];s=spec('source',h);q=spec(stage,key(c))
            with torch.no_grad():
                d,mar,con=distance(q,s,trained(h,k),return_parts=True)
                # Raw-kernel bandwidth is derived from source representatives only.
                d2=torch.pdist(s['Z']).square();gamma=1/max(float(d2[d2>0].median()),1e-8)
                raw=distance(q,s,raw_gamma=gamma).cpu().numpy();d=d.cpu().numpy()
            offline=np.array([quality('C',x) for x in cases('C') if (x['H'],x['K'])==(h,k)])
            ranks=np.argsort(np.argsort(offline,axis=1,kind='stable'),axis=1,kind='stable').mean(0)
            val=np.array([hist[stage][key(c)][str(i)]['validation_mse'] for i in BANK])
            diagnostics.append(dict(stage=stage,slug=key(c),H=h,K=k,learned=d.tolist(),raw=raw.tolist(),
                validation=val.tolist(),assessment=quality(stage,c).tolist() if stage in ['C','D'] else None,
                marginal_mmd=float(mar),conditional_mmd=con.cpu().tolist(),raw_gamma=gamma,
                overlapping_label_bins_by_model_horizon=bin_coverage(q,s)))
            if stage in ['C','D']:continue
            p=profile(h)
            for tier in CAPS:
                ids=feasible(h,tier)
                arg=lambda scores:min(ids,key=lambda i:(float(scores[BANK.index(i)]),*p[i],i))
                direct=arg(d);full=arg(val)
                legal=[i for i in ids if i==REF or val[BANK.index(i)]<=(1-TAU)*val[BANK.index(REF)]]
                old=min(legal,key=lambda i:(val[BANK.index(i)],*p[i],i))
                rows.append(dict(stage=stage,slug=key(c),VM=c['VM'],H=h,K=k,budget=tier,feasible=ids,
                    provisional={'RA-direct':direct,'Raw-MMD':arg(raw),'Source-prior':arg(ranks),
                        'MSA-original':old,'Full-validation':full,'Reference':REF}))
        log('selection_scored',stage=stage,cases=len(cases(stage)))
    write(OUT/'ranking_diagnostics.json',diagnostics)
    seal('provisional_selections.json',rows)

def infer(model,x,i):
    model.eval();parts=[]
    with u.candidate_backend_context(u.ARCH[i],DEVICE,'gru-native'),torch.no_grad():
        for start in range(0,len(x),256):parts.append(model(x[start:start+256]).cpu().numpy())
    return np.concatenate(parts)

def adapt():
    rows=verify_seal('provisional_selections.json');hist=read(OUT/'historical_experience.json');final=[];timings=[]
    for stage in ['E','azure']:
        for n,c in enumerate(cases(stage)):
            relevant=[r for r in rows if r['stage']==stage and r['slug']==key(c)]
            needed=sorted({i for r in relevant for i in r['provisional'].values()})
            d=prefix(stage,c);xs,ys,xv=[torch.tensor(d[t],device=DEVICE) for t in ['Xs','ys','Xv']]
            adapted={}
            for i in needed:
                base=OUT/'adapted'/stage/key(c);base.mkdir(exist_ok=True,parents=True)
                pt=base/f'A{i}.pt';meta=base/f'A{i}.json'
                if meta.exists():
                    rec=read(meta);assert file_hash(pt)==rec['state_sha256'];adapted[i]=rec;continue
                tic=time.perf_counter();model=u.build(i,c['H'],source_state(c['H'],i),c['seed'])
                with u.candidate_backend_context(u.ARCH[i],DEVICE,'gru-native'):
                    u.seed(c['seed']);opt=torch.optim.SGD(model.parameters(),lr=.01)
                    for _ in range(50):
                        model.train();opt.zero_grad(set_to_none=True)
                        ((model(xs)-ys)**2).mean().backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                pred=infer(model,xv,i);loss=float(np.square(pred.astype(np.float64)-d['yv'].astype(np.float64)).mean())
                torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},pt)
                np.save(base/f'A{i}_validation.npy',pred)
                old=hist[stage][key(c)][str(i)]['validation_mse']
                rec=dict(stage=stage,slug=key(c),arch=i,validation_mse=loss,archived_validation_mse=old,
                    validation_abs_drift=abs(loss-old),seconds=time.perf_counter()-tic,
                    state_path=str(pt),state_sha256=file_hash(pt),source_sha256=file_hash(OUT/f"weights/H{c['H']}_A{i}.pt"))
                write(meta,rec);adapted[i]=rec
            for r in relevant:
                chosen=dict(r['provisional']);i=chosen['RA-direct']
                chosen['RA-guard']=i if adapted[i]['validation_mse']<=(1-TAU)*adapted[REF]['validation_mse'] else REF
                for method,i in chosen.items():
                    final.append({k:r[k] for k in ['stage','slug','VM','H','K','budget']}|dict(method=method,arch=i,
                        state_path=adapted[i]['state_path'],state_sha256=adapted[i]['state_sha256'],
                        fresh_validation_mse=adapted[i]['validation_mse'],
                        selection_basis='fresh top1/reference validation' if method=='RA-guard' else
                          ('archived full-bank prefix validation' if method in ['MSA-original','Full-validation'] else 'frozen prefix selector')))
            timings.extend(adapted.values())
            log('fresh_adaptation',stage=stage,completed=n+1,total=len(cases(stage)),models=len(needed),
                max_validation_drift=max(v['validation_abs_drift'] for v in adapted.values()))
    write(OUT/'adaptation_records.json',timings)
    seal('final_selections.json',final)
    log('all_selections_sealed',decisions=len(final),unique_fresh_adaptations=len(timings))

def evaluate():
    decisions=verify_seal('final_selections.json');scored=[]
    log('evaluation_opened_after_global_seal',selection_sha256=file_hash(OUT/'final_selections.json'))
    for stage in ['E','azure']:
        for n,c in enumerate(cases(stage)):
            relevant=[r for r in decisions if r['stage']==stage and r['slug']==key(c)]
            data=carrier(stage,c,RAW);y,valid=truth(c,data)
            raw=np.frombuffer(data,dtype=DTYPE);feat=causal_features(raw['timestamp'],raw['raw'],NORM)
            origins=np.arange(c['T'],c['T']+c['B'])
            x=torch.tensor(np.stack([feat[o-95:o+1] for o in origins]),device=DEVICE)
            byarch={}
            for r in relevant:
                i=r['arch']
                if i not in byarch:
                    pt=Path(r['state_path']);assert file_hash(pt)==r['state_sha256']
                    m=u.build(i,c['H'],torch.load(pt,map_location='cpu',weights_only=True),c['seed'])
                    pred=infer(m,x,i)[valid];byarch[i]=metrics(pred,y)
                    dest=OUT/'predictions'/stage/key(c);dest.mkdir(exist_ok=True,parents=True)
                    np.savez_compressed(dest/f'A{i}.npz',prediction=pred,truth=y,origins=origins[valid])
                scored.append(r|byarch[i]|dict(n_valid=len(y)))
            if (n+1)%20==0:log('evaluation',stage=stage,completed=n+1,total=len(cases(stage)))
    seal('scores.json',scored)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','train','select','adapt','evaluate','prefetch','source_specs','all'])
    args=parser.parse_args()
    version=file_hash(Path(__file__));snapshot=OUT/'executed_source'/(args.stage+'_'+version[:12]+'.py')
    snapshot.parent.mkdir(exist_ok=True);snapshot.write_bytes(Path(__file__).read_bytes())
    log('started',stage=args.stage,source_sha256=version,source_snapshot=str(snapshot))
    if args.stage=='prefetch':prefetch();return
    if args.stage=='source_specs':source_specs();vendor_audit();return
    for name,fn in [('prepare',prepare),('train',train),('select',select),('adapt',adapt),('evaluate',evaluate)]:
        if args.stage in [name,'all']:fn()
    log('finished',stage=args.stage)

if __name__=='__main__':
    try:main()
    except Exception:
        with (OUT/'logs/failures.txt').open('a',encoding='utf-8') as fp:fp.write(time.ctime()+'\n'+traceback.format_exc()+'\n')
        raise
