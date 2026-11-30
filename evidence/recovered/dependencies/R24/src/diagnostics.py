"""R24 bounded diagnostics only. Run numerical work on the authorized VM."""
from bootstrap import *
from model import Net,pack21,norm,predict
from r22_core import attach
import r22_core as core
import argparse,copy,math

DCFG=read(ROOT/'diagnosis_protocol.json');R21=P/'r21_20261116';R22=P/'r22_20261116';R23=P/'r23_20261116'

def prepare(sh,stage):
    h,k=HK[sh];cas=[v for v in cases(stage) if (v['H'],v['K'])==(h,k)]
    rs=[enrich(read_cache(stage,v),h) for v in cas]
    lookup={(v['stage'],v['slug']):v for v in read(R21/'outputs'/f'derivatives_{sh}.json')}
    attach(rs,cas,stage,lookup)
    for r,ca in zip(rs,cas):r['slug']=ca['slug']
    if stage in ['E','azure']:
        from target_quality import ensure_quality
        y=ensure_quality(sh,stage,cas)
    else:y=np.array([[hist()[stage][v['slug']][str(i)]['assessment_mse'] for i in BANK] for v in cas],dtype=float)
    return cas,rs,y

def selected(d,y,h):
    ix=np.array([[BANK.index(choose(s,h,b)) for b in CAPS] for s in np.asarray(d)])
    return ix,np.take_along_axis(np.asarray(y),ix,1)

def risk_record(d,y,h):
    ix,q=selected(d,y,h);oi,oq=selected(y,y,h)
    return dict(choices=ix.tolist(),quality=q.tolist(),mean=float(q.mean()),per_task=q.mean(1).tolist(),hits=int((ix==oi).sum()),regret=float((q-oq).mean()))

def soft_regret(d,y,scale,h,tau):
    vals=[]
    for ix in legal(h):
        z=y[:,ix];ell=(z-z.min(1,keepdim=True).values)/scale[:,None]
        vals.append((torch.softmax(-d[:,ix]/(tau*scale[:,None]),1)*ell).sum(1))
    return torch.stack(vals,1).mean()

def coefficients_score(b,a):
    de,clip=response(b['kss'],b['kqs'],b['rs'],a)
    return scores(b['rq'],de,b['w']),de,clip

def finite_features(sh,stage,cas,rows):
    dest=OUT/'features'/f'{stage}_{sh}.npz';meta=dest.with_suffix('.json')
    if meta.exists():
        assert sha(dest)==read(meta)['sha256'];return np.load(dest)['finite8']
    arr=[]
    with torch.no_grad():
        for r in rows:
            basea=r['mask'];de0,cl0=response(r['kss'],r['kqs'],r['rs'],basea)
            err=r['rq']-de0;ww=r['w'];scale=r['scale'];values=[]
            for g in range(5):
                aa=basea.clone();aa[:,g]*=.5;dm,cm=response(r['kss'],r['kqs'],r['rs'],aa)
                aa=basea.clone();aa[:,g]*=2.;dp,cp=response(r['kss'],r['kqs'],r['rs'],aa)
                vm=dm-de0;vp=dp-de0
                em=(vm.square()*ww).sum(-1);ep=(vp.square()*ww).sum(-1);ee=(err.square()*ww).sum(-1)
                cos=lambda a,b,an,bn:((a*b*ww).sum(-1)/(an*bn).clamp_min(1e-24).sqrt()).clamp(-1,1)
                z=torch.stack([(scores(r['rq'],dm,ww)-r['d0'])/scale,(scores(r['rq'],dp,ww)-r['d0'])/scale,em/scale,ep/scale,cos(err,vm,ee,em),cos(err,vp,ee,ep),cos(vm,vp,em,ep),(cp-cm).mean(-1)],-1)
                z[:,:4]=torch.asinh(z[:,:4]);values.append(z*basea[:,g,None])
            arr.append(torch.stack(values,1).cpu().numpy())
    a=np.asarray(arr);dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,finite8=a)
    write(meta,dict(sha256=sha(dest),slugs=[c['slug'] for c in cas],shape=list(a.shape),information='frozen kernels and prefix only; no adapted or future labels'))
    return a

def reach(sh,stage,cas,rows,y,C):
    path=OUT/'reach'/f'{stage}_{sh}.json';arrpath=path.with_suffix('.npz')
    if path.exists():assert sha(arrpath)==read(path)['sha256'];return read(path),np.load(arrpath)
    tic=time.time();h=HK[sh][0];b=pack21(rows);mask=b['mask'];yt=torch.as_tensor(y,device=DEV,dtype=torch.float64)
    d0=np.stack([r['d0'].cpu().numpy() for r in rows]);best_d=d0.copy();best_a=mask.clone();best_q=selected(d0,y,h)[1].mean(1);best_origin=['fixed']*len(rows)
    trace=[];saved=[]
    def pocket(d,a,origin):
        nonlocal best_d,best_a,best_q
        dd=d.detach().cpu().numpy();rr=selected(dd,y,h)[1].mean(1);take=rr<best_q-1e-12
        best_q[take]=rr[take];best_d[take]=dd[take];tt=torch.as_tensor(take,device=DEV);best_a[tt]=a.detach()[tt]
        for j in np.where(take)[0]:best_origin[j]=origin
    for f in read(R23/'outputs'/f'training_{sh}.json'):
        if f['kind']!='Response-decision-new' or f['regime']!='B5-strict':continue
        ck=load(f['policies']['all-D']['path']);net=Net('Response-decision-new');net.load_state_dict(ck['state'])
        with torch.no_grad():d,_,a=net(b,ck['mean'].to(DEV),ck['std'].to(DEV))
        pocket(d,a,'saved-R23-s'+str(f['seed']));saved.append(dict(seed=f['seed'],scores=d.cpu().numpy().tolist(),quality=risk_record(d.cpu().numpy(),y,h)))
    warm=best_a.detach().clone();starts=[torch.zeros_like(mask),None,torch.log(warm.clamp_min(.25))]
    for sid in range(3):
        seed(20261124+sh*100+sid*10000+(0 if stage=='E' else 7))
        z=torch.nn.Parameter(((torch.rand_like(mask)*2-1)*np.log(4)) if sid==1 else starts[sid].clone())
        opt=torch.optim.Adam([z],lr=DCFG['reachability']['lr'])
        for step in range(401):
            tau=1. if step<150 else .2 if step<300 else .05
            if step:
                opt.zero_grad(set_to_none=True);d,_,_=coefficients_score(b,z.exp()*mask);value=soft_regret(d,yt,b['scale'],h,tau)
                assert torch.isfinite(value);value.backward();opt.step()
                with torch.no_grad():z.clamp_(-np.log(4),np.log(4))
            if step%5==0:
                with torch.no_grad():a=z.exp()*mask;d,_,_=coefficients_score(b,a)
                pocket(d,a,f'start{sid}-step{step}');trace.append(dict(start=sid,step=step,best_quality=float(best_q.mean())))
        log('reach_start',shard=sh,stage=stage,start=sid,quality=float(best_q.mean()),seconds=time.time()-tic)
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(arrpath,coefficients=best_a.cpu().numpy(),scores=best_d,fixed=d0,quality=y)
    result=dict(stage=stage,shard=sh,slugs=[c['slug'] for c in cas],fixed=risk_record(d0,y,h),witness=risk_record(best_d,y,h),library_oracle=risk_record(y,y,h),origin=best_origin,saved_R23=saved,trace=trace,sha256=sha(arrpath),seconds=time.time()-tic,role='target-label diagnostic only; no deployment; no global impossibility claim')
    write(path,result);return result,np.load(arrpath)

def terms_for(d,y,h,scale):
    ix,_=selected(d,y,h);terms=[]
    for i in range(len(d)):
        for bi,legalids in enumerate(legal(h)):
            win=ix[i,bi];other=legalids[legalids!=win];g=(d[i,other]-d[i,win])/scale[i]
            assert g.min(initial=0)>-1e-8
            terms.append((i,win,other,torch.as_tensor(np.minimum(.01,np.maximum(0,.5*g)),device=DEV)))
    return ix,terms

def imitation(d,b,terms):
    return torch.stack([torch.relu(m-(d[i,js]-d[i,w])/b['scale'][i]).square().mean() for i,w,js,m in terms]).mean()

def shared(sh,pool,rows,y,witness,C):
    h=HK[sh][0];mu,sd=norm(C);b=pack21(rows);scale=b['scale'].cpu().numpy();desired,terms=terms_for(witness,y,h,scale);out=[]
    for start in ['cold0','cold1','C-witness0']:
        for optimizer in ['Adam','LBFGS']:
            ident=f'{pool}_{sh}_{start}_{optimizer}';path=OUT/'shared'/f'{ident}.json'
            if path.exists():out.append(read(path));continue
            tic=time.time();seed(20261124+sh*100+(1 if start=='cold1' else 0)*10000);net=Net('Response-decision-new')
            if start=='C-witness0':
                ck=load(R21/'outputs'/f'shared_witness_{sh}_Response-geometry_0.pt');assert torch.equal(ck['mean'],mu.cpu()) and torch.equal(ck['std'],sd.cpu());net.load_state_dict(ck['state'])
            initial={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};best=None;trace=[];evaluations=0
            opt=torch.optim.Adam(net.parameters(),lr=.003) if optimizer=='Adam' else torch.optim.LBFGS(net.parameters(),lr=.5,max_iter=1,max_eval=1,history_size=20,line_search_fn=None)
            steps=500 if optimizer=='Adam' else 250
            def measure(step):
                nonlocal best
                ds=predict(net,rows,mu,sd);ev=risk_record(ds,y,h);matches=int((np.array(ev['choices'])==desired).sum());value=float(imitation(torch.as_tensor(ds,device=DEV),b,terms))
                record=dict(step=step,matches=matches,quality=ev['mean'],regret=ev['regret'],loss=value);trace.append(record)
                key=(-matches,ev['mean'],value)
                if best is None or key<best[0]:best=(key,{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},ds.copy(),record)
            measure(0)
            for step in range(1,steps+1):
                def closure():
                    nonlocal evaluations
                    evaluations+=1;opt.zero_grad(set_to_none=True);d,_,_=net(b,mu,sd);value=imitation(d,b,terms);assert torch.isfinite(value);value.backward();return value
                if optimizer=='Adam':closure();opt.step()
                else:opt.step(closure)
                if step%10==0:measure(step)
            path.parent.mkdir(parents=True,exist_ok=True);cp=path.with_suffix('.pt');torch.save(dict(state=best[1],mean=mu.cpu(),std=sd.cpu(),initial=initial),cp)
            npz=path.with_suffix('.npz');np.savez_compressed(npz,scores=best[2],target=witness,quality=y)
            rec=dict(id=ident,pool=pool,shard=sh,start=start,optimizer=optimizer,parameters=sum(p.numel() for p in net.parameters()),slugs=[r['slug'] for r in rows],desired=desired.tolist(),attained=risk_record(best[2],y,h),matches=-best[0][0],total=desired.size,trace=trace,evaluations=evaluations,checkpoint_sha256=sha(cp),array_sha256=sha(npz),seconds=time.time()-tic,role='in-sample target-label shared expressibility probe; not deployable')
            write(path,rec);out.append(rec);log('shared_fit',id=ident,matches=rec['matches'],total=rec['total'],seconds=rec['seconds'])
    return out

class Net30(Net):
    def __init__(self,kind):
        torch.nn.Module.__init__(self);self.kind=kind
        self.net=torch.nn.Sequential(torch.nn.Linear(30,16),torch.nn.Tanh(),torch.nn.Linear(16,1)).double().to(DEV)
        torch.nn.init.zeros_(self.net[-1].weight);torch.nn.init.zeros_(self.net[-1].bias)

def descriptors(rows,key='feature21'):
    return np.stack([(r[key]*r['mask'][...,None]).cpu().numpy().reshape(-1) for r in rows])

def standardized(x,z):
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-4)
    return np.clip((x-mu)/sd,-5,5),np.clip((z-mu)/sd,-5,5)

def coverage(sh,cas,C,y,finite):
    h=HK[sh][0];order=sorted(range(len(C)),key=lambda j:hashlib.sha256(str(cas[j]['VM']).encode()).hexdigest());results=[];probes=[];design=[]
    variants={}
    for name in ['old','finite']:
        variants[name]=[dict(r,feature21=torch.cat([r['feature21'],torch.as_tensor(finite[i] if name=='finite' else np.zeros_like(finite[i]),device=DEV)],-1)) for i,r in enumerate(C)]
    core.Net=Net30
    for fold in range(4):
        va=order[fold*5:(fold+1)*5];tr=[j for j in order if j not in va]
        raw=finite.reshape(len(C),-1);a,b=standardized(raw[tr],raw[va]);dist=((a[:,None]-b[None])**2).mean(-1)
        picked=[];nearest=np.full(len(va),np.inf)
        for _ in range(10):
            j=min((j for j in range(len(tr)) if j not in picked),key=lambda j:(float(np.minimum(nearest,dist[j]).mean()),cas[tr[j]]['slug']))
            picked.append(j);nearest=np.minimum(nearest,dist[j])
        srcs={'hash':sorted(tr,key=lambda j:hashlib.sha256(('coverage24:'+str(cas[j]['VM'])).encode()).hexdigest())[:10],'matched':[tr[j] for j in picked]}
        design.append(dict(fold=fold,train_pool=tr,heldout=va,source_sets=srcs,distances=dist.tolist()))
        for cover,sel in srcs.items():
            assert len(set(sel))==10 and not set(sel)&set(va)
            for feature in ['old','finite']:
                rs=variants[feature];fitrows=[rs[j] for j in sel];valrows=[rs[j] for j in va]
                for sid in [0,1]:
                    tag=f'coverage24-f{fold}-{cover}-{feature}'
                    f=core.fit(sh,'Response-decision-new',sid,dict(lambda_value=1.) if False else {'lambda':1.,'epsilon':1.,'mu':.01},fitrows,valrows,y[sel],y[va],tag,validation_checkpoint=False)
                    results.append(dict(fold=fold,coverage=cover,feature=feature,seed=sid,source_indices=sel,heldout_indices=va,fit=f))
                x=descriptors(fitrows);z=descriptors(valrows);x,z=standardized(x,z)
                d2=((x[:,None]-x[None])**2).mean(-1);band=max(float(np.median(d2[d2>1e-14])) if np.any(d2>1e-14) else 1.,1e-8)
                kernel=np.exp(-d2/band);cross=np.exp(-((z[:,None]-x[None])**2).mean(-1)/band)
                basefit=np.stack([r['d0'].cpu().numpy() for r in fitrows]);baseval=np.stack([r['d0'].cpu().numpy() for r in valrows])
                coef=np.linalg.solve(kernel+.01*len(sel)*np.eye(len(sel)),y[sel]-basefit);trainpred=basefit+kernel@coef;valpred=baseval+cross@coef
                probes.append(dict(fold=fold,coverage=cover,feature=feature,source_indices=sel,heldout_indices=va,bandwidth=band,ridge=.01*len(sel),train=risk_record(trainpred,y[sel],h),heldout=risk_record(valpred,y[va],h),fixed=risk_record(baseval,y[va],h),train_scores=trainpred.tolist(),scores=valpred.tolist(),role='closed-form conditional-information probe only'))
    write(OUT/f'coverage_{sh}.json',dict(fits=results,closed_form=probes,design=design,slugs=[r['slug'] for r in C],quality=y.tolist()))

def historical_windows(sh,cas,C):
    h=HK[sh][0];receipts=[];window_rows=[]
    for ca,r in zip(cas,C):
        tic=time.time();pre=base.prefix('C',ca);orig=pre['origins'];first=int(orig.min()-95);last=int(orig.max()+h+1);edges=np.linspace(first,last,4,dtype=int)
        ids=[np.where((orig-95>=edges[j])&(orig+h<edges[j+1]))[0] for j in range(3)]
        assert min(map(len,ids))>=50
        spans=[set(range(int(orig[ix].min()-95),int(orig[ix].max()+h+1))) for ix in ids]
        assert all(not(spans[j]&spans[k]) for j in range(3) for k in range(j))
        ix=c.spec('C',ca['slug'])['indices'];w=c.weights_query(c.spec('C',ca['slug']),h)
        for mi,arch in enumerate(BANK):
            dest=OUT/'historical_predictions'/ca['slug']/f'A{arch}.npz';meta=dest.with_suffix('.json')
            if meta.exists():
                rec=read(meta);assert sha(dest)==rec['sha256'];z=np.load(dest);pred=z['prediction'];assert np.array_equal(z['truth'],pre['yv'])
            else:
                m=u.build(arch,h,state(h,arch),ca['seed']);xs=torch.as_tensor(pre['Xs'],device=DEV);ys=torch.as_tensor(pre['ys'],device=DEV)
                with u.candidate_backend_context(u.ARCH[arch],DEV,'gru-native'):
                    seed(ca['seed']);opt=torch.optim.SGD(m.parameters(),lr=.01)
                    for _ in range(50):
                        m.train();opt.zero_grad(set_to_none=True);((m(xs)-ys)**2).mean().backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                pred=base.infer(m,pre['Xv'],arch);dest.parent.mkdir(parents=True,exist_ok=True)
                st=OUT/'historical_adapted'/ca['slug']/f'A{arch}.pt';st.parent.mkdir(parents=True,exist_ok=True);torch.save(m.state_dict(),st)
                np.savez_compressed(dest,prediction=pred,truth=pre['yv'],origins=orig,edges=edges)
                rec=dict(slug=ca['slug'],arch=arch,sha256=sha(dest),state=str(st),state_sha256=sha(st),source_sha256=sha(BO/f'weights/H{h}_A{arch}.pt'),steps=50,seed=ca['seed']);write(meta,rec)
            err=pred.astype(float)-pre['yv'].astype(float);mse=float((err**2).mean());old=hist()['C'][ca['slug']][str(arch)]['validation_mse'];assert abs(mse-old)<1e-6+abs(old)*1e-4,('U50 mismatch',ca['slug'],arch,mse,old)
            weighted=float((w*err[ix].reshape(-1)**2).sum());cached=float(r['post_q'][mi]);assert abs(weighted-cached)<1e-6+abs(cached)*1e-4
            windows=[float((err[j]**2).mean()) for j in ids]
            window_rows.append(dict(slug=ca['slug'],VM=ca['VM'],H=h,K=ca['K'],arch=arch,mse=windows,counts=[len(v) for v in ids],edges=edges.tolist(),timestamps=[int(pre['timestamps'][v]) for v in edges[:-1]]+[int(pre['timestamps'][last-1])],full_validation=mse,old_validation=old,assessment=hist()['C'][ca['slug']][str(arch)]['assessment_mse']))
            receipts.append(rec)
        log('historical_windows',shard=sh,slug=ca['slug'],seconds=time.time()-tic)
    seal(OUT/f'historical_windows_{sh}.json',window_rows);write(OUT/f'historical_receipts_{sh}.json',receipts)

def main(sh):
    tic=time.time();data={stage:prepare(sh,stage) for stage in ['C','E','azure']};cc,C,yc=data['C']
    extras={stage:finite_features(sh,stage,*data[stage][:2]) for stage in data};witness={};metadata={}
    for stage in ['E','azure']:
        cas,rs,y=data[stage];metadata[stage],a=reach(sh,stage,cas,rs,y,C);witness[stage]=a['scores'].copy()
    write(OUT/f'phase1_{sh}.json',dict(status='COMPLETE',seconds=time.time()-tic))
    shared_results=[]
    for pool in ['E','azure','E+azure']:
        stages=pool.split('+');rs=[r for s in stages for r in data[s][1]];y=np.concatenate([data[s][2] for s in stages]);d=np.concatenate([witness[s] for s in stages]);shared_results+=shared(sh,pool,rs,y,d,C)
    write(OUT/f'phase2_{sh}.json',dict(status='COMPLETE',fits=len(shared_results),seconds=time.time()-tic))
    coverage(sh,cc,C,yc,extras['C']);write(OUT/f'phase3_{sh}.json',dict(status='COMPLETE',seconds=time.time()-tic))
    historical_windows(sh,cc,C);write(OUT/f'completed_{sh}.json',dict(status='COMPLETE',seconds=time.time()-tic));log('R24_shard_complete',shard=sh,seconds=time.time()-tic)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,required=True);args=ap.parse_args();main(args.shard)
