"""R22 frozen proposals, whole-fitting-set acceptance and object-heldout diagnostics."""
from bootstrap import *
from model import Net,geometry,pack21,norm,predict
import argparse,copy,math

R21=P/'r21_20261116'

def attach(rows,cas,stage,lookup):
    for r,ca in zip(rows,cas):
        x=lookup[stage,ca['slug']]
        r['feature21']=torch.cat([r['feat'],torch.asinh(torch.as_tensor(x['b'],device=DEV,dtype=torch.float64))[...,None],torch.asinh(torch.as_tensor(x['C'],device=DEV,dtype=torch.float64))],-1)

def proposal(d,y,b,h,kind,par,diagnose=False):
    vals=[];records=[];raw=d.detach().cpu().numpy();yy=y.detach().cpu().numpy()
    for budget,ids in zip(CAPS,legal(h)):
        idx=torch.as_tensor(ids,device=DEV)
        z=d[:,idx]/b['scale'][:,None];q=y[:,idx]
        ell=(q-q.min(1,keepdim=True).values)/b['scale'][:,None]
        if 'topcost' in kind:
            winners=[int(np.where(ids==BANK.index(choose(v,h,budget)))[0][0]) for v in yy]
            wi=torch.as_tensor(winners,device=DEV)
            terms=torch.relu(ell-z+z.gather(1,wi[:,None]))
            vals.append(terms.max(1).values)
        else:
            eps=par['epsilon'];ii=[];jj=[]
            aug=(z.detach()+eps*ell).cpu().numpy()
            for n in range(len(raw)):
                i=int(np.where(ids==BANK.index(choose(raw[n],h,budget)))[0][0]);j=int(aug[n].argmin())
                if aug[n,i]<=aug[n,j]:j=i
                assert float(ell[n,j])<=float(ell[n,i])+1e-9,('quality-directed competitor',kind,budget,n,i,j)
                ii.append(i);jj.append(j)
                if diagnose:records.append(dict(budget=budget,row=n,current=int(ids[i]),challenger=int(ids[j]),z=z[n].detach().cpu().tolist(),ell=ell[n].detach().cpu().tolist(),epsilon=eps))
            it=torch.as_tensor(ii,device=DEV);jt=torch.as_tensor(jj,device=DEV)
            vals.append((z.gather(1,jt[:,None]).squeeze(1)-z.gather(1,it[:,None]).squeeze(1))/eps)
    return torch.stack(vals,1).mean(),records

def move_term(d,de,b):
    return (((de-b['delta0']).square()*b['w']).sum(-1)/b['scale'][:,None]).mean() if de is not None else ((d-b['d0'])/b['scale'][:,None]).square().mean()

def fit(sh,kind,sid,par,C,D,y,yd,tag,warm=None,validation_checkpoint=True):
    token=hashlib.sha256(json.dumps(par,sort_keys=True).encode()).hexdigest()[:10]
    stem=OUT/'fits'/f'{tag}_{sh}_{kind}_s{sid}_{token}';jp=stem.with_suffix('.json')
    if jp.exists():
        oldfit=read(jp)
        for policy in ['best','ndcg','last']:assert sha(oldfit[policy+'_checkpoint'])==oldfit[policy+'_sha256']
        return oldfit
    start=time.time();h=HK[sh][0];mu,sd=norm(C)
    seed(20261122+sh*100+sid*10000);net=Net(kind)
    if warm:
        wk=load(warm);used=slice(0,16) if kind.endswith('old') else slice(None)
        assert torch.equal(wk['mean'][used],mu.cpu()[used]) and torch.equal(wk['std'][used],sd.cpu()[used])
        net.load_state_dict(wk['state'])
    opt=torch.optim.AdamW([{'params':[p for p in net.parameters() if p.ndim>1],'weight_decay':CFG['weight_decay']},{'params':[p for p in net.parameters() if p.ndim<=1],'weight_decay':0}],lr=CFG['lr'])
    rng=np.random.default_rng(20261122+sh*100+sid*10000);yt=torch.as_tensor(y,device=DEV,dtype=torch.float64)
    crit=c.c.ListMLELoss(top_k=5,higher_is_better=True)
    def snapshot(ep):
        return dict(state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},mean=mu.cpu(),std=sd.cpu(),epoch=ep)
    def eval_train():
        d=predict(net,C,mu,sd);return d,quality(d,y,C,h)
    def record_state(ep,ds,ev):return dict(epoch=ep,scores=ds.tolist(),**ev)
    ds,ev=eval_train();initial=record_state(0,ds,ev)
    if warm is None:assert float(abs(ds-np.stack([r['d0'].cpu().numpy() for r in C])).max())<1e-10
    anchor=snapshot(0);anchor_opt=copy.deepcopy(opt.state_dict());anchor_ev=ev;anchor_scores=ds.copy()
    vd=predict(net,D,mu,sd);ve=quality(vd,yd,D,h)
    bestck=copy.deepcopy(anchor);ndck=copy.deepcopy(anchor);bestev=dict(C=ev,D=ve);ndev=dict(C=ev,D=ve)
    best=ve['risk'];nd=ve['ndcg'];trace=[];accepted=[dict(block=0,epoch=0,C=ev,D=ve,C_scores=ds.tolist(),D_scores=vd.tolist())];math_samples=[]
    for ep in range(1,CFG['epochs']+1):
        if (ep-1)%CFG['block_epochs']==0:
            blockbase=anchor_ev['risk'];blockbest=anchor_ev['risk'];candidate=copy.deepcopy(anchor);candidate_opt=copy.deepcopy(anchor_opt);candidate_ev=anchor_ev;candidate_scores=anchor_scores.copy();candidate_ep=anchor['epoch']
        net.train();order=rng.permutation(len(C));losses=[]
        lr=CFG['min_lr']+(CFG['lr']-CFG['min_lr'])*(1+math.cos(math.pi*(ep-1)/CFG['epochs']))/2
        for g in opt.param_groups:g['lr']=lr
        for st in range(0,len(C),CFG['batch_tasks']):
            ids=order[st:st+CFG['batch_tasks']];b=pack21([C[j] for j in ids]);opt.zero_grad(set_to_none=True)
            d,de,a=net(b,mu,sd);rank=crit(-d,-yt[ids]);decision,recs=proposal(d,yt[ids],b,h,kind,par,diagnose=ep==1 and st==0)
            movement=move_term(d,de,b);value=rank+par['lambda']*decision+par['mu']*movement
            assert torch.isfinite(value);value.backward();gn=torch.nn.utils.clip_grad_norm_(net.parameters(),CFG['clip'],error_if_nonfinite=True);opt.step()
            losses.append([float(value),float(rank),float(decision),float(movement),float(gn)])
            if recs:math_samples+=recs
        ds,ev=eval_train();trace.append(record_state(ep,ds,ev)|dict(block=(ep-1)//CFG['block_epochs']+1,losses=np.mean(losses,0).tolist(),lr=lr))
        if ev['risk']<blockbest-1e-10:
            blockbest=ev['risk'];candidate=snapshot(ep);candidate_opt=copy.deepcopy(opt.state_dict());candidate_ev=ev;candidate_scores=ds.copy();candidate_ep=ep
        if ep%CFG['block_epochs']==0:
            net.load_state_dict(candidate['state']);opt.load_state_dict(candidate_opt)
            anchor=copy.deepcopy(candidate);anchor_opt=copy.deepcopy(candidate_opt);anchor_ev=candidate_ev;anchor_scores=candidate_scores.copy()
            assert anchor_ev['risk']<=blockbase+1e-10
            vd=predict(net,D,mu,sd);ve=quality(vd,yd,D,h)
            rec=dict(block=ep//CFG['block_epochs'],epoch=candidate_ep,C=candidate_ev,D=ve,C_scores=anchor_scores.tolist(),D_scores=vd.tolist(),previous_risk=blockbase,accepted_improvement=anchor_ev['risk']<blockbase-1e-10)
            accepted.append(rec)
            if validation_checkpoint and ve['risk']<best-1e-10:best=ve['risk'];bestck=copy.deepcopy(anchor);bestev=dict(C=candidate_ev,D=ve)
            if validation_checkpoint and ve['ndcg']>nd+1e-10:nd=ve['ndcg'];ndck=copy.deepcopy(anchor);ndev=dict(C=candidate_ev,D=ve)
    if not validation_checkpoint:bestck=copy.deepcopy(anchor);ndck=copy.deepcopy(anchor);bestev=dict(C=anchor_ev,D=ve);ndev=bestev
    stem.parent.mkdir(parents=True,exist_ok=True);paths={}
    for policy,ck in [('best',bestck),('ndcg',ndck),('last',anchor)]:
        pp=Path(str(stem)+'.'+policy+'.pt');torch.save(ck,pp);paths[policy+'_checkpoint']=str(pp);paths[policy+'_sha256']=sha(pp)
    out=dict(kind=kind,shard=sh,seed=sid,params=par,tag=tag,warm_source=str(warm) if warm else None,validation_checkpoint=validation_checkpoint,parameters=sum(p.numel() for p in net.parameters()),seconds=time.time()-start,initial=initial,trace=trace,accepted=accepted,best=bestev,ndcg=ndev,last=dict(C=anchor_ev,D=ve),best_epoch=bestck['epoch'],ndcg_epoch=ndck['epoch'],last_epoch=anchor['epoch'],fit_slugs=[r['slug'] for r in C],validation_slugs=[r['slug'] for r in D],fit_quality=np.asarray(y).tolist(),validation_quality=np.asarray(yd).tolist(),fit_scales=[float(r['scale']) for r in C],validation_scales=[float(r['scale']) for r in D],math_samples=math_samples,**paths)
    write(jp,out);log('fit_done',shard=sh,kind=kind,tag=tag,seed=sid,C=bestev['C']['risk'],D=bestev['D']['risk'],accepted=sum(v.get('accepted_improvement',False) for v in accepted),seconds=out['seconds']);return out

def descriptors(rows,mu,sd):
    x=torch.stack([r['feat'] for r in rows]);mask=torch.stack([r['mask'] for r in rows])
    x=((x-mu[:16])/sd[:16]).clamp(-5,5)*mask[...,None]
    return x.flatten(1).cpu().numpy()

def main(sh):
    start=time.time();h,k,tc,dc,C,D,y,yd=t.prepare(sh)
    lookup={(v['stage'],v['slug']):v for v in read(R21/'outputs'/f'derivatives_{sh}.json')}
    attach(C,tc,'C',lookup);attach(D,dc,'D',lookup)
    # Explicit slugs are metadata only, never fed to the network.
    for rs,cas in [(C,tc),(D,dc)]:
        for r,ca in zip(rs,cas):r['slug']=ca['slug']
    order=sorted(range(len(tc)),key=lambda j:hashlib.sha256(str(tc[j]['VM']).encode()).hexdigest());vi=order[:5];ti=order[5:]
    fits=[];tunes=[];picked={}
    for kind in CFG['variants']:
        grid=CFG['topcost_grid'] if 'topcost' in kind else CFG['decision_grid'];options=[]
        for par in grid:
            v=fit(sh,kind,0,par,[C[i] for i in ti],[C[i] for i in vi],y[ti],y[vi],'inner');options.append(v);tunes.append(v)
        pick=min(enumerate(options),key=lambda x:(round(x[1]['best']['D']['risk'],10),x[0]))[1];picked[kind]=pick['params']
        for sid in CFG['seeds']:fits.append(fit(sh,kind,sid,pick['params'],C,D,y,yd,'final'))
    write(OUT/f'training_{sh}.json',fits);write(OUT/f'tuning_{sh}.json',tunes)
    diag=[];coverage=[];warm=[];par=CFG['transfer_diagnosis']['params']
    for fold in range(4):
        va=order[fold*5:(fold+1)*5];tr=[j for j in order if j not in va]
        trr=[C[j] for j in tr];var=[C[j] for j in va]
        for kind in CFG['transfer_diagnosis']['methods']:diag.append(fit(sh,kind,0,par,trr,var,y[tr],y[va],f'fold{fold}',validation_checkpoint=False))
        mu,sd=norm(trr);a=descriptors(trr,mu,sd);b=descriptors(var,mu,sd)
        distance=((a[:,None,:]-b[None,:,:])**2).mean(-1).mean(1)
        match=[tr[j] for j in sorted(range(len(tr)),key=lambda j:(float(distance[j]),tc[tr[j]]['slug']))[:10]]
        hashed=sorted(tr,key=lambda j:hashlib.sha256(('coverage22:'+str(tc[j]['VM'])).encode()).hexdigest())[:10]
        for typ,sel in [('matched',match),('hash',hashed)]:
            for kind in ['Response-decision-new','Score-decision-new']:
                f=fit(sh,kind,0,par,[C[j] for j in sel],var,y[sel],y[va],f'coverage{fold}_{typ}',validation_checkpoint=False)
                coverage.append(dict(fold=fold,type=typ,source_indices=sel,validation_indices=va,distances=distance.tolist(),fit=f))
    for kind in ['Response-decision-old','Response-decision-new']:
        oldkind='Response-old' if kind.endswith('old') else 'Response-geometry'
        for sid in [0,1]:
            pp=R21/'outputs'/f'shared_witness_{sh}_{oldkind}_{sid}.pt'
            warm.append(fit(sh,kind,sid,picked[kind],C,D,y,yd,'warm',warm=pp))
    write(OUT/f'transfer_diagnostics_{sh}.json',dict(folds=diag,coverage=coverage,warm=warm))
    nets=[]
    for f in fits:
        for policy in ['best','ndcg']:
            ck=load(f[policy+'_checkpoint']);net=Net(f['kind']);net.load_state_dict(ck['state']);net.eval();nets.append((f['kind'],f['seed'],policy,net,ck['mean'].to(DEV),ck['std'].to(DEV)))
    choices=[];raw=[];sources=[]
    for stage in ['E','azure']:
        for ca in cases(stage):
            if (ca['H'],ca['K'])!=(h,k):continue
            r=enrich(read_cache(stage,ca),h);attach([r],[ca],stage,lookup);bb=pack21([r])
            modes=[('NTK-fixed',-1,'fixed',r['d0'].cpu().numpy())]
            with torch.no_grad():
                for kind,sid,policy,net,mu,sd in nets:modes.append((kind,sid,policy,net(bb,mu,sd)[0][0].cpu().numpy()))
            for kind,sid,policy,d in modes:
                tag=kind if policy!='ndcg' else kind+'-ndcg';info={key:ca[key] for key in ['slug','VM','H','K']};info.update(stage=stage,method=tag,seed=sid)
                raw.append(info|dict(scores=d.tolist()))
                for budget in CAPS:choices.append(info|dict(budget=budget,arch=choose(d,h,budget)))
            fp=c.cachepath(stage,ca['slug']);sources.append(dict(path=str(fp),sha256=sha(fp)))
    seal(OUT/f'raw_scores_{sh}.json',raw);seal(OUT/f'selections_{sh}.json',choices);write(OUT/f'sources_{sh}.json',sources)
    write(OUT/f'completed_{sh}.json',dict(status='COMPLETE',seconds=time.time()-start,main_fits=len(fits),tuning=len(tunes),folds=len(diag),coverage=len(coverage),warm=len(warm),choices=len(choices)))
    log('shard_complete',shard=sh,seconds=time.time()-start)

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--shard',type=int,required=True);main(pa.parse_args().shard)
