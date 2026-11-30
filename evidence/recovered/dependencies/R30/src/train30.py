from model30 import *
import math,argparse
def val_aux(scores,y,h,cs):
    with torch.no_grad():
        q=torch.as_tensor(y,device=DEV,dtype=torch.float64)
        return float(torch.stack([softcost(torch.as_tensor(scores[:,bi],device=DEV),q,ids,float(cs[bi]),.1) for bi,ids in enumerate(legal(h))]).mean())
def pick_trace(trace):
    lo=min(x['D']['risk'] for x in trace)
    return min((x for x in trace if x['D']['risk']<=lo+1e-10),key=lambda x:(x['Daux'],x['epoch']))
def fit(sh,kind,seed,par,C,D,y,yd,tag):
    stem=OUT/'fits'/f"{tag}_{sh}_{kind}_{seed}_{hashlib.sha256(json.dumps(par,sort_keys=True).encode()).hexdigest()[:10]}"
    if stem.with_suffix('.json').exists():
        meta=read(stem.with_suffix('.json'));assert sha(meta['checkpoint'])==meta['checkpoint_sha256'];return meta
    tic=time.time();h=HK[sh][0];mu,sd=norm(C);mem=Data(C,mu,sd);query=Data(D,mu,sd)
    q=torch.as_tensor(y,device=DEV,dtype=torch.float64);cs=constants(y,C,h);vs=constants(yd,D,h)
    tc=CFG['training'];seedvalue=tc['seed_base']+sh*100+seed*10000;old.prev.old.seed(seedvalue)
    net=Model(kind,par['amplitude']);crit=old.c.c.ListMLELoss(top_k=5,higher_is_better=True)
    opt=torch.optim.AdamW([{'params':[p for p in net.parameters() if p.ndim>1],'weight_decay':tc['weight_decay']},{'params':[p for p in net.parameters() if p.ndim<=1],'weight_decay':0}],lr=tc['lr'])
    rng=np.random.default_rng(seedvalue);trace=[];states=[]
    def record(epoch,losses=None,null=False):
        sc=np.repeat(mem.b.cpu().numpy()[:,None],len(CAPS),1) if null else predict(net,mem,mem,q,cs)
        sv=np.repeat(query.b.cpu().numpy()[:,None],len(CAPS),1) if null else predict(net,query,mem,q,cs)
        rec=dict(epoch=epoch,C=actual(sc,y,h,cs),D=actual(sv,yd,h,vs),Caux=val_aux(sc,y,h,cs),Daux=val_aux(sv,yd,h,vs),losses=losses)
        trace.append(rec);states.append(dict(epoch=epoch,null=null,state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}))
    record(-1,null=True);record(0)
    for epoch in range(1,tc['epochs']+1):
        net.train();order=rng.permutation(len(C));losses=[]
        lr=tc['min_lr']+(tc['lr']-tc['min_lr'])*(1+math.cos(math.pi*(epoch-1)/tc['epochs']))/2
        for group in opt.param_groups:group['lr']=lr
        for start in range(0,len(C),tc['batch_tasks']):
            ii=order[start:start+tc['batch_tasks']];opt.zero_grad(set_to_none=True);ranks=[];aux=[]
            for bi,ids in enumerate(legal(h)):
                s,_=net(mem,mem,q,bi,float(cs[bi]),ii)
                ranks.append(crit(-s,-q[ii]));aux.append(softcost(s,q[ii],ids,float(cs[bi]),par['tau']))
            rank=torch.stack(ranks).mean();reg=torch.stack(aux).mean();loss=rank+par['lambda']*reg
            assert torch.isfinite(loss);loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(net.parameters(),tc['clip'],error_if_nonfinite=True);opt.step()
            losses.append([float(loss),float(rank),float(reg),float(gn)])
        record(epoch,np.mean(losses,0).tolist())
    best=pick_trace(trace);beststate=next(s for s in states if s['epoch']==best['epoch'])
    stem.parent.mkdir(parents=True,exist_ok=True);ck=stem.with_suffix('.pt')
    pack=dict(kind=kind,params=par,mu=mu,sd=sd,memory_slugs=[r['slug'] for r in C],memory_VM=mem.vm.tolist(),q=y,cs=cs,best=beststate,states=states)
    torch.save(pack,ck)
    meta=dict(shard=sh,kind=kind,seed=seed,seedvalue=seedvalue,tag=tag,params=par,parameters=sum(p.numel() for p in net.parameters()),seconds=time.time()-tic,trace=trace,best=best,best_epoch=best['epoch'],checkpoint=str(ck),checkpoint_sha256=sha(ck),memory_slugs=pack['memory_slugs'],memory_VM=pack['memory_VM'],fit_scales=cs,validation_scales=vs)
    write(stem.with_suffix('.json'),meta);log('fit_done',shard=sh,kind=kind,tag=tag,seed=seed,params=par,epoch=best['epoch'],seconds=meta['seconds']);return meta
def run(sh):
    assert read(OUT/'preflight.json')['status']=='PASS'
    data={s:load_data(sh,s) for s in ['C','D','E','azure']}
    C,D=data['C'],data['D'];y=quality(sh,'C',C);yd=quality(sh,'D',D);h=HK[sh][0]
    order=sorted(range(len(C)),key=lambda i:hashlib.sha256(str(C[i]['VM']).encode()).hexdigest());vi=order[:5];ti=order[5:]
    Ct=[C[i] for i in ti];Cv=[C[i] for i in vi];fits=[];tunes=[];picks={}
    grid=[dict(p,amplitude=a) for p in CFG['training']['grid'] for a in CFG['amplitudes'] if a>0]
    for kind in CFG['learned_methods']:
        options=[fit(sh,kind,0,p,Ct,Cv,y[ti],y[vi],'inner') for p in grid];tunes+=options
        low=min(f['best']['D']['risk'] for f in options)
        best=min(((i,f) for i,f in enumerate(options) if f['best']['D']['risk']<=low+1e-10),key=lambda v:(v[1]['best']['Daux'],v[0]))[1]
        picks[kind]=best['params']
        for seed in CFG['training']['seeds']:fits.append(fit(sh,kind,seed,picks[kind],C,D,y,yd,'main'))
    for kind in ['SharedBias','IndependentBias','PairDirect']:
        for seed in CFG['training']['seeds']:
            found=next((f for f in fits if f['kind']==kind and f['seed']==seed and f['params']==picks['PairBias']),None)
            fits.append(dict(found,tag='matched',reused=True) if found else fit(sh,kind,seed,picks['PairBias'],C,D,y,yd,'matched'))
    mu,sd=norm(Ct);mem=Data(Ct,mu,sd);query=Data(Cv,mu,sd);q=torch.as_tensor(y[ti],device=DEV,dtype=torch.float64)
    cs=constants(y[ti],Ct,h);vs=constants(y[vi],Cv,h);otunes=[];opicks={}
    for kind in CFG['ordinary_methods']:
        options=[]
        for k in (['all'] if kind=='UniformPair' else CFG['knn']):
            for amplitude in CFG['amplitudes']:
                s=ordinary(query,mem,q,cs,kind,k,amplitude)
                options.append(dict(kind=kind,k=k,amplitude=amplitude,risk=actual(s,y[vi],h,vs)['risk'],aux=val_aux(s,y[vi],h,vs)))
        low=min(o['risk'] for o in options)
        opicks[kind]=min(((i,o) for i,o in enumerate(options) if o['risk']<=low+1e-10),key=lambda v:(v[1]['aux'],v[0]))[1]
        otunes+=options
    opts=[o for o in otunes if o['kind']=='PairKNN' and o['amplitude']==picks['PairBias']['amplitude']]
    lo=min(o['risk'] for o in opts);opicks['MatchedPairKNN']=min((o for o in opts if o['risk']<=lo+1e-10),key=lambda o:o['aux'])
    write(OUT/f'training_{sh}.json',fits);write(OUT/f'tuning_{sh}.json',tunes)
    write(OUT/f'ordinary_tuning_{sh}.json',otunes);write(OUT/f'picks_{sh}.json',dict(learned=picks,ordinary=opicks))
    raw=[]
    def append(stage,rows,method,seed,tag,scores,extra):
        for t,r in enumerate(rows):
            raw.append(dict(stage=stage,slug=r['slug'],VM=str(r['VM']),H=r['case']['H'],K=r['case']['K'],method=method,seed=seed,tag=tag,scores=scores[t].tolist(),choices=[choose(scores[t,bi],h,b) for bi,b in enumerate(CAPS)],extra=extra))
    for f in fits:
        ck=load_checkpoint(f['checkpoint']);rows=[next(r for r in C if r['slug']==slug) for slug in ck['memory_slugs']]
        mem=Data(rows,ck['mu'],ck['sd']);q=torch.as_tensor(ck['q'],device=DEV,dtype=torch.float64);net=Model(f['kind'],f['params']['amplitude']);net.load_state_dict(ck['best']['state'])
        for stage,rows in data.items():
            query=Data(rows,ck['mu'],ck['sd'])
            scores=np.repeat(query.b.cpu().numpy()[:,None],len(CAPS),1) if ck['best']['null'] else predict(net,query,mem,q,ck['cs'])
            append(stage,rows,f['kind'],f['seed'],f['tag'],scores,dict(checkpoint=f['checkpoint'],null=ck['best']['null'],params=f['params']))
    mu,sd=norm(C);mem=Data(C,mu,sd);q=torch.as_tensor(y,device=DEV,dtype=torch.float64);cs=constants(y,C,h)
    for name,p in opicks.items():
        for stage,rows in data.items():
            scores=ordinary(Data(rows,mu,sd),mem,q,cs,p['kind'],p['k'],p['amplitude'])
            append(stage,rows,'PairKNN' if name=='MatchedPairKNN' else name,-1,'matched' if name=='MatchedPairKNN' else 'main',scores,p)
    for stage,rows in data.items():
        for name in ['NTK-P','JointRefresh-P']:
            scores=np.stack([r['poly'][:,0] if name=='NTK-P' else r['dR'] for r in rows])
            append(stage,rows,name,-1,'main',np.repeat(scores[:,None],len(CAPS),1),{})
    write(OUT/f'scores_{sh}.json',raw);write(OUT/f'sealed_{sh}.json',dict(status='SEALED',source=receipt(OUT/f'scores_{sh}.json'),time=time.time(),target_quality_access=False))
    log('shard_complete',shard=sh,rows=len(raw))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);run(p.parse_args().shard)

