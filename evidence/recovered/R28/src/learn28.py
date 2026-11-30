from ctx28 import *
import math,copy,argparse

def load_rows(sh,stage):
    result=[]
    for ca in cases(sh,stage):
        p=OUT/'cases'/stage/(ca['slug']+'.json');rr=read(p);assert rr['status']=='PASS'
        assert [x['arch'] for x in rr['candidates']]==BANK
        result.append(dict(slug=ca['slug'],VM=ca['VM'],case=ca,stage=stage,
            x=np.asarray([x['feature'] for x in rr['candidates']]),
            poly=np.asarray([x['polynomial'] for x in rr['candidates']]),
            qpoly=np.asarray([x['q_polynomial'] for x in rr['candidates']]),
            scale=rr['scale'],qold=np.asarray(rr['original_Q_scores']),receipt=receipt(p)))
    return result

def batch(rows):
    return {key:torch.as_tensor(np.asarray([r[key] for r in rows]),device=DEV,dtype=torch.float64) for key in ['x','poly','qpoly','scale']}

def norm(rows):
    xx=np.stack([r['x'] for r in rows]).reshape(-1,17)
    return torch.as_tensor(xx.mean(0),device=DEV,dtype=torch.float64),torch.as_tensor(np.maximum(xx.std(0),1e-8),device=DEV,dtype=torch.float64)

class Learner(torch.nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        if kind=='GlobalJoint-P':self.global_logit=torch.nn.Parameter(torch.zeros(1,device=DEV,dtype=torch.float64));return
        self.net=torch.nn.Sequential(torch.nn.Linear(17,16),torch.nn.Tanh(),torch.nn.Linear(16,2 if kind=='PolyJoint-P' else 1)).double().to(DEV)
        torch.nn.init.zeros_(self.net[-1].weight);torch.nn.init.zeros_(self.net[-1].bias)
    def forward(self,b,mu,sd):
        x=((b['x']-mu)/sd).clamp(-5,5);p=b['qpoly'] if self.kind=='ResponseJoint-Q' else b['poly']
        z=self.global_logit.expand(p.shape[:2]) if self.kind=='GlobalJoint-P' else self.net(x)
        if self.kind=='GlobalJoint-P':pass
        elif self.kind=='PolyJoint-P':return p[...,0]+p[...,1]*z[...,0]+p[...,2]*z[...,1],z
        else:z=z.squeeze(-1)
        if self.kind=='ScoreJoint-P':return p[...,0]+b['scale'][:,None]*z,z
        alpha=torch.tanh(z);pi,ei=(3,4) if self.kind=='ResponseEnd-P' else (1,2)
        return p[...,0]+p[...,pi]*alpha+p[...,ei]*alpha.square(),alpha

def prediction(net,rows,mu,sd,return_control=False):
    net.eval();ds=[];controls=[]
    with torch.no_grad():
        for j in range(0,len(rows),4):
            d,a=net(batch(rows[j:j+4]),mu,sd);ds.append(d.cpu().numpy());controls.append(a.cpu().numpy())
    d=np.concatenate(ds);a=np.concatenate(controls)
    return (d,a) if return_control else d

def constants(y,rows,h):
    ids=np.array([[BANK.index(choose(r['qold'],h,b)) for b in CAPS] for r in rows])
    return np.maximum(1e-8,np.take_along_axis(y,ids,1).mean(0))

def actual(d,y,h,cs):return prev.old.actual(d,y,h,cs)

def fit(sh,kind,sid,par,C,D,y,yd,tag):
    token=hashlib.sha256(json.dumps(par,sort_keys=True).encode()).hexdigest()[:10]
    stem=OUT/'fits'/f'{tag}_{sh}_{kind}_s{sid}_{token}';jp=stem.with_suffix('.json')
    if jp.exists():
        f=read(jp);assert sha(f['checkpoint'])==f['checkpoint_sha256'] and sha(f['all_states'])==f['all_states_sha256'];return f
    tic=time.time();h=HK[sh][0];mu,sd=norm(C);cs=constants(y,C,h);vs=constants(yd,D,h);tc=CFG['training']
    prev.old.seed(20261122+sh*100+sid*10000);net=Learner(kind)
    opt=torch.optim.AdamW([{'params':[p for p in net.parameters() if p.ndim>1],'weight_decay':tc['weight_decay']},{'params':[p for p in net.parameters() if p.ndim<=1],'weight_decay':0}],lr=tc['lr'])
    rng=np.random.default_rng(20261122+sh*100+sid*10000);yt=torch.as_tensor(y,device=DEV,dtype=torch.float64);crit=c.c.ListMLELoss(top_k=5,higher_is_better=True)
    def snap(ep):return dict(state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},mean=mu.cpu(),std=sd.cpu(),epoch=ep)
    def evaluate(ep,losses=None):
        ds=prediction(net,C,mu,sd);dv=prediction(net,D,mu,sd)
        return dict(epoch=ep,C=actual(ds,y,h,cs),D=actual(dv,yd,h,vs),C_scores=ds.tolist(),D_scores=dv.tolist(),losses=losses)
    initial=evaluate(0);expected=np.stack([r['qpoly' if kind=='ResponseJoint-Q' else 'poly'][:,0] for r in C]);assert np.max(abs(np.array(initial['C_scores'])-expected))<1e-12
    states=[snap(0)];trace=[initial];best=initial['D']['risk'];bestep=0
    for ep in range(1,tc['epochs']+1):
        net.train();order=rng.permutation(len(C));losses=[];lr=tc['min_lr']+(tc['lr']-tc['min_lr'])*(1+math.cos(math.pi*(ep-1)/tc['epochs']))/2
        for g in opt.param_groups:g['lr']=lr
        for st in range(0,len(C),tc['batch_tasks']):
            ids=order[st:st+tc['batch_tasks']];b=batch([C[j] for j in ids]);opt.zero_grad(set_to_none=True);d,_=net(b,mu,sd)
            rank=crit(-d,-yt[ids]);aux=prev.old.selection_aux(d,yt[ids],h,cs,par['tau']);loss=rank+par['lambda']*aux
            assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(net.parameters(),tc['clip'],error_if_nonfinite=True);opt.step();losses.append([float(loss),float(rank),float(aux),float(gn)])
        rec=evaluate(ep,np.mean(losses,0).tolist());trace.append(rec);states.append(snap(ep))
        if rec['D']['risk']<best-1e-10:best=rec['D']['risk'];bestep=ep
    stem.parent.mkdir(exist_ok=True,parents=True);ck=Path(str(stem)+'.best.pt');allp=Path(str(stem)+'.all.pt');torch.save(states[bestep],ck);torch.save(states,allp)
    f=dict(kind=kind,shard=sh,seed=sid,tag=tag,params=par,parameters=sum(p.numel() for p in net.parameters()),seconds=time.time()-tic,trace=trace,best_epoch=bestep,best=trace[bestep],checkpoint=str(ck),checkpoint_sha256=sha(ck),all_states=str(allp),all_states_sha256=sha(allp),fit_slugs=[r['slug'] for r in C],validation_slugs=[r['slug'] for r in D],fit_quality=y.tolist(),validation_quality=yd.tolist(),fit_group_scales=cs.tolist(),validation_group_scales=vs.tolist())
    write(jp,f);log('fit_done',shard=sh,kind=kind,seed=sid,tag=tag,epoch=bestep,seconds=f['seconds']);return f

def main(sh):
    tic=time.time();data={s:load_rows(sh,s) for s in ['C','D','E','azure']};C=data['C'];D=data['D'];h=HK[sh][0]
    history=c.hist();y=np.array([[history['C'][r['slug']][str(i)]['assessment_mse'] for i in BANK] for r in C]);yd=np.array([[history['D'][r['slug']][str(i)]['assessment_mse'] for i in BANK] for r in D]);del history
    order=sorted(range(len(C)),key=lambda j:hashlib.sha256(str(C[j]['VM']).encode()).hexdigest());vi=order[:5];ti=order[5:];fits=[];tunes=[];picks={}
    for kind in CFG['learned_methods']:
        options=[]
        for par in CFG['training']['grid']:
            f=fit(sh,kind,0,par,[C[i] for i in ti],[C[i] for i in vi],y[ti],y[vi],'inner');options.append(f);tunes.append(f)
        pick=min(enumerate(options),key=lambda x:(round(x[1]['best']['D']['risk'],10),x[0]))[1];picks[kind]=pick['params']
        for sid in CFG['training']['seeds']:fits.append(fit(sh,kind,sid,pick['params'],C,D,y,yd,'final'))
    parent=[x for x in read(R25/'outputs'/f'training_{sh}.json') if x['kind']=='Response-select']
    matched=[]
    for kind in ['ResponseJoint-P','ScoreJoint-P','PolyJoint-P','ResponseEnd-P']:
        for sid in CFG['training']['seeds']:
            par=next(x['params'] for x in parent if x['seed']==sid)
            existing=next((f for f in fits if f['kind']==kind and f['seed']==sid and f['params']==par),None)
            matched.append((existing|dict(reused_for_matched=True)) if existing else fit(sh,kind,sid,par,C,D,y,yd,'matched'))
    write(OUT/f'training_{sh}.json',fits);write(OUT/f'tuning_{sh}.json',tunes);write(OUT/f'matched_training_{sh}.json',matched);write(OUT/f'parameters_{sh}.json',picks)
    raw=[];selected=[]
    def append(stage,r,method,sid,d,control=None,tag='main'):
        info={key:r['case'][key] for key in ['slug','VM','H','K']};info.update(stage=stage,method=method,seed=sid,tag=tag)
        raw.append(info|dict(scores=np.asarray(d).tolist(),control=None if control is None else np.asarray(control).tolist()))
        for b in CAPS:selected.append(info|dict(budget=b,arch=choose(d,h,b)))
    for tag,ff in [('main',fits),('matched',matched)]:
        for f in ff:
            ck=load(f['checkpoint']);net=Learner(f['kind']);net.load_state_dict(ck['state']);mu=ck['mean'].to(DEV);sd=ck['std'].to(DEV)
            for stage,rows in data.items():
                ds,aa=prediction(net,rows,mu,sd,True)
                for r,d,a in zip(rows,ds,aa):append(stage,r,f['kind'],f['seed'],d,a,tag)
    for stage,rows in data.items():
        for r in rows:
            p=r['poly']
            for name,ds in [('NTK-P',p[:,0]),('EndFinite-P',p[:,0]+p[:,3]+p[:,4]),('JointRefresh-P',p[:,0]+p[:,1]+p[:,2]),('NTK-Q',r['qold'])]:append(stage,r,name,-1,ds)
    write(OUT/f'raw_scores_{sh}.json',raw);write(OUT/f'selections_{sh}.json',selected)
    write(OUT/f'sealed_selection_{sh}.json',dict(status='SEALED',scores=receipt(OUT/f'raw_scores_{sh}.json'),choices=receipt(OUT/f'selections_{sh}.json'),seconds=time.time()-tic,training=len(fits),tuning=len(tunes),matched=len(matched),target_outcomes_used=False))
    log('training_complete',shard=sh,seconds=time.time()-tic)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);main(p.parse_args().shard)
