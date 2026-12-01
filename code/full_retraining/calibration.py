"""Verbatim R34 numerical implementation; package-relative new-result input adapter."""
from calibration_runtime import *


@lru_cache(maxsize=None)
def priority(h,bi):
    remaining=list(legal(h)[bi]);order=[]
    while remaining:
        scores=np.ones(len(BANK));scores[remaining]=0.;m=BANK.index(choose(scores,h,CAPS[bi]));assert m in remaining;order.append(m);remaining.remove(m)
    return np.asarray(order)


def winners(scores,h,bi):
    order=priority(h,bi);return order[np.argmin(np.asarray(scores)[...,order],axis=-1)]


def theta_grid():return np.array(list(product(CFG['grid']['theta_values'],repeat=3)),dtype=float)


def iso_indices():return [i for i,t in enumerate(theta_grid()) if t[0]==t[1]==t[2]]


def basis(u):return np.concatenate((np.ones((*u.shape[:-1],1)),u,u*u),axis=-1)


def joint_pick(cals,restricted=False):
    grid=theta_grid();ids=iso_indices() if restricted else range(len(grid))
    k=min(ids,key=lambda k:(round(cals[k]['risk'],10),cals[k]['alpha']!=0,not(grid[k,0]==grid[k,1]==grid[k,2]),k))
    return dict(index=int(k),theta=grid[k],alpha=cals[k]['alpha'],risk=cals[k]['risk'],isotropic=bool(grid[k,0]==grid[k,1]==grid[k,2]))


class BankModel:
    def __init__(self,rows,q,ids):
        self.ids=tuple(sorted(ids));self.rows=[rows[i] for i in self.ids];self.q=q[list(self.ids)];self.vm=[str(r['VM']) for r in self.rows];assert len(set(self.vm))==len(self.vm)
        self.h=self.rows[0]['case']['H'];xx=np.stack([r['x'] for r in self.rows]);self.mu=xx.mean((0,1));self.sd=np.maximum(xx.std((0,1)),1e-8);self.z=np.clip((xx-self.mu)/self.sd,-5,5);self.b=np.stack([r['b'] for r in self.rows]);self.c=constants(self.q,self.rows);self.direct={};self.logs={}
    def pair_u(self,z,b,a,bi):return np.concatenate(((z+z[...,a:a+1,:])/2,z-z[...,a:a+1,:],((b-b[...,a:a+1])/self.c[bi])[...,None]),axis=-1)
    def context(self,row,bi,blind=False):
        allowed=np.array([v!=str(row['VM']) for v in self.vm]);assert allowed.any();z=np.clip((row['x']-self.mu)/self.sd,-5,5);a=anchor(row['b'],self.h,bi);u=self.pair_u(z,row['b'],a,bi);uh=self.pair_u(self.z[allowed],self.b[allowed],a,bi)
        if blind:u=uh.mean(axis=0)
        dist=np.stack((np.mean((u[None,:,:17]-uh[:,:,:17])**2,-1),np.mean((u[None,:,17:34]-uh[:,:,17:34])**2,-1),(u[None,:,34]-uh[:,:,34])**2),-1);e=self.q[allowed]-self.b[allowed];d=(e-e[:,a:a+1])/self.c[bi]
        return dict(u=u,a=a,dist=dist,d=d,history=[v for v,ok in zip(self.vm,allowed) if ok],c=float(self.c[bi]))
    def kernel(self,ctx,thetas):
        logits=-np.einsum('hmd,td->thm',ctx['dist'],np.atleast_2d(thetas));logits-=logits.max(1,keepdims=True);w=np.exp(logits);w/=w.sum(1,keepdims=True);D=np.einsum('thm,hm->tm',w,ctx['d']);D[:,ctx['a']]=0.;return D,w
    def fit_direct(self):
        tic=time.time();dx=[];dy=[];dw=[];n=len(self.rows)
        for i,row in enumerate(self.rows):
            for bi in range(3):
                ctx=self.context(row,bi);own=self.q[i]-row['b'];target=(own-own[ctx['a']])/self.c[bi];ids=[m for m in legal(self.h)[bi] if m!=ctx['a']];dx.extend(basis(ctx['u'][ids]));dy.extend(target[ids]);dw.extend([1/n/3/len(ids)]*len(ids))
        x=np.array(dx);y=np.array(dy);w=np.array(dw);self.dm=(w[:,None]*x).sum(0);self.ds=np.maximum(np.sqrt((w[:,None]*(x-self.dm)**2).sum(0)),1e-8);self.dm[0]=0.;self.ds[0]=1.;x=(x-self.dm)/self.ds
        for lam in CFG['grid']['direct_lambda']:
            H=2*x.T@(w[:,None]*x)+lam*np.eye(x.shape[1]);rhs=2*x.T@(w*y);beta=np.linalg.solve(H,rhs);self.direct[lam]=beta;self.logs['ridge_'+str(lam)]=dict(normal_residual=float(abs(H@beta-rhs).max()))
        self.logs.update(fit_indices=self.ids,fit_objects=self.vm,normal_mean=self.mu,normal_std=self.sd,scales=self.c,seconds=time.time()-tic,theta_training='NONE; all125 fixed candidates retained for joint OOF selection');return self
    def save(self,p):
        p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,dm=self.dm,ds=self.ds,**{'direct_'+str(k):v for k,v in self.direct.items()});write(p.with_suffix('.json'),self.logs|dict(model=receipt(p)))
    def restore(self,p):
        self.logs=read(Path(p).with_suffix('.json'));assert list(self.ids)==self.logs['fit_indices'] and sha(p)==self.logs['model']['sha256']
        with np.load(p) as z:self.dm=z['dm'];self.ds=z['ds'];self.direct={k:z['direct_'+str(k)] for k in CFG['grid']['direct_lambda']}
        return self
    def all_slopes(self,row):
        assert str(row['VM']) not in self.vm;result={'kernel':np.zeros((125,3,len(BANK))),'knn':np.zeros((5,3,len(BANK))),'direct':np.zeros((3,3,len(BANK))),'blind':np.zeros((125,3,len(BANK)))}
        for bi in range(3):
            ctx=self.context(row,bi);ids=legal(self.h)[bi];D,_=self.kernel(ctx,theta_grid());result['kernel'][:,bi,ids]=self.c[bi]*D[:,ids]
            bc=self.context(row,bi,blind=True);BD,_=self.kernel(bc,theta_grid());result['blind'][:,bi,ids]=bc['c']*BD[:,ids]
            dist=(17*ctx['dist'][:,:,0]+17*ctx['dist'][:,:,1]+ctx['dist'][:,:,2])/35
            for j,k in enumerate(CFG['grid']['knn']):
                k=len(self.vm) if k=='all' else min(k,len(self.vm));ix=np.argsort(dist,axis=0,kind='stable')[:k];w=np.zeros_like(dist);np.put_along_axis(w,ix,1/k,axis=0);d=(w*ctx['d']).sum(0);result['knn'][j,bi,ids]=self.c[bi]*d[ids]
            for j,lam in enumerate(CFG['grid']['direct_lambda']):
                d=((basis(ctx['u'])-self.dm)/self.ds)@self.direct[lam];result['direct'][j,bi,ids]=self.c[bi]*d[ids]
            for v in result.values():v[:,bi,ctx['a']]=0.
        return result
    def details(self,row,kind,index):
        assert str(row['VM']) not in self.vm;atoms=[]
        for bi in range(3):
            ctx=self.context(row,bi,blind=kind=='blind');theta=None
            if kind in ('kernel','blind'):theta=theta_grid()[index];dd,ww=self.kernel(ctx,theta);D=dd[0];w=ww[0]
            elif kind=='knn':
                dist=(17*ctx['dist'][:,:,0]+17*ctx['dist'][:,:,1]+ctx['dist'][:,:,2])/35;k=CFG['grid']['knn'][index];k=len(self.vm) if k=='all' else min(k,len(self.vm));ix=np.argsort(dist,axis=0,kind='stable')[:k];w=np.zeros_like(dist);np.put_along_axis(w,ix,1/k,axis=0);D=(w*ctx['d']).sum(0)
            else:D=((basis(ctx['u'])-self.dm)/self.ds)@self.direct[CFG['grid']['direct_lambda'][index]];D[ctx['a']]=0.;w=None
            for m in legal(self.h)[bi]:
                if m!=ctx['a']:atoms.append(dict(bi=bi,m=int(m),a=ctx['a'],c=ctx['c'],D=float(D[m]),history=self.vm,distances=ctx['dist'][:,m],d_history=ctx['d'][:,m],weights=None if w is None else w[:,m],theta=theta))
        return atoms


def intersections(b,v):
    ii,jj=np.triu_indices(len(b),1);den=v[ii]-v[jj];ok=den!=0
    xx=(b[jj[ok]]-b[ii[ok]])/den[ok];xx=xx[(xx>0)&(xx<1)&np.isfinite(xx)]
    return np.unique(np.r_[0.,xx,1.])


def objective_curve(base,slopes,q,cs,orders,compressed=True):
    n=len(base);events={0.,1.};A=B=C=0.
    for bi,ids in enumerate(orders):
        ii,jj=np.triu_indices(len(ids),1)
        if len(ii):
            v=(slopes[:,bi,ids[ii]]-slopes[:,bi,ids[jj]])/cs[bi]
            r=((q[:,ids[ii]]-q[:,ids[jj]])-(base[:,ids[ii]]-base[:,ids[jj]]))/cs[bi]
            A+=float(np.mean(v*v))/len(orders);B+=float(np.mean(v*r))/len(orders);C+=float(np.mean(r*r))/len(orders)
        for i in range(n):
            b=base[i,ids];v=slopes[i,bi,ids];pts=intersections(b,v)
            if compressed and len(pts)>2:
                on=np.argmin(b[None]+pts[:,None]*v,axis=1);mid=(pts[:-1]+pts[1:])/2
                inside=np.argmin(b[None]+mid[:,None]*v,axis=1);keep=np.ones(len(pts),dtype=bool)
                keep[1:-1]=(inside[:-1]!=inside[1:])|(on[1:-1]!=inside[:-1])|(on[1:-1]!=inside[1:]);pts=pts[keep]
            events.update(map(float,pts))
    pts=np.array(sorted(events));legacy=np.unique(np.r_[pts,(pts[:-1]+pts[1:])/2])
    extras=[]
    for direction in [-np.inf,np.inf]:
        near=pts.copy()
        for step in range(1,9):
            near=np.nextafter(near,direction)
            if step in (1,2,4,8):extras.append(near.copy())
    stationary=float(np.clip(B/A,0,1)) if A>0 else 0.
    lo=np.nextafter(pts[:-1],np.inf);hi=np.nextafter(pts[1:],-np.inf);ok=lo<=hi
    projected=np.clip(stationary,lo[ok],hi[ok]);mid=(pts[:-1][ok]+pts[1:][ok])/2
    def all_choices(aa):
        return np.concatenate([ids[np.argmin(base[:,None,ids]+aa[None,:,None]*slopes[:,bi,ids][:,None,:],axis=2)].T for bi,ids in enumerate(orders)],axis=1)
    # A mathematical crossing can round to a tie over several alpha ULPs.
    # Keep the projected point inside the ACTUAL interior choice region.
    target=all_choices(mid);bad=np.any(all_choices(projected)!=target,axis=1);repairs=int(bad.sum())
    if repairs:
        ix=np.flatnonzero(bad);outside=projected[ix].copy();inside=mid[ix].copy();wanted=target[ix]
        for step in range(64):
            trial=outside+(inside-outside)/2;valid=np.all(all_choices(trial)==wanted,axis=1)
            inside=np.where(valid,trial,inside);outside=np.where(valid,outside,trial)
            if np.all((trial==outside)|(trial==inside)) and step>55:break
        projected[ix]=inside
    extras.extend([projected,np.nextafter(projected,-np.inf),np.nextafter(projected,np.inf),np.array([stationary])])
    positive=np.unique(np.clip(np.concatenate([legacy]+extras),0,1));alphas=positive
    risk=np.zeros(len(alphas));choices=np.zeros((len(alphas),n,len(orders)),dtype=np.int16);oracle=0.
    for bi,ids in enumerate(orders):
        val=base[:,None,ids]+alphas[None,:,None]*slopes[:,bi,ids][:,None,:]
        idx=ids[np.argmin(val,axis=2)];choices[:,:,bi]=idx.T
        oracle+=float(q[:,ids].min(axis=1).mean()/cs[bi])/len(orders)
    # Keep the original per-task accumulation order for lambda0 compatibility.
    for i in range(n):
        for bi in range(len(orders)):risk+=q[i,choices[:,i,bi]]/cs[bi]/(n*len(orders))
    pair=np.maximum(0.,A*alphas**2-2*B*alphas+C)
    legacy_ids=np.searchsorted(alphas,legacy);assert np.array_equal(alphas[legacy_ids],legacy)
    return dict(alphas=alphas,risk=risk,pair=pair,choices=choices,legacy_ids=legacy_ids,ABC=[A,B,C],oracle=oracle,points=pts,stationary=stationary,boundary_repairs=repairs)


def solve(base,slopes,q,cs,orders,lambdas=LAMBDAS,compressed=True,keep_curve=False):
    cv=objective_curve(base,slopes,q,cs,orders,compressed);out=[]
    for lam in lambdas:
        ids=cv['legacy_ids'] if lam==0 else range(len(cv['alphas']))
        values=cv['risk'] if lam==0 else cv['risk']-cv['oracle']+lam*cv['pair']
        ix=min(ids,key=lambda j:(round(float(values[j]),10),float(cv['alphas'][j])))
        alpha=float(cv['alphas'][ix]);risk=float(cv['risk'][ix]);pair=float(cv['pair'][ix]);regret=risk-cv['oracle']
        out.append(dict(alpha=alpha,risk=risk,regret=regret,pair=pair,objective=regret+lam*pair,pair_lambda=lam,
                        choices=cv['choices'][ix],candidate_index=int(ix),legacy_representative=bool(ix in cv['legacy_ids'])))
    result=dict(ABC=cv['ABC'],oracle=cv['oracle'],regions=len(cv['points'])-1,candidate_count=len(cv['alphas']),stationary=cv['stationary'],boundary_repairs=cv['boundary_repairs'],solutions=out)
    if keep_curve:result['curve']=cv
    return result


def pick(options,indices,li,kind):
    grid=theta_grid();lam=LAMBDAS[li]
    def rank(k):
        s=options[k]['solutions'][li];value=s['risk'] if lam==0 else s['objective'];iso=bool(kind in ('kernel','blind') and len(set(grid[k]))==1)
        return round(float(value),10),s['alpha']!=0,not iso,k
    index=min(indices,key=rank);s=options[index]['solutions'][li]
    return dict(kind=kind,index=int(index),theta=theta_grid()[index] if kind in ('kernel','blind') else None,**s)


class Runner:
    def __init__(self,sh):
        self.sh=sh;self.rows=load_rows(sh,'C');self.q=quality_C(self.rows);self.ids=tuple(range(20));assert len(self.rows)==20
        self.h=HK[sh][0];self.orders=[priority(self.h,b) for b in range(3)];self.models={};self.pred={};self.fits={};self.tunes={}
        self.mroot=OUT/'models'/f'sh{sh}';self.froot=OUT/'fits'/f'sh{sh}';self.counts=dict(models=0,predictions=0,fits=0,tunes=0)
    def model(self,ids):
        ids=tuple(sorted(ids))
        if ids not in self.models:
            p=self.mroot/(key(ids)+'.npz');m=BankModel(self.rows,self.q,ids)
            if p.exists():m.restore(p)
            else:m.fit_direct();m.save(p)
            self.models[ids]=m;self.counts['models']+=1
        return self.models[ids]
    def predict(self,ids,i):
        ids=tuple(sorted(ids));assert i not in ids;k=(ids,i)
        if k not in self.pred:self.pred[k]=self.model(ids).all_slopes(self.rows[i]);self.counts['predictions']+=1
        return self.pred[k]
    def score(self,pred,spec,row):
        base=np.tile(row['b'],(3,1))
        return base if spec['kind']=='base' else base+spec['alpha']*pred[spec['kind']][spec['index']]
    def metrics(self,scores,i,cs):
        idx=[BANK.index(choose(scores[b],self.h,CAPS[b])) for b in range(3)];risk=float(np.mean(self.q[i,idx]/cs));pair=0.;oracle=0.
        for bi,ids in enumerate(self.orders):
            ii,jj=np.triu_indices(len(ids),1);e=scores[bi,ids]-self.q[i,ids]
            if len(ii):pair+=float(np.mean(((e[ii]-e[jj])/cs[bi])**2))/3
            oracle+=float(self.q[i,ids].min()/cs[bi])/3
        return dict(risk=risk,regret=risk-oracle,pair=pair,choices=idx)
    def fit(self,ids):
        ids=tuple(sorted(ids));tag=key(ids);path=self.froot/(tag+'.json')
        if ids in self.fits:return self.fits[ids]
        if path.exists():
            obj=read(path);assert obj['ids']==list(ids);self.fits[ids]=obj;return obj
        tic=time.time();rows=[self.rows[i] for i in ids];q=self.q[list(ids)];cs=constants(q,rows);base=np.stack([r['b'] for r in rows])
        bundles=[self.predict([j for j in ids if j!=i],i) for i in ids];arrays=dict(quality=q,base=base,scales=cs);cals={}
        for kind in ('kernel','knn','direct','blind'):
            slopes=np.stack([v[kind] for v in bundles],axis=1);arrays[kind]=slopes
            cals[kind]=[solve(base,sl,q,cs,self.orders) for sl in slopes]
        old=pick(cals['kernel'],range(125),0,'kernel');winners={f:[] for f in FAMILIES}
        for li in range(len(LAMBDAS)):
            for name,kind,indices in [('JointPair','kernel',range(125)),('IsotropicPair','kernel',iso_indices()),('PairKNNPair','knn',range(5)),('DirectBiasPair','direct',range(3)),('AmplitudeOnly','kernel',[old['index']]),('TargetBlindPair','blind',range(125))]:
                winners[name].append(pick(cals[kind],indices,li,kind))
        self.froot.mkdir(parents=True,exist_ok=True);np.savez_compressed(path.with_suffix('.npz'),**arrays)
        provenance=[dict(query=i,history=[j for j in ids if j!=i],model=receipt(self.mroot/(key([j for j in ids if j!=i])+'.npz'))) for i in ids]
        obj=dict(ids=ids,objects=[str(r['VM']) for r in rows],scales=cs,calibrations=cals,winners=winners,old_relation=old,provenance=provenance,arrays=receipt(path.with_suffix('.npz')),seconds=time.time()-tic)
        write(path,obj);self.fits[ids]=obj;self.counts['fits']+=1
        log('fit_complete',shard=self.sh,n=len(ids),fit_count=self.counts['fits'],seconds=obj['seconds'],models=len(self.models),pair_winner=[winners['JointPair'][li]['index'] for li in range(4)])
        return obj
    def tune(self,ids):
        ids=tuple(sorted(ids));tag=key(ids);path=OUT/'tuning'/f'sh{self.sh}_{tag}.json'
        if ids in self.tunes:return self.tunes[ids]
        if path.exists():obj=read(path);assert obj['ids']==list(ids);self.tunes[ids]=obj;return obj
        cs=constants(self.q[list(ids)],[self.rows[i] for i in ids]);records=[]
        for v in ids:
            rest=[i for i in ids if i!=v];fit=self.fit(rest);pred=self.predict(rest,v);base=np.tile(self.rows[v]['b'],(3,1));rec=dict(query=v,history=rest,base=self.metrics(base,v,cs),methods={})
            for name in FAMILIES:
                rec['methods'][name]=[]
                for li,spec in enumerate(fit['winners'][name]):
                    sc=self.score(pred,spec,self.rows[v]);rec['methods'][name].append(dict(**self.metrics(sc,v,cs),spec=spec,fit=receipt(self.froot/(key(rest)+'.json'))))
            records.append(rec)
        selection={};family_risk={'Response':float(np.mean([r['base']['risk'] for r in records]))}
        for name in FAMILIES:
            risks=np.mean([[r['risk'] for r in rec['methods'][name]] for rec in records],axis=0)
            li=min(range(4),key=lambda j:(round(float(risks[j]),10),j));selection[name]=dict(lambda_index=li,pair_lambda=LAMBDAS[li],risks=risks,risk=float(risks[li]));family_risk[name]=float(risks[li])
        ss=min(SIMPLE_ORDER,key=lambda f:(round(family_risk[f],10),SIMPLE_ORDER.index(f)));fs=min(FULL_ORDER,key=lambda f:(round(family_risk[f],10),FULL_ORDER.index(f)))
        obj=dict(ids=ids,scales=cs,records=records,selection=selection,family_risks=family_risk,selectors=dict(SimpleSelector=ss,FullSelector=fs));write(path,obj);self.tunes[ids]=obj;self.counts['tunes']+=1
        log('tune_complete',shard=self.sh,n=len(ids),selectors=obj['selectors'],lambdas={f:selection[f]['pair_lambda'] for f in FAMILIES});return obj
    def specs(self,ids):
        tune=self.tune(ids);fit=self.fit(ids);specs={'Response':dict(kind='base',alpha=0.,index=-1,theta=None,pair_lambda=0.)}
        for f in FAMILIES:specs[f]=fit['winners'][f][tune['selection'][f]['lambda_index']]
        return tune,specs
    def run(self):
        tic=time.time();outer=[];cs=constants(self.q,self.rows)
        for j in self.ids:
            ids=[i for i in self.ids if i!=j];tune,specs=self.specs(ids);pred=self.predict(ids,j);rec=dict(query=j,object=str(self.rows[j]['VM']),fit_ids=ids,selectors=tune['selectors'],methods={})
            for f,spec in specs.items():
                sc=self.score(pred,spec,self.rows[j]);rec['methods'][f]=dict(**self.metrics(sc,j,cs),scores=sc,spec=spec)
            for f,origin in tune['selectors'].items():rec['methods'][f]=dict(**rec['methods'][origin],origin=origin)
            outer.append(rec);write(OUT/f'outer_{self.sh}.json',outer);log('outer_complete',shard=self.sh,done=len(outer),selectors=tune['selectors'])
        tune,specs=self.specs(self.ids);model=self.model(self.ids);raw=[];details=[]
        for stage in ('D','E','azure'):
            if os.environ.get('MSADTI_WAIT_TARGET_RESPONSES')=='1':
                required=[FULL_OUT/'responses'/stage/c['slug']/'complete.json' for c in cases(stage) if (c['H'],c['K'])==HK[self.sh]]
                while not all(p.is_file() for p in required):time.sleep(10)
            for row in load_rows(self.sh,stage):
                info=dict(stage=stage,slug=row['slug'],VM=str(row['VM']),H=row['case']['H'],K=row['case']['K'],shard=self.sh);pred=model.all_slopes(row);rr={}
                for f,spec in specs.items():
                    sc=self.score(pred,spec,row);rr[f]=dict(**info,method=f,origin=f,scores=sc,choices=[choose(sc[b],self.h,CAPS[b]) for b in range(3)],alpha=spec['alpha'],effective_alpha=spec['alpha'],theta=spec['theta'],pair_lambda=spec['pair_lambda'],kind=spec['kind'],index=spec['index'])
                    if spec['kind']!='base':
                        for atom in model.details(row,spec['kind'],spec['index']):details.append(dict(**atom,**info,method=f,alpha=spec['alpha'],pair_lambda=spec['pair_lambda']))
                sc=np.tile(row['poly'][:,0],(3,1));rr['NTK-P']=dict(**info,method='NTK-P',origin='NTK-P',scores=sc,choices=[choose(sc[b],self.h,CAPS[b]) for b in range(3)],alpha=0.,effective_alpha=0.,theta=None,pair_lambda=0.)
                for f,origin in tune['selectors'].items():rr[f]=dict(rr[origin],method=f,origin=origin)
                raw.extend(rr.values())
        write(OUT/f'scores_{self.sh}.json',raw);write(OUT/f'details_{self.sh}.json',details)
        write(OUT/f'final_{self.sh}.json',dict(specs=specs,selectors=tune['selectors'],tuning=receipt(OUT/'tuning'/f'sh{self.sh}_{key(self.ids)}.json'),fit=receipt(self.froot/(key(self.ids)+'.json')),counts=self.counts,seconds=time.time()-tic))
        write(OUT/f'sealed_{self.sh}.json',dict(status='SEALED',scores=receipt(OUT/f'scores_{self.sh}.json'),details=receipt(OUT/f'details_{self.sh}.json'),protocol=receipt(ROOT/'protocol.json'),target_quality_read=False));log('complete',shard=self.sh,seconds=time.time()-tic,selectors=tune['selectors'],counts=self.counts)

if __name__=='__main__':
    import argparse,shutil
    parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True)
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    target=ROOT/'protocol.json'
    original=Path(__file__).with_name('calibration_protocol.json')
    if not target.exists():shutil.copyfile(original,target)
    assert sha(target)==sha(original)
    assert not (OUT/f'sealed_{args.shard}.json').exists(),'Never overwrite completed calibration'
    Runner(args.shard).run()
