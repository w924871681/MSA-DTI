"""Independent line-envelope geometry, centered-error identity and pipeline audit."""
from common34 import *
import argparse,itertools

def order_for(h,bi):
    remaining=list(legal(h)[bi]);result=[]
    while remaining:
        x=np.ones(len(BANK));x[remaining]=0.;i=BANK.index(choose(x,h,CAPS[bi]));result.append(i);remaining.remove(i)
    return np.array(result)

def envelope(b,v,full=False):
    if full:
        return [(b[j]-b[i])/(v[i]-v[j]) for i in range(len(b)) for j in range(i) if v[i]!=v[j] and 0<(b[j]-b[i])/(v[i]-v[j])<1]
    lines=[]
    for j in sorted(range(len(b)),key=lambda j:(-float(v[j]),float(b[j]),j)):
        if not lines or v[j]!=v[lines[-1]]:lines.append(j)
    kept=[];starts=[]
    for j in lines:
        start=-np.inf
        while kept:
            k=kept[-1];start=float((b[j]-b[k])/(v[k]-v[j]))
            if start>starts[-1]:break
            kept.pop();starts.pop()
        if not kept:start=-np.inf
        kept.append(j);starts.append(start)
    return [x for x in starts if 0<x<1]

def coefficients(base,v,q,cs,orders):
    aa=bb=cc=0.
    for bi,ids in enumerate(orders):
        n=len(ids)
        if n<2:continue
        x=v[:,bi,ids]/cs[bi];y=(q[:,ids]-base[:,ids])/cs[bi];x=x-x.mean(1,keepdims=True);y=y-y.mean(1,keepdims=True)
        aa+=float((x*x).sum(1).mean()*2/(n-1))/len(orders);bb+=float((x*y).sum(1).mean()*2/(n-1))/len(orders);cc+=float((y*y).sum(1).mean()*2/(n-1))/len(orders)
    return np.array([aa,bb,cc])

def selections(base,v,aa,orders):
    return np.stack([ids[np.argmin(base[:,None,ids]+np.asarray(aa)[None,:,None]*v[:,bi,ids][:,None,:],axis=-1)].T for bi,ids in enumerate(orders)],axis=2)

def independent_best(base,v,q,cs,orders,abc,full=False):
    events=[0.,1.]
    for i in range(len(base)):
        for bi,ids in enumerate(orders):events.extend(envelope(base[i,ids],v[i,bi,ids],full))
    events=np.unique(events);mid=(events[1:]+events[:-1])/2;stationary=np.clip(abc[1]/abc[0],0,1) if abc[0]>0 else 0.
    projected=np.clip(stationary,np.nextafter(events[:-1],np.inf),np.nextafter(events[1:],-np.inf));interior=selections(base,v,mid,orders)
    mismatch=np.any(selections(base,v,projected,orders)!=interior,axis=(1,2));ix=np.flatnonzero(mismatch)
    if len(ix):
        good=mid[ix].copy();bad=projected[ix].copy();want=interior[ix]
        for _ in range(64):
            trial=(good+bad)/2;ok=np.all(selections(base,v,trial,orders)==want,axis=(1,2));bad=np.where(ok,bad,trial);good=np.where(ok,trial,good)
        projected[ix]=good
    points=[events,mid,projected,np.array([stationary])]
    for sign in (-np.inf,np.inf):
        x=events.copy()
        for n in range(8):
            x=np.nextafter(x,sign)
            if n in (0,1,3,7):points.append(x.copy())
        points.append(np.nextafter(projected,sign))
    aa=np.unique(np.clip(np.concatenate(points),0,1));choices=selections(base,v,aa,orders);risk=np.zeros(len(aa));oracle=0.
    for i in range(len(base)):
        for bi,ids in enumerate(orders):risk+=q[i,choices[:,i,bi]]/cs[bi]/len(base)/len(orders)
    for bi,ids in enumerate(orders):oracle+=q[:,ids].min(1).mean()/cs[bi]/len(orders)
    pair=np.maximum(0.,abc[0]*aa*aa-2*abc[1]*aa+abc[2]);return [float(np.min(risk-oracle+lam*pair)) for lam in LAMBDAS[1:]]

def run(sh):
    tic=time.time();rows=load_rows(sh,'C');qall=quality_C(rows);h=HK[sh][0];orders=[order_for(h,b) for b in range(3)]
    counts=dict(fits=0,calibrations=0,solutions=0,geometry=0,full_geometry=0,legacy=0,provenance=0,tune_records=0,outer_predictions=0,scalar_scores=0);worst=dict(abc=0.,objective=0.,geometry=0.,scalar=0.)
    fits={};mroot=OUT/'models'/f'sh{sh}';froot=OUT/'fits'/f'sh{sh}'
    for p in sorted(froot.glob('*.json')):
        f=read(p);ids=f['ids'];fits[tuple(ids)]=f;assert sha(f['arrays']['path'])==f['arrays']['sha256'];counts['fits']+=1
        with np.load(f['arrays']['path']) as zz:z={k:zz[k] for k in zz.files}
        assert np.array_equal(z['quality'],qall[ids]);assert np.array_equal(z['base'],np.stack([rows[i]['b'] for i in ids]));cs=z['scales']
        for prov in f['provenance']:
            target=prov['query'];expected=[i for i in ids if i!=target];assert prov['history']==expected
            meta=read(Path(prov['model']['path']).with_suffix('.json'));assert meta['fit_indices']==expected and sha(prov['model']['path'])==prov['model']['sha256'];counts['provenance']+=1
        old=None
        if len(ids)>=19:
            tag='final' if len(ids)==20 else 'outer'+str(next(i for i in range(20) if i not in ids));old=read(R33/'outputs/calibration'/f'sh{sh}_{tag}.json')
        for kind,options in f['calibrations'].items():
            for index,cal in enumerate(options):
                v=z[kind][index];abc=coefficients(z['base'],v,z['quality'],cs,orders);err=float(np.max(abs(abc-np.array(cal['ABC']))));worst['abc']=max(worst['abc'],err);assert np.allclose(abc,cal['ABC'],rtol=1e-9,atol=1e-9)
                aa=np.array([s['alpha'] for s in cal['solutions']]);chosen=selections(z['base'],v,aa,orders);rr=np.zeros(4)
                for i in range(len(ids)):
                    for bi in range(3):rr+=z['quality'][i,chosen[:,i,bi]]/cs[bi]/len(ids)/3
                for li,sol in enumerate(cal['solutions']):
                    assert np.array_equal(chosen[li],sol['choices']);assert abs(rr[li]-sol['risk'])<1e-9*max(1.,abs(rr[li]))
                    pair=max(0.,abc[0]*aa[li]**2-2*abc[1]*aa[li]+abc[2]);obj=rr[li]-cal['oracle']+LAMBDAS[li]*pair;diff=abs(obj-sol['objective']);worst['objective']=max(worst['objective'],diff);assert diff<1e-8*max(1.,abs(obj));counts['solutions']+=1
                ref=independent_best(z['base'],v,z['quality'],cs,orders,abc)
                for li,best in enumerate(ref,1):
                    diff=cal['solutions'][li]['objective']-best;worst['geometry']=max(worst['geometry'],abs(diff));assert abs(diff)<1e-7*max(1.,abs(best)),(sh,ids,kind,index,li,diff)
                counts['geometry']+=1
                if index in (0,len(options)-1) and len(ids)==20:
                    full=independent_best(z['base'],v,z['quality'],cs,orders,abc,full=True);assert np.allclose(full,ref,rtol=1e-7,atol=1e-7);counts['full_geometry']+=1
                if old is not None and kind!='blind':
                    os=old['calibrations'][kind][index];ns=cal['solutions'][0];assert ns['alpha']==os['alpha'] and np.array_equal(ns['choices'],os['choices']);counts['legacy']+=1
                counts['calibrations']+=1
        # Selection over ALL candidates and amplitudes: independently reconstruct keys.
        grid=np.array(list(itertools.product(CFG['grid']['theta_values'],repeat=3)))
        oldindex=f['old_relation']['index']
        for name,kind,indices in [('JointPair','kernel',list(range(125))),('IsotropicPair','kernel',[j for j,t in enumerate(grid) if len(set(t))==1]),('PairKNNPair','knn',list(range(5))),('DirectBiasPair','direct',list(range(3))),('AmplitudeOnly','kernel',[oldindex]),('TargetBlindPair','blind',list(range(125)))]:
            for li in range(4):
                def rk(j):
                    s=f['calibrations'][kind][j]['solutions'][li];iso=kind in ('kernel','blind') and len(set(grid[j]))==1
                    return round(s['risk'] if li==0 else s['objective'],10),s['alpha']!=0,not iso,j
                best=min(indices,key=rk);assert f['winners'][name][li]['index']==best
        if counts['fits']%10==0:log('audit_fit',shard=sh,done=counts['fits'],seconds=time.time()-tic)
    for p in sorted((OUT/'tuning').glob(f'sh{sh}_*.json')):
        t=read(p);ids=t['ids'];risks={'Response':float(np.mean([r['base']['risk'] for r in t['records']]))}
        for r in t['records']:
            assert r['history']==[i for i in ids if i!=r['query']]
            for name in FAMILIES:
                for li,record in enumerate(r['methods'][name]):
                    assert record['spec']==fits[tuple(r['history'])]['winners'][name][li]
                    choices=np.array(record['choices']);risk=float(np.mean(qall[r['query'],choices]/np.array(t['scales'])));assert abs(risk-record['risk'])<1e-9;counts['tune_records']+=1
        for name in FAMILIES:
            rr=np.mean([[v['risk'] for v in r['methods'][name]] for r in t['records']],axis=0);li=min(range(4),key=lambda j:(round(float(rr[j]),10),j));assert t['selection'][name]['lambda_index']==li;risks[name]=float(rr[li])
        for name,pool in [('SimpleSelector',SIMPLE_ORDER),('FullSelector',FULL_ORDER)]:assert t['selectors'][name]==min(pool,key=lambda f:(round(risks[f],10),pool.index(f)))
    for r in read(OUT/f'outer_{sh}.json'):
        j=r['query'];assert r['fit_ids']==[i for i in range(20) if i!=j];t=read(OUT/'tuning'/f'sh{sh}_{key(r["fit_ids"])}.json');assert t['selectors']==r['selectors']
        for name,p in r['methods'].items():
            sc=np.array(p['scores']);idx=[BANK.index(choose(sc[b],h,CAPS[b])) for b in range(3)];assert idx==p['choices'];counts['outer_predictions']+=1
            origin=p.get('origin',name)
            if origin!='Response':assert p['spec']==fits[tuple(r['fit_ids'])]['winners'][origin][t['selection'][origin]['lambda_index']]
    # Scalar history reconstruction on every final candidate correction.
    final=read(OUT/f'final_{sh}.json');details=read(OUT/f'details_{sh}.json');base_rows={(st,r['slug']):r for st in ('D','E','azure') for r in load_rows(sh,st)}
    mmeta=read(mroot/(key(range(20))+'.json'));mu=np.array(mmeta['normal_mean']);sd=np.array(mmeta['normal_std']);cs=np.array(mmeta['scales']);zh=np.clip((np.stack([r['x'] for r in rows])-mu)/sd,-5,5);bh=np.stack([r['b'] for r in rows]);state=np.load(mroot/(key(range(20))+'.npz'))
    for atom in details:
        row=base_rows[atom['stage'],atom['slug']];bi=atom['bi'];m=atom['m'];a=atom['a'];c=cs[bi];zq=np.clip((row['x']-mu)/sd,-5,5);u=np.r_[(zq[m]+zq[a])/2,zq[m]-zq[a],(row['b'][m]-row['b'][a])/c]
        uh=np.concatenate(((zh[:,m]+zh[:,a])/2,zh[:,m]-zh[:,a],((bh[:,m]-bh[:,a])/c)[:,None]),axis=1);spec=final['specs'][atom['method']]
        if spec['kind']=='blind':u=uh.mean(0)
        d=((qall[:,m]-qall[:,a])-(bh[:,m]-bh[:,a]))/c;delta=np.stack([((uh[:,:17]-u[:17])**2).mean(1),((uh[:,17:34]-u[17:34])**2).mean(1),(uh[:,34]-u[34])**2],axis=1)
        if spec['kind'] in ('kernel','blind'):
            logits=-delta@np.array(spec['theta']);ww=np.exp(logits-logits.max());ww/=ww.sum();D=float(ww@d);assert np.allclose(ww,atom['weights'],rtol=1e-9,atol=1e-10)
        elif spec['kind']=='knn':
            dist=(17*delta[:,0]+17*delta[:,1]+delta[:,2])/35;k=CFG['grid']['knn'][spec['index']];k=20 if k=='all' else k;ix=np.argsort(dist,kind='stable')[:k];D=float(d[ix].mean())
        else:
            x=np.r_[1.,u,u*u];D=float(((x-state['dm'])/state['ds'])@state['direct_'+str(CFG['grid']['direct_lambda'][spec['index']])])
        diff=abs(D-atom['D']);worst['scalar']=max(worst['scalar'],diff);assert diff<1e-8*max(1.,abs(D));counts['scalar_scores']+=1
    write(OUT/f'audit_{sh}.json',dict(status='PASS',counts=counts,worst=worst,seconds=time.time()-tic));log('audit_complete',shard=sh,counts=counts,seconds=time.time()-tic)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,required=True);run(ap.parse_args().shard)
