from ctx28 import *
from learn28 import load_rows,constants
import pandas as pd,itertools,argparse


def interval(p):
    d,b,e=p[:,0],p[:,1],p[:,2]
    aa=np.clip(np.divide(-b,2*e,out=np.zeros_like(b),where=e>1e-30),-1,1)
    vals=np.stack([d-b+e,d+b+e,d+b*aa+e*aa*aa],1)
    amin=np.array([-1.,1.,0.])[vals.argmin(1)];amin=np.where(vals.argmin(1)==2,aa,amin)
    amax=np.where(vals[:,0]>=vals[:,1],-1.,1.)
    return vals.min(1),vals[:,:2].max(1),amin,amax


def inverse(p,s):
    aa=[]
    for (d,b,e),v in zip(p,s):
        if e<1e-25:
            a=0. if abs(b)<1e-25 else (v-d)/b
        else:
            disc=max(0.,b*b+4*e*(v-d));roots=[(-b+np.sqrt(disc))/(2*e),(-b-np.sqrt(disc))/(2*e)]
            possible=[x for x in roots if -1-1e-6<=x<=1+1e-6]
            assert possible,(d,b,e,v,roots)
            a=min(possible,key=abs)
        aa.append(float(np.clip(a,-1,1)))
    return np.array(aa)


def witness(p,y,h,cs):
    legal=prev.old.legal(h);lo,hi,amin,amax=interval(p);scale=max(1e-12,float(np.median(abs(p[:,0]))));att=[]
    for bi,ids in enumerate(legal):
        possible=[]
        for i in ids:
            a=amax.copy();a[i]=amin[i];d=p[:,0]+p[:,1]*a+p[:,2]*a*a
            if choose(d,h,list(CAPS)[bi])==BANK[i]:possible.append(int(i))
        assert possible;att.append(possible)
    # Independent-budget optimum is a relaxation. Joint witness has one coefficient vector for all budgets.
    best_a=np.zeros(len(BANK));best_d=p[:,0].copy();best_ix=np.array([BANK.index(choose(best_d,h,b)) for b in CAPS]);best=float(np.mean(y[best_ix]/cs));examined=0;feasible=0
    patterns=[]
    for a in att[0]:
        for b in att[1]:
            if b in legal[0] and b!=a:continue
            for c0 in att[2]:
                if c0 in legal[1] and c0!=b:continue
                ix=np.array([a,b,c0]);patterns.append((float(np.mean(y[ix]/cs)),ix))
    patterns.sort(key=lambda z:z[0])
    for risk,ix in patterns:
        if risk>=best-1e-14:break
        examined+=1;edges={(int(w),int(j)) for w,ids in zip(ix,legal) for j in ids if j!=w}
        # Positive margin avoids falsely claiming reachability because of numerical tie changes.
        for eps in [scale*1e-8,scale*1e-10,0.]:
            s=lo.copy()
            for _ in range(len(BANK)):
                old=s.copy()
                for w,j in edges:s[j]=max(s[j],s[w]+eps)
                if np.array_equal(old,s):break
            if np.any(s>hi+scale*1e-13):continue
            try:alpha=inverse(p,np.minimum(s,hi))
            except AssertionError:continue
            d=p[:,0]+p[:,1]*alpha+p[:,2]*alpha*alpha
            chosen=np.array([BANK.index(choose(d,h,b)) for b in CAPS])
            if not np.array_equal(chosen,ix):continue
            feasible+=1;best=risk;best_ix=ix;best_a=alpha;best_d=d;break
    return dict(alpha=best_a.tolist(),scores=best_d.tolist(),indices=best_ix.tolist(),risk=best,independent_lower_risk=float(np.mean([min(y[v] for v in ids)/cs[b] for b,ids in enumerate(att)])),independent_reachable=att,examined=examined,feasible_patterns=feasible,score_min=lo.tolist(),score_max=hi.tolist(),shared_across_budgets=True)


def run(sh):
    tic=time.time();assert read(OUT/'metrics_summary.json')['status']=='PASS'
    raw=[x for x in read(OUT/'all_scores_sealed.json') if (x['H'],x['K'])==HK[sh]]
    lookup={(x['stage'],x['slug'],x['tag'],x['method'],x['seed']):x for x in raw}
    hist=c.hist();qknown={(x['stage'],x['slug'],x['arch']):x for x in read(OUT/'evaluated_candidate_metrics.json')}
    qreceipts={}
    for stage in ['E','azure']:
        for v in read(R24/'outputs'/f'quality_receipts_{stage}_{sh}.json'):qreceipts[stage,v['slug'],v['arch']]=v
    allquality=[];allw=[];cross=[];fidelity=[];inputshift=[]
    for stage in ['C','D','E','azure']:
        rows=load_rows(sh,stage);ys=[]
        for rr in rows:
            ca=rr['case'];slug=rr['slug'];truth=None;qq=[]
            for i in BANK:
                if stage in ['C','D']:
                    m={'MSE':hist[stage][slug][str(i)]['assessment_mse']}
                elif (stage,slug,i) in qknown:m={k:qknown[stage,slug,i][k] for k in ['MSE','MAE','Worst10']}
                else:
                    rec=qreceipts[stage,slug,i];assert sha(rec['prediction'])==rec['prediction_sha256']
                    if truth is None:
                        pp=BO/'future_carriers'/stage/(slug+'.bin');assert sha(pp)==rec['future_sha256'];truth=base.truth(ca,pp.read_bytes())[0]
                    with np.load(rec['prediction']) as z:
                        assert np.array_equal(z['truth'],truth);err=z['prediction'].astype(float)-z['truth'].astype(float)
                    pt=(err*err).reshape(len(err),-1).mean(1);m=dict(MSE=float((err*err).mean()),MAE=float(abs(err).mean()),Worst10=float(np.sort(pt)[-max(1,round(.1*len(pt))):].mean()))
                    assert max(abs(m[k]-rec['metrics'][k]) for k in m)<1e-8
                allquality.append(dict(stage=stage,slug=slug,arch=i,**m));qq.append(m['MSE'])
            ys.append(qq)
        ys=np.array(ys);cs=constants(ys,rows,HK[sh][0])
        for rr,y in zip(rows,ys):
            ca=rr['case'];slug=rr['slug'];p=rr['poly'][:,:3];w=witness(p,y,ca['H'],cs)
            allw.append(dict(stage=stage,slug=slug,VM=ca['VM'],H=ca['H'],K=ca['K'],quality=y.tolist(),group_scales=cs.tolist(),witness=w))
            pre=base.prefix(stage,ca);prefix_true=None
            if stage in ['E','azure']:
                prefix_true=[]
                for ai,i in enumerate(BANK):
                    with np.load(R27/'outputs/responses'/stage/slug/f'A{i}.npz') as z:actual=z['actual'].astype(float);source=z['source'].astype(float)
                    prefix_true.append(float(np.mean((pre['yv']-source-actual)**2)))
                    with np.load(OUT/'responses'/stage/slug/f'A{i}.npz') as z:
                        for name in ['ntk','end','joint']:
                            fidelity.append(dict(stage=stage,slug=slug,VM=ca['VM'],arch=i,method=name,error=float(np.mean((z[name]-actual)**2)),prefix_mse=float(np.mean((pre['yv']-source-z[name])**2))))
                        for sid in [0,1,2]:
                            a=lookup[stage,slug,'main','ResponseJoint-P',sid]['control'][ai];v=z['ntk']+a*(z['joint']-z['ntk'])
                            fidelity.append(dict(stage=stage,slug=slug,VM=ca['VM'],arch=i,method='learned',seed=sid,error=float(np.mean((v-actual)**2)),prefix_mse=float(np.mean((pre['yv']-source-v)**2))))
            for sid in [0,1,2]:
                for tag,method in [('main','ResponseJoint-P'),('main','ScoreJoint-P'),('main','PolyJoint-P'),('main','GlobalJoint-P'),('main','ResponseEnd-P')]:
                    x=lookup[stage,slug,tag,method,sid];d=np.array(x['scores'])
                    for b in CAPS:
                        old=BANK.index(choose(p[:,0],ca['H'],b));new=BANK.index(choose(d,ca['H'],b));wi=w['indices'][list(CAPS).index(b)]
                        cross.append(dict(stage=stage,slug=slug,VM=ca['VM'],H=ca['H'],K=ca['K'],seed=sid,method=method,budget=b,old=BANK[old],new=BANK[new],witness_arch=BANK[wi],changed=old!=new,old_q=float(y[old]),new_q=float(y[new]),witness_q=float(y[wi]),old_gap=float(p[new,0]-p[old,0]),new_gap=float(d[new]-d[old]),correction_difference=float((d[new]-p[new,0])-(d[old]-p[old,0])),true_prefix_gap=None if prefix_true is None else prefix_true[new]-prefix_true[old],witness_risk=w['risk'],lower_bound_risk=w['independent_lower_risk']))
    write(OUT/f'diagnostic_quality_{sh}.json',allquality);write(OUT/f'witnesses_{sh}.json',allw)
    pd.DataFrame(cross).to_csv(OUT/'tables'/f'crossings_{sh}.csv',index=False);pd.DataFrame(fidelity).to_csv(OUT/'tables'/f'fidelity_{sh}.csv',index=False)
    write(OUT/f'diagnosis_{sh}.json',dict(status='PASS',witnesses=len(allw),quality=len(allquality),crossings=len(cross),seconds=time.time()-tic,oracle_diagnostic_only=True))
    print('R28_DIAGNOSIS_PASS',sh,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--shard',type=int,required=True);run(a.parse_args().shard)
