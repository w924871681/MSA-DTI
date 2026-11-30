"""Joint decision-plus-pair objective. Positive lambda searches quadratic interiors."""
from bank34 import *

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
