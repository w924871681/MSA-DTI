from common import *
from head62 import per_horizon
from head63 import MENUS as PREVIOUS_MENUS,menu_idx,augment_head,eval_head
def scales(x):
    return np.maximum(x.std(axis=0),1e-6)

def normalizer(h):
    mu=h.mean(axis=0)
    return mu,max(float(np.square(h-mu).mean()),1e-12)**.5

def project_known(h,outputs,penalty=.01):
    mu,s=normalizer(h);z=(h-mu)/s
    mat=z.T@z/len(z)+penalty*np.eye(z.shape[1])
    coef=np.linalg.solve(mat,z.T@(outputs-outputs.mean(axis=0))/len(z))/s
    return augment_head(coef.T,outputs.mean(axis=0)-mu@coef)

def calibrated_response(hv,uv,ref,oldhead,j):
    initial=oldhead.copy()
    if j is not None:initial[:,j]=0
    return initial+project_known(hv,ref-eval_head(hv,uv,initial))

def proposal_set(hs,hv,us,uv,y_support,p_s,p_v,base,levels,tag):
    """All coefficients, except the choice among fixed heads, depend only on K outcomes and causal observations."""
    d=hs.shape[1];H=base.shape[0]
    qv=eval_head(hv,uv,levels);qs=eval_head(hs,us,levels)
    families=[tag+"base"];labels=[tag+"base"];weights=[base]
    def add(family,label,par):
        families.append(tag+family);labels.append(tag+label);weights.append(par)
    for slow in range(1,4):
        for fast in range(slow):
            x=np.column_stack((qv[:,slow],qv[:,fast]-qv[:,slow]))
            xm=x.mean(axis=0);sd=scales(x);zc=(x-xm)/sd
            levels2=np.stack([levels[slow],levels[fast]-levels[slow]])
            # Fit the old forecast to the target's slow level and fast innovation using only past predictions.
            beta=np.linalg.solve(zc.T@zc/len(zc)+1e-6*np.eye(2),zc.T@(p_v-p_v.mean(axis=0))/len(zc))/sd[:,None]
            comp=beta.T@levels2
            comp[:,-1]+=p_v.mean(axis=0)-xm@beta
            for n,e in enumerate((0.,.25,.5,.75,1.,1.25)):
                lev=levels[slow]+e*(levels[fast]-levels[slow])
                means= y_support.mean(axis=0) - (qs[:,slow]+e*(qs[:,fast]-qs[:,slow])).mean()
                gg=np.repeat(lev[None,:],H,axis=0)
                for shift in (0,1):
                    g=gg.copy()
                    if shift:g[:,-1]+=means
                    for k,t in enumerate((.25,.5,.75,1.)):
                        suffix=f"{fast}{slow}_{n}{shift}{k}"
                        add("mix",f"mix_{suffix}",(1.-t)*base+t*g)
                        mixed=(1.-t)*comp+t*g
                        for q,gamma in enumerate((.5,1.)):
                            add("separate",f"sep{q}_{suffix}",mixed+gamma*(base-comp))
            # Give ordinary support ridge the three same observed coordinates (old response, fast, slow).
            rr=y_support-p_s; target=rr-rr.mean(axis=0)
            for lam in (.01,1.,100.):
                corr=np.zeros_like(base)
                for k in range(H):
                    vv=np.column_stack((p_v[:,k],qv[:,slow],qv[:,fast]-qv[:,slow]))
                    ss=np.column_stack((p_s[:,k],qs[:,slow],qs[:,fast]-qs[:,slow]))
                    dur=scales(vv);ms=ss.mean(axis=0);zz=(ss-ms)/dur
                    a=np.linalg.solve(zz.T@zz/len(zz)+lam*np.eye(3),zz.T@target[:,k]/len(zz))/dur
                    corr[k]=a[0]*base[k]+a[1:]@levels2
                    corr[k,-1]+=rr[:,k].mean()-ms@a
                for k,t in enumerate((.25,.5,1.)):
                    add("reg",f"reg_{fast}{slow}_{lam}_{k}",base+t*corr)
    # A four-timescale direct support estimator is a stronger ordinary alternative.
    for lam in (.01,1.,100.):
        corr=np.zeros_like(base)
        residual=y_support-p_s
        for j in range(H):
            vv=np.column_stack((p_v[:,j],qv));ss=np.column_stack((p_s[:,j],qs))
            scale=scales(vv);mu=ss.mean(axis=0);z=(ss-mu)/scale
            beta=np.linalg.solve(z.T@z/len(z)+lam*np.eye(5),z.T@(residual[:,j]-residual[:,j].mean())/len(z))/scale
            corr[j]=beta[0]*base[j]+beta[1:]@levels
            corr[j,-1]+=residual[:,j].mean()-mu@beta
        for k,t in enumerate((.25,.5,1.)):add("reg",f"allreg_{lam}_{k}",base+t*corr)
    return np.array(families),np.array(labels),np.stack(weights).astype(np.float32)

def earlier_options(data,external):
    old_family=data["family"]
    named=("all_simple" if external else "native_simple")
    if external:
        extra="X_orth"
    else:
        extra="V_orth"
    ix=menu_idx(old_family,PREVIOUS_MENUS[named]); more=np.flatnonzero(old_family==extra)
    ids=np.concatenate((ix,more)); labels=data["action"][ids]
    kind=np.array(["legacy"]*len(ix)+["legacy_special"]*len(more))
    return kind,labels,data["theta"][ids],data["prefix_h"][ids]

def geometric_menus(body,hs,hv,us,uv,ys,yv,pa_s,pa_v,measured,refhead,orighead,old_bank,j=None,channel_scale=1.,width=0):
    """Old and external menus use the same available predictors. Modified menus keep a single physical body."""
    d=hs.shape[1]
    external=body=="external"; original=body in ("orig","external")
    if external:
        levels=np.column_stack((np.zeros((4,d)),np.eye(4),np.zeros(4)))
    else:
        levels=project_known(hv,uv)
        if j is not None:
            levels[[1,5,20,96].index(width)]=0
            levels[[1,5,20,96].index(width),j]=1./channel_scale
    base=refhead if original else calibrated_response(hv,uv,pa_v,refhead,j)
    sx=pa_s if original else eval_head(hs,us,base)
    vx=pa_v if original else eval_head(hv,uv,base)
    f,l,theta=proposal_set(hs,hv,us,uv,ys,sx,vx,base,levels,"r_")
    if original:
        lf,ll,lp,old_scores=earlier_options(old_bank,external)
    else:
        lf,ll,lp=proposal_set(hs,hv,us,uv,ys,eval_head(hs,us,refhead),
                              eval_head(hv,uv,refhead),refhead,levels,"n_")
    pred_cost=per_horizon(np.column_stack((hv,uv)),yv,measured,orighead[:,:-1],orighead[:,-1],
                          theta[:,:,:-1],theta[:,:,-1])
    if not original:
        old_scores=per_horizon(np.column_stack((hv,uv)),yv,measured,orighead[:,:-1],orighead[:,-1],
                               lp[:,:,:-1],lp[:,:,-1])
    kind=np.concatenate((lf,f)); lab=np.concatenate((ll,l));params=np.concatenate((lp,theta))
    scores=np.vstack((old_scores,pred_cost))
    numeric={"repaired_ref_error":float(np.square(vx-pa_v).mean()),
             "unchanged_head_transfer_error":float(np.square(eval_head(hv,uv,refhead)-pa_v).mean()),
             "routed_signal_mse":float(np.square(eval_head(hv,uv,levels)[:,[1,5,20,96].index(width)]-uv[:,[1,5,20,96].index(width)]).mean()) if j is not None else 0.}
    return kind,lab,params,scores,numeric

def eligible(kind,family,is_original):
    modes={
        "legacy_simple":("legacy",),"legacy":("legacy","legacy_special"),
        "ordinary":("legacy","r_base","r_mix","r_reg"),
        "full":("legacy","legacy_special","r_base","r_mix","r_reg","r_separate"),
        "unrepaired":(("legacy","legacy_special","r_base","r_mix","r_reg","r_separate") if is_original else ("n_base","n_mix","n_reg","n_separate")),
        "onlyrepair":("r_base",)}
    return np.concatenate([np.flatnonzero(kind==n) for n in modes[family]])

def best_heads(ix,scores,grain):
    subset=scores[ix]
    if grain=="whole":
        means=subset.mean(axis=1);row=ix[np.flatnonzero(means<=means.min()+1e-14)[0]]
        selected=np.repeat(row,scores.shape[1])
    else:
        selected=ix[(subset<=subset.min(axis=0,keepdims=True)+1e-14).argmax(axis=0)]
    return selected,float(scores[selected,np.arange(scores.shape[1])].mean())

