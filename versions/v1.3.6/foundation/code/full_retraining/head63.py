from common import *
from head62 import KEY,ANCHOR,sha,atom_json,per_horizon
WIDTHS=(1,5,20,96)
TAU=(.25,.5,1.)
MORE=(.125,.375,.625,.75,.875)

def family_set(tag, names):
    return tuple(tag+"_"+a for a in names)
MENUS={"anchor":("raw",),"raw_cpu":("X_pure",),"raw_cpu_offset":("X_pure","X_shifted")}
for tag,prefix in [("V","native"),("S","strict"),("X","external")]:
    mix=("raw",)+family_set(tag,("mix",))
    wide=mix+family_set(tag,("wide",))
    reg=("raw",)+family_set(tag,("reg",))
    simple=wide+family_set(tag,("reg",))
    if tag!="X":
        simple+=family_set(tag,("joint",))
        MENUS[prefix+"_joint"]=("raw",tag+"_joint")
    MENUS[prefix+"_mix"]=mix
    MENUS[prefix+"_wide"]=wide
    MENUS[prefix+"_reg"]=reg
    MENUS[prefix+"_simple"]=simple
    MENUS[prefix+"_orth"]=mix+(tag+"_orth",)
    MENUS[prefix+"_plus"]=simple+(tag+"_orth",)
MENUS["all_simple"] = MENUS["native_simple"]+tuple(x for x in MENUS["external_simple"] if x!="raw")
MENUS["all_plus_native"] = MENUS["all_simple"]+("V_orth",)

def augment_head(w,b):
    return np.column_stack((w.astype(float),np.zeros((len(b),4)),b.astype(float)))

def eval_head(h,u,params):
    return h@params[:,:h.shape[1]].T+u@params[:,h.shape[1]:-1].T+params[:,-1]

def argbest(mse,ix):
    return int(ix[np.flatnonzero(mse[ix]<=mse[ix].min()+1e-14)[0]])

def menu_idx(family,menu):
    return np.concatenate([np.flatnonzero(family==name) for name in menu])

def proposals(hs,hv,ps,pv,ys,us,uv,base):
    """ys is the only future-outcome label input to this function. pv/ps are baseline network predictions."""
    H,dim=ys.shape[1],hs.shape[1]
    params=[base];families=["raw"];action=["raw"];audit=[]
    def append(group,identity,value):
        families.append(group);action.append(identity);params.append(value)
    for label in ("V","S","X"):
        if label=="S":
            hf,uf,pf=hs,us,ps
        else:
            hf,uf,pf=hv,uv,pv
        mh=hf.mean(axis=0); scale=max(float(np.square(hf-mh).mean()),1e-12)**.5
        z=(hf-mh)/scale; z_s=(hs-mh)/scale
        eye=np.eye(dim)
        coef=np.linalg.solve(z.T@z/len(z)+.01*eye,z.T@(uf-uf.mean(axis=0))/len(z))/scale
        q_native=np.column_stack((coef.T,np.zeros((4,4)),uf.mean(axis=0)-mh@coef))
        q_direct=np.column_stack((np.zeros((4,dim)),np.eye(4),np.zeros(4)))
        allq=q_direct if label=="X" else q_native
        q_f=eval_head(hf,uf,allq)
        q_s=eval_head(hs,us,allq)
        for w_idx,width in enumerate(WIDTHS):
            qm=q_f[:,w_idx];qs=q_s[:,w_idx]
            qparam=np.repeat(allq[w_idx:w_idx+1],H,axis=0)
            centered=qm-qm.mean()
            var=float(np.square(centered).mean())
            beta=(centered[:,None]*(pf-pf.mean(axis=0))).mean(axis=0)/var if var>1e-12 else np.zeros(H)
            component=beta[:,None]*qparam
            component[:,-1]+=pf.mean(axis=0)-beta*qm.mean()
            audit.append([label,width,float(np.square(qm-uf[:,w_idx]).mean()),float(np.var(uf[:,w_idx])),
                          float(np.mean(np.square(pf-(qm[:,None]*beta+pf.mean(axis=0)-qm.mean()*beta))))])
            for shift in (0,1):
                teacher=qparam.copy()
                if shift:teacher[:,-1]+=ys.mean(axis=0)-qs.mean()
                if label=="X":
                    append("X_shifted" if shift else "X_pure",f"X_cpu_{width}_{shift}",teacher)
                for t in TAU+MORE:
                    grp="mix" if t in TAU else "wide"
                    append(label+"_"+grp,f"{label}_{grp}_{width}_{shift}_{t}",(1.-t)*base+t*teacher)
                for t in TAU:
                    append(label+"_orth",f"{label}_orth_{width}_{shift}_{t}",base+t*(teacher-component))
            # Ordinary two-feature support residual fit using identical level information.
            residual=ys-ps
            target=residual-residual.mean(axis=0)
            smean=np.column_stack((ps.mean(axis=0),np.full(H,qs.mean())))
            sdev=np.maximum(np.column_stack((pf.std(axis=0),np.full(H,np.sqrt(var)))),1e-6)
            for lam in (.01,1.,100.):
                correction=np.zeros_like(base)
                for j in range(H):
                    xd=(np.column_stack((ps[:,j],qs))-smean[j])/sdev[j]
                    reg=np.linalg.solve(xd.T@xd/len(xd)+lam*np.eye(2),xd.T@target[:,j]/len(xd))/sdev[j]
                    correction[j]=reg[0]*base[j]+reg[1]*qparam[j]
                    correction[j,-1]+=residual[:,j].mean()-smean[j]@reg
                for t in TAU:
                    append(label+"_reg",f"{label}_reg_{width}_{lam}_{t}",base+t*correction)
            if label!="X":
                # Standard joint ridge against support future outcomes and raw input-only auxiliary targets.
                xf=np.column_stack((z,np.ones(len(z))))
                xs=np.column_stack((z_s,np.ones(len(z_s))))
                penalty=np.diag(np.r_[np.full(dim,.1),0.])
                for g in (.1,1.,10.):
                    lhs=xs.T@xs/len(xs)+g*xf.T@xf/len(xf)+penalty
                    rhs=xs.T@(ys-ps)/len(xs)+g*xf.T@(uf[:,w_idx,None]-pf)/len(xf)
                    bstd=np.linalg.solve(lhs,rhs)
                    delta=augment_head(bstd[:-1].T/scale,bstd[-1]-mh@(bstd[:-1]/scale))
                    for t in TAU:
                        append(label+"_joint",f"{label}_joint_{width}_{g}_{t}",base+t*delta)
    return np.array(families),np.array(action),np.stack(params).astype(np.float32),np.array(audit,dtype=object)

