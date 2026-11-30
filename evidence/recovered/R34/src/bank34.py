"""R33 fixed-relation bank. Relations are never fitted or pruned at alpha=1."""
from common34 import *
from functools import lru_cache
from itertools import product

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

