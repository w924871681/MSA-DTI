from common import *
from selection import lead_full,TIME_GRID
import argparse
p=argparse.ArgumentParser();p.add_argument('--shard',type=int,default=2);a=p.parse_args();h,k=b.HK[a.shard]
c=next(c for c in b.cases('D') if (c['H'],c['K'])==(h,k));old=read(O/'lead_cases'/'D'/(c['slug']+'.json'));d=b.prefix('D',c);ix=np.linspace(0,len(d['Xv'])-1,min(256,len(d['Xv']))).astype(int);x,y=[torch.tensor(d[q][ix],device=DEV) for q in ['Xv','yv']]
scores=[];start=time.time()
for i in BANK:scores.append(lead_full(b.model(h,i),x,y,i,c['seed']+i)[0])
oldv=np.asarray(old['scores']);newv=np.asarray(scores);err=float(abs(oldv-newv).max());rel=float((abs(oldv-newv)/np.maximum(abs(oldv),1e-20)).max());changed=[]
for tier in b.CAPS:
    ids=feasible(h,tier,BANK)
    for j in range(len(TIME_GRID)):
        left=min(ids,key=lambda i:(oldv[BANK.index(i),j],*b.u.profile_arch(ARCH[i],96,25,h),i));right=min(ids,key=lambda i:(newv[BANK.index(i),j],*b.u.profile_arch(ARCH[i],96,25,h),i))
        if left!=right:changed.append(dict(tier=tier,time=TIME_GRID[j],old=left,new=right))
result=dict(status='PASS' if err<1e-7 and not changed else 'FAIL',slug=c['slug'],max_abs_error=err,max_relative_error=rel,changed_selections=changed,scalar_seconds=old['seconds'],batch_seconds=time.time()-start)
write(O/'lead_equivalence.json',result);print(json.dumps(result));assert result['status']=='PASS'
