import worker as w
import torch,numpy as np,json
from template_core import TEMPLATE
from CKA import CudaCKA
r=[]
for h,k in [(1,10),(4,10)]:
    c=next(c for c in w.cases('C') if c['H']==h and c['K']==k);d=w.prefix('C',c);x=torch.tensor(d['Xv'][np.linspace(0,len(d['Xv'])-1,256).astype(int)],device=w.DEV);m=w.model(h,0);a,b,_=w.features(m,x,0)
    for key,z in [('first',a),('last',b)]:
        z=z.double();D=torch.cdist(z,z).square();positive=D[D>0];md=positive.median() if len(positive) else torch.tensor(0.,device=w.DEV);K=torch.exp(-.5*D/md) if md>0 else torch.ones_like(D);K=K-K.mean(0)-K.mean(1)[:,None]+K.mean();den=(K*K).sum()
        r.append(dict(slug=c['slug'],which=key,range=float((z.max(0).values-z.min(0).values).max()),median_squared_distance=float(md),centered_norm2=float(den),author_CKA=float(CudaCKA(w.DEV).kernel_CKA(z.float(),z.float())),stable_self_cka=float(den/den) if den>0 else None))
print(json.dumps(r,indent=2));w.write(w.O/'template_numeric_diagnostic.json',[{k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in x.items()} for x in r])
