"""VM mathematical equivalence/timing check, separate from production outputs."""
from common import *
from selection import representation
results=[]
c=b.cases('C')[0];d=b.prefix('C',c);x=torch.tensor(d['Xv'][:32],device=DEV)
for i in [0,31,57,63]:
    m=b.model(c['H'],i);m.eval()
    with torch.no_grad():z=representation(m,x,i)
    b.u.seed(c['seed']+i);head=torch.nn.Sequential(torch.nn.Linear(z.shape[1],64),torch.nn.ReLU(),torch.nn.Linear(64,128),torch.nn.ReLU(),torch.nn.Linear(128,c['H'])).to(DEV)
    params=tuple(m.parameters())+tuple(head.parameters());n=len(x)
    reference=[];start=time.time()
    with torch.backends.cudnn.flags(enabled=False):
        for q in x:
            out=head(representation(m,q[None],i)).sum();grads=torch.autograd.grad(out,params,allow_unused=True)
            reference.append(sum(float(g.double().square().sum()) for g in grads if g is not None))
    scalar_time=time.time()-start;start=time.time();values=[]
    with torch.backends.cudnn.flags(enabled=False):
        out=head(representation(m,x,i)).sum(1)
        for lo in range(0,n,8):
            eye=torch.eye(n,device=DEV)[lo:lo+8]
            grads=torch.autograd.grad(out,params,grad_outputs=eye,is_grads_batched=True,retain_graph=lo+8<n,allow_unused=True)
            norms=sum(g.double().flatten(1).square().sum(1) for g in grads if g is not None);values.extend(norms.cpu().tolist())
    batch_time=time.time()-start;error=float(np.max(np.abs(np.asarray(values)-reference)/np.maximum(reference,1e-10)))
    results.append(dict(arch=i,scalar_seconds=scalar_time,batch_seconds=batch_time,relative_error=error));assert error<1e-5
write(O/'ntk_batch_check.json',results);print(json.dumps(results))
