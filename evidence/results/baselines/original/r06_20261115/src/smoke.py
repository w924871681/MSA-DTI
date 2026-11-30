from common import *
from supernet import Supernet,inner
from selection import representation,lead_full
import copy
b.u.seed(20261115);sn=Supernet(4);x=torch.randn(3,96,25,device=DEV);worst=0.;checks=[]
for i in range(66):
    m=b.u.build(i,4,sn.extract(i));m.eval()
    with torch.no_grad():delta=float((m(x)-sn.forward_one(x,i,train=False)).abs().max())
    assert delta<1e-6,(i,delta);worst=max(worst,delta);checks.append(dict(arch=i,error=delta))
# Finite derivative of architecture logits verifies that selection can actually adapt.
alpha=torch.zeros(len(BANK),device=DEV,requires_grad=True);y=torch.randn(3,4,device=DEV)
z=sn.forward_mix(x,alpha,train=False);loss=(z-y).square().mean();g=torch.autograd.grad(loss,alpha)[0];assert float(g.abs().max())>1e-8
j=int(g.abs().argmax());eps=.001
with torch.no_grad():
    aa=alpha.clone();aa[j]+=eps;plus=(sn.forward_mix(x,aa,train=False)-y).square().mean()
    aa[j]-=2*eps;minus=(sn.forward_mix(x,aa,train=False)-y).square().mean()
error=abs(float((plus-minus)/(2*eps))-float(g[j]));assert error<2e-4
c=b.cases('C')[0];d=b.prefix('C',c);sx,sy=[torch.tensor(d[q],device=DEV) for q in ['Xs','ys']];sn=Supernet(c['H']);aa=torch.zeros(len(BANK),device=DEV)
t=time.time();p,a=inner(sn,sx,sy,BANK,5,aa);elapsed=time.time()-t;assert float(a.abs().max())>0
m=b.model(c['H'],57);xx=torch.tensor(d['Xv'][:24],device=DEV);yy=torch.tensor(d['yv'][:24],device=DEV)
with torch.no_grad():_,z,_=b.features(m,xx,57);delta=float((z-representation(m,xx,57)).abs().max())
assert delta<1e-5
v,detail=lead_full(m,xx,yy,57,c['seed']);assert detail['backbone_trace']>0
write(O/'smoke.json',dict(status='PASS',subnet_checks=checks,max_subnet_error=worst,architecture_gradient_finite_difference_error=error,tnas_5_inner_seconds=elapsed,lead_representation_error=delta,lead_full_NTK=detail))
log('smoke_pass',tnas_5_inner_seconds=elapsed)
