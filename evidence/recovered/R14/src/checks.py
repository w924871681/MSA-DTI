"""Independent numerical checks, executed on VM only."""
from common import *
from build_cache import jacobian_blocks

def main():
    seed(123);dtype=torch.float64;J=torch.randn(11,17,device=DEV,dtype=dtype);Z=torch.randn(7,17,device=DEV,dtype=dtype);r=torch.randn(11,device=DEV,dtype=dtype)*5
    kd=J@J.T;kc=Z@J.T
    out,_=response(kd[None],kc[None],r,torch.ones(1,device=DEV,dtype=dtype))
    v=torch.zeros(17,device=DEV,dtype=dtype,requires_grad=True);opt=torch.optim.SGD([v],lr=.01)
    for _ in range(50):
        opt.zero_grad();((J@v-r)**2).mean().backward();torch.nn.utils.clip_grad_norm_([v],1.);opt.step()
    err=float((out-Z@v).abs().max());assert err<1e-10,err
    # New metric is invariant to splitting one representative's mass.
    rq=torch.randn(7,device=DEV,dtype=dtype);w=torch.softmax(torch.randn(7,device=DEV,dtype=dtype),0)
    z=scores(rq,out,w);r2=torch.cat([rq,rq[:1]]);o2=torch.cat([out,out[:1]]);w2=torch.cat([w,w[:1]/2]);w2[0]/=2
    inv=float((z-scores(r2,o2,w2)).abs());assert inv<1e-12
    records=[];ca=[a for a in cases('C') if (a['H'],a['K'])==(4,20)][0];pre=c.prefix('C',ca)
    for i in [0,32,57]:
        model=u.build(i,4,state(4,i),ca['seed']);model.eval();x=torch.tensor(pre['Xs'][:2],device=DEV);groups=extract_groups(model)
        with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
            f,blocks=jacobian_blocks(model,x,groups);out2=model(x).reshape(-1);rr=3
            named=list(model.named_parameters());gr=torch.autograd.grad(out2[rr],[p for _,p in named]);lookup={n:g.reshape(-1) for (n,_),g in zip(named,gr)}
            maxerr=0.
            for (_,gg),j in zip(groups,blocks):
                exact=torch.cat([lookup[n] for n,_ in gg]);maxerr=max(maxerr,float((exact-j[rr]).abs().max()))
            assert maxerr<1e-5,(i,maxerr)
            # Parameter-space single clipped step, versus function-space first order.
            js=torch.cat(blocks,1).double();r=(torch.tensor(pre['ys'][:2],device=DEV).reshape(-1)-out2).double().detach()
            predicted,_=response((js@js.T)[None],(js@js.T)[None],r,torch.ones(1,device=DEV,dtype=dtype),steps=1)
            dp=.02/len(r)*(js.T@r);dp=dp*torch.clamp(1./((2/len(r))*torch.linalg.vector_norm(js.T@r)+1e-6),max=1.)
            kernelerr=float((predicted-js@dp).abs().max());assert kernelerr<1e-8
        records.append(dict(arch=i,independent_single_vjp_max_error=maxerr,kernel_one_step_error=kernelerr))
    # Coefficient gradient check at the actual fixed response geometry.
    ss=torch.stack([kd*.3,kd*.7]);qs=torch.stack([kc*.3,kc*.7]);a=torch.tensor([1.1,.9],device=DEV,dtype=dtype,requires_grad=True)
    rr=torch.randn(11,device=DEV,dtype=dtype);yy=torch.randn(7,device=DEV,dtype=dtype)
    delta,_=response(ss,qs,rr,a);loss=(delta-yy).square().mean();g=torch.autograd.grad(loss,a)[0];errs=[]
    for j in range(2):
        aa=a.detach().clone();bb=aa.clone();aa[j]+=1e-5;bb[j]-=1e-5
        la=(response(ss,qs,rr,aa)[0]-yy).square().mean();lb=(response(ss,qs,rr,bb)[0]-yy).square().mean();errs.append(abs(float((la-lb)/2e-5-g[j])))
    assert max(errs)<1e-7
    write(O/'implementation_checks.json',dict(status='PASS',linear_clipped_SGD50_max_error=err,weight_split_error=inv,coefficient_gradient_errors=errs,candidate_checks=records))
    log('implementation_checks',status='PASS',linear_error=err)
if __name__=='__main__':main()
