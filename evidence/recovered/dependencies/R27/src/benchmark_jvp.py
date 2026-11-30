from directional import *
import traceback

def forward_many(model,xx,dirs):
    named=list(model.named_parameters());params=tuple(p for _,p in named);names=[n for n,_ in named]
    def one(*tangent):
        def fun(*p):return torch.func.functional_call(model,dict(zip(names,p)),(xx,))
        return torch.func.jvp(fun,params,tangent)[1]
    with torch.no_grad():
        f=model(xx);j=torch.vmap(one)(*dirs)
    return f.detach(),j.detach()

def main():
    cas,rows,zs,lookup=prepare(0,'E');ca=cas[0];pre=base.prefix('E',ca);results=[]
    for i in [0,27,57]:
        ai=BANK.index(i);m=u.build(i,ca['H'],old.state(ca['H'],i),ca['seed']);m.eval()
        coeff=torch.as_tensor(np.vstack([rows[0]['mask'][ai].cpu().numpy()]+[z['coefficients'][0,ai] for z in zs]),device=DEV,dtype=torch.float64)
        with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
            dirs,_,_=directions(m,torch.as_tensor(pre['Xs'],device=DEV),rows[0]['rs'][ai],rows[0]['kss'][ai],coeff,load(lookup[ca['slug'],i]['state']))
            xx=torch.as_tensor(pre['Xv'][:128],device=DEV);t=time.time();f,j=jvp_many(m,xx,dirs);torch.cuda.synchronize();base_time=time.time()-t
            out=dict(arch=i,reverse_seconds=base_time)
            try:
                t=time.time();ff,jj=forward_many(m,xx,dirs);torch.cuda.synchronize();ft=time.time()-t
                er=float((jj-j).abs().max());rel=float(((jj-j).abs()/(1+j.abs())).max());assert rel<5e-5
                out.update(forward_seconds=ft,absolute_error=er,relative_error=rel)
                xx=torch.as_tensor(pre['Xv'][:512],device=DEV);t=time.time();f2,j2=forward_many(m,xx,dirs);torch.cuda.synchronize();out['forward512_seconds']=time.time()-t
                out['batch512_error']=float(abs(j2[:,:128]-jj).max());assert out['batch512_error']<5e-5
            except Exception as ex:out['forward_error']=repr(ex);out['trace']=traceback.format_exc()
            results.append(out);log('benchmark_jvp',**out)
    write(OUT/'jvp_benchmark.json',dict(results=results,role='implementation performance/derivative equivalence only; no new selection algorithm'))
if __name__=='__main__':main()
