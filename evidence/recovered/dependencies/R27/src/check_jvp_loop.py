from directional import *

def jvp_loop(model,xx,dirs):
    params=list(model.parameters());out=model(xx);dummy=torch.zeros_like(out,requires_grad=True)
    gs=torch.autograd.grad(out,params,grad_outputs=dummy,create_graph=True)
    products=sum((g.unsqueeze(0)*v).flatten(1).sum(1) for g,v in zip(gs,dirs))
    value=torch.stack([torch.autograd.grad(products[j],dummy,retain_graph=j+1<len(products))[0] for j in range(len(products))])
    return out.detach(),value.detach()

def main():
    results=[]
    for sh in [0,3]:
        cas,rows,zs,lookup=prepare(sh,'E');ca=cas[0];pre=base.prefix('E',ca)
        for i in BANK:
            ai=BANK.index(i);m=u.build(i,ca['H'],old.state(ca['H'],i),ca['seed']);m.eval()
            coeff=torch.as_tensor(np.vstack([rows[0]['mask'][ai].cpu().numpy()]+[z['coefficients'][0,ai] for z in zs]),device=DEV,dtype=torch.float64)
            with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
                dirs,_,_=directions(m,torch.as_tensor(pre['Xs'],device=DEV),rows[0]['rs'][ai],rows[0]['kss'][ai],coeff,load(lookup[ca['slug'],i]['state']))
                xx=torch.as_tensor(pre['Xv'][:128],device=DEV);t=time.time();f,j=jvp_many(m,xx,dirs);torch.cuda.synchronize();batched=time.time()-t
                t=time.time();ff,jj=jvp_loop(m,xx,dirs);torch.cuda.synchronize();looptime=time.time()-t
                error=float((j-jj).abs().max());assert error<5e-5
                results.append(dict(H=ca['H'],arch=i,batched_seconds=batched,loop_seconds=looptime,error=error));log('jvp_loop_check',**results[-1])
    write(OUT/'jvp_loop_check.json',dict(status='PASS',records=results,role='Equivalent reverse-mode derivative assembly; no response model change'))
if __name__=='__main__':main()
