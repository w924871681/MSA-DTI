from directional import *

def receptive_length(model):
    return 1+sum(conv.dilation[0]*(conv.kernel_size[0]-1) for block in model.blocks for conv in [block.conv1,block.conv2])

def main():
    results=[]
    for sh in [0,3]:
        cas,rows,zs,lookup=prepare(sh,'E');ca=cas[0];pre=base.prefix('E',ca)
        for i in BANK:
            if u.ARCH[i].family!='TCN':continue
            ai=BANK.index(i);m=u.build(i,ca['H'],old.state(ca['H'],i),ca['seed']);m.eval();length=min(96,receptive_length(m))
            coeff=torch.as_tensor(np.vstack([rows[0]['mask'][ai].cpu().numpy()]+[z['coefficients'][0,ai] for z in zs]),device=DEV,dtype=torch.float64)
            with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
                dirs,_,_=directions(m,torch.as_tensor(pre['Xs'],device=DEV),rows[0]['rs'][ai],rows[0]['kss'][ai],coeff,load(lookup[ca['slug'],i]['state']))
                xx=torch.as_tensor(pre['Xv'][:128],device=DEV);t=time.time();f,j=jvp_many(m,xx,dirs);torch.cuda.synchronize();fulltime=time.time()-t
                t=time.time();fc,jc=jvp_many(m,xx[:,-length:,:],dirs);torch.cuda.synchronize();croptime=time.time()-t
                error=float((j-jc).abs().max());ferror=float((f-fc).abs().max());assert error<5e-5 and ferror<5e-5
                results.append(dict(H=ca['H'],arch=i,length=length,full_seconds=fulltime,receptive_seconds=croptime,derivative_error=error,output_error=ferror));log('receptive_check',**results[-1])
    write(OUT/'receptive_field_check.json',dict(status='PASS',records=results,role='Exact causal receptive-field evaluation of last TCN output; no change to input information, architecture or adapted weights'))
if __name__=='__main__':main()
