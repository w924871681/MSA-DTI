from directional import *

def main():
    tic=time.time();cas,rows,zs,lookup=prepare(0,'E');ca=cas[0];pre=base.prefix('E',ca);spec=c.spec('E',ca['slug']);ix=spec['indices'];rr=[]
    for i in [0,32,57]:
        if i not in BANK:continue
        ai=BANK.index(i);coef=np.vstack([rows[0]['mask'][ai].cpu().numpy()]+[z['coefficients'][0,ai] for z in zs]);st=time.time()
        v=compute_candidate(ca,rows[0],ai,torch.as_tensor(coef,device=DEV,dtype=torch.float64),pre,lookup[ca['slug'],i],check=True)
        errors={}
        for name,key in [('ntk','delta0'),('actual','actual_delta')]:errors[name]=float(abs(v[name][ix].reshape(-1)-zs[0][key][0,ai,:len(ix)*ca['H']]).max())
        errors['calibrated']=max(float(abs(v['calibrated'][s,ix].reshape(-1)-zs[s]['delta'][0,ai,:len(ix)*ca['H']]).max()) for s in range(3))
        assert max(errors.values())<5e-5,errors
        rr.append(dict(arch=i,seconds=time.time()-st,points=len(pre['Xv']),errors=errors,audit=v['audit']));log('preflight_candidate',**rr[-1])
    write(OUT/'preflight.json',dict(status='PASS',records=rr,seconds=time.time()-tic,python=sys.version,torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name(0)))
    print('R27_PREFLIGHT_PASS',flush=True)
if __name__=='__main__':main()
