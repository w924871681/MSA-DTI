from path28 import *

def run():
    ca=cases(0,'E')[0];r=row(ca,'E');pre=base.prefix('E',ca);sp=c.spec('E',ca['slug']);records=[]
    for i in [0,13,32,57,63]:
        ai=BANK.index(i);tic=time.time();z=candidate(ca,i,ai,r,pre,'E');ss=stats(ca,ai,r,pre,sp,z)
        # Refresh every step must agree with SGD using the same graph mode/random stream/backend.
        mm,ff,trace=joint_path(ca,i,pre,1);ref=source_model(ca,i);ref.train();opt=torch.optim.SGD(ref.parameters(),lr=.01)
        xx=torch.as_tensor(pre['Xs'],device=DEV);yy=torch.as_tensor(pre['ys'],device=DEV)
        with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
            for _ in range(50):
                opt.zero_grad(set_to_none=True);loss=(ref(xx)-yy).square().mean();loss.backward();torch.nn.utils.clip_grad_norm_(ref.parameters(),1.,error_if_nonfinite=True);opt.step()
        exact=base.infer(ref,pre['Xv'],i).astype(float)
        perror=max(float((a-b).abs().max()) for a,b in zip(mm.parameters(),ref.parameters()));ferror=float(abs(ff-exact).max())
        assert perror<5e-5 and ferror<5e-5,(i,perror,ferror)
        rec=dict(arch=i,parameter_error=perror,prediction_error=ferror,seconds=time.time()-tic,polynomial=ss['polynomial'],trace=z['trace'])
        records.append(rec);write(OUT/'preflight_progress.json',records);log('preflight_candidate',arch=i,seconds=rec['seconds'],parameter_error=perror,prediction_error=ferror)
    write(OUT/'preflight.json',dict(status='PASS',case=ca,records=records,numeric_host='VM',production_block=10));print('R28_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':run()

