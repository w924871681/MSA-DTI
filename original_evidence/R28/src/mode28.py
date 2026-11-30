from ctx28 import *
from path28 import virtual_block
import inspect,argparse,pandas as pd


def run(sh):
    tic=time.time();source=inspect.getsource(virtual_block);assert source.count('model.train()')==1
    ns=dict(virtual_block.__globals__);exec(source.replace('model.train()','model.eval()'),ns);block_eval=ns['virtual_block']
    raw={(x['stage'],x['slug'],x['method'],x['seed']):x for x in read(OUT/f'raw_scores_{sh}.json') if x['tag']=='main'}
    affected=[13,61,63];results=[];quality={(x['stage'],x['slug'],x['arch']):x['MSE'] for x in read(OUT/f'diagnostic_quality_{sh}.json')};modef=[]
    for stage in ['E','azure']:
        for ti,ca in enumerate(cases(sh,stage)):
            rr=read(OUT/'cases'/stage/(ca['slug']+'.json'));pre=base.prefix(stage,ca);poly=np.array([x['polynomial'] for x in rr['candidates']]);alt=poly.copy()
            for i in affected+([32] if ti==0 else []):
                dest=OUT/'mode_responses'/stage/ca['slug']/f'A{i}.npz';meta=dest.with_suffix('.json')
                if meta.exists():rec=read(meta);assert sha(dest)==rec['sha256'];pp=rec['polynomial']
                else:
                    m=source_model(ca,i);x=torch.as_tensor(pre['Xs'],device=DEV);y=torch.as_tensor(pre['ys'],device=DEV);trace=[]
                    with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
                        for _ in range(5):trace.append(block_eval(m,x,y,10))
                    f=base.infer(m,pre['Xv'],i).astype(float)
                    with np.load(OUT/'responses'/stage/ca['slug']/f'A{i}.npz') as z:
                        response=f-z['source'];r=pre['yv']-z['source']-z['ntk'];delta=response-z['ntk'];pp=[float(np.mean(r*r)),float(-2*np.mean(r*delta)),float(np.mean(delta*delta))];diff=float(abs(response-z['joint']).max())
                    save_npz(dest,response=response);write(meta,receipt(dest)|dict(polynomial=pp,trace=trace,train_eval_max_difference=diff))
                    if i==32:assert diff<1e-7
                if i in affected:alt[BANK.index(i),:3]=pp
                with np.load(dest) as z:res=z['response']
                with np.load(R27/'outputs/responses'/stage/ca['slug']/f'A{i}.npz') as z:actual=z['actual']
                modef.append(dict(stage=stage,slug=ca['slug'],arch=i,error=float(np.mean((res-actual)**2))))
            for sid in [0,1,2]:
                aa=np.array(raw[stage,ca['slug'],'ResponseJoint-P',sid]['control'])
                for method,d0,d1 in [('JointRefresh',poly[:,0]+poly[:,1]+poly[:,2],alt[:,0]+alt[:,1]+alt[:,2]),('ResponseJoint-fixed-alpha',poly[:,0]+poly[:,1]*aa+poly[:,2]*aa*aa,alt[:,0]+alt[:,1]*aa+alt[:,2]*aa*aa)]:
                    for b in CAPS:
                        a=choose(d0,ca['H'],b);z=choose(d1,ca['H'],b);results.append(dict(stage=stage,slug=ca['slug'],VM=ca['VM'],H=ca['H'],K=ca['K'],seed=sid,budget=b,method=method,train_arch=a,eval_arch=z,train_quality=quality[stage,ca['slug'],a],eval_quality=quality[stage,ca['slug'],z]))
            log('mode_case_done',shard=sh,stage=stage,slug=ca['slug'])
    pd.DataFrame(results).to_csv(OUT/'tables'/f'mode_choices_{sh}.csv',index=False);pd.DataFrame(modef).to_csv(OUT/'tables'/f'mode_fidelity_{sh}.csv',index=False)
    write(OUT/f'mode_{sh}.json',dict(status='PASS',changed_architectures=affected,check_architecture=32,rows=len(results),seconds=time.time()-tic,source_train=source,source_eval=source.replace('model.train()','model.eval()'),scope='controlled training-mode intervention only; all main weights, choices and calibration coefficients frozen'))
    print('R28_MODE_PASS',sh,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);run(p.parse_args().shard)
