"""Fresh response kernels and real U50 fits, using only the task prefix for targets."""
from common import *
import argparse
import response_math as rm
import representatives

def run(worker,workers,stages):
    check=read(OUT/'screening/comparison.json')
    assert check['reference_match'] and check['bank_match'],'Resolve screening drift before using the paper bank'
    # Keep source/training sample order unchanged; balance independent H/K tasks
    # across workers instead of assigning every slow H4/K20 case to one shard.
    todo=[(s,c) for s in stages for c in sorted(cases(s),key=lambda c:(c['H'],c['K'],c['slug']))]
    for pos,(stage,c) in enumerate(todo):
        if pos%workers!=worker:continue
        folder=OUT/'responses'/stage/c['slug'];meta=folder/'complete.json'
        if meta.exists():continue
        start=time.time();pre,pp,norm=prefix(stage,c)
        sp=representatives.query(stage,c,pre)
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'spec.npz',**sp)
        kern=rm.kernels(c,pre,sp,rm)
        polys=[];qpolys=[];features=[];blocks_before=[];blocks_after=[];validation=[];states=[];records=[]
        groups=np.array_split(np.arange(len(pre['yv'])),4)
        for ai,i in enumerate(rm.BANK):
            ts=time.time();z=rm.candidate(c,i,ai,kern,pre,'fresh_input')
            assert z['prior'] is None
            st=rm.stats(c,ai,kern,pre,sp,z)
            polys.append(st['polynomial']);qpolys.append(st['q_polynomial']);features.append(st['feature'])
            for dest,pred in [(blocks_before,z['source']),(blocks_after,z['source']+z['joint'])]:
                err=np.square(pred-pre['yv'].astype(float)).mean(1)
                dest.append([float(err[g].mean()) for g in groups])
            model=adapt(source_model(c,i),c,i,pre);pred=infer(model,pre['Xv'],i)
            sd=cpu_state(model);del model
            weight_path=folder/f'A{i}_U50.pt';torch.save(sd,weight_path)
            states.append(weight_path);validation.append(pred)
            np.savez_compressed(folder/f'A{i}_response.npz',**{k:z[k] for k in ('source','ntk','end','joint','ntk_clips')})
            ix=np.linspace(0,len(pre['Xv'])-1,min(256,len(pre['Xv']))).astype(int)
            zm=source_model(c,i);zp=infer(zm,pre['Xv'][ix],i);del zm
            records.append(dict(arch=i,validation_mse=mse(pred,pre['yv']),zero_mse=mse(z['source'],pre['yv']),zero_256_mse=mse(zp,pre['yv'][ix]),source_sha256=file_hash(source_path(c['H'],i)),state_sha256=file_hash(weight_path),response_stats=st,trace=z['trace'],seconds=time.time()-ts))
        after=np.asarray(blocks_after);before=np.asarray(blocks_before)
        # Same four chronological block definitions and sign convention as R43/R119.
        np.savez_compressed(folder/'prefix_features.npz',x=features,poly=polys,qpoly=qpolys,qold=rm.LAST_KERNEL_Q,feat=np.column_stack([-after,before-after]),indices=sp['indices'],beta=sp['beta'],scale=float(kern['scale']),validation_predictions=np.asarray(validation),validation_targets=pre['yv'])
        seal=folder/'prefix_seal.json'
        write(seal,dict(case=c,stage=stage,prefix_sha256=file_hash(pp),records=records,future_read=False,features_sha256=file_hash(folder/'prefix_features.npz')))
        if stage in ('C','D'):
            x,y,valid,full_sha=after_seal_inputs(stage,c,norm,seal)
            for i,p,rec in zip(rm.BANK,states,records):
                sd=torch.load(p,map_location='cpu',weights_only=True)
                model=rt.build(i,c['H'],sd,c['seed']);pred=infer(model,x,i)[valid];del model
                rec['assessment_mse']=mse(pred,y)
                rec['assessment_metrics']=metrics(pred,y)
                np.savez_compressed(folder/f'A{i}_assessment.npz',prediction=pred,truth=y)
        write(meta,dict(stage=stage,case=c,records=records,seconds=time.time()-start,prefix_seal_sha256=file_hash(seal),target_future_read=False,development_outcomes_read=stage in ('C','D'),sampling_protocol_sha256=file_hash(CODE/'protocol/representative_inputs.json')))
        print(stage,c['slug'],pos,len(todo),time.time()-start,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--stages',nargs='+',default=['C','D','E','azure','ufcg']);a=p.parse_args()
    run(a.worker,a.workers,a.stages)
