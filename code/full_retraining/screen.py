"""Fresh A/B adaptation, followed by the unchanged historical evidence-count rule."""
from common import *
import argparse
from screening import count_wins

def run(stage,worker,workers):
    assert stage in ('A','B')
    for pos,c in enumerate(cases(stage)):
        if pos%workers!=worker:continue
        folder=OUT/'screening'/stage/c['slug'];done=folder/'complete.json'
        if done.exists():continue
        start=time.time();pre,pp,norm=prefix(stage,c);h=c['H'];ids=list(range(66))
        if stage=='B':
            cap=FROZEN['deployment_budgets'][c['tier']]
            ids=[i for i in ids if PROFILE[h,i][0]<=cap['max_parameters'] and PROFILE[h,i][1]<=cap['max_operations']]
            ref=read(OUT/'screening/A_reference.json')['architecture_index'];assert ref in ids
        rows=[];preds=[];states=[]
        for i in ids:
            model=adapt(source_model(c,i),c,i,pre)
            pred=infer(model,pre['Xv'],i,batch_size=None);preds.append(pred)
            if stage=='B':states.append(cpu_state(model))
            params,operations=PROFILE[h,i]
            rows.append(dict(arch_id=i,validation_mse=mse(pred,pre['yv']),params=params,operations=operations,source_sha256=file_hash(source_path(h,i))))
            del model
        seal=folder/'validation_seal.json'
        write(seal,dict(case=c,rows=rows,prefix_sha256=file_hash(pp),future_read=False))
        arrays=dict(validation_predictions=np.asarray(preds),validation_targets=pre['yv'],arch_id=ids)
        if stage=='B':
            x,y,valid,full_sha=after_seal_inputs(stage,c,norm,seal);checks=[]
            for i,sd,row in zip(ids,states,rows):
                model=rt.build(i,h,sd,c['seed']);pred=infer(model,x,i,batch_size=None)[valid];checks.append(pred)
                row['check_mse']=mse(pred,y);del model
            arrays.update(check_predictions=np.asarray(checks),check_targets=y)
        np.savez_compressed(folder/'predictions.npz',**arrays)
        write(done,dict(stage=stage,case=c,rows=rows,seconds=time.time()-start,validation_seal_sha256=file_hash(seal),predictions_sha256=file_hash(folder/'predictions.npz')))
        print(stage,worker,pos,c['slug'],len(ids),time.time()-start,flush=True)

def summarize(stage):
    records=[read(OUT/'screening'/stage/c['slug']/'complete.json') for c in cases(stage)]
    if stage=='A':
        assert len(records)==80 and all(len(r['rows'])==66 for r in records)
        means=np.asarray([[v['validation_mse'] for v in r['rows']] for r in records]).mean(axis=0)
        # Equal tasks per VM and four H/K settings makes this the balanced VM mean.
        order=sorted(range(66),key=lambda i:(means[i],PROFILE[1,i][0],PROFILE[1,i][1],i))
        write(OUT/'screening/A_reference.json',dict(architecture_index=order[0],balanced_validation_mse=means[order[0]],all_architecture_mse=means,rows=5280,source='fresh source weights and fresh 50-step adaptations'))
    else:
        ref=read(OUT/'screening/A_reference.json')['architecture_index']
        counts={i:dict(check_wins=0,validation_wins=0) for i in range(66)}
        decisions=[]
        for r in records:
            _,d=count_wins(r['rows'],ref);decisions.append(dict(slug=r['case']['slug'],**d))
            for key,field in [('check_point','check_wins'),('validation_point','validation_wins')]:
                if d[key] is not None:counts[d[key]][field]+=1
        retained=[i for i in range(66) if i==ref or max(counts[i].values())>=2]
        write(OUT/'screening/B_bank.json',dict(reference=ref,counts=counts,retained=retained,threshold=2,tasks=len(records),rows=sum(len(r['rows']) for r in records),decisions=decisions))
        write(OUT/'screening/comparison.json',dict(reference_match=ref==55,bank_match=retained==FROZEN['candidate_bank'],observed_reference=ref,observed_bank=retained,expected_bank=FROZEN['candidate_bank']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['A','B']);p.add_argument('--worker',type=int);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.worker is None:summarize(a.stage)
    else:run(a.stage,a.worker,a.workers)
