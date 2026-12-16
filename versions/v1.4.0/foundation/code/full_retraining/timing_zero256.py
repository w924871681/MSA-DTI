"""Repeat the original 256-window Zero-step timing with new source weights."""
from common import *
import timing_full as timing
import pandas as pd


def main():
    dest=timing.OUT
    refs=pd.read_csv(dest/'C_REFERENCE_SELECTIONS.csv').set_index(['stage','slug','budget'])
    selected=pd.read_csv(dest/'C_TIMING_CASES.csv');rows=[]
    profiles=timing.cc.load_profiles()
    for number,row in enumerate(selected.itertuples(index=False),1):
        timing.cc.record_device_snapshot(timing.exclusive_device_snapshot())
        case=next(c for c in cases(row.stage) if c['slug']==row.slug)
        pre,_,_=prefix(row.stage,case)
        xs,ys,xv=[torch.as_tensor(pre[k],device=DEV) for k in ('Xs','ys','Xv')]
        yv=pre['yv'].astype(np.float64)
        if number==1:
            model=rt.build(55,row.H,timing.cc.load_source_state(row.H,55),case['seed'])
            timing.cc.infer_model(model,xv[:64],55);del model
        timing.cc.sync();start=time.perf_counter()
        ids=np.linspace(0,len(yv)-1,min(256,len(yv))).astype(int)
        q=xv.index_select(0,torch.as_tensor(ids,device=DEV));yq=yv[ids]
        timing.cc.sync();sample_time=time.perf_counter()-start
        result=timing.measure_standard(row.H,case['seed'],xs,ys,q,yq,profiles,fit=False)
        deploy_start=time.perf_counter()
        fit,_=timing.cc.run_sgd_trajectory(result['choices']['medium'],row.H,case['seed'],xs,ys,lr=.01,steps=50,grad_clip=1.,save_steps=())
        delivered=timing.cc.clone_state_dict(fit);del fit
        timing.cc.sync();u50_time=time.perf_counter()-deploy_start;digest=timing.compact_state_hash(delivered)
        timing.cc.record_device_snapshot(timing.exclusive_device_snapshot())
        for budget,order in timing.orders_for_case(profiles,row.H).items():
            detail=timing.rank_details(result['scores'],order,int(refs.loc[(row.stage,row.slug,budget),'zero_ref']))
            rows.append(dict(stage=row.stage,slug=row.slug,H=row.H,K=row.K,budget=budget,
                n_windows=len(ids),sample_sec=sample_time,full_three_outer_sec=sample_time+result['full_three'],
                outer_to_decision_sec=sample_time+result['cumulative'][budget],
                shared_profile_budget_sec=sample_time+result['profile']+result['decision'][budget],
                profile_sec=sample_time+result['profile'],budget_decision_sec=result['decision'][budget],
                peak_tensor_mib=result['peak'],medium_u50_sec=u50_time if budget=='medium' else None,
                medium_state_sha256=digest if budget=='medium' else None,**detail))
        print('ZERO256',number,row.stage,row.slug,flush=True)
    assert len(rows)==36 and all(r['match'] for r in rows)
    pd.DataFrame(rows).to_csv(dest/'C_ZERO256_RAW.csv',index=False)
    snapshots=[json.loads(s) for s in (dest/'device_snapshots.jsonl').read_text().splitlines()]
    write(dest/'C_FRESH_RECEIPT.json',dict(status='PASS',cases=12,decisions=36,zero256_matches=36,
        source='Freshly trained weights and current-run historical calibration',
        exclusive_gpu=all(x['exclusive_gpu'] for x in snapshots),
        timing_scope='Current VM outer wall clock; GPU co-tenancy is recorded and historical laptop timings are not asserted identical',
        hardware=snapshots[0],torch=str(torch.__version__)))


if __name__=='__main__':main()
