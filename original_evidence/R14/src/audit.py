"""Independent saved-result/decision audit; no fits, VM only."""
from common import *
import argparse
def main(sh):
    verify(O/f'scores_{sh}.json');verify(O/f'prediction_receipts_{sh}.json')
    vals=read(O/f'scores_{sh}.json');rr=read(O/f'prediction_receipts_{sh}.json');maxerr=0.;metrics={}
    for r in rr:
        assert sha(Path(r['state']))==r['state_sha256'];assert sha(Path(r['prediction']))==r['prediction_sha256']
        with np.load(r['prediction']) as z:p=z['prediction'].astype(np.float64);y=z['truth'].astype(np.float64)
        sq=np.mean((p-y)**2,axis=1);w=max(1,round(.1*len(sq)));mm=dict(MSE=float(sum(sq)/len(sq)),MAE=float(np.mean(abs(p-y))),Worst10=float(sum(sorted(sq)[-w:])/w))
        for key in mm:maxerr=max(maxerr,abs(mm[key]-r['metrics'][key]))
        metrics[r['stage'],r['slug'],r['arch']]=mm
    assert maxerr<1e-12
    raw=read(O/f'raw_scores_{sh}.json');mapping={(r['stage'],r['slug'],r['method'],r['seed']):r for r in raw}
    for r in vals:
        d=mapping[r['stage'],r['slug'],r['method'],r['seed']]['scores'];h=r['H'];cap=CAPS[r['budget']]
        legal=[i for i in BANK if all(a<=b for a,b in zip(u.profile_arch(u.ARCH[i],96,25,h),cap))]
        winner=sorted(legal,key=lambda i:(d[BANK.index(i)],*u.profile_arch(u.ARCH[i],96,25,h),i))[0];assert winner==r['arch']
        for key,v in metrics[r['stage'],r['slug'],r['arch']].items():assert abs(v-r[key])<1e-12
    # All cache files tied to their receipts; no silent nonfinite scores.
    count=0;prefixsources={};weight_error=0.;minimum_weight=1.
    for stage in ['C','D','E','azure']:
        for ca in cases(stage):
            if HK.index((ca['H'],ca['K']))!=sh:continue
            p=cachepath(stage,ca['slug']);meta=read(p.with_suffix('.json'));assert sha(p)==meta['sha256'];count+=1
            prefix=(BO if stage in ['E','azure'] else OLD/'inputs')/'prefixes'/stage/(ca['slug']+'.bin')
            assert sha(prefix)==ca.get('prefix_hash',ca.get('prefix_sha256'))
            with np.load(p) as z:
                for key in z.files:assert np.isfinite(z[key]).all(),(p,key)
                assert np.array_equal(z['bank'],np.array(BANK))
                weight_error=max(weight_error,float(abs(z['w'].sum(-1)-1).max()));minimum_weight=min(minimum_weight,float(z['w'].min()))
                assert np.max(abs(z['kss']-z['kss'].swapaxes(-1,-2)))<1e-7
                if stage in ['E','azure']:assert not np.any(z['delta']) and not np.any(z['post_q'])
                assert np.allclose(np.sum(z['rq']**2*z['w'],axis=-1),z['pre_q'],rtol=1e-6,atol=1e-10)
            for rec in meta['records']:
                source=BO/f"weights/H{ca['H']}_A{rec['arch']}.pt";prefixsources[str(source)]=rec['source_sha256']
            assert sha(OLD/'inputs/specs'/stage/(ca['slug']+'.npz'))==meta['source_spec_sha256']
    for p,dig in prefixsources.items():assert sha(Path(p))==dig
    assert weight_error<1e-6 and minimum_weight>=0
    write(O/f'audit_{sh}.json',dict(status='PASS',rows=len(vals),predictions=len(rr),independent_metric_max_error=maxerr,cache_cases=count,source_weights_unchanged=len(prefixsources),weight_sum_max_error=weight_error,minimum_weight=minimum_weight,target_response_labels_absent=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);main(p.parse_args().shard)
