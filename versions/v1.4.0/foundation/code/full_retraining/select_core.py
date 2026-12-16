"""Fresh RGMS and comparator decisions, using newly fitted C calibration only."""
from common import *
from functools import lru_cache
from msa_dti.selection import select_candidate
import calibration_runtime as cr
import argparse
BANK=FROZEN['candidate_bank'];BUDGETS=list(FROZEN['deployment_budgets'])

def feasible_order(h,budget,cap_mode='both'):
    cap=FROZEN['deployment_budgets'][budget]
    ids=[j for j,i in enumerate(BANK) if (cap_mode=='operations' or PROFILE[h,i][0]<=cap['max_parameters']) and (cap_mode=='parameters' or PROFILE[h,i][1]<=cap['max_operations'])]
    return sorted(ids,key=lambda j:(*PROFILE[h,BANK[j]],BANK[j]))

@lru_cache(maxsize=4)
def history(sh):
    rows=cr.load_rows(sh,'C');q=cr.quality_C(rows)
    root=cr.OUT;final=read(root/f'final_{sh}.json')['specs']['PairKNNPair']
    outer=read(root/f'outer_{sh}.json');assert [r['query'] for r in outer]==list(range(20))
    def nk(spec,n):
        value=cr.CFG['grid']['knn'][spec['index']]
        return n if value=='all' else min(value,n)
    return dict(rows=rows,x=np.stack([r['x'] for r in rows]),b=np.stack([r['b'] for r in rows]),q=q,qold=np.stack([r['qold'] for r in rows]),feat=np.stack([r['feat'] for r in rows]),k=nk(final,20),alpha=final['alpha'],loo_k=[nk(r['methods']['PairKNNPair']['spec'],19) for r in outer],loo_alpha=[r['methods']['PairKNNPair']['spec']['alpha'] for r in outer])

def rgms(stage,c,budget,mode='both'):
    h=history(cr.HK.index((c['H'],c['K'])))
    with np.load(OUT/'responses'/stage/c['slug']/'prefix_features.npz') as z:
        return select_candidate(z['x'],z['poly'][:,:3].sum(1),z['feat'],h['x'],h['b'],h['q'],h['qold'],h['feat'],feasible_order(c['H'],budget,mode),h['k'],h['alpha'],hist_loo_k=h['loo_k'],hist_loo_alpha=h['loo_alpha'])

def decide(stage,c):
    folder=OUT/'selection'/stage/c['slug'];done=folder/'complete.json'
    if done.exists():return read(done)
    p=OUT/'responses'/stage/c['slug'];report=read(p/'complete.json');rec=report['records'];assert [r['arch'] for r in rec]==BANK
    with np.load(p/'prefix_features.npz') as z:
        vectors={'NTKQ':z['qpoly'][:,0] if stage=='ufcg' else z['qold'],'NTKP':z['poly'][:,0],'RefreshedVal':z['poly'][:,:3].sum(1)}
    vectors['FullVal']=np.asarray([r['validation_mse'] for r in rec])
    vectors['ZeroStep']=np.asarray([r['zero_mse' if stage=='ufcg' else 'zero_256_mse'] for r in rec])
    if stage!='ufcg':
        import ra
        with torch.no_grad():vectors['RA']=ra.distance(ra.spec(stage,c['slug']),ra.spec('source',c['H']),ra.trained(c['H'],c['K'])).cpu().numpy()
    rows=[]
    for budget in BUDGETS:
        order=feasible_order(c['H'],budget)
        def choice(values):return BANK[min(order,key=lambda j:(float(values[j]),*PROFILE[c['H'],BANK[j]],BANK[j]))]
        selected={name:choice(v) for name,v in vectors.items()}
        vals=vectors['FullVal'];best=selected['FullVal'];ref=57;assert BANK.index(ref) in order
        selected['RefMargin']=best if vals[BANK.index(best)]<=.8*vals[BANK.index(ref)] else ref
        detail=rgms(stage,c,budget);selected.update(PairKNN=detail['initial_arch'],RGMS=detail['selected_arch'],UngatedConsensus=detail['consensus_arch'])
        rows.append(dict(budget=budget,choices=selected,rgms=detail))
    result=dict(stage=stage,case=c,rows=rows,scores={k:np.asarray(v).tolist() for k,v in vectors.items()},response_receipt_sha256=file_hash(p/'complete.json'),future_read=False)
    write(done,result);return result

def run(worker,workers,stages):
    todo=[(s,c) for s in stages for c in cases(s)]
    for pos,(s,c) in enumerate(todo):
        if pos%workers==worker:
            decide(s,c);print('SELECT',s,c['slug'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);p.add_argument('--stages',nargs='+',default=['E','azure','ufcg']);a=p.parse_args();run(a.worker,a.workers,a.stages)
