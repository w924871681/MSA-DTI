"""Freeze history-pool and single-cap choices using newly generated C/target responses."""
from common import *
from select_core import history,feasible_order
from msa_dti.selection import select_candidate
import calibration_runtime as cr
from sensitivity_math import r44_select_batch
import argparse
BANK=FROZEN['candidate_bank'];BUDGETS=list(FROZEN['deployment_budgets'])

def plan():
    # Original subset seed, draw order and shared VM subset across all H/K.
    vm=[r['VM'] for r in sorted(history(0)['rows'],key=lambda r:r['slug'])];rng=np.random.default_rng(20261124);rows=[]
    for n in (5,10,15,20):
        for rep in range(1 if n==20 else 5):
            selected=vm if n==20 else rng.choice(vm,size=n,replace=False).tolist()
            rows.append(dict(n_hist=n,rep=rep,VMs=selected))
    return rows

def choose(sh):
    dest=OUT/'sensitivity'/f'choices_{sh}.json'
    if dest.exists():return
    hist=history(sh);original_pool=[r|dict(q=hist['q'][i],loo_k=hist['loo_k'][i],loo_alpha=hist['loo_alpha'][i]) for i,r in enumerate(hist['rows'])]
    pool=sorted(original_pool,key=lambda r:r['slug'])
    targets=sorted(cr.load_rows(sh,'E'),key=lambda r:r['slug'])+sorted(cr.load_rows(sh,'azure'),key=lambda r:r['slug']);h,k=cr.HK[sh];rows=[]
    for setting in [dict(n_hist=0,rep=0,VMs=[])]+plan():
        n=setting['n_hist'];sub=[r for r in pool if r['VM'] in setting['VMs']]
        specs=[(r['loo_k'],r['loo_alpha']) for r in pool] if n==20 else None
        for budget in BUDGETS:
            order=np.asarray(feasible_order(h,budget),dtype=int)
            if n:
                chosen=r44_select_batch(sub,targets,order,hist['k'],hist['alpha'],pool_specs=specs)
            else:
                chosen=[(None,BANK[int(order[np.argmin(r['b'][order])])],None) for r in targets]
            for r,(_,i,_) in zip(targets,chosen):
                rows.append(dict(kind='history',n_hist=n,rep=setting['rep'],stage=r['stage'],slug=r['slug'],VM=r['VM'],H=h,K=k,budget=budget,arch=i))
    for mode in ('both','operations','parameters'):
        for budget in BUDGETS:
            targets_E=[r for r in targets if r['stage']=='E'];order=np.asarray(feasible_order(h,budget,mode),dtype=int)
            result=r44_select_batch(pool,targets_E,order,hist['k'],hist['alpha'],pool_specs=[(r['loo_k'],r['loo_alpha']) for r in pool])
            for r,(_,i,_) in zip(targets_E,result):
                rows.append(dict(kind='cap',cap_mode=mode,stage='E',slug=r['slug'],VM=r['VM'],H=h,K=k,budget=budget,arch=i))
    for j,r in enumerate(original_pool):
        ids=[q for q in range(len(original_pool)) if q!=j]
        for budget in BUDGETS:
            d=select_candidate(r['x'],r['b'],r['feat'],hist['x'][ids],hist['b'][ids],hist['q'][ids],hist['qold'][ids],hist['feat'][ids],feasible_order(h,budget),hist['loo_k'][j],hist['loo_alpha'][j])
            rows.append(dict(kind='routing_population',stage='C',slug=r['slug'],VM=r['VM'],H=h,K=k,budget=budget,arch=d['selected_arch']))
    write(dest,dict(shard=sh,history_subsets=plan(),rows=rows,future_read=False,inputs=[r['receipt'] for r in pool+targets]))
    print('SENSITIVITY_CHOICES',sh,len(rows),flush=True)

def seal():
    paths=[OUT/'sensitivity'/f'choices_{sh}.json' for sh in range(4)];records=[]
    for p in paths:
        d=read(p);assert d['future_read'] is False;records.append(dict(path=p.relative_to(OUT).as_posix(),sha256=file_hash(p)))
    write(OUT/'sensitivity/choice_seal.json',dict(status='SEALED',inputs=records,future_read=False,time=time.time()))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int);ap.add_argument('--seal',action='store_true');a=ap.parse_args()
    seal() if a.seal else choose(a.shard)
