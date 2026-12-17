"""Fresh PT-FT/NAS/PAVE/LEAD target fitting and sealed evaluation."""
from common import *
from select_core import feasible_order
from functools import lru_cache
import argparse
BANK=FROZEN['candidate_bank'];STAGES=['E','azure'];NAS=OUT/'baselines/nas/outputs'
DEST=OUT/'baseline_evaluation'
@lru_cache(maxsize=1)
def nas_rows():return read(NAS/'selections.json')

@lru_cache(maxsize=1)
def lead_r06_states():
    # The original R06 runner reused earlier fitted states when available and
    # otherwise executed its own adapt() body. Preserve this recorded execution
    # provenance without loading any historical weights or prediction values.
    return {(r['stage'],r['slug'],r['arch']) for r in read(CODE/'protocol/lead_target_execution.json')['fresh_r06_states']}

def prefix_task(stage,c):
    folder=DEST/stage/c['slug'];done=folder/'prefix_complete.json'
    if done.exists():return
    import ptft,pave
    pre,pp,norm=prefix(stage,c);rows=[];states={};pv=pave.score_case(stage,c)['scores']
    fixed=read(ptft.PTOUT/'selection.json')['selected']
    nr=[r for r in nas_rows() if r['stage']==stage and r['slug']==c['slug']]
    assert len(nr)==9
    for r in nr:
        rows.append(dict(method={'T-NAS-style':'TNAS','H-Meta-NAS-shared':'HMetaNAS','LEAD-full-NTK':'LEAD'}[r['method']],budget=r['budget'],arch=r['arch'],source_kind='Strong' if r['method']=='LEAD-full-NTK' else 'NAS'))
    for budget in FROZEN['deployment_budgets']:
        order=feasible_order(c['H'],budget);j=min(order,key=lambda j:(pv[j],*PROFILE[c['H'],BANK[j]],BANK[j]))
        native=min(range(len(BANK)),key=lambda j:(pv[j],*PROFILE[c['H'],BANK[j]],BANK[j]))
        rows.extend([dict(method='PTFT',budget=budget,arch=fixed,source_kind='PT'),dict(method='PAVE',budget=budget,arch=BANK[j],native_arch=BANK[native],source_kind='Strong')])
    # The LEAD grid was tuned on fresh D outcomes. Its native feasibility uses the unfiltered ranking.
    lead=read(NAS/'lead_cases'/stage/(c['slug']+'.json'))
    tuning=next(r for r in read(NAS/'lead_tuning.json') if (r['H'],r['K'])==(c['H'],c['K']))
    ti=tuning['grid'].index(tuning['chosen']);leadsc=np.asarray(lead['scores'])[:,ti]
    leadnative=BANK[min(range(len(BANK)),key=lambda j:(leadsc[j],*PROFILE[c['H'],BANK[j]],BANK[j]))]
    folder.mkdir(exist_ok=True,parents=True)
    for row in rows:
        i=row['arch'];kind=row['source_kind']
        if row['method']=='LEAD' and (stage,c['slug'],i) in lead_r06_states():
            kind='R06Strong';row['source_kind']=kind
        key=f'{kind}_A{i}'
        if row['method']=='LEAD':row['native_arch']=leadnative
        row.setdefault('native_arch',i);cap=FROZEN['deployment_budgets'][row['budget']]
        par,ops=PROFILE[c['H'],row['native_arch']];row['native_feasible']=par<=cap['max_parameters'] and ops<=cap['max_operations']
        if key not in states:
            if kind=='Strong':
                path=OUT/'responses'/stage/c['slug']/f'A{i}_U50.pt';src=source_path(c['H'],i)
            else:
                src=source_path(c['H'],i) if kind=='R06Strong' else ptft.path(c['H'],i) if kind=='PT' else NAS/'final_source'/f"H{c['H']}_A{i}.pt"
                obj=torch.load(src,map_location='cpu',weights_only=False)
                if kind=='NAS':assert obj['iterations']==400 and obj['source_only']
                model=rt.build(i,c['H'],obj['state_dict'],c['seed'])
                if kind in ('NAS','R06Strong'):
                    # R06/run_target.py calls its original adaptation body
                    # after build(), with no extra RNG reset and with the
                    # default deterministic cuDNN backend. The main method's
                    # native-GRU/reseeded adapter changes dropout trajectories.
                    from nas_runtime import adapt as nas_target_adapt
                    assert torch.backends.cudnn.enabled and torch.backends.cudnn.deterministic
                    xs,ys=[torch.as_tensor(pre[k],device=DEV) for k in ('Xs','ys')]
                    nas_target_adapt(model,xs,ys)
                else:
                    adapt(model,c,i,pre)
                path=folder/(key+'.pt');torch.save(cpu_state(model),path);del model
            contract={'NAS':'R06: build seed, no extra reseed, deterministic cuDNN SGD50','R06Strong':'R06 missing-cache LEAD: build seed, no extra reseed, deterministic cuDNN SGD50','PT':'PT: fixed-target reseeded native-GRU SGD50','Strong':'new response U50 state'}[kind]
            states[key]=dict(arch=i,kind=kind,path=str(path.relative_to(PACKAGE)),sha256=file_hash(path),source_path=str(src.relative_to(PACKAGE)),source_sha256=file_hash(src),target_adaptation_contract=contract)
        row['state_key']=key
    write(done,dict(stage=stage,case=c,rows=rows,states=states,prefix_sha256=file_hash(pp),future_read=False))

def seal():
    p=DEST/'all_prefix_sealed.json';assert not p.exists()
    rows=[dict(stage=s,slug=c['slug'],sha256=file_hash(DEST/s/c['slug']/'prefix_complete.json')) for s in STAGES for c in cases(s)]
    assert len(rows)==240;write(p,dict(status='SEALED',rows=rows,future_read=False))

def future_task(stage,c):
    folder=DEST/stage/c['slug'];done=folder/'future_complete.json'
    if done.exists():return
    sealfile=DEST/'all_prefix_sealed.json';sealdata=read(sealfile)
    check=next(r for r in sealdata['rows'] if r['stage']==stage and r['slug']==c['slug']);pp=folder/'prefix_complete.json'
    assert file_hash(pp)==check['sha256'];meta=read(pp)
    x,y,valid,sha=after_seal_inputs(stage,c,read(CODE/'protocol/E/normalization.json'),sealfile)
    scores={};arrays={'truth':y}
    for key,rec in meta['states'].items():
        p=PACKAGE/rec['path'];assert file_hash(p)==rec['sha256'] and file_hash(PACKAGE/rec['source_path'])==rec['source_sha256']
        state=torch.load(p,map_location='cpu',weights_only=True);model=rt.build(rec['arch'],c['H'],state,c['seed']);pred=infer(model,x,rec['arch'])[valid];del model
        arrays[key]=pred;scores[key]=metrics(pred,y)
    rows=[dict(r,**scores[r['state_key']]) for r in meta['rows']]
    np.savez_compressed(folder/'predictions.npz',**arrays)
    write(done,dict(stage=stage,case=c,rows=rows,carrier_sha256=sha,prefix_sha256=file_hash(pp),predictions_sha256=file_hash(folder/'predictions.npz')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prefix','seal','future']);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.phase=='seal':seal()
    else:
        for pos,(s,c) in enumerate((s,c) for s in STAGES for c in cases(s)):
            if pos%a.workers==a.worker:
                (prefix_task if a.phase=='prefix' else future_task)(s,c);print(a.phase,s,c['slug'],flush=True)
