"""Seal all fresh target decisions before loading any target future carrier."""
from common import *
from instantiate import fit_instance
from standalone import fit_standalone_cpu
from causal_inputs import prefix_levels,future_levels,contract
import argparse
STAGES=['E','azure','ufcg']
def taskdir(stage,c):return OUT/'evaluation'/stage/c['slug']
def selection(stage,c):return read(OUT/'selection'/stage/c['slug']/'complete.json')

def prefix_task(stage,c):
    folder=taskdir(stage,c);done=folder/'prefix_complete.json'
    if done.exists():return
    start=time.time();sel=selection(stage,c);pre,pp,norm=prefix(stage,c)
    ids=sorted({i for r in sel['rows'] for i in r['choices'].values()});records=[]
    for i in ids:
        fit_instance(stage,c,i,pre);p=OUT/'instantiation'/stage/c['slug']/f'A{i}'/'complete.json'
        records.append(dict(arch=i,sha256=file_hash(p)))
    us,uv=prefix_levels(stage,pre)
    cpu,acts=fit_standalone_cpu(us,uv,pre['ys'].astype(float),pre['yv'].astype(float))
    write(done,dict(stage=stage,case=c,source='fresh source weights and fresh prefix fitting',selection_sha256=file_hash(OUT/'selection'/stage/c['slug']/'complete.json'),instances=records,standalone_cpu_weights=cpu,standalone_cpu_actions=acts,prefix_sha256=file_hash(pp),future_read=False,seconds=time.time()-start,causal_input_contract=contract(stage)))

def seal():
    path=OUT/'evaluation/all_prefix_sealed.json';assert not path.exists(),'Existing seal cannot be overwritten'
    rows=[]
    for stage in STAGES:
        for c in cases(stage):
            p=taskdir(stage,c)/'prefix_complete.json';m=read(p);assert m['future_read'] is False
            rows.append(dict(stage=stage,slug=c['slug'],sha256=file_hash(p)))
    assert len(rows)==288
    write(path,dict(status='SEALED',targets=rows,time=time.time(),source='fresh training and prefix selection',future_read=False))

def future_task(stage,c):
    folder=taskdir(stage,c);done=folder/'future_complete.json'
    if done.exists():return
    start=time.time();global_seal=OUT/'evaluation/all_prefix_sealed.json';s=read(global_seal)
    check=next(r for r in s['targets'] if r['stage']==stage and r['slug']==c['slug'])
    prepath=folder/'prefix_complete.json';assert file_hash(prepath)==check['sha256'];sealed=read(prepath)
    assert file_hash(OUT/'selection'/stage/c['slug']/'complete.json')==sealed['selection_sha256']
    norm=read(CODE/'protocol/E/normalization.json');x,y,valid,carrier_sha=after_seal_inputs(stage,c,norm,global_seal)
    if stage=='ufcg':x=x[valid];valid=np.ones(len(x),dtype=bool)
    uf=future_levels(stage,c,x,valid,global_seal,carrier_sha);cpu=np.column_stack((uf,np.ones(len(uf))))@np.asarray(sealed['standalone_cpu_weights']).T
    predictions={'truth':y,'StandaloneCPU':cpu};rows=[dict(arch=-1,adaptation='StandaloneCPU',**metrics(cpu,y))]
    for record in sealed['instances']:
        i=record['arch'];p=OUT/'instantiation'/stage/c['slug']/f'A{i}'
        assert file_hash(p/'complete.json')==record['sha256'];meta=read(p/'complete.json')
        response_root=OUT/'responses'/stage/c['slug'];response_meta=read(response_root/'complete.json')
        response_record=next(r for r in response_meta['records'] if r['arch']==i)
        state_path=response_root/f'A{i}_U50.pt';assert file_hash(state_path)==response_record['state_sha256']
        state=torch.load(state_path,map_location='cpu',weights_only=True)
        model=rt.build(i,c['H'],state,c['seed']);pred=infer(model,x,i)[valid];del model
        predictions[f'A{i}_StandardFT']=pred;rows.append(dict(arch=i,adaptation='StandardFT',**metrics(pred,y)))
        for r in meta['rows']:
            dest=p/r['path'];assert file_hash(dest)==r['sha256']
            obj=torch.load(dest,map_location='cpu',weights_only=False)
            state=obj if r['method']=='BackboneState' else obj['state_dict']
            model=rt.build(i,c['H'],state,c['seed']);pred=infer(model,x,i)[valid].astype(float);del model
            if r['body']=='external':pred=pred+uf@np.asarray(obj['external'],dtype=float).T
            predictions[f"A{i}_{r['method']}"]=pred;rows.append(dict(arch=i,adaptation=r['method'],**metrics(pred,y)))
    np.savez_compressed(folder/'predictions.npz',**predictions)
    write(done,dict(stage=stage,case=c,rows=rows,seconds=time.time()-start,future_carrier_sha256=carrier_sha,prefix_seal_sha256=file_hash(prepath),global_seal_sha256=file_hash(global_seal),predictions_sha256=file_hash(folder/'predictions.npz')))

def run(phase,worker,workers):
    todo=[(s,c) for s in STAGES for c in cases(s)]
    for pos,(s,c) in enumerate(todo):
        if pos%workers!=worker:continue
        (prefix_task if phase=='prefix' else future_task)(s,c)
        print(phase,s,c['slug'],pos,len(todo),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prefix','seal','future']);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.phase=='seal':seal()
    else:run(a.phase,a.worker,a.workers)
