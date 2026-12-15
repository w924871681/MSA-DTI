"""Rebuild the original routing population and independently reload deployed networks."""
from common import *
from instantiate import fit_instance
import argparse

def population():
    result={}
    for sh in range(4):
        d=read(OUT/'sensitivity'/f'choices_{sh}.json')
        for r in d['rows']:
            keep=r['kind']=='routing_population' or (r['kind']=='history' and r['n_hist']==20)
            if keep:result.setdefault((r['stage'],r['slug']),set()).add(r['arch'])
    return result

def prefix_c(worker,workers):
    pop=population()
    for n,c in enumerate(cases('C')):
        if n%workers!=worker:continue
        pre,_,_=prefix('C',c)
        for i in sorted(pop['C',c['slug']]):fit_instance('C',c,i,pre)
        print('ROUTING_C_PREFIX',c['slug'],flush=True)

def reload_future(worker,workers):
    pop=population();norm=read(CODE/'protocol/E/normalization.json');seal=OUT/'evaluation/all_prefix_sealed.json';assert read(seal)['status']=='SEALED';rows=[]
    for c in cases('ufcg'):
        pop['ufcg',c['slug']]={r['choices']['RGMS'] for r in read(OUT/'selection/ufcg'/c['slug']/'complete.json')['rows']}
    for n,(stage,c) in enumerate((s,c) for s in ('E','azure','ufcg') for c in cases(s)):
        if n%workers!=worker:continue
        ev=OUT/'evaluation'/stage/c['slug'];done=read(ev/'future_complete.json');assert file_hash(ev/'predictions.npz')==done['predictions_sha256']
        x,y,valid,carrier_sha=after_seal_inputs(stage,c,norm,seal)
        if stage=='ufcg':x=x[valid];valid=np.ones(len(x),dtype=bool)
        with np.load(ev/'predictions.npz') as z:
            for i in sorted(pop[stage,c['slug']]):
                p=OUT/'instantiation'/stage/c['slug']/f'A{i}';meta=read(p/'complete.json');entry=next(v for v in meta['rows'] if v['method']=='FullAdaptation')
                cp=p/entry['path'];assert file_hash(cp)==entry['sha256'];state=torch.load(cp,map_location='cpu',weights_only=False)['state_dict']
                m=rt.build(i,c['H'],state,c['seed']);pred=infer(m,x,i)[valid];del m
                expected=z[f'A{i}_FullAdaptation'];delta=float(np.max(np.abs(pred.astype(float)-expected)))
                exact=bool(np.array_equal(pred,expected));assert exact,(stage,c['slug'],i,delta)
                rows.append(dict(stage=stage,slug=c['slug'],arch=i,family=rt.ARCH[i].family,body=entry['body'],checkpoint_sha256=entry['sha256'],reloaded_prediction_exact=exact,max_abs=delta))
    write(OUT/'routing'/f'reload_{worker}.json',dict(rows=rows,status='PASS'))

def summarize():
    pop=population();geom=[];refs=[]
    for (stage,slug),ids in sorted(pop.items()):
        for i in sorted(ids):
            p=OUT/'instantiation'/stage/slug/f'A{i}'/'complete.json';m=read(p);refs.append(dict(path=p.relative_to(OUT).as_posix(),sha256=file_hash(p)))
            for body in ('low1','low5'):geom.append(dict(stage=stage,slug=slug,arch=i,family=rt.ARCH[i].family,body=body,**m['body_diagnostics'][body]))
    physical=[]
    for p in sorted((OUT/'routing').glob('reload_*.json')):physical.extend(read(p)['rows'])
    external=[r for r in physical if r['stage']=='ufcg'];physical=[r for r in physical if r['stage'] in ('E','azure')]
    expected=sum(len(v) for (s,_),v in pop.items() if s in ('E','azure'));assert len(physical)==expected
    expected_external=sum(len({r['choices']['RGMS'] for r in read(OUT/'selection/ufcg'/c['slug']/'complete.json')['rows']}) for c in cases('ufcg'))
    assert len(external)==expected_external and all(r['reloaded_prediction_exact'] for r in external)
    write(OUT/'routing/ufcg_reload.json',dict(status='PASS',instances=len(external),rows=external))
    rows=[]
    for fam in ('MLP','TCN','GRU'):
        gg=[r for r in geom if r['family']==fam];pp=[r for r in physical if r['family']==fam]
        rows.append(dict(family=fam,n_geom=len(gg),med_route_mse=float(np.median([r['routed_signal_mse'] for r in gg])),max_route_mse=max(r['routed_signal_mse'] for r in gg),med_rep_err=float(np.median([r['repaired_ref_error'] for r in gg])),n_phys=len(pp),max_delta=max(r['max_abs'] for r in pp),bitwise=sum(r['reloaded_prediction_exact'] for r in pp)))
    write(OUT/'routing/summary.json',dict(status='PASS',population_instances=sum(map(len,pop.values())),geometry_states=len(geom),deployed_instances=len(physical),original_counts_match=len(geom)==1082 and len(physical)==408,family_fidelity=rows,geometry=geom,physical=physical,input_receipts=refs))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prefix_C','reload','summary']);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.phase=='summary':summarize()
    elif a.phase=='prefix_C':prefix_c(a.worker,a.workers)
    else:reload_future(a.worker,a.workers)
