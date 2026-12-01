from common import *
import argparse
def modelpath(r):
    if r['method']=='LEAD-full-NTK':return old_state(r['stage'],r,r['arch'])
    return O/'nas_adapted'/r['stage']/r['slug']/f"A{r['arch']}.pt"
def target(shard):
    rows=read(O/'selections.json');assert b.file_hash(O/'selections.json')==read(O/'selections.sha256.json')['sha256']
    for pos,(stage,c) in enumerate([(s,c) for s in ['E','azure'] for c in b.cases(s)]):
        if pos%4!=shard:continue
        rr=[r for r in rows if r['stage']==stage and r['slug']==c['slug']];d=None
        for r in rr:
            path=modelpath(r)
            if path.exists():continue
            if d is None:d=b.prefix(stage,c)
            x,y=[torch.tensor(d[q],device=DEV) for q in ['Xs','ys']]
            source=b.BO/f"weights/H{c['H']}_A{r['arch']}.pt" if r['method']=='LEAD-full-NTK' else O/'final_source'/f"H{c['H']}_A{r['arch']}.pt"
            m=b.u.build(r['arch'],c['H'],b.load(source)['state_dict'],c['seed']);start=time.time();adapt(m,x,y)
            save(path,state(m));pred=b.infer(m,d['Xv'],r['arch']);loss=float(np.square(pred.astype(float)-d['yv'].astype(float)).mean())
            write(path.with_suffix('.json'),dict(arch=r['arch'],source_sha256=b.file_hash(source),sha256=b.file_hash(path),validation_mse=loss,seconds=time.time()-start,steps=50))
        log('target_adapt',stage=stage,slug=c['slug'])

def seal_weights():
    rows=read(O/'selections.json');paths=sorted(set(modelpath(r) for r in rows));assert all(p.exists() for p in paths)
    b.seal(O/'weight_manifest.json',[dict(path=str(p),sha256=b.file_hash(p)) for p in paths])

def evaluate(shard):
    assert b.file_hash(O/'weight_manifest.json')==read(O/'weight_manifest.sha256.json')['sha256']
    locked={r['path']:r['sha256'] for r in read(O/'weight_manifest.json')}
    rows=read(O/'selections.json');out=[]
    assert b.file_hash(O/'selections.json')==read(O/'selections.sha256.json')['sha256']
    for pos,(stage,c) in enumerate([(s,c) for s in ['E','azure'] for c in b.cases(s)]):
        if pos%4!=shard:continue
        rr=[r for r in rows if r['stage']==stage and r['slug']==c['slug']];raw=(b.BO/'future_carriers'/stage/(c['slug']+'.bin')).read_bytes();assert hashlib.sha256(raw).hexdigest()==c['future_hash']
        y,valid=b.truth(c,raw);a=np.frombuffer(raw,dtype=b.DTYPE);f=b.causal_features(a['timestamp'],a['raw'],b.NORM);orig=np.arange(c['T'],c['T']+c['B']);x=np.stack([f[o-95:o+1] for o in orig]);cache={}
        for r in rr:
            path=modelpath(r);key=str(path)
            if key not in cache:
                assert b.file_hash(path)==locked[key];m=b.u.build(r['arch'],c['H'],b.load(path),c['seed']);pred=b.infer(m,x,r['arch'])[valid]
                cache[key]=b.metrics(pred,y)
                family='LEAD' if r['method']=='LEAD-full-NTK' else 'NAS';p=O/'predictions'/stage/c['slug']/f"{family}_A{r['arch']}.npz";p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,prediction=pred,truth=y)
            out.append({q:r[q] for q in ['stage','slug','VM','H','K','budget','method','arch']}|dict(feasible=r['arch'] in feasible(r['H'],r['budget']),**cache[key]))
        log('evaluate',stage=stage,slug=c['slug'])
    write(O/f'scores_{shard}.json',out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('--shard',type=int,default=0);a=p.parse_args()
    if a.mode=='seal':seal_weights()
    else:globals()[a.mode](a.shard)
