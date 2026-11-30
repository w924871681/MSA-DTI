"""Aggregate saved outcomes only. No experiment or model execution locally."""
import json,hashlib,math,html
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];O=R/'outputs';R2=R.parent/'r02_20261115';R1=R.parent/'r01_20261115_0412'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
new=read(O/'scores.json');selections=read(O/'selections.json');cfg=read(R1/'outputs/config.json')
checks={'VM_smoke':read(O/'smoke.json')['status']=='PASS','row_count':len(new)==len(selections)==2160,'unique_choices':len({(x['stage'],x['slug'],x['method'],x['budget']) for x in new})==2160,'selection_seal':sha(O/'selections.json')==read(O/'selections.sha256.json')['sha256']}
sel={(x['stage'],x['slug'],x['method'],x['budget']):x['arch'] for x in selections}
feas={(x['stage'],x['slug'],x['budget']):x['feasible'] for x in read(R1/'outputs/provisional_selections.json')}
checks['selection_matches']=all(x['arch']==sel[x['stage'],x['slug'],x['method'],x['budget']] for x in new)
checks['resource_bounds']=all(x['arch'] in feas[x['stage'],x['slug'],x['budget']] for x in new)
cache={};err=0.;overlap=0;overlaperr=0.;finite=True
for x in new:
    key=x['stage'],x['slug'],x['arch']
    if key not in cache:
        p=O/'predictions'/key[0]/key[1]/f'A{key[2]}.npz'
        with np.load(p) as z:
            pred=z['prediction'];truth=z['truth'];finite=finite and bool(np.isfinite(pred).all() and np.isfinite(truth).all());d=pred.astype(float)-truth.astype(float);w=(d*d).mean(1)
            cache[key]=dict(MSE=float(w.mean()),MAE=float(abs(d).mean()),Worst10=float(np.sort(w)[-max(1,round(.1*len(w))):].mean()))
            for old in [R2,R1]:
                op=old/'outputs/predictions'/key[0]/key[1]/f'A{key[2]}.npz'
                if op.exists():
                    with np.load(op) as zz:
                        assert np.array_equal(truth,zz['truth']);overlaperr=max(overlaperr,float(abs(pred-zz['prediction']).max()));overlap+=1
                    break
    err=max(err,max(abs(x[m]-cache[key][m]) for m in ['MSE','MAE','Worst10']))
checks.update(finite=finite,metric_recompute=err<1e-12,overlap=overlaperr<1e-6)
fits=[x for j in range(4) for x in read(O/f'adapt_{j}.json')]
checks['adapted_hashes']=all(sha(O/'adapted'/x['stage']/x['slug']/f"A{x['arch']}.pt")==x['sha256'] for x in fits)
checks['validation_drift']=all(x['validation_abs_drift']<1e-6 for x in fits)
events=[]
for p in O.glob('*.log'):
    for l in p.read_text(encoding='utf-8',errors='replace').splitlines():
        try:v=json.loads(l)
        except ValueError:continue
        if 'event' in v:events.append(v)
sealed=[e['time'] for e in events if e['event']=='all_new_choices_sealed'];evaluated=[e['time'] for e in events if e['event']=='evaluation_after_seal']
checks['seal_before_future']=len(sealed)==1 and len(evaluated)==4 and sealed[0]<min(evaluated)
audit=dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,rows=len(new),new_fits=len(fits),unique_predictions=len(cache),metric_error=err,overlap_predictions=overlap,overlap_error=overlaperr,max_validation_drift=max([x['validation_abs_drift'] for x in fits],default=0))
write(O/'audit.json',audit);assert audit['status']=='PASS',audit

audit['scores_sha256']=sha(O/'scores.json')
write(O/'audit.json',audit)
import tarfile
with tarfile.open(R/'compact.tar.gz','w:gz',compresslevel=9) as t:
    for p in O.rglob('*'):
        if p.is_file() and p.suffix in ['.json','.log','.py']:t.add(p,arcname=p.relative_to(R).as_posix(),recursive=False)
p=R/'compact.tar.gz';write(R/'compact_manifest.json',dict(bytes=p.stat().st_size,sha256=sha(p)))
print(json.dumps(audit))
