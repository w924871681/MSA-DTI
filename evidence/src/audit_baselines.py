"""Replay five original ports, recover original evidence, run ten saved-weight forwards."""
from pathlib import Path
import sys,os,json,hashlib,shutil,collections,importlib.util
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];OLD=Path('/dev/shm/msa_dti_paper1_r18_20261116');O=ROOT/'results/baselines';O.mkdir(parents=True,exist_ok=True)
R1=OLD/'r01_20261115_0412';R2=OLD/'r02_20261115';R6=OLD/'r06_20261115'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
index={}
HOMEOLD=Path('/home/test_qhyd_1/msa_dti_paper1')
def relative_original(p):
    for base in (OLD,HOMEOLD):
        if p.is_relative_to(base):return p.relative_to(base)
    raise ValueError('Unexpected original source path: '+str(p))
def copy(p):
    p=Path(p);rel=relative_original(p);dest=O/'original'/rel
    if str(p) not in index:
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest);index[str(p)]=dict(original_path=str(p),return_path=str(dest.relative_to(O)),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=sha(p))
    return index[str(p)]['return_path']
def protected(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
        if (p.is_relative_to(OLD) or p.is_relative_to(HOMEOLD)) and ((isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))):raise PermissionError('Original evidence write denied')
sys.addaudithook(protected)
sys.path.insert(0,str(R2/'src'));import worker as b
sys.path.insert(0,str(R6/'src'));import common as c6
methods={'RA-direct':R1,'PAVE-formula':R2,'T-NAS-style':R6,'H-Meta-NAS-shared':R6,'LEAD-full-NTK':R6}
# Preserve original source and model-training contracts, including their absolute historical paths.
for r in [R1,R2,R6,OLD/'r04_20261115']:
    for p in (r/'src').rglob('*.py'):copy(p)
    for p in r.glob('*.md'):copy(p)
    for pat in ['config*.json','*selection*.json','*tuning*.json','*manifest*.json','*environment*.json','pave_source_H*.json','pave_source_H*.pt','*training*.json','raw_scores_*.json','*clarification*.json','source_tasks.json']:
        for p in (r/'outputs').glob(pat):copy(p)
for sub in ['source_models','training','final_source','nas_cases','lead_cases','source_tasks']:
    for p in (R6/'outputs'/sub).rglob('*'):
        if p.is_file():copy(p)
for p in (R1/'code/protocol').rglob('*.json'):copy(p)
rows=[];summary=[];online=[];prediction_cache={};weight_hash_cache={}
weight_manifest={x['path']:x['sha256'] for x in read(R6/'outputs/weight_manifest.json')}
def manifest_sha(p):
    matches=[v for k,v in weight_manifest.items() if k.endswith('/'+relative_original(p).as_posix())]
    assert len(matches)==1,(str(p),matches)
    return matches[0]
for method,r in methods.items():
    scores=[x for x in read(r/'outputs/scores.json') if x['method']==method];assert len(scores)==720
    selpath=r/'outputs'/('final_selections.json' if r==R1 else 'selections.json');sel=read(selpath)
    assert sha(selpath)==read(selpath.with_suffix('.sha256.json'))['sha256']
    choices={(x['stage'],x['slug'],x['budget']):x for x in sel if x['method']==method};assert len(choices)==720
    copied_scores=copy(r/'outputs/scores.json');copied_selection=copy(selpath);maxerr=0.;seen=set();states=set();reps=[]
    for x in scores:
        key=x['stage'],x['slug'],x['budget'];chosen=choices[key];assert chosen['arch']==x['arch'];arch=int(x['arch']);stage=x['stage'];slug=x['slug']
        family=('LEAD' if method=='LEAD-full-NTK' else 'NAS') if r==R6 else ''
        p=r/'outputs/predictions'/stage/slug/f'{family+"_" if family else ""}A{arch}.npz'
        if str(p) not in prediction_cache:
            with np.load(p) as z:
                pr=z['prediction'].astype(float);y=z['truth'].astype(float);d=pr-y;win=np.square(d).mean(1)
                metrics=dict(MSE=float(win.mean()),MAE=float(abs(d).mean()),Worst10=float(np.sort(win)[-max(1,round(.1*len(win))):].mean()))
            prediction_cache[str(p)]=metrics
        metrics=prediction_cache[str(p)];err=max(abs(x[k]-metrics[k]) for k in metrics);maxerr=max(maxerr,err);assert err<1e-12
        case=next(v for v in b.cases(stage) if v['slug']==slug)
        if r==R1:state=R1/'outputs/adapted'/stage/slug/f'A{arch}.pt';expected=chosen['state_sha256']
        elif r==R2:state=b.statepath(stage,case,arch);meta=read(state.with_suffix('.json'));expected=meta.get('state_sha256',meta.get('sha256'))
        elif method=='LEAD-full-NTK':state=c6.old_state(stage,case,arch);expected=manifest_sha(state)
        else:state=R6/'outputs/nas_adapted'/stage/slug/f'A{arch}.pt';expected=manifest_sha(state)
        if str(state) not in weight_hash_cache:weight_hash_cache[str(state)]=sha(state)
        assert weight_hash_cache[str(state)]==expected
        source=(R6/'outputs/final_source' if family=='NAS' else R1/'outputs/weights')/f'H{x["H"]}_A{arch}.pt';source_sha=sha(source)
        if family=='NAS':assert source_sha==read(source.with_suffix('.json'))['sha256']
        rawrel=copy(p);staterel=copy(state);srcrel=copy(source);seen.add(str(p));states.add(str(state))
        rows.append(dict(method=method,stage=stage,slug=slug,VM=x['VM'],H=x['H'],K=x['K'],budget=x['budget'],arch=arch,**metrics,archived_MSE=x['MSE'],max_metric_error=err,selection_path=copied_selection,selection_sha256=sha(selpath),prediction_path=rawrel,prediction_sha256=sha(p),adapted_state_path=staterel,adapted_state_sha256=expected,source_path=srcrel,source_sha256=source_sha))
        if len([q for q in reps if q[0]==stage])==0 and x['H']==1 and x['K']==10 and x['budget']=='tight':reps.append((stage,case,arch,p,state))
    # Ten original forwards (two per method), not a new selection or retraining run.
    for stage,ca,arch,p,state in reps:
        raw=(R1/'outputs/future_carriers'/stage/(ca['slug']+'.bin')).read_bytes();assert hashlib.sha256(raw).hexdigest()==ca['future_hash'];y,valid=b.truth(ca,raw)
        a=np.frombuffer(raw,dtype=b.DTYPE);f=b.causal_features(a['timestamp'],a['raw'],b.NORM);orig=np.arange(ca['T'],ca['T']+ca['B']);xx=np.stack([f[o-95:o+1] for o in orig]);model=b.u.build(arch,ca['H'],b.load(state),ca['seed']);pr=b.infer(model,xx,arch)[valid]
        with np.load(p) as z:err=float(abs(pr-z['prediction']).max());assert np.array_equal(y,z['truth'])
        assert err<1e-6
        dest=O/'online_forward'/f'{method}_{stage}.npz';dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,prediction=pr,truth=y)
        online.append(dict(method=method,stage=stage,slug=ca['slug'],arch=arch,max_prediction_error=err,status='PASS'))
    summary.append(dict(method=method,rows=720,unique_predictions=len(seen),unique_adapted_states=len(states),max_metric_error=maxerr,raw_replay='PASS',representative_saved_weight_forward='PASS',online_selection='NOT RUN',source_training='NOT RUN',scope='original research port; not the lightweight release harness'))
    print(summary[-1],flush=True)
pd.DataFrame(rows).to_csv(O/'BASELINE_DEPLOYMENT_REPLAY_3600.csv',index=False,float_format='%.17g');pd.DataFrame(summary).to_csv(O/'BASELINE_COVERAGE_MATRIX.csv',index=False)
pd.DataFrame(index.values()).to_csv(O/'BASELINE_ORIGINAL_EVIDENCE_INDEX.csv',index=False)
(O/'RESULT.json').write_text(json.dumps(dict(status='PASS',deployments=len(rows),methods=summary,online_forwards=online,source_files=len(index),full_raw_training_pipeline='NOT RUN; no blind retraining',preserved_original_bytes=sum(x['bytes'] for x in index.values())),indent=2))
