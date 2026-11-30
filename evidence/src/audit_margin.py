"""Recompute R44 raw MSE and historical descriptive bootstrap; VM only."""
from pathlib import Path
import os,json,hashlib,shutil
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];OLD=Path('/dev/shm/msa_dti_paper1_r18_20261116');O=ROOT/'results/margin';O.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def copy(p,rel):
    dest=O/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest);return rel
r44=OLD/'r44_direct_check_20261119';r24=OLD/'r24_20261116';r28=OLD/'r28_20261117'
seal=read(r44/'outputs/seal.json')
for rel,h in seal.items():assert sha(r44/rel)==h
e=pd.read_csv(r44/'outputs/events.csv.gz',float_precision='round_trip');e=e[(e.scope=='full')&(e.arm=='Match')&(e.stage.isin(['E','azure']))].copy();assert len(e)==720
receipt={}
for st in ('E','azure'):
    for sh in range(4):
        for x in read(r24/f'outputs/quality_receipts_{st}_{sh}.json'):receipt[x['stage'],x['slug'],x['arch']]=x
mt=pd.read_csv(r28/'outputs/tables/all_task_metrics.csv',float_precision='round_trip');ns=mt.groupby(['stage','H','K','budget']).normscale.first().to_dict()
cache={};rows=[];maxerr=0.
for x in e.to_dict('records'):
    rec={k:x[k] for k in ['stage','slug','VM','H','K','budget','orig','top','pick','margin','veto']};den=ns[x['stage'],x['H'],x['K'],x['budget']];rec['fixed_normscale']=den
    for field,risk in [('orig','rPairKNN'),('top','oldrisk'),('pick','guardrisk')]:
        key=x['stage'],x['slug'],int(x[field])
        if key not in cache:
            q=receipt[key];p=Path(q['prediction']);assert sha(p)==q['prediction_sha256']
            with np.load(p) as z:mse=float(np.square(z['prediction'].astype(float)-z['truth'].astype(float)).mean())
            cache[key]=(mse,copy(p,f'raw_predictions/{key[0]}/{key[1]}/A{key[2]}.npz'),q['prediction_sha256'])
        mse,path,h=cache[key];rec[field+'_MSE']=mse;rec[field+'_prediction']=path;rec[field+'_sha256']=h;rec[field+'_risk']=mse/den
        maxerr=max(maxerr,abs(mse/den-x[risk]))
    assert x['pick']==(x['orig'] if x['orig']!=x['top'] and x['margin']<=0 else x['top'])
    rows.append(rec)
d=pd.DataFrame(rows);d.to_csv(O/'DIRECT_MARGIN_RAW_720.csv',index=False,float_format='%.17g');assert maxerr<1e-9,maxerr
def compare(g,arm,ref):
    centers=g.groupby(['stage','VM'])[[arm,ref]].mean();vals=centers.groupby(level=0).mean().mean().to_numpy();rng=np.random.default_rng(4319);samples=[]
    for _,sub in centers.groupby(level=0):
        v=sub.to_numpy();samples.append(v[rng.integers(len(v),size=(10000,len(v)))].mean(1))
    ratio=lambda v:100*(1-v[...,0]/v[...,1]);ci=np.percentile(ratio(np.mean(samples,axis=0)),[2.5,97.5]);return [float(ratio(vals)),*map(float,ci)]
summary=[];old=pd.read_csv(r44/'outputs/results.csv',float_precision='round_trip')
for name,g in [('E',d[d.stage=='E']),('azure',d[d.stage=='azure']),('dev',d)]:
    v=compare(g,'pick_risk','top_risk');ref=old[(old.scope=='full')&(old.arm=='Match')&(old.group==name)].iloc[0]
    assert np.allclose(v,[ref.vs_old,ref.lo_old,ref.hi_old],rtol=0,atol=1e-9)
    summary.append(dict(cohort=name,deployments=len(g),veto=int(g.veto.sum()),normalized_improvement_pct=v[0],ci_low=v[1],ci_high=v[2],unnormalized_MSE_comparison_pct=compare(g,'pick_MSE','top_MSE')[0],scope='E main text' if name=='E' else 'supplemental development-only diagnostic'))
for rel in ['src/evaluate.py','src/decide.py','outputs/seal.json','outputs/results.csv','outputs/events.csv.gz','outputs/decisions.csv.gz']:copy(r44/rel,'sources/'+Path(rel).name)
(O/'RESULT.json').write_text(json.dumps(dict(status='PASS',rows=720,unique_original_predictions=len(cache),max_raw_to_saved_risk_error=maxerr,bootstrap_draws=10000,seed=4319,center_equal=True,cohort_equal_joint=True,denominators_fixed=True,no_inverse_normalization=True,comparisons=summary),indent=2))
print(summary,flush=True)
