"""VM-only original prediction/selection audit. No training or inverse normalization."""
from pathlib import Path
import os,sys,json,hashlib,shutil,traceback
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/p0';OUT.mkdir(parents=True,exist_ok=True)
OLD=Path('/dev/shm/msa_dti_paper1_r18_20261116')
PKG=ROOT/'candidate/msa_dti_v1.1_closeout'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def csv(name,rows):pd.DataFrame(rows).to_csv(OUT/name,index=False,float_format='%.17g')
def copy(p,rel):
    d=OUT/rel;d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,d);return str(d.relative_to(OUT))
TOL=1e-12 # full-precision double CSV, fixed before inspecting this run
R28=OLD/'r28_20261117';R24=OLD/'r24_20261116'
cfg=read(PKG/'code/protocol/frozen_config.json');bank=list(map(int,cfg['candidate_bank']))
profiles=read(PKG/'code/data/budget_resource_profiles.json')
def feasible(h,b):
    cap=cfg['deployment_budgets'][b];p=profiles[str(h)]
    return [a for a in bank if p[str(a)]['parameters']<=cap['max_parameters'] and p[str(a)]['operations']<=cap['max_operations']]
def choose(s,h,b):
    return min(feasible(h,b),key=lambda a:(s[bank.index(a)],profiles[str(h)][str(a)]['parameters'],profiles[str(h)][str(a)]['operations'],a))
def main():
    scores=read(R28/'outputs/all_scores_sealed.json')
    scores={(r['stage'],r['slug']):r for r in scores if r['tag']=='main' and r['method']=='NTK-Q'}
    table=pd.read_csv(R28/'outputs/tables/all_task_metrics.csv',float_precision='round_trip')
    table=table[(table.variant=='main/NTK-Q')&(table.seed==0)]
    assert len(table)==720 and not table.duplicated(['stage','slug','budget']).any()
    receipts={}
    for st in ('E','azure'):
        for sh in range(4):
            p=R24/f'outputs/quality_receipts_{st}_{sh}.json';copy(p,'sources/'+p.name)
            for r in read(p):receipts[r['stage'],r['slug'],r['arch']]=r
    for p in (R28/'protocol.json',R28/'src/metrics28.py',R28/'outputs/all_scores_sealed.json',R28/'outputs/all_scores_seal.json'):
        copy(p,'sources/'+p.name)
    rows=[];preds={};errors=[]
    for r in table.itertuples():
        st,sl,h,b,a=r.stage,r.slug,int(r.H),r.budget,int(r.arch)
        rec=receipts[st,sl,a];p=Path(rec['prediction']);state=Path(rec['state'])
        if (st,sl,a) not in preds:
            assert sha(p)==rec['prediction_sha256'];assert sha(state)==rec['state_sha256']
            with np.load(p,allow_pickle=False) as z:
                mse=float(np.square(z['prediction'].astype(float)-z['truth'].astype(float)).mean())
            preds[st,sl,a]=(mse,copy(p,f'raw_predictions/{st}/{sl}/A{a}.npz'))
        mse,raw=preds[st,sl,a];s=scores[st,sl]
        selected=choose(s['scores'],h,b)
        ok=selected==a and abs(mse-r.MSE)<=TOL and abs(mse-rec['metrics']['MSE'])<=TOL
        if not ok:errors.append([st,sl,b,selected,a,mse,float(r.MSE)])
        rows.append(dict(cohort='Bitbrains-E' if st=='E' else 'Azure',stage=st,center_id=r.VM,slug=sl,H=h,K=int(r.K),budget=b,
                         feasible_set='|'.join(map(str,feasible(h,b))),winner_arch=a,recomputed_winner=selected,
                         source_sha256=profiles[str(h)][str(a)]['sha256'],protocol_sha256=sha(R28/'protocol.json'),
                         selection_evidence_path='sources/all_scores_sealed.json',selection_sha256=sha(R28/'outputs/all_scores_sealed.json'),
                         raw_prediction_evidence_path=raw,raw_prediction_original_path=str(p),raw_prediction_sha256=rec['prediction_sha256'],
                         adapted_state_original_path=str(state),adapted_state_sha256=rec['state_sha256'],
                         MSE_StandardFT=mse,MSE_archived=float(r.MSE),normscale_original=float(r.normscale),status='PASS' if ok else 'FAIL'))
    d=pd.DataFrame(rows);csv('NTKQ_DEPLOYMENT_AUDIT.csv',rows)
    public=pd.read_csv(PKG/'code/data/deployment_events_720.csv.gz',float_precision='round_trip')
    ufcg=pd.read_csv(PKG/'code/data/external_deployments.csv.gz',float_precision='round_trip')
    groups=[]
    for cohort,frame,keys,mcol,ccol in [('E_Azure',d,['cohort','stage','H','K','budget'],'MSE_StandardFT','center_id'),
                                      ('UFCG',ufcg.assign(cohort='UFCG',stage='ufcg',normscale_original=ufcg.normscale),['cohort','stage','H','K','budget'],'MSE_NTKQ__StandardFT','VM')]:
        for key,g in frame.groupby(keys,sort=True):
            center=g.groupby(ccol)[mcol].mean();mean=float(center.mean());ns=float(g.normscale_original.iloc[0]);dif=abs(mean-ns)
            rng=np.random.default_rng(20261128);ix=rng.integers(len(center),size=(10000,len(center)))
            # Bootstrap resamples center risks with the archived scalar fixed.
            risks=center.to_numpy()/ns;ci=np.quantile(risks[ix].mean(axis=1),[.025,.975])
            ext=public[(public.stage==key[1])&(public.H==key[2])&(public.K==key[3])&(public.budget==key[4])] if cohort=='E_Azure' else None
            public_ns_diff=0.0 if ext is None else float(np.max(np.abs(ext.normscale.to_numpy()-ns)))
            public_ns_ok=public_ns_diff<=TOL
            constant=g.normscale_original.nunique()==1
            groups.append(dict(zip(keys,key))|dict(n_centers=len(center),n_records=len(g),mean_MSE_original=mean,normscale_original=ns,
                abs_diff=dif,rel_diff=dif/abs(ns),tolerance=TOL,denominator_constant=constant,public_normscale_within_precision=public_ns_ok,public_normscale_max_diff=public_ns_diff,
                center_equal_aggregation=bool(abs(mean-g[mcol].mean())<=TOL),bootstrap_fixed_denominator=True,
                bootstrap_ci_low=float(ci[0]),bootstrap_ci_high=float(ci[1]),status='PASS' if dif<=TOL and constant and public_ns_ok else 'FAIL'))
    csv('NTKQ_DENOMINATOR_AUDIT.csv',groups)
    sem=[]
    for key,g in public.groupby(['stage','H','K','budget']):
        dif=abs(float(g.MSE_NTK__StandardFT.mean()-g.normscale.iloc[0]));sem.append(dict(zip(['stage','H','K','budget'],key))|dict(candidate_abs_diff=dif,status='FAIL' if dif>TOL else 'PASS',tested_claim='public NTK column equals NTK-Q denominator'))
    csv('PUBLIC_NTK_COLUMN_REJECTED.csv',sem)
    write(OUT/'P0_RESULT.json',dict(status='PASS' if not errors and all(g['status']=='PASS' for g in groups) else 'FAIL',
          deployments=len(rows),unique_raw_predictions=len(preds),groups=len(groups),errors=errors,
          EA_max_abs=max(g['abs_diff'] for g in groups if g['stage']!='ufcg'),UFCG_max_abs=max(g['abs_diff'] for g in groups if g['stage']=='ufcg'),
          public_column_max_abs=max(x['candidate_abs_diff'] for x in sem),tolerance=TOL,
          evidence_level='Original predictions + original sealed scores; no inverse normalization; no retraining',bootstrap_draws=10000,bootstrap_seed=20261128))
    print((OUT/'P0_RESULT.json').read_text(),flush=True)
if __name__=='__main__':main()
