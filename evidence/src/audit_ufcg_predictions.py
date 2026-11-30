"""New forward-only replay of the original UFCG NTK-Q U50 seals; never historical output."""
from pathlib import Path
import os,sys,json,hashlib
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[1];OLD=Path('/dev/shm/msa_dti_paper1_r18_20261116');R=OLD/'r119_external_confirm_20261123';O=ROOT/'results/ufcg_prediction_replay';O.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(OLD/'r58_adapt_20261120/src'));import states58 as s
s.science();norm=s.jread(s.CODE/'protocol/E/normalization.json')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
seal=s.jread(R/'outputs/prefix_seal.json');cases=pd.read_csv(R/'outputs/ufcg_cases.csv');historical=pd.read_csv(R/'outputs/instance_future_metrics.csv.gz',float_precision='round_trip');public=pd.read_csv(R/'outputs/external_deployments.csv.gz',float_precision='round_trip');public=public[public.cohort=='ufcg']
rows=[];rawcount=0;maxerr=0.
for p in sorted((R/'outputs/prefix_tasks/ufcg').glob('*/task_meta.json')):
    assert sha(p)==seal['tasks'][p.relative_to(R).as_posix()];meta=s.jread(p);ca=cases[cases.slug==meta['slug']].iloc[0];fp=R/ca.future_path;assert sha(fp)==ca.future_hash
    a=np.frombuffer(fp.read_bytes(),dtype=s.DTYPE);orig=np.arange(meta['T'],meta['T']+meta['B']);feats=s.causal_features(a['timestamp'],a['raw'],norm);yraw=a['raw'][orig[:,None]+np.arange(1,meta['H']+1),3];valid=np.all(np.isfinite(yraw)&(yraw>=0),axis=1);y=(yraw[valid]/100).astype(np.float32).astype(float);x=torch.as_tensor(np.stack([feats[t-95:t+1] for t in orig[valid]]),device=s.u.DEVICE);cache={}
    for budget,selection in meta['selections'].items():
        arch=selection['NTKQ'];state=meta['archs'][str(arch)];pt=R/state['u50_pt'];assert sha(pt)==state['u50_sha']
        if arch not in cache:
            original,h=s.source(meta['H'],arch);assert h==state['source_sha'];model=s.u.build(arch,meta['H'],original,meta['seed']);model.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True));pred=s.infer(model,x,arch).astype(float);mse=float(np.square(pred-y).mean());dest=O/'new_forward_predictions'/meta['slug']/f'A{arch}.npz';dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,prediction=pred,truth=y);cache[arch]=(mse,dest.relative_to(O).as_posix(),sha(dest));rawcount+=1
        mse,rel,h=cache[arch];old=historical[(historical.cohort=='ufcg')&(historical.slug==meta['slug'])&(historical.arch==arch)&(historical.inst_method=='U50')].iloc[0];pub=public[(public.slug==meta['slug'])&(public.budget==budget)].iloc[0];err=max(abs(mse-old.MSE),abs(mse-pub.MSE_NTKQ__U50));maxerr=max(maxerr,err);assert err<1e-12
        rows.append(dict(cohort='ufcg',project=meta['project'],VM=meta['VM'],slug=meta['slug'],H=meta['H'],K=meta['K'],budget=budget,winner_arch=arch,MSE_StandardFT=mse,original_instance_MSE=old.MSE,normscale_original=pub.normscale,source_sha256=state['source_sha'],state_sha256=state['u50_sha'],prediction_path=rel,prediction_sha256=h,evidence_type='NEW_FORWARD_FROM_ORIGINAL_SEALED_U50'))
    print('UFCG replay',meta['slug'],flush=True)
d=pd.DataFrame(rows);d.to_csv(O/'UFCG_NTKQ_144.csv',index=False,float_format='%.17g');groups=[]
for key,g in d.groupby(['H','K','budget']):
    # Eligible UFCG set: one VM per project for these 12 projects.
    center=g.groupby('project').MSE_StandardFT.mean();delta=abs(center.mean()-g.normscale_original.iloc[0]);assert delta<1e-12
    groups.append(dict(H=int(key[0]),K=int(key[1]),budget=key[2],projects=len(center),raw_mean=float(center.mean()),normscale=float(g.normscale_original.iloc[0]),abs_diff=float(delta)))
(O/'RESULT.json').write_text(json.dumps(dict(status='PASS',tasks=48,deployments=len(rows),new_forward_predictions=rawcount,max_error_to_original_metrics=maxerr,groups=groups,scope='new forward validation; historical task seals, timestamps and one-time original evaluation log are unchanged'),indent=2))
