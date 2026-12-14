"""Rebuild the v1.3 event tables and Figures 5--10 from the paired study records."""
from pathlib import Path
import sys,os,shutil,json,subprocess
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent
out=root/'build';d=root/'records';data=out/'publication_data'
os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(out/'mpl'),PYTHONDONTWRITEBYTECODE='1')
tiers=['tight','medium','loose']
def metrics(z,method):
 x=z['MSE_'+method]
 return np.array([x.mean(),z['MAE_'+method].mean(),z['Worst10_'+method].mean(),x.nlargest(int(np.ceil(len(x)*.1))).mean()])
def prepare():
 data.mkdir(parents=True,exist_ok=True)
 (out/'figures').mkdir(exist_ok=True)
 for name in ['primary_task_scores.csv','primary_baselines.csv','same_bank_control.csv','budget_resource_profiles.json']:shutil.copyfile(d/name,data/name)
 check=pd.read_csv(d/'decision_check.csv')
 assert len(check[check.H==1])==684 and (check.optimized==check.reference).all()
 ext=[]
 for path in sorted((d/'external').glob('*.json')):
  j=json.loads(path.read_text());a=j['result']['actions'];assert set(a)==set(tiers)
  fit=json.loads((d/'fit'/path.name).read_bytes())
  import hashlib
  assert fit['selection_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
  assert set(fit['weights'])=={str(value['selected_arch']) for value in a.values()}
  for b,v in a.items():
   assert len(v['shortlist_archs'])==3 and v['selected_arch']==min(v['shortlist_archs'],key=lambda i:v['verified_val_mse'][str(i)])
   ext.append(dict(slug=j['slug'],budget=b,optimized=v['selected_arch']))
 assert len(ext)==72
 prof=json.loads((data/'budget_resource_profiles.json').read_text())
 for file,n in [('deployment_events_720.csv.gz',720),('external_deployments.csv.gz',144)]:
  z=pd.read_csv(d/file,float_precision='round_trip')
  dec=(check[check.panel=='development'] if n==720 else pd.DataFrame(ext))
  z=z.merge(dec[['slug','budget','optimized']],on=['slug','budget'],how='left',validate='one_to_one')
  h=z.H==4
  assert len(z)==n and (z.loc[h,'optimized']==z.loc[h,'arch_FullVal']).all()
  if n==720: assert (z.loc[~h,'optimized']!=z.loc[~h,'arch_RGMS']).sum()==30
  # Preserve the one-step frozen response stream. Reuse the paired outputs only after checking the architecture.
  for col in z:
   if 'RGMS' in col:
    ref=col.replace('RGMS','FullVal')
    assert ref in z and not z.loc[h,ref].isna().any(),col
    z.loc[h,col]=z.loc[h,ref]
  for x in z.itertuples():
   a=prof[str(x.H)][str(int(x.arch_RGMS))];b=tiers.index(x.budget)
   assert a['parameters']<=[30000,100000,500000][b] and a['operations']<=[1500000,5000000,20000000][b]
  z=z.drop(columns='optimized')
  z.to_csv(data/file,index=False)
  if n==720:dev=z
 sel=pd.read_csv(d/'selection_decisions.csv.gz')
 sel['budget']=sel.bi.map(dict(enumerate(tiers)))
 sel=sel.merge(dev[['slug','budget','arch_RGMS']],on=['slug','budget'],validate='one_to_one')
 sel['pick']=sel.arch_RGMS.astype(int)
 sel[['slug','stage','scope','bi','arm','pick']].to_csv(data/'selection_decisions.csv.gz',index=False)
 mat=pd.read_csv(d/'coupling_matrix_risk.csv').iloc[:,:5]
 for i,row in mat.iterrows():
  key=row.selector+'__'+row.instantiation
  mat.loc[i,['dev_risk','E_risk','azure_risk']]=[dev[key].mean(),dev.loc[dev.stage=='E',key].mean(),dev.loc[dev.stage=='azure',key].mean()]
 mat.to_csv(data/'coupling_matrix_risk.csv',index=False)
 u=pd.read_csv(d/'unified_benchmark_summary.csv')
 for i,row in u.iterrows():
  key={'MSA-DTI (Full)':'SPA','RGMS + Standard-FT':'StandardFT','RGMS + Output-Calib-Only':'OutputCalib','RGMS + External-Bypass':'ExternalBypass'}.get(row.method)
  if key:u.loc[i,['MSE','MAE','Worst10','CVaR10']]=metrics(dev[(dev.stage==row.stage)&(dev.budget==row.budget)],'RGMS__'+key)
 u.to_csv(data/'unified_benchmark_summary.csv',index=False)
 print(mat[mat.selector=='RGMS'].to_string(index=False))
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--panel':
  from render import render_worker
  render_worker(root,out,sys.argv[2])
 else:
  prepare()
  for k in ['prepare','5','6','7','8','9','10']:
   print('Rendering',k,flush=True)
   subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--panel',k],check=True)
  if (root/'analysis.py').exists():subprocess.run([sys.executable,'-B',str(root/'analysis.py')],check=True)

  subprocess.run([sys.executable,'-B',str(root/'table_values.py')],check=True)
