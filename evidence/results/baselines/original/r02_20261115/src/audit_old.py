"""Read-only replay of archived predictions; result aggregation, no fitting."""
import sys,os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
sys.dont_write_bytecode=True
from pathlib import Path
import json,io,zipfile,hashlib
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs';R1=R.parent/'20261115_R01_ReuseAware完整迁移';CODE=Path('E:/MSA-DTI/code')
sys.path.insert(0,str(CODE));sys.path.insert(0,str(CODE/'native/src'))
from inputs import cases,truth,metrics,METHODS,file_hash
from verify_results import reference
from msa_dti import runtime as u
caps=json.loads((R1/'outputs/config.json').read_bytes())['caps'];rows=[];sources=[];checks=[]
for dataset,stage in [('bitbrains','E'),('azure','azure')]:
    path=R.parent/'assets'/(dataset+'-forecasts.zip');sources.append(dict(path=str(path),sha256=file_hash(path)))
    with zipfile.ZipFile(path) as z:
        rec=json.loads(z.read('records.json'));by={}
        for r in rec:by.setdefault(r['slug'],[]).append(r)
        for c in cases(stage):
            raw=(R1/'remote_payload/outputs/future_carriers'/stage/(c['slug']+'.bin')).read_bytes();y,_=truth(c,raw)
            assert hashlib.sha256(raw).hexdigest()==c['future_hash']
            with np.load(io.BytesIO(z.read(c['slug']+'.npz'))) as p:
                for r in by[c['slug']]:
                    assert r['future_sha256']==c['future_hash'];prof=tuple(u.profile_arch(u.ARCH[r['arch']],96,25,c['H']))
                    rows.append(dict(stage=stage,method=METHODS[r['method']],budget=r['budget'],VM=c['VM'],H=c['H'],K=c['K'],slug=c['slug'],arch=r['arch'],feasible=all(a<=b for a,b in zip(prof,caps[r['budget']])),params=prof[0],mops=prof[1],**metrics(p[r['key']],y)))
    df=pd.DataFrame([r for r in rows if r['stage']==stage]);key=['method','budget','VM','H','K'];a=df.set_index(key).sort_index();b=reference(dataset).loc[a.index]
    err=float(np.abs(a[['MSE','MAE','Worst10']].to_numpy()-b[['MSE','MAE','Worst10']].to_numpy()).max());arch=int((a.arch!=b.arch).sum());assert err<1e-12 and arch==0
    checks.append(dict(dataset=dataset,rows=len(df),max_metric_error=err,arch_mismatches=arch,budget_violations=int((~df.feasible).sum())))
pd.DataFrame(rows).to_csv(O/'old_scores.csv',index=False,encoding='utf-8-sig')
(O/'old_audit.json').write_text(json.dumps(dict(status='PASS',sources=sources,checks=checks),indent=2))
print(json.dumps(checks,indent=2))
