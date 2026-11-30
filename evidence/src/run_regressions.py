"""CPU regressions on VM, all new outputs isolated under results/."""
from pathlib import Path
import subprocess,sys,os,json,time,importlib.metadata,platform
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'candidate/msa_dti_v1.1_closeout';O=ROOT/'results/regression';O.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',KMP_DUPLICATE_LIB_OK='TRUE')
cmds=[('strict_cpu',['code/verification/verify_results.py','--strict','--device','cpu']),
('reproduce_strict',['code/reproduce.py','verify','--strict-verification','--verification-device','cpu']),
('selection_9',['code/tests/test_selection_boundaries.py']),('access_12',['code/tests/test_access_isolation.py']),
('azure_access_4',['code/tests/test_v5_azure_access.py']),('weights_38',['code/train.py','check-source','--weights-dir','code/data/checkpoints']),
('azure_120',['code/prepare_azure_split.py','--check'])]
rows=[]
for name,cmd in cmds:
    t=time.monotonic()
    with (O/(name+'.log')).open('w') as f:
        r=subprocess.run([sys.executable,'-B',*cmd],cwd=P,env=env,stdout=f,stderr=subprocess.STDOUT)
    row=dict(name=name,command=[sys.executable,'-B',*cmd],cwd=str(P),exit_code=r.returncode,seconds=time.monotonic()-t,status='PASS' if r.returncode==0 else 'FAIL')
    rows.append(row);print(row,flush=True)
(O/'RESULTS.json').write_text(json.dumps(rows,indent=2))
(O/'ENVIRONMENT.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','torch','scipy']},device='cpu',env={k:env[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','PYTHONUTF8']}),indent=2))
