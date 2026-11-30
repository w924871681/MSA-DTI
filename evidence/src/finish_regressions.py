from pathlib import Path
import subprocess,sys,os,json,zipfile,hashlib,importlib.metadata
ROOT=Path(__file__).resolve().parents[1];PKG=ROOT/'candidate/msa_dti_v1.1_closeout';O=ROOT/'results/regression_finish';O.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,PYTHONPATH=str(ROOT/'dependencies'),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
records=[]
def run(name,cmd,cwd):
    with (O/(name+'.log')).open('w') as f:r=subprocess.run([sys.executable,'-B',*cmd],cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT)
    records.append(dict(name=name,command=cmd,cwd=str(cwd),exit_code=r.returncode,status='PASS' if r.returncode==0 else 'FAIL'));print(records[-1],flush=True)
run('reproduce_strict_attempt2',['code/reproduce.py','verify','--strict-verification','--verification-device','cpu'],PKG)
zpath=O/'fresh_candidate.zip'
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(PKG.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and not p.is_relative_to(PKG/'work'):z.write(p,p.relative_to(PKG))
fresh=ROOT/'fresh_中文 空格/复现包';fresh.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(zpath) as z:z.extractall(fresh)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
identical=all(sha(p)==sha(PKG/p.relative_to(fresh)) for p in fresh.rglob('*') if p.is_file());assert identical
run('fresh_nonascii_external_output',['code/run_targets.py','--dataset','azure','--tasks','1','--budgets','tight','--device','cpu','--output-dir',str(ROOT/'external_output_中文/azure')],fresh)
run('fresh_strict_cpu',['code/verification/verify_results.py','--strict','--device','cpu'],fresh)
(O/'RESULT.json').write_text(json.dumps(dict(status='PASS' if all(x['status']=='PASS' for x in records) else 'FAIL',fresh_unzip_exact=identical,archive_sha256=sha(zpath),records=records),indent=2))
