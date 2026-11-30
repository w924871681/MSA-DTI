"""Audit each completed shard on its VM GPU, then aggregate once."""
from pathlib import Path
import subprocess,os,json,time,hashlib,sys
r=Path(__file__).resolve().parents[1];o=r/'outputs'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2))
assert not (o/'postprocess_launch.json').exists()
write(o/'analysis_execution.json',[dict(path=str(r/'src'/n),sha256=sha(r/'src'/n)) for n in ['audit.py','summarize.py','postprocess.py']])
write(o/'postprocess_launch.json',dict(time=time.time(),pid=os.getpid()));ps={};start=time.time()
while len(ps)<4 or any(p.poll() is None for p in ps.values()):
    if (o/'failure02.json').exists():write(o/'postprocess_failure.json',dict(phase='upstream'));raise SystemExit(1)
    for sh in range(4):
        if sh not in ps and (o/f'completed_{sh}.json').exists():
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(sh),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            with (o/f'audit_{sh}.log').open('w') as f:ps[sh]=subprocess.Popen([sys.executable,'-B',str(r/'src/audit.py'),'--shard',str(sh)],cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT)
    if any(p.poll() not in [None,0] for p in ps.values()):write(o/'postprocess_failure.json',dict(phase='audit',codes={k:v.poll() for k,v in ps.items()}));raise SystemExit(1)
    if time.time()-start>16200:write(o/'postprocess_failure.json',dict(phase='wait_timeout'));raise SystemExit(1)
    time.sleep(5)
for x in json.loads((o/'frozen_sources.json').read_text()):assert sha(x['path'])==x['sha256'],x['path']
for x in json.loads((o/'frozen_execution02.json').read_text()):assert sha(x['path'])==x['sha256'],x['path']
checks=[json.loads((o/f'audit_{sh}.json').read_text()) for sh in range(4)];assert all(x['status']=='PASS' for x in checks)
write(o/'audit.json',dict(status='PASS',shards=checks,frozen_sources_unchanged=True,execution_sources_unchanged=True,scope='diagnostic numerical and data-boundary verification only'))
with (o/'summary.log').open('w') as f:rc=subprocess.run([sys.executable,'-B',str(r/'src/summarize.py')],cwd=r,stdout=f,stderr=subprocess.STDOUT).returncode
if rc:write(o/'postprocess_failure.json',dict(phase='summary',code=rc));raise SystemExit(rc)
write(o/'complete.json',dict(status='COMPLETE',four_probes=True,new_algorithm=False,time=time.time()));print('R24_ALL_COMPLETE',flush=True)
