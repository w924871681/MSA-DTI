"""Resume after the recorded label-field failure; no completed fit is repeated."""
from pathlib import Path
import subprocess,os,json,time,hashlib,sys
r=Path(__file__).resolve().parents[1];o=r/'outputs'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2))
assert not (o/'resume02.json').exists()
assert json.loads((o/'preflight.json').read_text())['status']=='PASS'
for x in json.loads((o/'frozen_sources.json').read_text()):assert sha(x['path'])==x['sha256'],x['path']
for pid in json.loads((o/'launch.json').read_text())['pids']:assert not Path(f'/proc/{pid}').exists()
write(o/'frozen_execution02.json',[dict(path=str(p),sha256=sha(p)) for p in sorted((r/'src').glob('*.py'))]+[dict(path=str(p),sha256=sha(p)) for p in sorted(r.glob('*.json'))+sorted(r.glob('*.md'))])
ps=[]
for sh in range(4):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(sh),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (o/f'worker02_{sh}.log').open('w') as log:p=subprocess.Popen([sys.executable,'-B',str(r/'src/diagnostics.py'),'--shard',str(sh)],cwd=r,env=env,stdout=log,stderr=subprocess.STDOUT)
    ps.append(p)
write(o/'resume02.json',dict(pids=[p.pid for p in ps],time=time.time(),reason='target labels completed from original-U predictions; four-probe protocol unchanged'));start=time.time()
while any(p.poll() is None for p in ps):
    if time.time()-start>14400:
        for p in ps:
            if p.poll() is None:p.terminate()
        write(o/'failure02.json',dict(phase='timeout',codes=[p.poll() for p in ps]));raise SystemExit(1)
    if any(p.poll() not in [None,0] for p in ps):write(o/'failure02.json',dict(phase='worker',codes=[p.poll() for p in ps]));raise SystemExit(1)
    time.sleep(5)
assert all(p.returncode==0 for p in ps)
write(o/'production_complete.json',dict(status='COMPLETE',seconds=time.time()-start))
print('R24_PRODUCTION_COMPLETE',flush=True)
