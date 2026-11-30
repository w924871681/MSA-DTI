import os,sys,time,json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs';start=time.time();workers=[]
for sh in range(4):
    env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES=str(sh),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');f=(O/f'train_{sh}.log').open('w');p=subprocess.Popen([sys.executable,'-u','-B',str(R/'src/train34.py'),'--shard',str(sh)],cwd=R,stdout=f,stderr=subprocess.STDOUT,env=env);workers.append((sh,p,f))
while True:
    states=[]
    for sh,p,f in workers:
        if time.time()-start>21600 and p.poll() is None:p.terminate()
        states.append(dict(shard=sh,pid=p.pid,returncode=p.poll(),log_bytes=(O/f'train_{sh}.log').stat().st_size))
    done=all(x['returncode'] is not None for x in states);status='COMPLETE' if done and all(x['returncode']==0 for x in states) else 'FAILED' if done else 'RUNNING';tmp=O/'run_status.tmp';tmp.write_text(json.dumps(dict(status=status,elapsed=time.time()-start,workers=states,hard_timeout=21600),indent=2));tmp.replace(O/'run_status.json')
    if done:break
    time.sleep(5)
for _,_,f in workers:f.close()
sys.exit(0 if status=='COMPLETE' else 1)
