from pathlib import Path
import sys,os,json,time,hashlib,subprocess
r=Path(__file__).resolve().parents[1];o=r/'outputs';start=time.time()
while not (o/'production_status.json').exists():
    if time.time()-start>21600:raise TimeoutError('Production not complete within frozen horizon')
    time.sleep(10)
assert json.loads((o/'production_status.json').read_text())['status']=='COMPLETE'
for entry in json.loads((o/'production_execution.json').read_text()):assert hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()==entry['sha256']
files=[r/'protocol.json',r/'src/ctx28.py',r/'src/learn28.py',r/'src/train_launch28.py']
(o/'training_execution.json').write_text(json.dumps([dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],indent=2))
procs=[]
for sh in range(4):
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(sh);env['PYTHONDONTWRITEBYTECODE']='1'
    f=(o/f'training_{sh}.log').open('w');p=subprocess.Popen([sys.executable,'-B',str(r/'src/learn28.py'),'--shard',str(sh)],cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT);procs.append((sh,p,f))
(o/'training_launch.json').write_text(json.dumps(dict(start=time.time(),workers=[dict(shard=s,pid=p.pid) for s,p,f in procs]),indent=2))
codes=[]
for sh,p,f in procs:code=p.wait();f.close();codes.append(dict(shard=sh,exit_code=code))
(o/'training_status.json').write_text(json.dumps(dict(status='COMPLETE' if all(x['exit_code']==0 for x in codes) else 'FAILED',workers=codes,time=time.time()),indent=2));print(json.dumps(codes),flush=True)
