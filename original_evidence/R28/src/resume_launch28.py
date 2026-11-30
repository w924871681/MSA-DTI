from pathlib import Path
import os,sys,time,json,hashlib,subprocess
r=Path(__file__).resolve().parents[1];o=r/'outputs';start=time.time();ps=[]
for part in [2,3]:
    f=(o/f'production_3_{part}_resumed.log').open('w');p=subprocess.Popen([sys.executable,'-B',str(r/'src/produce28.py'),'--shard','3','--part',str(part),'--parts','4'],cwd=r,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1'),stdout=f,stderr=subprocess.STDOUT);ps.append((part,p,f))
(o/'resumed_workers.json').write_text(json.dumps(dict(start=start,workers=[dict(shard=3,part=q,pid=p.pid,gpu=0) for q,p,f in ps]),indent=2))
while not all((o/f'produced_{sh}_{part}.json').exists() for sh in range(4) for part in range(4)):
    for q,p,f in ps:
        rc=p.poll();assert rc in [None,0],(q,rc)
    if time.time()-start>21600:raise TimeoutError('resumed production incomplete')
    time.sleep(10)
for sh in range(4):
    for part in range(4):
        d=json.loads((o/f'produced_{sh}_{part}.json').read_text());assert d['status']=='PASS'
        for z in d['cases']:assert hashlib.sha256(Path(z['path']).read_bytes()).hexdigest()==z['sha256']
(o/'production_status.json').write_text(json.dumps(dict(status='COMPLETE',resumed=True,completed_partitions=16,time=time.time()),indent=2))
for q,p,f in ps:assert p.wait()==0;f.close()
f=(o/'train_driver_resumed.log').open('w');p=subprocess.Popen([sys.executable,'-B',str(r/'src/train_launch28.py')],cwd=r,stdout=f,stderr=subprocess.STDOUT);assert p.wait()==0
print('R28_RESUME_AND_TRAIN_PASS',flush=True)
