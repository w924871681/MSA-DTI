from pathlib import Path
import sys,time,json,hashlib,subprocess
r=Path(__file__).resolve().parents[1];o=r/'outputs';start=time.time()
while not all((o/f'produced_{sh}_{part}.json').exists() for sh in range(4) for part in range(4)):
    if time.time()-start>21600:raise TimeoutError('production incomplete')
    time.sleep(10)
for sh in range(4):
    for part in range(4):
        d=json.loads((o/f'produced_{sh}_{part}.json').read_text());assert d['status']=='PASS'
        for z in d['cases']:assert hashlib.sha256(Path(z['path']).read_bytes()).hexdigest()==z['sha256']
(o/'production_status.json').write_text(json.dumps(dict(status='COMPLETE',resumed=True,completed_partitions=16,time=time.time()),indent=2))
f=(o/'train_driver_final.log').open('w');p=subprocess.Popen([sys.executable,'-B',str(r/'src/train_launch28.py')],cwd=r,stdout=f,stderr=subprocess.STDOUT);assert p.wait()==0
print('R28_COMPLETION_AND_TRAIN_PASS',flush=True)
