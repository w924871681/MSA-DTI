from ctx28 import *
import subprocess

tic=time.time()
while not all((OUT/f'diagnosis_{sh}.json').exists() for sh in range(4)):
    assert time.time()-tic<CFG['timeout_seconds'];time.sleep(20)
assert all(read(OUT/f'diagnosis_{sh}.json')['status']=='PASS' for sh in range(4))
write(OUT/'mode_execution.json',[receipt(ROOT/'src'/n) for n in ['mode28.py','mode_launch28.py']]);ps=[]
for sh in range(4):
    f=(OUT/f'mode_{sh}.log').open('w');ps.append(subprocess.Popen(['/usr/bin/python3','-B',str(ROOT/'src/mode28.py'),'--shard',str(sh)],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(sh),PYTHONUNBUFFERED='1'),stdout=f,stderr=subprocess.STDOUT))
codes=[p.wait() for p in ps];assert codes==[0]*4,codes
write(OUT/'mode_status.json',dict(status='PASS',seconds=time.time()-tic));print('R28_MODE_ALL_PASS',flush=True)
