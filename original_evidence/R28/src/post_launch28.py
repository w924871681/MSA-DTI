from ctx28 import *
import subprocess


def call(script,args,name,gpu=0):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1');f=(OUT/(name+'.log')).open('w')
    return subprocess.Popen(['/usr/bin/python3','-B',str(ROOT/'src'/script),*args],env=env,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)


def run():
    tic=time.time()
    while not (OUT/'training_status.json').exists():
        assert time.time()-tic<CFG['timeout_seconds'];time.sleep(20)
    status=read(OUT/'training_status.json');assert status['status']=='COMPLETE',status
    names=['metrics28.py','audit_cache28.py','diagnose28.py','teacher28.py','post_launch28.py']
    write(OUT/'analysis_execution.json',[receipt(ROOT/'src'/s) for s in names])
    ps=[call('audit_cache28.py',['--shard',str(sh)],f'audit_cache_{sh}',sh) for sh in range(4)]
    mp=call('metrics28.py',[],'metrics',0);codes=[p.wait() for p in ps];assert codes==[0]*4,codes
    assert mp.wait()==0,'metric computation failed'
    ps=[call('diagnose28.py',['--shard',str(sh)],f'diagnosis_{sh}',sh) for sh in range(4)]
    codes=[p.wait() for p in ps];assert codes==[0]*4,codes
    ps=[call('teacher28.py',['--shard',str(sh)],f'teacher_{sh}',sh) for sh in range(4)]
    codes=[p.wait() for p in ps];assert codes==[0]*4,codes
    write(OUT/'post_status.json',dict(status='PASS',seconds=time.time()-tic));print('R28_POST_PASS',flush=True)

if __name__=='__main__':run()
