from ctx28 import *
import subprocess

def launch(script,args,name,gpu=0):
    f=(OUT/(name+'.log')).open('w');return subprocess.Popen(['/usr/bin/python3','-B',str(ROOT/'src'/script),*args],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1'),stdout=f,stderr=subprocess.STDOUT)

tic=time.time();write(OUT/'recovery_execution.json',[receipt(ROOT/'src'/p) for p in ['finalize_metrics28.py','resume_post28.py']]);p=launch('finalize_metrics28.py',[],'metrics_recovery');assert p.wait()==0
for sh in range(4):assert read(OUT/f'cache_audit_{sh}.json')['status']=='PASS'
ps=[launch('diagnose28.py',['--shard',str(sh)],f'diagnosis_{sh}',sh) for sh in range(4)];assert [p.wait() for p in ps]==[0]*4
ps=[launch('teacher28.py',['--shard',str(sh)],f'teacher_{sh}',sh) for sh in range(4)];assert [p.wait() for p in ps]==[0]*4
write(OUT/'post_status.json',dict(status='PASS',seconds=time.time()-tic,recovered_summary_serialization=True));print('R28_POST_RECOVERY_PASS',flush=True)
