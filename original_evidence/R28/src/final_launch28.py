from ctx28 import *
import subprocess


def spawn(script,args,name,gpu=0):
    f=(OUT/(name+'.log')).open('w');return subprocess.Popen(['/usr/bin/python3','-B',str(ROOT/'src'/script),*args],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1'),stdout=f,stderr=subprocess.STDOUT)

def waitfor(name):
    tic=time.time()
    while not (OUT/name).exists():
        assert time.time()-tic<CFG['timeout_seconds'];time.sleep(20)

def run():
    waitfor('training_status.json');assert read(OUT/'training_status.json')['status']=='COMPLETE'
    write(OUT/'final_analysis_execution.json',[receipt(ROOT/'src'/n) for n in ['audit_learning28.py','summarize28.py','final_launch28.py']])
    ps=[spawn('audit_learning28.py',['--shard',str(sh)],f'learning_audit_{sh}',sh) for sh in range(4)]
    codes=[p.wait() for p in ps];assert codes==[0]*4,codes
    waitfor('post_status.json');assert read(OUT/'post_status.json')['status']=='PASS'
    p=spawn('summarize28.py',[],'summary');assert p.wait()==0
    print('R28_FINAL_ANALYSIS_PASS',flush=True)

if __name__=='__main__':run()
