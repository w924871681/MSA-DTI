import subprocess,sys,time,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs';start=time.time()
def status(stage,**kw):
    p=O/'post_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(stage=stage,elapsed=time.time()-start,**kw),indent=2));tmp.replace(p)
def call(script):
    status(script);f=(O/(script+'.log')).open('w');p=subprocess.Popen([sys.executable,'-u','-B',str(R/'src'/script)],cwd=R,stdout=f,stderr=subprocess.STDOUT);code=p.wait(timeout=14400);f.close();assert code==0,(script,code)
try:
    while True:
        s=json.loads((O/'run_status.json').read_text());status('WAIT_MAIN',main=s['status'])
        if s['status']=='FAILED':raise RuntimeError('main training failed')
        if s['status']=='COMPLETE':break
        if time.time()-start>22000:raise TimeoutError('main wait timeout')
        time.sleep(10)
    jobs=[]
    for sh in range(4):
        f=(O/f'audit_{sh}.log').open('w');p=subprocess.Popen([sys.executable,'-u','-B',str(R/'src/audit34.py'),'--shard',str(sh)],cwd=R,stdout=f,stderr=subprocess.STDOUT);jobs.append((p,f))
    call('evaluate34.py');status('WAIT_AUDITS')
    for p,f in jobs:code=p.wait(timeout=14400);f.close();assert code==0,('audit',p.pid,code)
    call('finish_audit34.py');call('diagnostics34.py');call('report34.py');status('READY_TO_PACKAGE');call('package34.py');status('COMPLETE')
except Exception as ex:status('FAILED',error=repr(ex));raise
