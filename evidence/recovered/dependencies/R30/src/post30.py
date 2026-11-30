import os,sys,json,time,subprocess
from pathlib import Path
r=Path(__file__).resolve().parents[1];o=r/'outputs'
assert json.loads((o/'training_status.json').read_text())['status']=='COMPLETE'
status=[]
def one(script):
    f=(o/(script+'.log')).open('w');t=time.time();p=subprocess.Popen([sys.executable,'-B',str(r/'src'/script)],cwd=r,stdout=f,stderr=subprocess.STDOUT)
    rc=p.wait(timeout=14400);f.close();status.append({'script':script,'exit_code':rc,'seconds':time.time()-t})
    (o/'post_status.json').write_text(json.dumps({'status':'RUNNING' if rc==0 else 'FAILED','steps':status},indent=2))
    return rc==0
if not one('evaluate30.py'):sys.exit(1)
workers=[]
for sh in range(4):
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(sh);f=(o/f'audit_{sh}.log').open('w')
    p=subprocess.Popen([sys.executable,'-B',str(r/'src/audit30.py'),'--shard',str(sh)],cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT);workers.append((sh,p,f))
for sh,p,f in workers:
    rc=p.wait(timeout=14400);f.close();status.append({'script':'audit30.py','shard':sh,'exit_code':rc})
if any(x['exit_code']!=0 for x in status):
    (o/'post_status.json').write_text(json.dumps({'status':'FAILED','steps':status},indent=2));sys.exit(1)
if not one('diagnose30.py'):sys.exit(1)
(o/'post_status.json').write_text(json.dumps({'status':'COMPLETE','steps':status},indent=2))

