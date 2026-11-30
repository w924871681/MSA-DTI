import sys,json,time,subprocess
from pathlib import Path
r=Path(__file__).resolve().parents[1];o=r/'outputs';deadline=time.time()+14400
while time.time()<deadline:
    s=json.loads((o/'training_status.json').read_text())
    if s['status']=='FAILED':
        (o/'pipeline_status.json').write_text(json.dumps({'status':'FAILED_TRAINING','time':time.time()}));sys.exit(1)
    if s['status']=='COMPLETE':break
    time.sleep(10)
else:raise TimeoutError('Waiting for training')
for script in ['post30.py','package30.py']:
    f=(o/(script+'.driver.log')).open('w')
    p=subprocess.Popen([sys.executable,'-B',str(r/'src'/script)],cwd=r,stdout=f,stderr=subprocess.STDOUT)
    (o/'pipeline_status.json').write_text(json.dumps({'status':'RUNNING','script':script,'pid':p.pid,'time':time.time()}))
    rc=p.wait(timeout=14400);f.close()
    if rc:
        (o/'pipeline_status.json').write_text(json.dumps({'status':'FAILED','script':script,'exit_code':rc,'time':time.time()}));sys.exit(rc)
(o/'pipeline_status.json').write_text(json.dumps({'status':'COMPLETE','time':time.time()}))

