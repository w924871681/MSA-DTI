from pathlib import Path
import json,time,subprocess,sys,hashlib
r=Path(__file__).resolve().parents[1];o=r/'outputs';start=json.loads((o/'launch_partitioned.json').read_text())['start']
while True:
    p=o/'production_complete.json'
    if p.exists():
        x=json.loads(p.read_text())
        if x['time']>=start:
            assert x['status']=='COMPLETE',x
            break
    time.sleep(10)
for script,logname in [('analyze.py','analysis.log'),('format_tables.py','format.log')]:
    p=r/'src'/script;receipt=dict(script=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),started=time.time())
    (o/(script+'.execution.json')).write_text(json.dumps(receipt,indent=2))
    with (o/logname).open('w') as f:code=subprocess.run([sys.executable,'-B',str(p)],cwd=r,stdout=f,stderr=subprocess.STDOUT).returncode
    (o/(script+'.exit.json')).write_text(json.dumps(dict(exit_code=code,time=time.time()),indent=2))
    if code:raise SystemExit(code)
print('R27_POSTPROCESS_COMPLETE',flush=True)
