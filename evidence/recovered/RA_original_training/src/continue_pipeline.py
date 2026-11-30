"""Serial continuation after immutable preparation seal; preserves failures."""
import sys,time,subprocess
from pathlib import Path
r=Path(__file__).resolve().parents[1]
started=time.monotonic()
while not (r/'outputs/preparation_complete.json').exists():
    if time.monotonic()-started>3600:raise RuntimeError('Preparation did not complete within one hour; inspect logs')
    time.sleep(10)
for stage in ['train','select','adapt','evaluate']:
    print('START',stage,flush=True)
    subprocess.run([sys.executable,'-B',str(r/'src/run.py'),stage],check=True)
subprocess.run([sys.executable,'-B',str(r/'src/audit_report.py')],check=True)
subprocess.run([sys.executable,'-B',str(r/'src/diagnose_distance.py')],check=True)
