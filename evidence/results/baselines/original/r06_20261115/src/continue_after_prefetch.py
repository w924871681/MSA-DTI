"""Resume the already authorized run after independent branches complete."""
import sys,json,time,subprocess,shutil,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs'
def read(p):return json.loads(p.read_bytes())
while True:
    st=read(O/'status.json');pf=O/'prefetch_status.json'
    if pf.exists() and read(pf)['status']=='FAILED':raise RuntimeError(read(pf))
    if st['phase']=='failed':
        assert st['error'] in ["RuntimeError('meta_and_lead_2 failed 1')","RuntimeError('meta_and_lead_3 failed 1')"],st
        assert len(list((O/'training').glob('*.json')))==4
        assert all(read(p)['trace'][-1]['step']==400 for p in (O/'training').glob('*.json'))
        if pf.exists() and read(pf)['status']=='COMPLETE':break
    time.sleep(10)
assert len(list((O/'lead_cases').rglob('*.json')))==320
assert len(list((O/'hmeta_prefetch').rglob('*.json')))==240
d=O/'scheduled_continuation';d.mkdir()
for p in [*list((R/'src').glob('*.py')),O/'status.json',R/'master.log',*O.glob('*.log')]:shutil.copy2(p,d/p.name)
(d/'source_manifest.json').write_text(json.dumps([dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (R/'src').glob('*.py')]))
with (R/'master.log').open('a') as f:
    subprocess.run([sys.executable,'-B',str(R/'src/master.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
assert read(O/'status.json')['phase']=='production_complete'
with (R/'audit.log').open('a') as f:
    subprocess.run([sys.executable,'-B',str(R/'src/audit_remote.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
(O/'continuation_complete.json').write_text(json.dumps(dict(status='COMPLETE',audit=read(O/'audit.json')['status'])))
print('All production and VM audit complete',flush=True)
