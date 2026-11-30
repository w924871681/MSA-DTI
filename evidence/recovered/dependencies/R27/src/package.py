from pathlib import Path
import json,hashlib,tarfile
r=Path(__file__).resolve().parents[1];o=r/'outputs'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert json.loads((o/'summary.json').read_text())['status']=='PASS'
assert json.loads((o/'response_audit.json').read_text())['status']=='PASS'
assert json.loads((o/'source_integrity.json').read_text())['status']=='PASS'
assert json.loads((o/'frozen_state_validation_audit.json').read_text())['status']=='PASS'
for x in json.loads((o/'historical_state_label_inventory.json').read_text())['records']:
    if x['receipt_sha256'] is not None:assert sha(Path(x['state_receipt']))==x['receipt_sha256']
for name in ['execution.json','verified_inputs.json']:
    for x in json.loads((o/name).read_text()):assert sha(Path(x['path']))==x['sha256'],x['path']
for phase in sorted(o.glob('scheduling_phase*')):
    for x in json.loads((phase/'execution.json').read_text()):
        p=Path(x['path']);archived=phase/p.name
        if archived.exists() and sha(archived)==x['sha256']:p=archived
        assert sha(p)==x['sha256'],str(p)
    for x in json.loads((phase/'preserved_results.json').read_text()):assert sha(Path(x['path']))==x['sha256']
x=json.loads((o/'analysis_execution.json').read_text());assert sha(Path(x['path']))==x['sha256']
if (o/'audit_alignment_execution.json').exists():
    for x in json.loads((o/'audit_alignment_execution.json').read_text()):assert sha(Path(x['path']))==x['sha256']
files=sorted([p for p in r.glob('*.md')]+[r/'protocol.json']+[p for p in (r/'src').glob('*') if p.is_file() and p.name!='remote.py']+[p for p in o.rglob('*') if p.is_file() and p.name!='all_files_manifest.json'])
manifest=[dict(path=p.relative_to(r).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files];mp=o/'all_files_manifest.json';mp.write_text(json.dumps(manifest,indent=2));files.append(mp)
ar=r/'results.tar.gz'
with tarfile.open(ar,'w:gz',compresslevel=3) as tf:
    for p in files:tf.add(p,arcname=p.relative_to(r).as_posix(),recursive=False)
info=dict(status='COMPLETE',sha256=sha(ar),bytes=ar.stat().st_size,files=len(files));(r/'result_manifest.json').write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)
