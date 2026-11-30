"""Package verified R24 diagnostics. No deletion and no algorithm acceptance."""
from pathlib import Path
import hashlib, json, tarfile, time

r = Path(__file__).resolve().parents[1]
o = r / 'outputs'
assert json.loads((o / 'audit.json').read_text())['status'] == 'PASS'
assert json.loads((o / 'complete.json').read_text())['status'] == 'COMPLETE'
assert json.loads((o / 'summary_audit.json').read_text())['status'] == 'PASS'
excluded = {'delivery_files.json', 'r24_manifest.json'}
files = [p for folder in ['src', 'outputs'] for p in (r / folder).rglob('*')
         if p.is_file() and '__pycache__' not in p.parts
         and p.name not in excluded and not p.name.startswith('transfer_receipt')]
files += [p for pattern in ['*.md', '*.json'] for p in r.glob(pattern)
          if p.name not in excluded]
files = sorted(set(files))
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
manifest = [dict(path=p.relative_to(r).as_posix(), bytes=p.stat().st_size,
                 sha256=digest(p)) for p in files]
(o / 'delivery_files.json').write_text(json.dumps(manifest, indent=2,
                                                ensure_ascii=False))
files.append(o / 'delivery_files.json')
archive = r / 'r24_complete.tar.gz'
with tarfile.open(archive, 'w:gz', compresslevel=3) as tf:
    for p in files:
        tf.add(p, arcname=p.relative_to(r).as_posix(), recursive=False)
receipt = dict(archive=archive.name, files=len(files), bytes=archive.stat().st_size,
               sha256=digest(archive), time=time.time(),
               status='DIAGNOSIS_COMPLETE', new_algorithm_accepted=False)
(r / 'r24_manifest.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt), flush=True)
