"""Local file-byte verification only; no scientific computation."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()

manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
errors = []
for row in manifest:
    path = (ROOT / row['relative']).resolve()
    assert path.is_relative_to(ROOT)
    if not path.is_file():
        errors.append({'path': row['relative'], 'error': 'missing'})
    elif path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
        errors.append({'path': row['relative'], 'error': 'byte_mismatch'})
archive = ROOT / 'vm_results.tar.gz'
result = dict(status='PASS' if not errors else 'FAIL', verified_files=len(manifest),
              errors=errors, archive_sha256=digest(archive), archive_bytes=archive.stat().st_size,
              scope='Local delivery hashes only; all numerical work ran on VM.')
(ROOT / 'local_delivery_verification.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False))
assert not errors
