from common34 import *
import tarfile
files=[p for p in ROOT.rglob('*') if p.is_file() and p.name not in ('results.tar.gz','manifest.json') and '__pycache__' not in str(p) and not p.name.endswith('.tmp')]
write(ROOT/'manifest.json',[dict(relative=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size) for p in files])
with tarfile.open(ROOT/'results.tar.gz','w:gz',compresslevel=2) as tf:
    for p in files+[ROOT/'manifest.json']:tf.add(p,arcname=str(p.relative_to(ROOT)))
log('package_complete',archive=receipt(ROOT/'results.tar.gz'),files=len(files))
