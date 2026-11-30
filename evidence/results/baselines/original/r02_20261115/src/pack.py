"""Export read-only inputs; all model computation runs on the VM."""
import sys,json,tarfile,zipfile,hashlib,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[1];R1=R.parent/'20261115_R01_ReuseAware完整迁移';P=R/'payload'
O=R/'outputs';O.mkdir(exist_ok=True,parents=True);P.mkdir(exist_ok=True)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files=[]
for sub in ['specs','checkpoints']:
    for p in (R1/'outputs'/sub).rglob('*'):
        if p.is_file():files.append((p,Path('inputs')/p.relative_to(R1/'outputs')))
for stage in ['C','D']:
    for p in (R1/'outputs/prefixes'/stage).glob('*.bin'):files.append((p,Path('inputs/prefixes')/stage/p.name))
for p in (R1/'src/vendor').glob('*.py'):files.append((p,Path('src/vendor')/p.name))
src=Path('E:/MSA-DTI/work/algorithm-audit-20261115/code/template/metric')
text=(src/'metrics.py').read_text(encoding='utf-8')
start=text.index('def power_iteration(')
core='import numpy as np\nfrom scipy.stats import pearsonr\n'+text[start:]
(R/'src/template_core.py').write_text(core,encoding='utf-8')
files.append((src/'CKA.py',Path('src/CKA.py')))
files.append((src/'metrics.py',Path('inputs/author_template_metrics.py')))
for p in (R/'src').glob('*.py'):files.append((p,Path('src')/p.name))
source=json.loads(Path('E:/MSA-DTI/code/native/protocol/source_development.json').read_bytes())
with zipfile.ZipFile('E:/MSA-DTI/work/downloads/fastStorage.zip') as z:
    for m in source['machines']:
        if m['group']!='source':continue
        b=z.read(m['member']);assert hashlib.sha256(b).hexdigest()==m['member_sha256']
        p=P/'inputs/source_raw'/Path(m['member']).name;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b)
for p,rel in files:
    dst=P/rel;dst.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(p,dst)
manifest=[dict(path=p.relative_to(P).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in P.rglob('*') if p.is_file()]
(P/'manifest.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(R/'payload.tar.gz','w:gz',compresslevel=1) as t:
    for p in P.rglob('*'):
        if p.is_file():t.add(p,arcname=p.relative_to(P).as_posix(),recursive=False)
(O/'transfer_manifest.json').write_text(json.dumps(manifest,indent=2))
print('package bytes', (R/'payload.tar.gz').stat().st_size,'sha256',sha(R/'payload.tar.gz'))
