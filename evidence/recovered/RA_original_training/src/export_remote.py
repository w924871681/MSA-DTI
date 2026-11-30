"""Package frozen inputs and checkpoints; no fitting or outcome scoring locally."""
import sys,json,shutil,tarfile,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1];P=R/'remote_payload';P.mkdir(exist_ok=True)
CODE=Path('E:/MSA-DTI/code');sys.path.insert(0,str(CODE))
from inputs import cases,carrier,digest,file_hash
RAW=CODE.parent/'work/downloads/fastStorage.zip'
shutil.copytree(CODE,P/'code',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
(P/'src').mkdir(exist_ok=True)
shutil.copy2(R/'src/remote_worker.py',P/'src/remote_worker.py')
out=P/'outputs';out.mkdir(exist_ok=True)
for name in ['config.json','historical_experience.json','provisional_selections.json','provisional_selections.sha256.json']:
    shutil.copy2(R/'outputs'/name,out/name)
for name in ['weights','adapted']:
    shutil.copytree(R/'outputs'/name,out/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*_validation.npy','*.tmp'))
for stage in ['E','azure']:
    shutil.copytree(R/'outputs/prefixes'/stage,out/'prefixes'/stage,dirs_exist_ok=True)
    for c in cases(stage):
        raw=carrier(stage,c,RAW);assert digest(raw)==c['future_hash']
        p=out/'future_carriers'/stage/(c['slug']+'.bin');p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(raw)
transfer=dict(local_root=R.as_posix(),purpose='resume remaining adaptation and all evaluation on VM; no selector or settings changed',
    future_data='Opaque carrier export only; no truth extraction or outcome scoring until global final selection seal',
    checkpoint_count=len(list((out/'adapted').rglob('*.json'))))
(P/'transfer.json').write_text(json.dumps(transfer,indent=2),encoding='utf-8')
bundle=R/'remote_payload.tar.gz'
with tarfile.open(bundle,'w:gz',compresslevel=1) as t:
    for p in P.rglob('*'):
        if p.is_file():t.add(p,arcname=p.relative_to(P).as_posix(),recursive=False)
(R/'outputs/remote_transfer.json').write_text(json.dumps(transfer|dict(bundle_sha256=file_hash(bundle),bundle_bytes=bundle.stat().st_size),indent=2),encoding='utf-8')
print('Bundle bytes',bundle.stat().st_size,'checkpoints',transfer['checkpoint_count'],flush=True)
