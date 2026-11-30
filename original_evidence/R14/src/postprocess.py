import sys,time,json,hashlib,tarfile
from pathlib import Path
from master import phase,write
R=Path(__file__).resolve().parents[1];O=R/'outputs'
def main():
    assert json.loads((O/'status.json').read_text())['phase']=='SCORING_COMPLETE'
    write('evaluation_source_manifest.json',[dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (R/'src').glob('*.py')])
    phase('evaluate',[['--seal']]);phase('evaluate',[['--shard',str(j)] for j in range(4)])
    phase('audit',[['--shard',str(j)] for j in range(4)])
    phase('diagnose',[[]]);phase('benchmark',[['--shard',str(j)] for j in range(4)]);phase('summarize',[[]])
    write('status.json',dict(phase='COMPLETE',time=time.time()))
    # Compact result package excludes reproducible large kernel cache and old inputs.
    dest=R/'results.tar.gz'
    with tarfile.open(dest,'w:gz') as tf:
        for p in O.rglob('*'):
            if p.is_file() and p.relative_to(O).parts[0] not in ['cache','adapted','predictions']:
                tf.add(p,arcname=p.relative_to(R).as_posix())
        for p in (O/'cache').rglob('*.json'):tf.add(p,arcname=p.relative_to(R).as_posix())
    (R/'result_manifest.json').write_text(json.dumps(dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),bytes=dest.stat().st_size,scope='compact reports, receipts, checkpoints; kernel cache and new predictions retained on VM'),indent=2))
    # Separate raw-evidence archive so the reports can be transferred first.
    dest=R/'evidence.tar.gz'
    with tarfile.open(dest,'w:gz',compresslevel=1) as tf:
        for name in ['cache','adapted','predictions']:
            folder=O/name
            if folder.exists():tf.add(folder,arcname=folder.relative_to(R).as_posix())
        tf.add(R/'src',arcname='src');tf.add(R/'protocol.json',arcname='protocol.json')
    (R/'evidence_manifest.json').write_text(json.dumps(dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),bytes=dest.stat().st_size,scope='all new raw kernel caches, newly needed adapted weights and predictions, executed source and frozen protocol; old baseline inputs referenced by hashes'),indent=2))
if __name__=='__main__':main()
