import os,sys,subprocess,json,time,tarfile,hashlib,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs';O.mkdir(exist_ok=True);W=R/'src/worker.py'
def status(phase,**kw):(O/'status.json').write_text(json.dumps(dict(phase=phase,time=time.time(),**kw),indent=2))
def run(mode,parallel=False):
    status(mode);jobs=[]
    for i in range(4 if parallel else 1):
        fp=(O/f'{mode}_{i}.log').open('w');pr=subprocess.Popen([sys.executable,'-B',str(W),mode,'--shard',str(i)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i)),stdout=fp,stderr=subprocess.STDOUT);jobs.append((pr,fp))
    codes=[]
    for pr,fp in jobs:codes.append(pr.wait());fp.close()
    if any(codes):raise RuntimeError((mode,codes))
try:
    resume=len(sys.argv)>1 and sys.argv[1]=='resume'
    for item in json.loads((R/'manifest.json').read_bytes()):
        if resume and item['path'] in ['src/worker.py','src/master.py']:continue
        with (R/item['path']).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==item['sha256']
    if not resume:run('source');run('train',True);run('pave_source')
    (O/'executed_code').mkdir(exist_ok=True)
    for p in (R/'src').glob('*.py'):(O/'executed_code'/p.name).write_bytes(p.read_bytes())
    run('score',True);run('select');run('adapt',True);run('evaluate',True)
    scores=[r for i in range(4) for r in json.loads((O/f'scores_{i}.json').read_bytes())];(O/'scores.json').write_text(json.dumps(scores))
    status('package');package=R/'return.tar.gz'
    with tarfile.open(package,'w:gz',compresslevel=1) as t:
        for p in O.rglob('*'):
            if p.is_file() and not p.name.startswith('source_full_'):t.add(p,arcname=p.relative_to(R).as_posix(),recursive=False)
    with package.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    status('complete',rows=len(scores),sha256=sha,bytes=package.stat().st_size)
except BaseException:status('failed',error=traceback.format_exc());raise
