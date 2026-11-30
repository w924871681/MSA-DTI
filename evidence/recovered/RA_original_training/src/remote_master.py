"""Run R01 remaining stages on four GPUs and package results."""
import os,sys,json,subprocess,tarfile,traceback,time,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs';W=R/'src/remote_worker.py'
def status(phase,**kw):(O/'remote_status.json').write_text(json.dumps(dict(phase=phase,time=time.time(),**kw),indent=2))
def single(mode):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0')
    subprocess.run([sys.executable,'-B',str(W),mode],env=env,check=True)
def parallel(mode):
    jobs=[]
    for i in range(4):
        fp=(O/f'{mode}_gpu{i}.log').open('w')
        jobs.append((subprocess.Popen([sys.executable,'-B',str(W),mode,'--shard',str(i)],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i)),stdout=fp,stderr=subprocess.STDOUT),fp))
    codes=[]
    for p,fp in jobs:codes.append(p.wait());fp.close()
    if any(codes):raise RuntimeError((mode,codes))
try:
    status('smoke');single('smoke')
    status('adapt');parallel('adapt');single('finalize')
    status('evaluate');parallel('evaluate');single('merge')
    status('package')
    package=R/'return_results.tar.gz';paths=[]
    for p in O.rglob('*'):
        if not p.is_file():continue
        rel=p.relative_to(O)
        if rel.parts[0] in ['predictions','remote_logs']:paths.append(p)
        elif rel.parts[0]=='adapted' and p.suffix=='.json':
            rec=json.loads(p.read_bytes())
            if rec.get('execution')=='vm1':
                paths.extend([p,p.with_suffix('.pt'),p.with_name(p.stem+'_validation.npy')])
        elif len(rel.parts)==1 and p.suffix in ['.json','.log'] and p.name not in ['config.json','historical_experience.json','provisional_selections.json','provisional_selections.sha256.json']:
            paths.append(p)
    with tarfile.open(package,'w:gz',compresslevel=1) as t:
        for p in sorted(set(paths)):t.add(p,arcname=p.relative_to(R).as_posix(),recursive=False)
    with package.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    status('complete',package_sha256=sha,package_bytes=package.stat().st_size,files=len(set(paths)))
except BaseException:
    status('failed',error=traceback.format_exc());raise
