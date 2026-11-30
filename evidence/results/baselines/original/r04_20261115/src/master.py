import sys,os,subprocess,time,json,tarfile,hashlib,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs';O.mkdir(exist_ok=True)
def status(phase,**kw):(O/'status.json').write_text(json.dumps(dict(phase=phase,time=time.time(),**kw),indent=2))
def run(mode,n):
    status(mode);jobs=[]
    for i in range(n):
        f=(O/f'{mode}_{i}.log').open('w');p=subprocess.Popen([sys.executable,'-B',str(R/'src/worker.py'),mode,'--shard',str(i)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i)),stdout=f,stderr=subprocess.STDOUT);jobs.append((p,f))
    codes=[]
    for p,f in jobs:codes.append(p.wait());f.close()
    if any(codes):raise RuntimeError((mode,codes))
try:
    for x in json.loads((R/'manifest.json').read_bytes()):assert hashlib.sha256((R/x['path']).read_bytes()).hexdigest()==x['sha256']
    for mode,n in [('smoke',1),('score',4),('select',1),('adapt',4),('evaluate',4)]:run(mode,n)
    rows=[r for i in range(4) for r in json.loads((O/f'scores_{i}.json').read_bytes())];assert len(rows)==2160
    (O/'scores.json').write_text(json.dumps(rows));status('package')
    with tarfile.open(R/'return.tar.gz','w:gz',compresslevel=1) as t:
        for p in O.rglob('*'):
            if p.is_file():t.add(p,arcname=p.relative_to(R).as_posix(),recursive=False)
    p=R/'return.tar.gz';status('complete',rows=len(rows),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
except BaseException:status('failed',error=traceback.format_exc());raise
