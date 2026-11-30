"""Schedule independent H-Meta-NAS work across four GPUs, without new settings."""
import os,sys,time,json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs'
def launch(file,args,g,name):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(g),PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    f=(O/(name+'.log')).open('a');p=subprocess.Popen([sys.executable,'-B',str(R/'src'/file),*args],stdout=f,stderr=subprocess.STDOUT,env=env);return p,f
def wait(jobs):
    for p,f in jobs:
        p.wait();f.close();assert p.returncode==0
try:
    while len(list((O/'lead_cases').rglob('*.json')))<320:time.sleep(10)
    wait([launch('prefetch_hmeta.py',['--shard',str(i)],i,f'hmeta_prefetch_{i}') for i in range(4)])
    rows=[r for p in sorted((O/'hmeta_prefetch').rglob('*.json')) for r in json.loads(p.read_bytes())['rows']];assert len(rows)==720
    (O/'hmeta_prefetch_selections.json').write_text(json.dumps(rows))
    wait([launch('train.py',['prefinal','--shard',str(i)],i,f'hmeta_prefinal_{i}') for i in range(4)])
    (O/'prefetch_status.json').write_text(json.dumps(dict(status='COMPLETE',selections=720)))
except Exception as e:
    (O/'prefetch_status.json').write_text(json.dumps(dict(status='FAILED',error=repr(e))));raise
