import os,sys,subprocess,time,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs';O.mkdir(exist_ok=True)
def status(phase,**k):(O/'status.json').write_text(json.dumps(dict(phase=phase,time=time.time(),**k)))
def start(script,args,gpu,name):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu%4),PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    f=(O/(name+'.log')).open('a');p=subprocess.Popen([sys.executable,'-B',str(R/'src'/script),*args],stdout=f,stderr=subprocess.STDOUT,env=env);return p,f,name
def wait(jobs):
    while any(p.poll() is None for p,_,_ in jobs):time.sleep(5)
    for p,f,name in jobs:
        f.close()
        if p.returncode:raise RuntimeError(name+' failed '+str(p.returncode))
def phase(name,script,args):
    status(name);jobs=[start(script,a,g,name+'_'+str(g)) for g,a in enumerate(args)];wait(jobs)
try:
    status('prepare');wait([start('setup.py',[],0,'prepare')])
    phase('smoke','smoke.py',[[]])
    # Each GPU proceeds to LEAD as soon as its source-training job is finished.
    status('meta_and_lead');jobs=[start('pipeline.py',['--shard',str(i)],i,'meta_and_lead_'+str(i)) for i in range(4)];wait(jobs)
    phase('nas_select','selection.py',[['nas','--shard',str(i)] for i in range(4)])
    phase('selection_seal','selection.py',[['seal']])
    phase('final_source','train.py',[['final','--shard',str(i),'--workers','8'] for i in range(8)])
    phase('target_adapt','run_target.py',[['target','--shard',str(i)] for i in range(4)])
    phase('weight_seal','run_target.py',[['seal']])
    phase('evaluate','run_target.py',[['evaluate','--shard',str(i)] for i in range(4)])
    rows=[r for i in range(4) for r in json.loads((O/f'scores_{i}.json').read_bytes())]
    assert len(rows)==2160;(O/'scores.json').write_text(json.dumps(rows));status('production_complete',rows=len(rows))
except Exception as e:status('failed',error=repr(e));raise
