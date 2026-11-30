import os,sys,json,subprocess,time,hashlib,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs'
def write(n,x):(O/n).write_text(json.dumps(x,indent=2))
def phase(script,args):
    jobs=[]
    for j,arg in enumerate(args):
        f=(O/f'{script}_{j}.log').open('a');cmd=[sys.executable,'-B','src/'+script+'.py']+arg
        p=subprocess.Popen(cmd,cwd=R,env=os.environ|{'CUDA_VISIBLE_DEVICES':str(j%4),'PYTHONDONTWRITEBYTECODE':'1'},stdout=f,stderr=subprocess.STDOUT)
        jobs.append((p,f));write(f'{script}_launch_{j}.json',dict(pid=p.pid,command=cmd,gpu=j%4,time=time.time()))
    start=time.time()
    while any(p.poll() is None for p,_ in jobs):
        write('status.json',dict(phase=script,pids=[p.pid for p,_ in jobs],codes=[p.poll() for p,_ in jobs],elapsed=time.time()-start,time=time.time()))
        if time.time()-start>10800:raise RuntimeError('Phase exceeded 3-hour monitor boundary; child PIDs retained for inspection')
        time.sleep(10)
    for p,f in jobs:f.close()
    assert all(p.returncode==0 for p,_ in jobs),[(p.pid,p.returncode) for p,_ in jobs]
def main():
    files=[R/'protocol.json']+list((R/'src').glob('*.py'))
    write('execution_source_manifest.json',[dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])
    phase('checks',[[]])
    phase('build_cache',[['--worker',str(j)] for j in range(8)])
    phase('train',[['--shard',str(j)] for j in range(4)])
    phase('score',[['--shard',str(j)] for j in range(4)])
    write('status.json',dict(phase='SCORING_COMPLETE',time=time.time()))
if __name__=='__main__':
    try:main()
    except Exception:write('status.json',dict(phase='FAILED',error=traceback.format_exc(),time=time.time()));raise
