from pathlib import Path
import sys,os,json,time,hashlib,subprocess
r=Path(__file__).resolve().parents[1];o=r/'outputs'
assert json.loads((o/'preflight.json').read_text())['status']=='PASS'
files=[r/'protocol.json',r/'README.md']+list((r/'src').glob('*.py'))
(o/'production_execution.json').write_text(json.dumps([dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],indent=2))
procs=[]
for sh in range(4):
    for part in range(4):
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(sh);env['PYTHONDONTWRITEBYTECODE']='1'
        f=(o/f'produce_{sh}_{part}.log').open('w');p=subprocess.Popen([sys.executable,'-B',str(r/'src/produce28.py'),'--shard',str(sh),'--part',str(part),'--parts','4'],cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT)
        procs.append((sh,part,p,f))
(o/'production_launch.json').write_text(json.dumps(dict(start=time.time(),workers=[dict(shard=s,part=t,pid=p.pid) for s,t,p,f in procs]),indent=2))
codes=[]
for sh,part,p,f in procs:
    code=p.wait();f.close();codes.append(dict(shard=sh,part=part,exit_code=code))
good=all(x['exit_code']==0 for x in codes)
(o/'production_status.json').write_text(json.dumps(dict(status='COMPLETE' if good else 'FAILED',workers=codes,time=time.time()),indent=2));print(json.dumps(codes),flush=True)

