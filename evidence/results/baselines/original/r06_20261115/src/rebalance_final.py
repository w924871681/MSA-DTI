"""Increase concurrency only at completed-model boundaries; preserve results."""
import os,sys,time,json,signal,subprocess,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs';D=O/'source_concurrency_change';setup=json.loads((D/'setup.json').read_bytes())
def write(p,x):p.write_text(json.dumps(x,indent=2))
def last(shard):
    p=O/f'hmeta_prefinal_{shard}.log'
    for line in reversed(p.read_text(errors='replace').splitlines()):
        try:a=json.loads(line)
        except Exception:continue
        if a.get('event')=='final_meta':return a
    return None
def alive(pid):
    if pid is None:return False
    try:return bool(Path(f'/proc/{pid}/cmdline').read_bytes())
    except OSError:return False
jobs=[];events=[];waiting=list(setup['workers'])
write(O/'prefetch_status.json',dict(status='RUNNING',operation='Increase independent-model concurrency at completed checkpoints'))
try:
    while waiting:
        for item in waiting[:]:
            shard=item['shard'];a=last(shard);initial=item['last'];pid=item['pid'];living=alive(pid)
            ready=not living
            if not living:
                p=O/f'hmeta_prefinal_{shard}.log'
                assert not any('Traceback' in l for l in p.read_text(errors='replace').splitlines()[-15:]),p
            elif a and a['step']==400:
                fresh=initial is None or a['H']!=initial['H'] or a['arch']!=initial['arch'] or initial['step']!=400
                ready=fresh and (O/'final_source'/f"H{a['H']}_A{a['arch']}.json").exists()
            if not ready:continue
            if living:
                try:os.kill(pid,signal.SIGTERM)
                except ProcessLookupError:pass
                while alive(pid):time.sleep(.1)
            events.append(dict(shard=shard,previous_pid=pid,completed_boundary=a,time=time.time()))
            for newshard in [shard,shard+4]:
                env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(shard),PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                f=(O/f'hmeta_prefinal8_{newshard}.log').open('a')
                p=subprocess.Popen([sys.executable,'-B',str(R/'src/train.py'),'prefinal','--shard',str(newshard),'--workers','8'],stdout=f,stderr=subprocess.STDOUT,env=env);jobs.append((p,f,newshard))
            waiting.remove(item);write(D/'completed_boundary_events.json',events)
        time.sleep(1)
    for p,f,shard in jobs:p.wait();f.close();assert p.returncode==0,(shard,p.returncode)
    wanted={(r['H'],r['arch']) for r in json.loads((O/'hmeta_prefetch_selections.json').read_bytes())}
    assert all(json.loads((O/'final_source'/f'H{h}_A{i}.json').read_bytes())['steps']==400 for h,i in wanted)
    for old in setup['completed']:
        assert hashlib.sha256((R/old['path']).read_bytes()).hexdigest()==old['sha256']
    write(O/'prefetch_status.json',dict(status='COMPLETE',selections=720,source_pairs=len(wanted),workers=8))
except Exception as e:
    write(O/'prefetch_status.json',dict(status='FAILED',error=repr(e)));raise
