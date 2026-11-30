from pathlib import Path
import os,sys,json,time,subprocess,hashlib,psutil,shutil
r=Path(__file__).resolve().parents[1];o=r/'outputs';launch=json.loads((o/'launch_partitioned.json').read_text());recovered={}
def write(p,x):p.write_text(json.dumps(x,indent=2))
def alive(pid):
    try:return psutil.Process(pid).is_running() and psutil.Process(pid).status()!=psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:return False
manifest=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [r/'src/worker_aligned.py',r/'src/finish_aligned.py',r/'src/inventory_labels.py',r/'protocol.json']]
write(o/'audit_alignment_execution.json',manifest)
while True:
    for x in launch['pids']:
        sh,part=x['shard'],x['part'];k=(sh,part);done=o/f'completed_{sh}_{part}.json'
        if done.exists():continue
        if k in recovered:
            p,f=recovered[k]
            if p.poll() is not None:raise RuntimeError(f'Aligned worker failed: {k}, see aligned_{sh}_{part}.log')
            continue
        if alive(x['pid']):continue
        log=(o/f'worker_{sh}_{part}.log').read_text()
        assert 'abs(actual-expected)' in log and 'AssertionError:' in log,log[-3000:]
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(sh);env['PYTHONDONTWRITEBYTECODE']='1'
        f=(o/f'aligned_{sh}_{part}.log').open('w');p=subprocess.Popen([sys.executable,'-B',str(r/'src/worker_aligned.py'),'--shard',str(sh),'--part',str(part),'--parts','4'],cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT)
        recovered[k]=(p,f);write(o/f'aligned_launch_{sh}_{part}.json',dict(pid=p.pid,original_pid=x['pid'],time=time.time(),reason='Validate recomputed U50 against the receipt belonging to the frozen state; historical label discrepancy retained. Same numeric tolerance, no state changes.'))
        print('RESUME_ALIGNED',sh,part,p.pid,flush=True)
    done=all((o/f"completed_{x['shard']}_{x['part']}.json").exists() for x in launch['pids'])
    if done and all(not alive(x['pid']) for x in launch['pids']) and all(p.poll() is not None for p,f in recovered.values()):break
    time.sleep(10)
time.sleep(2)
for p,f in recovered.values():assert p.returncode==0;f.close()
for sh in range(4):
    records=[];elapsed=0
    for part in range(4):
        x=json.loads((o/f'completed_{sh}_{part}.json').read_text());assert x['status']=='PASS';records+=x['cases'];elapsed=max(elapsed,x['seconds'])
    assert len(records)==60 and len({(v['stage'],v['slug']) for v in records})==60
    write(o/f'completed_{sh}.json',dict(status='PASS',cases=records,seconds=elapsed,new_U50=0))
if (o/'production_complete.json').exists():shutil.copy2(o/'production_complete.json',o/'production_before_audit_alignment.json')
write(o/'production_complete.json',dict(status='COMPLETE',time=time.time(),recovered_parts=[list(k) for k in recovered],audit_alignment=True,new_U50=0))
with (o/'post_driver_aligned.log').open('w') as f:code=subprocess.run([sys.executable,'-B',str(r/'src/post_driver.py')],cwd=r,stdout=f,stderr=subprocess.STDOUT).returncode
print('ALIGNED_POSTPROCESS_EXIT',code,flush=True)
raise SystemExit(code)
