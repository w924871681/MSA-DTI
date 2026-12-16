"""Re-measure the documented Fig. S3 protocol on the freshly trained bank."""
from common import *
import platform,subprocess
import pandas as pd
DEST=OUT/'latency';DEST.mkdir(parents=True,exist_ok=True)

def device_context(label):
    command=['nvidia-smi','--query-gpu=index,name,driver_version,memory.used,utilization.gpu','--format=csv,noheader']
    result=subprocess.run(command,capture_output=True,text=True,timeout=30)
    write(DEST/(label+'.json'),dict(time=time.time(),command=command,returncode=result.returncode,
        stdout=result.stdout,stderr=result.stderr,exclusive_gpu_ownership_claimed=False))

def measure():
    assert DEV.type=='cuda';torch.set_num_threads(1);rows=[]
    device_context('device_context_before')
    hardware=dict(cpu=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.processor()),gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),python=platform.python_version(),system=platform.platform(),threads=1,warmup_calls=100,timed_blocks=5,calls_per_block=1000)
    write(DEST/'hardware.json',hardware)
    for kind in ('cpu','cuda'):
        device=torch.device(kind)
        for h in (1,4):
            for i in FROZEN['candidate_bank']:
                done=DEST/f'{kind}_H{h}_A{i}.json'
                if done.exists():rows.append(read(done)['summary']);continue
                source=source_path(h,i);obj=torch.load(source,map_location='cpu',weights_only=False);assert obj['source_only'] and obj['updates']==2000
                model=rt.build(i,h,obj['state_dict'],2904+101*h+i).to(device).eval();x=torch.zeros((1,96,25),device=device)
                def sync():
                    if kind=='cuda':torch.cuda.synchronize(device)
                elapsed=[]
                with rt.candidate_backend_context(rt.ARCH[i],device,'gru-native'),torch.no_grad():
                    for _ in range(100):model(x)
                    sync()
                    for block in range(5):
                        for call in range(1000):
                            sync();start=time.perf_counter_ns();model(x);sync();elapsed.append((time.perf_counter_ns()-start)/1e6)
                summary=dict(arch=i,H=h,device=kind,median_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)),calls=len(elapsed))
                write(done,dict(summary=summary,times_ms=elapsed,source_sha256=file_hash(source),hardware_sha256=file_hash(DEST/'hardware.json')));rows.append(summary);del model
                print('LATENCY',kind,h,i,summary['median_ms'],flush=True)
    assert len(rows)==76;pd.DataFrame(rows).to_csv(DEST/'latency.csv',index=False)
    device_context('device_context_after')
    write(DEST/'complete.json',dict(status='MEASURED',rows=76,hardware=hardware,latency_sha256=file_hash(DEST/'latency.csv'),historical_latency_equality_claimed=False,exclusive_gpu_ownership_claimed=False))

if __name__=='__main__':measure()
