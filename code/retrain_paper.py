"""Public from-scratch paper-training entry. All new outputs are isolated under work/."""
from pathlib import Path
import argparse,os,sys,json,hashlib,subprocess,time
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'work/full_retraining';MOD='code/full_retraining/'

def inline(code):return ['-c',"import sys;sys.path.insert(0,'code/full_retraining');"+code]
def workers(module,*args,flag='--worker'):
    return [[MOD+module+'.py',*args,flag,str(i)] for i in range(4)]

def stages(raw,response_workers=4):
    return [
        ('prepare',[['code/train.py','prepare','--bitbrains',str(raw)]],True),
        ('source_models',workers('source_models'),False),
        ('source_verify',[[MOD+'source_models.py','--verify']],True),
        ('nas_prepare',[inline('import nas_runtime as n;n.prepare_raw();n.prepare()')],True),
        ('nas_meta',[[MOD+'nas_train.py',kind,'--h',str(h)] for kind,h in [('hmeta',1),('tnas',1),('hmeta',4),('tnas',4)]],False),
        ('nas_search',workers('nas_select','nas',flag='--shard'),False),
        ('nas_search_seal',[inline("import nas_runtime as n;rows=[];[rows.extend(n.read(p)['rows']) for p in sorted((n.O/'nas_cases').rglob('*.json'))];assert len(rows)==1440;n.b.seal(n.O/'nas_selections.json',rows)")],True),
        ('nas_final_source',workers('nas_train','final',flag='--shard'),False),
        ('screen_A',workers('screen','A','--workers','4'),False),
        ('screen_A_aggregate',[[MOD+'screen.py','A']],True),
        ('screen_B',workers('screen','B','--workers','4'),False),
        ('screen_B_aggregate',[[MOD+'screen.py','B']],True),
        ('responses',[[MOD+'responses.py','--worker',str(i),'--workers',str(response_workers)] for i in range(response_workers)],False),
        ('nested_calibration',workers('calibration',flag='--shard'),True),
        ('reuse_aware',[inline('import ra;ra.prepare_fresh();ra.prefetch();ra.source_specs();ra.train()')],False),
        ('pave_source',[inline('import pave;pave.source();pave.pave_source()')],False),
        ('selection',workers('select_core'),False),
        ('sensitivity_selection',workers('sensitivity',flag='--shard'),True),
        ('sensitivity_seal',[[MOD+'sensitivity.py','--seal']],True),
        ('core_prefix',workers('evaluate_core','prefix'),False),
        ('core_seal',[[MOD+'evaluate_core.py','seal']],True),
        ('core_future',workers('evaluate_core','future'),False),
        ('all_bank_future',workers('evaluate_all_bank'),False),
        ('pt57_source',[[MOD+'ptft.py','source']],False),
        ('pt_C_selection',workers('ptft','select'),False),
        ('pt_C_summary',[[MOD+'ptft.py','summarize']],True),
        ('lead_scores',workers('nas_select','lead',flag='--shard'),False),
        ('baseline_selection_seal',[[MOD+'nas_select.py','seal']],True),
        ('baseline_prefix',workers('evaluate_baselines','prefix'),False),
        ('baseline_seal',[[MOD+'evaluate_baselines.py','seal']],True),
        ('baseline_future',workers('evaluate_baselines','future'),False),
        ('routing_C_prefix',workers('routing_audit','prefix_C'),False),
        ('routing_reload',workers('routing_audit','reload'),False),
        ('routing_summary',[[MOD+'routing_audit.py','summary']],True),
        *[(f'diagnostic_{kind}_{phase}',([[MOD+'diagnostics.py',kind,phase]] if phase=='seal' else workers('diagnostics',kind,phase)),phase=='seal') for kind in ('B','A1','A2_A3_A4') for phase in ('prefix','seal','future')],
        ('timing',[[MOD+'timing.py']],False),
        ('latency',[[MOD+'latency.py']],False),
        ('aggregate',[[MOD+'aggregate.py']],True),
        ('compare_published',[[MOD+'compare_published.py']],True),
        ('figures',[[MOD+'render_fresh.py']],True),
        ('review_publication',[[MOD+'review_publication.py']],True),
        ('audit_complete',[[MOD+'audit_complete.py']],True),
    ]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bitbrains',type=Path,required=True);p.add_argument('--cublas-dir',type=Path,required=True);p.add_argument('--gpus',default='0,1,2,3');p.add_argument('--response-workers-per-gpu',type=int,choices=(1,2),default=2);p.add_argument('--resume',action='store_true');p.add_argument('--stage');p.add_argument('--list-stages',action='store_true');a=p.parse_args()
    gpus=a.gpus.split(',');assert gpus and all(g.strip().isdigit() for g in gpus)
    raw=a.bitbrains.resolve();plan=stages(raw,len(gpus)*a.response_workers_per_gpu)
    if a.list_stages:
        print('\n'.join(n for n,_,_ in plan));return
    if not raw.is_file():p.error('The original fastStorage.zip is required')
    libs=[a.cublas_dir.resolve()/n for n in ('libcublasLt.so.12','libcublas.so.12')]
    expected=['44a813aa2da08830f9083f81d0eb73f1ae4052a4d9b0b0de480a8f6cd9eb3078','4cc45526449a95d3985389785e985b7832460ea3db178bc9e9963be2111fbee8']
    for lib,digest in zip(libs,expected):
        if not lib.is_file():p.error('Install the documented nvidia-cublas-cu12==12.4.5.8 runtime first')
        with lib.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=digest:p.error('CUDA BLAS binary differs from the tested official wheel: '+str(lib))
    if OUT.exists() and any(OUT.iterdir()) and not a.resume:p.error('Existing outputs found. Use a clean package extraction or explicitly pass --resume.')
    OUT.mkdir(parents=True,exist_ok=True);logs=OUT/'run_logs';receipts=OUT/'run_receipts';logs.mkdir(exist_ok=True);receipts.mkdir(exist_ok=True)
    env=os.environ|{'MSADTI_RAW_BITBRAINS':str(raw),'PYTHONDONTWRITEBYTECODE':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','LD_PRELOAD':':'.join(map(str,libs)),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    if a.stage:
        plan=[x for x in plan if x[0]==a.stage]
        if not plan:p.error('Unknown stage')
    for name,commands,cpu in plan:
        complete=receipts/(name+'.json')
        if a.resume and complete.exists() and json.loads(complete.read_text())['status']=='PASS':continue
        start=time.time();runs=[];pending=list(enumerate(commands));active=[];limit=4 if cpu else len(gpus)*(a.response_workers_per_gpu if name=='responses' else 1)
        while pending or active:
            while pending and len(active)<limit:
                idx,cmd=pending.pop(0);args=[sys.executable,'-u','-B',*cmd];log=logs/f'{name}_{idx}.log';f=log.open('a')
                occupied={r['slot'] for r in active};slot=next(i for i in range(limit) if i not in occupied)
                e=env|({'MSADTI_DEVICE':'cpu'} if cpu else {'CUDA_VISIBLE_DEVICES':gpus[slot%len(gpus)],'MSADTI_DEVICE':'cuda'})
                proc=subprocess.Popen(args,cwd=ROOT,env=e,stdout=f,stderr=subprocess.STDOUT)
                active.append(dict(process=proc,stream=f,slot=slot,index=idx,command=args,started=time.time(),log=log.relative_to(ROOT).as_posix()))
            for r in list(active):
                code=r['process'].poll()
                if code is None:continue
                r['stream'].close();runs.append({k:r[k] for k in ('index','command','started','log')}|dict(returncode=code,ended=time.time()));active.remove(r)
            if any(r['returncode'] for r in runs):
                for r in active:r['process'].terminate()
                for r in active:r['process'].wait();r['stream'].close()
                pending=[];active=[]
            if pending or active:time.sleep(2)
        result=dict(stage=name,status='PASS' if len(runs)==len(commands) and all(r['returncode']==0 for r in runs) else 'FAIL',commands=runs,started=start,ended=time.time(),runtime_libraries=dict(zip(map(str,libs),expected)))
        complete.write_text(json.dumps(result,indent=2));print(name,result['status'],flush=True)
        if result['status']!='PASS':raise SystemExit('Stage failed; inspect '+str(complete))

if __name__=='__main__':main()
