"""Run public release checks, with explicit commands, statuses, and environment records.

This is verification/replay with small live adaptation fixtures, not source retraining.
"""
from pathlib import Path
import argparse, importlib.metadata, json, os, platform, subprocess, sys, time
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--figure-python',type=Path,default=Path(sys.executable))
    ap.add_argument('--skip-figures',action='store_true')
    ap.add_argument('--azure-tasks',type=int,default=1)
    args=ap.parse_args()
    out=ROOT/'work/public_validation';out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(out/'mplconfig'))
    cmds=[
      ('screening_reference_regression',['code/tests/test_screening_reference.py']),
      ('selection_boundaries',['code/tests/test_selection_boundaries.py']),
      ('access_isolation',['code/tests/test_access_isolation.py']),
      ('azure_physical_split',['code/tests/test_v5_azure_access.py']),
      ('source_checkpoint_identity',['code/train.py','check-source','--weights-dir','code/data/checkpoints']),
      ('azure_split_identity',['code/prepare_azure_split.py','--check']),
      ('recommended_entry',['code/reproduce.py','verify' if args.skip_figures else 'all','--strict-verification','--verification-device','cpu','--verification-json',str(out/'verification_tiers.json'),'--figure-python',str(args.figure_python)]),
      ('azure_target_instantiation',['code/run_targets.py','--dataset','azure','--weights-dir','code/data/checkpoints','--source-mode','frozen','--device','cpu','--tasks',str(args.azure_tasks),'--output-dir',str(out/'azure_live')]),
    ]
    results=[]
    for name,parts in cmds:
        cmd=[sys.executable,'-B',*parts];start=time.monotonic()
        with (out/(name+'.log')).open('w',encoding='utf8') as f:
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=3600)
        row=dict(name=name,command=cmd,cwd=str(ROOT),exit_code=result.returncode,seconds=time.monotonic()-start,status='PASS' if result.returncode==0 else 'FAIL')
        results.append(row);(out/'RESULTS.json').write_text(json.dumps(results,indent=2),encoding='utf8');print(json.dumps(row),flush=True)
    packages={}
    for n in ['numpy','pandas','torch','scipy','matplotlib','PyMuPDF']:
        try:packages[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:packages[n]='not installed'
    (out/'ENVIRONMENT.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),packages=packages,figure_python=str(args.figure_python),mode='frozen replay + live verification/adaptation; no source retraining'),indent=2),encoding='utf8')
    return int(any(r['exit_code'] for r in results))
if __name__=='__main__':raise SystemExit(main())
