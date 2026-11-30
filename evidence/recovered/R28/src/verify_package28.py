from ctx28 import *
import tarfile,pandas as pd


def run():
    assert read(OUT/'summary_status.json')['status']=='PASS'
    assert read(OUT/'mode_status.json')['status']=='PASS'
    assert read(OUT/'trajectory_status.json')['status']=='PASS'
    for name in ['metrics_summary.json','attainability_bounds.json','calibration_crossing_case.json','report_facts.json']:
        assert read(OUT/name)['status']=='PASS'
    checks=[];sources={}
    for manifest in ['production_execution.json','training_execution.json','analysis_execution.json','final_analysis_execution.json','mode_execution.json','trajectory_execution.json','recovery_execution.json']:
        for x in read(OUT/manifest):assert sha(x['path'])==x['sha256'];sources[x['path']]=x['sha256']
    for sh in range(4):
        for typ in ['cache_audit','learning_audit','diagnosis','teacher','mode','trajectory']:
            x=read(OUT/f'{typ}_{sh}.json');assert x['status']=='PASS';checks.append(dict(check=typ,shard=sh,status='PASS'))
        for x in read(OUT/f'cache_audit_{sh}.json')['sources']:
            if x['path'] in sources:assert sources[x['path']]==x['sha256']
            sources[x['path']]=x['sha256']
    for p,h in sources.items():assert sha(p)==h,p
    # Independently recompute four metric tables directly from sealed per-task rows.
    df=pd.read_csv(OUT/'tables/all_task_metrics.csv');original=pd.read_csv(OUT/'tables/platform_metrics.csv');errs=[]
    for _,ref in original.iterrows():
        g=df[(df.variant==ref.variant)&(df.stage==ref.stage)];assert len(g)==1080
        independent={k:float(g[k].sum()/len(g)) for k in ['MSE','MAE','Worst10']}
        tails=[]
        for seed in [0,1,2]:
            for b in CAPS:
                vals=sorted(g[(g.seed==seed)&(g.budget==b)].MSE.tolist(),reverse=True);assert len(vals)==120;tails.append(sum(vals[:12])/12)
        independent['CVaR10']=sum(tails)/len(tails);err=max(abs(independent[k]-ref[k]) for k in independent);assert err<1e-10;errs.append(err)
    modes=pd.concat([pd.read_csv(OUT/'tables'/f'mode_choices_{sh}.csv') for sh in range(4)]);modes.to_csv(OUT/'tables/all_mode_choices.csv',index=False)
    mode_summary=[]
    for (stage,method),g in modes.groupby(['stage','method']):
        ch=g[g.train_arch!=g.eval_arch];mode_summary.append(dict(stage=stage,method=method,train_MSE=float(g.train_quality.mean()),eval_MSE=float(g.eval_quality.mean()),changed=len(ch),eval_better=int((ch.eval_quality<ch.train_quality).sum()),eval_worse=int((ch.eval_quality>ch.train_quality).sum())))
    write(OUT/'mode_summary.json',mode_summary)
    write(OUT/'final_audit.json',dict(status='PASS',checks=checks,immutable_sources=len(sources),metric_table_max_error=max(errs),candidate_tasks=7600,target_objects=60,target_tasks=240,baseline_and_U50_unchanged=True,original_ranking_loss_unchanged=True,main_targets_sealed_before_assessment=True,no_R29=True,independent_confirmation=False))
    write(OUT/'source_manifest.json',[dict(path=p,sha256=h) for p,h in sorted(sources.items())])
    files=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or p.name in ['results.tar.gz','result_manifest.json','files_manifest.json','packaging.log'] or '__pycache__' in p.parts:continue
        files.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size))
    write(ROOT/'files_manifest.json',files)
    arc=ROOT/'results.tar.gz'
    with tarfile.open(arc,'w:gz',compresslevel=3) as t:
        for x in files:t.add(ROOT/x['path'],arcname=x['path'])
        t.add(ROOT/'files_manifest.json',arcname='files_manifest.json')
    write(ROOT/'result_manifest.json',dict(status='PASS',file='results.tar.gz',sha256=sha(arc),bytes=arc.stat().st_size,files=len(files),new_actual_U50=0));print('R28_PACKAGE_PASS',flush=True)

if __name__=='__main__':run()
