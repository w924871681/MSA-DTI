"""Read saved results and diagnostics. No model training."""
import json,csv,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs';P=R.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def main():
    vm=P/'r01_20261115_0412'
    if vm.exists():
        roots={f'r{i:02d}':next(P.glob(f'r{i:02d}_*')) for i in [1,2,5,6,7,8,12]}
    else:
        roots={f'r{i:02d}':next(P.glob(f'202611*_R{i:02d}_*')) for i in [1,2,5,6,7,8,12]}
    new=pd.DataFrame([v for sh in range(4) for v in read(O/f'scores_{sh}.json')]);assert len(new)==10080
    old=[]
    # Later rounds supersede only the corresponding methods, not every older row.
    for key in ['r01','r02','r05','r06','r07']:
        p=roots[key]/'outputs/scores.json'
        if p.exists():
            q=pd.DataFrame(read(p));q['seed']=-1;q['source_round']=key;old.append(q)
    frozen=pd.concat(old,ignore_index=True);frozen=frozen.drop_duplicates(['method','stage','slug','budget'],keep='last')
    # Includes raw baseline rows for context, while mechanism comparison is separate.
    new['source_round']='r14';full=pd.concat([frozen,new],ignore_index=True);T=O/'tables';T.mkdir(exist_ok=True)
    full.to_csv(T/'all_task_scores.csv',index=False)
    # Same candidate + same frozen source + same U must yield the same old result.
    common=frozen[(frozen.source_round.isin(['r01','r02','r05']))]
    oldlookup={(r['stage'],r['slug'],r['arch']):r for r in common.to_dict('records')}
    overlap=0;overlap_error=0.
    for r in new.to_dict('records'):
        key=(r['stage'],r['slug'],r['arch'])
        if key in oldlookup:
            overlap+=1;overlap_error=max(overlap_error,max(abs(r[col]-oldlookup[key][col]) for col in ['MSE','MAE','Worst10']))
    assert overlap>0 and overlap_error<1e-8,(overlap,overlap_error)
    summary=[];cols=['MSE','MAE','Worst10'];byseed=[]
    for (method,s,stage,budget),g in full.groupby(['method','seed','stage','budget'],sort=False):
        if len(g)!=120:continue
        feasible=g['feasible'].fillna(True).astype(bool) if 'feasible' in g else pd.Series(True,index=g.index)
        row=dict(method=method,seed=int(s),stage=stage,budget=budget,tasks=len(g),feasible_tasks=int(feasible.sum()))
        if feasible.all():
            vv=g.groupby('VM')[cols].mean();row.update(vv.mean().to_dict());row['CVaR10']=float(g['MSE'].nlargest(12).mean())
        else:row.update({col:None for col in cols+['CVaR10']})
        byseed.append(row)
    bs=pd.DataFrame(byseed);bs.to_csv(T/'metrics_by_seed.csv',index=False)
    means=bs.groupby(['method','stage','budget'],sort=False)[cols+['CVaR10','feasible_tasks']].mean().reset_index();means.to_csv(T/'all_methods_metrics.csv',index=False)
    methods=['RA-direct','MSA-original','Target-static','NTK-fixed','Static-MLP','Scalar-response','Block-rank-only','Mechanism-A']
    means[means.method.isin(methods)].to_csv(T/'mechanism_comparison.csv',index=False)
    paired=[];v=full.groupby(['method','seed','stage','budget','VM'])[cols].mean().reset_index();v=v.groupby(['method','stage','budget','VM'])[cols].mean()
    rng=np.random.default_rng(20261116);boot=rng.integers(0,30,size=(10000,30))
    for method in ['Mechanism-A','Block-rank-only','Scalar-response']:
        for base in ['RA-direct','Target-static','NTK-fixed','Static-MLP','Scalar-response','Block-rank-only']:
            if method==base:continue
            for stage in ['E','azure']:
                for budget in ['tight','medium','loose']:
                    a=v.loc[(method,stage,budget)].sort_index();b=v.loc[(base,stage,budget)].sort_index();assert a.index.equals(b.index)
                    for col in cols:
                        d=(a[col]-b[col]).to_numpy();ci=np.quantile(d[boot].mean(1),[.025,.975]);idx=int(np.argmax(abs(d)))
                        paired.append(dict(method=method,reference=base,stage=stage,budget=budget,metric=col,difference=float(d.mean()),relative_percent=float(d.mean()/b[col].mean()*100),ci_low=float(ci[0]),ci_high=float(ci[1]),wins=int((d<0).sum()),losses=int((d>0).sum()),ties=int((d==0).sum()),leave_largest_effect_out=float(np.delete(d,idx).mean())))
    pd.DataFrame(paired).to_csv(T/'paired_VM.csv',index=False)
    raw=[v for sh in range(4) for v in read(O/f'raw_scores_{sh}.json')];mapping={}
    bank=read(roots['r01']/'outputs/config.json')['bank']
    for r in raw:mapping.setdefault((r['stage'],r['slug']),[]).append(r)
    def summarize_pairs(records,problem):
        out=[]
        for rec in records:
            good=int(rec['good']);bad=int(rec['bad']);stage=rec['stage'];slug=rec['slug']
            for r in mapping[stage,slug]:
                d=r['scores'][bank.index(bad)]-r['scores'][bank.index(good)]
                # New scores are risk units, so use scale-aware numeric tolerance.
                eps=1e-10+1e-6*max(abs(r['scores'][bank.index(bad)]),abs(r['scores'][bank.index(good)]))
                out.append(dict(problem=problem,stage=stage,slug=slug,method=r['method'],seed=r['seed'],good=good,bad=bad,margin=d,correct=int(d>eps),wrong=int(d< -eps),tie=int(abs(d)<=eps)))
        z=pd.DataFrame(out);z.to_csv(T/(problem+'_pairs.csv'),index=False)
        z.groupby(['stage','method','seed'])[['correct','wrong','tie']].sum().reset_index().to_csv(T/(problem+'_summary.csv'),index=False)
    oldpairs=pd.concat([pd.read_csv(roots['r12']/f'outputs/pairs_{sh}.csv') for sh in range(4)])
    gates=oldpairs[(oldpairs.baseline_wrong|oldpairs.baseline_tied)&oldpairs.removal_of_omission_restores_order]
    summarize_pairs(gates.to_dict('records'),'gate_witnesses')
    collisions=pd.read_csv(roots['r12']/'outputs/signature_collision_pairs.csv');collisions=collisions[collisions['mode']=='original_all']
    summarize_pairs(collisions.to_dict('records'),'hardbin_collisions')
    diag=pd.DataFrame([v for sh in range(4) for v in read(O/f'response_diagnostics_{sh}.json')]);diag.to_csv(T/'response_diagnostics.csv',index=False)
    diag['score_error']=abs(diag.predicted_score-diag.actual_post_q)
    dr=diag.groupby(['method','seed','stage'])[['response_mse','response_energy','score_error']].mean().reset_index();dr['response_error_over_zero_response']=dr.response_mse/dr.response_energy;dr.to_csv(T/'response_quality.csv',index=False)
    epochs=[v for sh in range(4) for v in read(O/f'training_{sh}.json')]
    pd.DataFrame([{k:v for k,v in x.items() if k!='trace'} for x in epochs]).to_csv(T/'checkpoints.csv',index=False)
    costs=[]
    for p in (O/'cache').rglob('*.json'):
        r=read(p);costs.append(dict(stage=r['stage'],H=r['H'],K=r['K'],slug=r['slug'],total_seconds=r['seconds'],jacobian_seconds=sum(x['jacobian_seconds'] for x in r['records']),adaptation_label_seconds=sum(x['adapt_seconds'] for x in r['records'])))
    pd.DataFrame(costs).to_csv(T/'preparation_costs.csv',index=False)
    pd.DataFrame([r for j in range(4) for r in read(O/f'benchmark_{j}.json')['summary']]).to_csv(T/'isolated_cost_benchmark.csv',index=False)
    # Pure-loop independent aggregate check, no DataFrame aggregation.
    error=0.
    for rr in bs[bs.method.isin(methods)].to_dict('records'):
        selected=[r for r in full.to_dict('records') if all(r[k]==rr[k] for k in ['method','seed','stage','budget'])]
        if not selected:continue
        for col in cols+['CVaR10']:
            expected=sum(sorted(r['MSE'] for r in selected)[-12:])/12 if col=='CVaR10' else sum(r[col] for r in selected)/120
            error=max(error,abs(expected-rr[col]))
    assert error<1e-12
    correction=read(O/'source_corrections/import_fix.json')
    assert hashlib.sha256((R/correction['backup']).read_bytes()).hexdigest()==correction['old_sha256']
    for mf in ['execution_source_manifest.json','evaluation_source_manifest.json']:
        for item in read(O/mf):
            expected=item['sha256']
            if mf=='execution_source_manifest.json' and item['path']==correction['path']:
                assert expected==correction['old_sha256'];expected=correction['new_sha256']
            assert hashlib.sha256((R/item['path']).read_bytes()).hexdigest()==expected,item['path']
    deps=read(O/'frozen_dependencies.json')['files']
    for item in deps:assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['sha256'],item['path']
    write(O/'summary_audit.json',dict(status='PASS',new_rows=len(new),aggregate_max_error=error,frozen_overlap_rows=overlap,frozen_overlap_max_error=overlap_error,frozen_dependency_count=len(deps),units='30 VMs per platform, four HK per VM; paired CI clusters VM',limits=['Previously exposed E/Azure, no independent confirmation','No E/Azure selection of hyperparameters','Single source-weight seed; three calibrator initializations only','Descriptive CIs across multiple comparisons, no corrected significance claim']))
if __name__=='__main__':main()
