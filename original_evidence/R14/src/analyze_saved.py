"""Local post-run aggregation only. Reads audited records; runs no models."""
import json,math,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs';T=O/'tables'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def main():
    raw=pd.DataFrame([r for j in range(4) for r in read(O/f'scores_{j}.json')])
    saved=pd.read_csv(T/'metrics_by_seed.csv',float_precision='round_trip')
    err=0.
    for key,g in raw.groupby(['method','seed','stage','budget']):
        s=saved[(saved.method==key[0])&(saved.seed==key[1])&(saved.stage==key[2])&(saved.budget==key[3])].iloc[0]
        for col in ['MSE','MAE','Worst10','CVaR10']:
            v=math.fsum(g.MSE.nlargest(12))/12 if col=='CVaR10' else math.fsum(g[col])/120
            err=max(err,abs(v-s[col]))
    assert err<1e-12
    pairs=raw[raw.method=='Mechanism-A'].merge(raw[raw.method=='NTK-fixed'],on=['stage','slug','budget'],suffixes=('','_base'))
    changes=[]
    for (stage,budget),g in pairs.groupby(['stage','budget']):
        same=0;taildiff=0.
        for s,q in g.groupby('seed'):
            tail=q.nlargest(12,'MSE_base');same+=int((tail.arch==tail.arch_base).sum());taildiff=max(taildiff,float(abs(tail.MSE-tail.MSE_base).max()))
        changes.append(dict(stage=stage,budget=budget,decisions=len(g),changed=int((g.arch!=g.arch_base).sum()),old_tail_decisions=36,old_tail_same_choice=same,old_tail_max_MSE_change=taildiff))
    pd.DataFrame(changes).to_csv(T/'selection_changes_vs_fixed.csv',index=False)
    dd=pd.DataFrame([r for j in range(4) for r in read(O/f'response_diagnostics_{j}.json')]);dd=dd[dd.stage=='D']
    arch=dd.groupby(['arch','method']).response_mse.mean().unstack();arch['reduction']=arch['NTK-fixed']-arch['Mechanism-A']
    choices=pd.read_csv(T/'dev_selected_risk.csv')
    for method in ['NTK-fixed','Mechanism-A']:
        q=choices[(choices.stage=='D')&(choices.budget=='loose')&(choices.method==method)]
        counts=q.groupby('arch').size()/q.seed.nunique();arch[method+'_D_top1_count_per_seed']=counts.reindex(arch.index).fillna(0)
    arch.sort_values('reduction',ascending=False).to_csv(T/'response_gain_by_arch.csv')
    # Remove false win/loss counts caused by averaging identical results in a
    # different floating-point order. Keep original VM CSV and its CIs intact.
    full=pd.read_csv(T/'all_task_scores.csv',float_precision='round_trip')
    old=pd.read_csv(T/'paired_VM.csv',float_precision='round_trip');corrected=[];count_changes=0
    lookup={k:g for k,g in full.groupby(['method','stage','budget','VM','slug'])}
    vm_lists={k:list(g.VM.unique()) for k,g in full.groupby(['stage','budget'])}
    for r in old.to_dict('records'):
        method,ref,stage,budget,col=r['method'],r['reference'],r['stage'],r['budget'],r['metric'];values=[];tol=[]
        for vm in vm_lists[stage,budget]:
            slugs=full[(full.method==method)&(full.stage==stage)&(full.budget==budget)&(full.VM==vm)].slug.unique();per_task=[];scale=[]
            assert len(slugs)==4
            for slug in slugs:
                aa=lookup[method,stage,budget,vm,slug][col].to_numpy();bb=lookup[ref,stage,budget,vm,slug][col].to_numpy()
                per_task.append(math.fsum(float(a-b) for a in aa for b in bb)/(len(aa)*len(bb)))
                scale.extend(abs(float(v)) for v in [*aa,*bb])
            values.append(math.fsum(per_task)/4);tol.append(64*np.finfo(float).eps*max([1e-12,*scale]))
        v=np.array(values);eps=np.array(tol);assert abs(v.mean()-r['difference'])<1e-12
        wins=int((v< -eps).sum());losses=int((v>eps).sum());ties=len(v)-wins-losses
        count_changes+=int((wins,losses,ties)!=(r['wins'],r['losses'],r['ties']))
        r.update(wins=wins,losses=losses,ties=ties,numerical_tolerance='64 float64 eps times maximum paired error scale per VM; differences computed before averaging')
        corrected.append(r)
    pd.DataFrame(corrected).to_csv(T/'paired_VM_numerical_ties.csv',index=False)
    sources=[O/f'scores_{j}.json' for j in range(4)]+[T/'all_task_scores.csv',T/'metrics_by_seed.csv',T/'paired_VM.csv',T/'dev_selected_risk.csv']
    audit=dict(status='PASS',aggregate_max_error=err,tail_choice_records=216,tail_all_unchanged=all(x['old_tail_same_choice']==36 and x['old_tail_max_MSE_change']==0 for x in changes),paired_rows_with_roundoff_count_changes=count_changes,paired_CIs_and_metric_values_unchanged=True,D_response_gain_A13_share=float(arch.loc[13,'reduction']/arch.reduction.sum()),sources=[dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources])
    (O/'local_saved_result_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(audit,ensure_ascii=False))
if __name__=='__main__':main()
