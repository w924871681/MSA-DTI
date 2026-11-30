"""Post-seal component swaps only. No fitting, tuning, deployment, or new candidate."""
from bank34 import *
import pandas as pd

def run():
    assert read(OUT/'evaluation.json')['status']=='PASS_NUMERICAL';actual=pd.read_csv(OUT/'tables/all_task_metrics.csv');qm={(r['stage'],r['slug'],r['arch']):r['MSE'] for r in read(R30/'outputs/candidate_metrics.json')};norm=actual[['stage','slug','budget','normscale']].drop_duplicates();ns={(r.stage,r.slug,r.budget):r.normscale for r in norm.itertuples()};rowsout=[];params=[]
    for sh in range(4):
        rows=load_rows(sh,'C');q=quality_C(rows);m=BankModel(rows,q,list(range(20))).restore(OUT/'models'/f'sh{sh}'/(key(range(20))+'.npz'));new=read(OUT/f'final_{sh}.json')['specs']['JointPair'];old=read(R33/'outputs'/f'final_{sh}.json')['specs']['JointRelation'];params.append(dict(shard=sh,H=HK[sh][0],K=HK[sh][1],old_index=old['index'],new_index=new['index'],old_alpha=old['alpha'],new_alpha=new['alpha'],new_lambda=new['pair_lambda']))
        for stage in ('E','azure'):
            for row in load_rows(sh,stage):
                pred=m.all_slopes(row);base=np.tile(row['b'],(3,1));scores={
                    'old_old':base+old['alpha']*pred['kernel'][old['index']],
                    'old_new':base+new['alpha']*pred['kernel'][old['index']],
                    'new_old':base+old['alpha']*pred['kernel'][new['index']],
                    'new_new':base+new['alpha']*pred['kernel'][new['index']],
                    'blind_new':base+new['alpha']*pred['blind'][new['index']]}
                for method,sc in scores.items():
                    for bi,budget in enumerate(CAPS):
                        arch=choose(sc[bi],HK[sh][0],budget);quality=qm[stage,row['slug'],arch];rowsout.append(dict(stage=stage,slug=row['slug'],VM=str(row['VM']),H=HK[sh][0],K=HK[sh][1],budget=budget,method=method,arch=arch,MSE=quality,risk=quality/ns[stage,row['slug'],budget]))
    df=pd.DataFrame(rowsout);keys=['stage','slug','budget']
    for diagnostic,original in [('old_old','Legacy33Joint'),('new_new','JointPair')]:
        z=df[df.method==diagnostic].merge(actual[actual.method==original],on=keys,suffixes=('_d','_a'),validate='one_to_one');assert len(z)==720 and (z.arch_d==z.arch_a).all()
    summary=[]
    groups=[('ALL',df,actual)]+[(f'H{h}/K{k}',df[(df.H==h)&(df.K==k)],actual[(actual.H==h)&(actual.K==k)]) for h,k in HK]
    for label,g,a in groups:
        rr=g.groupby(['method','stage']).risk.mean().groupby('method').mean().to_dict();base=a[a.method=='Response'].groupby('stage').risk.mean().mean();total=rr['old_old']-rr['new_new'];amp=rr['old_old']-rr['old_new'];rel=rr['old_new']-rr['new_new'];rel_old=rr['old_old']-rr['new_old'];inter=total-amp-rel_old;condition=rr['blind_new']-rr['new_new']
        z=g[g.method=='new_new'].merge(g[g.method=='old_new'],on=keys,suffixes=('_new','_old'));changed=z[z.arch_new!=z.arch_old]
        summary.append(dict(setting=label,total_gain_common_response_pct=100*total/base,amplitude_at_old_relation_pct=100*amp/base,relation_at_new_amplitude_pct=100*rel/base,relation_at_old_amplitude_pct=100*rel_old/base,interaction_pct=100*inter/base,target_condition_at_fixed_new_parameters_pct=100*condition/base,weight_only_changed=len(changed),weight_only_better=int((changed.MSE_new<changed.MSE_old-1e-12).sum()),weight_only_worse=int((changed.MSE_new>changed.MSE_old+1e-12).sum())))
    df.to_csv(OUT/'tables/component_swap_decisions.csv',index=False);pd.DataFrame(summary).to_csv(OUT/'tables/component_swap_summary.csv',index=False);write(OUT/'component_attribution.json',dict(status='POST_SEAL_DIAGNOSTIC',params=params,summary=summary,limits='Frozen component swaps, no refit or selection. These are diagnostic interventions, not independently optimized competing methods. Cannot replace actual Full or acceptance. Comparisons of separately tuned JointPair and AmplitudeOnly alone do not isolate the weight path because their selected amplitudes can differ.'))
    from report34 import table
    text='''# R34固定参数的关系与幅度归因

研究问题：在部署约束和有限目标观测下，利用候选响应辨认适用的历史相对质量偏差，改善适配后的模型选择。

状态：封存后的诊断，不训练、不选参、不改变最终选型或验收。主体已包含独立重新选参的AmplitudeOnly与TargetBlindPair；本补充进一步区分它们与JointPair的差异是否由幅度而非权重造成。特别是两者最终关系相同但幅度不同的设置，不能把两完整流程的收益差直接叫作权重收益。

四条固定路径为：R33关系/R33幅度、R33关系/R34幅度、R34关系/R33幅度、R34关系/R34幅度。另在R34关系和幅度均固定时，将当前目标匹配条件替换为历史均值。全部使用同一冻结历史库和原始可行选择器。两个原始端点共1440次选择与封存结果完全一致。

所有百分比统一以对应响应风险作分母；total=amplitude_at_old_relation+relation_at_new_amplitude。另一路径的交互单列，不能选择更有利的分解当作唯一归因。

'''+table(pd.DataFrame(summary),list(summary[0]))+'\n参数：\n\n'+table(pd.DataFrame(params),list(params[0]))+'''\n这些诊断只解释已冻结输出。若固定新幅度后替换关系并未提高选择质量，就不能把总体改善全归为新关系。目标条件在某个已有关系下有用，也不等于R34重新估计关系带来了额外价值。\n'''
    (ROOT/'固定参数归因补充.md').write_text(text,encoding='utf-8');log('component_attribution_complete',summary=summary)

if __name__=='__main__':run()
