"""Reuse the accepted R06/R07 tables, preserving native and control scopes."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from export_tables import table
R=Path(__file__).resolve().parents[1];O=R/'outputs';T=O/'tables'
BASE=R.parent/'20261115_R06_迁移核心修正/outputs/tables'
main_order=['PT-FT','MeDeT-native-MAML','T-NAS-style','H-Meta-NAS-shared','IBFS-style','RA-direct','PAVE-formula','TEMPLATE-paper-ext','LEAD-full-NTK','ITM-style-500','MSA-original','Full-validation','Mechanism-A']
controls=['Reference','Source-prior','Zero-step-validation','Full-validation','RA-direct','PAVE-formula','TEMPLATE-paper-ext','LEAD-full-NTK','ITM-style-500','IBFS-style','MSA-original']
ablation=['MSA-original','RA-direct','Raw-MMD','RA-bandwidth','RA-completebins','RA-complete-trained','Joint-MMD','RA-guard','RA-complete-trained+guard','TEMPLATE-paper-ext','TEMPLATE-code-ext','ITM-style','ITM-style-500','Scratch50','Zero-shot NAS','Zero-shot NAS+FT']
new_order=['Target-static','NTK-fixed','Static-MLP','Scalar-response','Block-rank-only','Mechanism-A']

def summarize(df):
    rows=[]
    for (method,seed,stage,budget),g in df.groupby(['method','seed','stage','budget']):
        assert len(g)==120 and g.VM.nunique()==30
        row=dict(method=method,seed=seed,stage=stage,budget=budget,feasible_tasks=int(g.feasible.sum()))
        for col in ['MSE','MAE','Worst10']:row[col]=g[col].mean() if g.feasible.all() else np.nan
        row['CVaR10']=g.MSE.nlargest(12).mean() if g.feasible.all() else np.nan;rows.append(row)
    return pd.DataFrame(rows).groupby(['method','stage','budget'])[['MSE','MAE','Worst10','CVaR10','feasible_tasks']].mean().reset_index()

def export(name,title,df,order,scope):
    df.to_csv(T/(name+'_tasks.csv'),index=False);sm=summarize(df);sm.to_csv(T/(name+'_metrics.csv'),index=False)
    lines=['# '+title,'',scope,'','本轮 Mechanism-A 为探索候选，尚未达到定稿贡献标准。原方法复用已接受的 R06/R07 冻结表，没有重新选模型或改变其流程。新训练方法为三个预定种子的均值。N/F 表示至少一个配置部署不可行，不删除超限配置后计算可部署子集均值。', '', '每平台 30 台 VM × 四个 H/K。Worst-10% 为任务内最差时间点均方误差的汇总，CVaR-10% 为 120 个配置中最差 12 个任务 MSE 的均值。']
    for stage,label in [('E','Bitbrains E'),('azure','Azure')]:
        for budget,bl in [('tight','紧预算'),('medium','中预算'),('loose','宽预算')]:
            lines+=['',f'## {label} · {bl}','',table(sm[(sm.stage==stage)&(sm.budget==budget)],order)]
    (R/(title+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf-8');return sm

def main():
    p=BASE/'全部有效版本_逐任务.csv';mp=BASE/'正文整体_逐任务.csv'
    old=pd.read_csv(p,float_precision='round_trip');native=pd.read_csv(mp,float_precision='round_trip')
    assert len(old)==19440 and old.method.nunique()==27 and len(native)==8640 and native.method.nunique()==12
    old['seed']=-1;native['seed']=-1
    new=pd.DataFrame([v for j in range(4) for v in json.loads((O/f'scores_{j}.json').read_text())]);new['feasible']=True
    prior=pd.read_csv(T/'all_task_scores.csv',float_precision='round_trip');prior=prior[prior.source_round!='r14']
    check=prior.merge(old,on=['method','stage','slug','budget'],suffixes=('','_accepted'))
    err=max(float(abs(check[x]-check[x+'_accepted']).max()) for x in ['MSE','MAE','Worst10']);assert err<1e-12
    assert (check.arch==check.arch_accepted).all()
    export('paper_native','正文整体口径对比表',pd.concat([native,new[new.method=='Mechanism-A']],ignore_index=True),main_order,'保留各方法自身流程：原方法没有部署过滤，就不添加过滤；只检查其原输出是否满足资源上限。这一表才对应此前约定的正文整体比较口径，但当前数据仍是开发数据。')
    export('same_bank','机制一同库对比表',pd.concat([old[old.method.isin(controls)],new],ignore_index=True),controls+new_order,'给选型器相同的可行候选子库、源权重和 U50，比较匹配机制。原 MSA 单列为原框架参照。这里的受控结果不能冒充各方法原生整体流程。')
    export('ablations','消融与普通替代对比表',pd.concat([old[old.method.isin(ablation)],new],ignore_index=True),ablation+new_order,'复用旧机制消融，并加入本轮静态评分、固定响应、标量校准、无响应监督的块校准和完整机制。原保护只存在于旧框架及其已经冻结的专门消融行。')
    export('all_effective','完整数值表',pd.concat([old,new],ignore_index=True),sorted(old.method.unique())+new_order,'收录 27 个历史有效版本与 6 个本轮候选/对照。历史有效记录中包含同库控制、完整方法及工程消融，不将这一混合追踪表当作论文主表；正文和同库口径分别看对应表。')
    audit=dict(status='PASS',frozen_methods=27,frozen_native_main_methods=12,matched_old_task_rows=len(check),old_metric_max_error=err,old_architectures_identical=True,source_files=[dict(path=str(x),sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in [p,mp]],no_experiments_rerun=True)
    (O/'consolidated_table_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(audit,ensure_ascii=False))
if __name__=='__main__':main()
