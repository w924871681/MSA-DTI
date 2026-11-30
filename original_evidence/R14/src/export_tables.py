"""Format already-audited saved CSVs on the local machine; no experiments."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1];T=R/'outputs/tables'

def number(v):
    if pd.isna(v):return 'N/F'
    return f'{v:.8f}'

def table(df,methods=None):
    if methods is not None:
        df=df.set_index('method').reindex(methods).dropna(subset=['stage']).reset_index()
    lines=['| 方法 | MSE ↓ | MAE ↓ | Worst-10% ↓ | CVaR-10% ↓ | 可行任务数 |','|---|---:|---:|---:|---:|---:|']
    for r in df.to_dict('records'):
        lines.append('| '+r['method']+' | '+' | '.join(number(r[k]) for k in ['MSE','MAE','Worst10','CVaR10'])+f" | {int(r['feasible_tasks'])}/120 |")
    return '\n'.join(lines)

def main():
    df=pd.read_csv(T/'all_methods_metrics.csv')
    methods=['RA-direct','MSA-original','Full-validation','PAVE-formula','LEAD-full-NTK','ITM-style-500','Target-static','NTK-fixed','Static-MLP','Scalar-response','Block-rank-only','Mechanism-A']
    for filename,subset,title in [('完整数值表.md',None,'冻结方法与本轮候选的完整数值汇总'),('机制一对比表.md',methods,'机制一、普通替代与已冻结近邻的比较')]:
        lines=[f'# {title}', '', '本轮为已暴露数据上的开发诊断，不是独立最终论文测试。新训练评分器报告三个预定种子的均值，固定方法与旧 baseline 沿用原冻结结果。每平台 30 台 VM、四个 H/K，共 120 个配置。', '', 'Worst-10% 为每个任务最差 10% 时间点的均方误差再汇总；CVaR-10% 为 120 个配置中最差 12 个任务 MSE 的均值。N/F 表示该预算下存在不可行配置，不以删除不可行对象后计算的均值冒充完整结果。', '', '逐种子数值见 outputs/tables/metrics_by_seed.csv；逐对象、逐配置结果见 all_task_scores.csv。附表收录既有诊断/工程对照用于追踪，不代表每一行都建议进入最终论文主表。']
        for stage,label in [('E','Bitbrains E'),('azure','Azure')]:
            for budget,bl in [('tight','紧预算'),('medium','中预算'),('loose','宽预算')]:
                lines += ['',f'## {label} · {bl}','',table(df[(df.stage==stage)&(df.budget==budget)],subset)]
        (R/filename).write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Saved full and mechanism tables from audited CSVs')

if __name__=='__main__':main()
