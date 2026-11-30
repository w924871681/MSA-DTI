from pathlib import Path
import csv,json
r=Path(__file__).resolve().parents[1];o=r/'outputs'
assert json.loads((o/'summary.json').read_text())['status']=='PASS'
def read(name):
    with (o/'tables'/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
rows=read('platform_metrics.csv');comparisons=read('comparisons.csv')
labels={'L0D0C0':'固定 NTK（N）','L0D0C1':'原校准（C）','L0D1C0':'真实参数变化的初始线性投影（L）','L0D1C1':'L＋原校准增量','L1D0C0':'N＋线性化残差','L1D0C1':'N＋线性化残差＋原校准增量','L1D1C0':'真实 U50 响应（U）','L1D1C1':'U＋原校准增量'}
measures={'weighted_Q':'原带权代表点','uniform_Q':'均匀代表点','full_prefix':'完整合法前缀'}
lines=['# R27 完整四指标与条件效应表','','本轮只做原因诊断，不是新算法主表。除原N/C端点外，干预分支使用真实目标U50参数或响应，不能作为可部署方法成绩。','',
'指标越低越好。Worst-10%为任务内最差10%时间点平方误差；CVaR-10%为同平台/预算/种子下最差10%对象-HK任务的MSE。先分组计算再平均，与R26一致。','',
'主指标按原带权Q固定NTK的同平台/HK/预算均值归一化MSE后等权汇总。置信区间按对象聚类；已暴露数据仅支持探索性诊断。C0分支没有独立训练种子，三份确定性记录不计为三次独立重复。','']
for stage,title in [('E','Bitbrains E'),('azure','Azure')]:
    for measure,mtitle in measures.items():
        lines+=['## '+title+'／'+mtitle,'','| 诊断响应 | MSE | MAE | Worst-10% | CVaR-10% |','|---|---:|---:|---:|---:|']
        lookup={v['method']:v for v in rows if v['stage']==stage and v['measure']==measure}
        for method,label in labels.items():
            v=lookup[method];lines.append('| '+label+' | '+' | '.join(f'{float(v[k]):.9f}' for k in ['MSE','MAE','Worst10','CVaR10'])+' |')
        lines+=['']
lines+=['## 对原固定NTK的主指标变化','','正值为改善，负值为恶化。此处所有分支都使用同一个原带权Q固定NTK作为参照。','','| 测度 | 响应 | 改善率 | 对象95%区间 | 改判中改善／变差 |','|---|---|---:|---|---:|']
for v in comparisons:
    if v['kind']!='vs_original_NTK':continue
    measure,method=v['variant'].split('/')
    lines.append(f"| {measures[measure]} | {labels[method]} | {float(v['gain'])*100:+.4f}% | [{float(v['ci_low'])*100:.4f}%, {float(v['ci_high'])*100:.4f}%] | {v['future_better']}／{v['future_worse']} |")
lines+=['','## 固定其他因素时的条件效应','','完整配对结果和因素交互另存 `outputs/tables/comparisons.csv` 与 `interactions.csv`，不能把一组条件下的改善解释为所有条件下均有效。','',
'每次干预都保持原学得校准增量不变；移除其他误差后并未重新训练校准网络。某一分支变差可能是交互或原误差抵消被打破，不自动等于该因素可以从实际算法中删除。','']
(r/'完整四指标与条件效应表.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('R27_TABLES_FORMATTED')
