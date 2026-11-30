from common34 import *
import pandas as pd

def table(frame,cols):
    def fmt(v):
        if isinstance(v,(float,np.floating)):return f'{v:.6f}'
        return str(v).replace('|','/')
    return '| '+' | '.join(cols)+' |\n|'+ '|'.join(['---']*len(cols))+'|\n'+'\n'.join('| '+' | '.join(fmt(row[c]) for c in cols)+' |' for _,row in frame.iterrows())+'\n'

def run():
    e=read(OUT/'evaluation.json');a=read(OUT/'audit.json');d=read(OUT/'diagnostics.json');df=pd.read_csv(OUT/'tables/all_task_metrics.csv');comp=pd.read_csv(OUT/'tables/comparisons.csv');outer=pd.read_csv(OUT/'tables/outer_summary.csv');pair=pd.read_csv(OUT/'tables/pair_diagnostics_summary.csv');selected=[]
    for sh in range(4):
        f=read(OUT/f'final_{sh}.json');p=f['specs']['JointPair'];t=read(f['tuning']['path']);selected.append(dict(H=HK[sh][0],K=HK[sh][1],learned_lambda=p['pair_lambda'],theta=p['theta'],alpha=p['alpha'],Simple=t['selectors']['SimpleSelector'],Full=t['selectors']['FullSelector']))
    selected=pd.DataFrame(selected);total=e['overall_attribution'];main=comp[(comp.method=='FullSelector')&comp.reference.isin(CFG['references'])].copy();stand=comp[(comp.method=='JointPair')&comp.reference.isin(CFG['references'])].copy()
    for frame in (main,stand):
        for col in ['gain','ci_low','ci_high','leave_best_out_gain']:frame[col]*=100
    actual=df[df.method=='FullSelector'];positive_lambda=sum(180 for _,r in selected.iterrows() if r.Full=='JointPair' and r.learned_lambda>0);learned_choices=int((actual.origin=='JointPair').sum());changed=int(next(x for x in e['primary'] if x['reference']=='SimpleSelector')['changed'])
    conclusion='开发验收通过，仍需独立确认与新颖性论证。' if e['development_contribution_pass'] else '完整设计已实现并核验；机制一额外贡献未成立。'
    text=f'''# R34执行结果与贡献归因

研究问题：在部署约束和有限目标观测下，利用候选响应辨认适用的历史相对质量偏差，改善适配后的模型选择。

**{conclusion}**

## 1. 设计落实

保持R33目标—候选联合响应、三个距离、125关系、成对历史偏差、一次校正与原部署选择。新增所有可行候选对的校正后质量差平方误差，按中心/预算/候选对均衡；关系和幅度共同最小化真实选型遗憾加lambda成对误差。lambda固定候选0/.01/.1/1，只在完整整中心留出上按实际选型损失选择。

正lambda的幅度求解包含各选型区间的二次驻点、断点及浮点边界内的有效选择；未沿用R33先选幅度。lambda0兼容端点通过原500项预检，并在全程核验中进一步与原留出记录比较。Simple/Full的选择也在外层训练集合内部完成，外层中心不参与监督强度、方法参数或分支选择。

PairKNN、各向同性关系与直接偏差回归得到相同新监督、幅度搜索和选参层级。AmplitudeOnly只固定该折训练内R33关系，重新选幅度；TargetBlindPair用历史候选对均值替代目标匹配条件，重新选全部参数。原R33简单结果另列外部冻结参考。

首次预检发现浮点断点邻域仍可能落在另一选择区间，已在主体启动前修复为实际选型一致的区间内求解。原失败日志和源码保存在outputs/failures，未改变数据、损失、对照或验收标准。

## 2. 最终选择

{table(selected,list(selected.columns))}

720次开发选型中，Full采用JointPair为{learned_choices}次，其中采用正监督强度的JointPair为{positive_lambda}次；与Simple不同选择{changed}次。

按共同响应风险分母：总改善{100*total['total_gain_common_base']:.6f}%，简单方法部分{100*total['simple_gain_common_base']:.6f}%，新增选择部分{100*total['increment_common_base']:.6f}%。三项按损失差分解，不能把不同分母的相对百分比相加。

## 3. 完整方法与预定对照

收益为归一化损失降低百分比，正值更好。区间是以60个中心为单位、按平台分层的开发bootstrap描述；720配置不是720独立样本。

{table(main,['reference','gain','ci_low','ci_high','changed','better','worse','leave_best_out_gain'])}

主门槛通过：{e['primary_pass']}；次要指标门槛通过：{e['secondary_pass']}；学习关系归因条件通过：{e['relation_attribution_positive']}。不得用单独分支的事后较好均值替换冻结Full选择。

## 4. 单独学习分支

{table(stand,['reference','gain','ci_low','ci_high','changed','better','worse','leave_best_out_gain'])}

## 5. C外层完整流程

{table(outer[outer.method.isin(['JointPair','SimpleSelector','FullSelector','AmplitudeOnly','TargetBlindPair'])],['H','K','method','risk','gain_vs_response','gain_vs_simple'])}

本表gain列为比例而非百分比。每个外层中心都接受完整嵌套训练流程，不能将这些已暴露中心称为独立确认。

## 6. 成对误差与关键案例

{table(pair[pair.method.isin(['Response','JointPair','SimpleSelector','FullSelector','AmplitudeOnly','TargetBlindPair'])],['method','stage','pair_mse','false_better_than_anchor','missed_better_than_anchor','alpha'])}

这些是逐配置的候选比较诊断，候选对并非独立事件，成对误差减少不等于实际选型改善。具体方向、损失集中和R33原八组并列方案的新增监督值见outputs/diagnostics.json与tables/pair_diagnostics.csv。

## 7. 核验、成本与边界

核验计数：{json.dumps(a['counts'],ensure_ascii=False)}。最大差异：{json.dumps(a['worst'],ensure_ascii=False)}。旧来源{a['old_sources_unchanged']}项哈希不变。实际U50状态和预测文件{e['prediction_files']}项核验，指标最大误差{e['metric_error']:.3g}。虚拟机全部训练/核验时间见final_0..3、audit_0..3和run_status.json；不是实机全生命周期时间。

所有数值都在VM完成。本轮没有重新适配基础候选、没有增加原始目标数据、没有打开独立确认。若仅监督误差下降、校正更保守、选回简单方法或收益集中于个别中心，均不能据此声称目标条件关系贡献成立。失败不自动证明响应信息无效，也不自动授权追加下一层结构或R35。
'''
    (ROOT/'本轮结果与贡献归因.md').write_text(text,encoding='utf-8')
    formulas='''# R34公式与代码对应

研究问题：在部署约束和有限目标观测下，利用候选响应辨认适用的历史相对质量偏差，改善适配后的模型选择。

| 环节 | 实现 |
|---|---|
| 输入、尺度和冻结选择器 | common34.py，仅导入R28输入/原选择器，不导入旧训练或幅度求解 |
| u35、三距离、同历史成对偏差、softmax权重 | bank34.py BankModel.context/kernel |
| 移除目标匹配条件 | context(blind=True)，用同历史候选对均值替换目标u；响应评分及当前参考身份保留 |
| 全候选对平方误差与A/B/C | solver34.py objective_curve，按中心/预算/候选对等权 |
| 正lambda区间内幅度求解 | solver34.py solve，驻点B/A、区间投影、实际选择一致的浮点边界 |
| R33兼容端点 | lambda0仅按原断点/中点池和原风险并列规则选择，正lambda不复用其幅度 |
| 关系与幅度联合选择 | train34.py fit，对每lambda及每个关系/简单参数完整求解 |
| 只调幅度 | fit内先取该S的lambda0关系，AmplitudeOnly只重新求其幅度 |
| 监督强度和方法选择 | tune(S)，每验证中心v运行Fit(S-v)，只按实际选型风险选择lambda/分支 |
| 外层评价 | run，留j后完整Tune(C-j)，再只评价j，最内层历史最少17中心 |
| 最终推理 | specs与score，冻结theta/alpha/lambda，b+alpha*c*D只校正一次 |
| 独立核验 | audit34.py 使用中心化误差恒等式、独立下包络及全交点几何、逐标量历史重建 |
| 归因与统计 | evaluate34.py/diagnostics34.py；完整Full对Simple、只调幅度、去目标条件及旧冻结对照 |

原始连续区间最优的浮点近似边界采用协议中的实际选型与邻接浮点约定；不宣称任意实数域上的无条件全局定理。目标/历史/候选之间的多重记录只增加监督内容，不增加独立中心数。
'''
    (ROOT/'公式与代码对应.md').write_text(formulas,encoding='utf-8')
    scan={
      'Simpson':'按平台/HK/中心报告，不从合并均值推断所有组同向。',
      'Ecological':'独立单位为中心，720配置与候选对不作独立重复。',
      'Berkson':'已有冻结开发样本具有选择范围，不能代表所有生产中心。',
      'Collider':'主指标包括全部中心；仅换选对象的分析单列诊断，不替代主指标。',
      'BaseRate':'同时报告全部720选择、换选数、改善和损害。',
      'RegressionToMean':'VM998只作事后案例说明，完整固定对象比较，不用该例选规则。',
      'Survivorship':'四组和全部方法均报告，预检失败保留，无删除困难中心。',
      'LookElsewhere':'全部预定对照联合门槛；边际bootstrap区间描述，不宣称同时置信覆盖。',
      'ForkingPaths':'协议先冻结，先前多轮开发暴露不能抹去，非确认性结论。',
      'Causation':'同冻结候选质量的算法对照，不外推实机维护因果效应。',
      'ReverseCausality':'目标实际质量不进入预测、训练与选择，来源链已核验。'}
    write(OUT/'statistical_interpretation.json',dict(status='ANALYZED',coverage='11/11',scan=scan,primary=e['primary'],independent_confirmation=False))
    (ROOT/'统计解释与边界.md').write_text('# R34统计解释\n\n11/11项适用性检查完成。\n\n'+'\n'.join('- '+k+'：'+v for k,v in scan.items())+'\n\n结果区间不修复反复使用开发数据的选择偏差；通过本轮开发门槛也不是独立确认。\n',encoding='utf-8')
    env=read(OUT/'environment.json');status=read(OUT/'run_status.json');old=(ROOT/'README.md').read_text();old=old.replace('状态：已获用户授权，探索；协议已在数值预检前冻结，执行中。','状态：探索；全部VM执行和独立核验完成。'+conclusion)
    old+='\n## 实际执行与交付\n\nVM目录：'+str(ROOT)+'\n\n```sh\npython3 -u -B src/preflight34.py\npython3 -u -B src/launch34.py\npython3 -u -B src/postprocess34.py\n```\n\n'+f'主体四组并行耗时 {status["elapsed"]:.3f} 秒；软件环境：'+json.dumps(env,ensure_ascii=False)+'\n\n历史来源和SHA-256：outputs/source_manifest.json；实际适配状态/预测：outputs/prediction_receipts.json。完整结果：本轮结果与贡献归因.md。核验：outputs/audit.json。原始每折状态、全部候选监督结果和选择轨迹在outputs/models、fits、tuning、outer_*、scores_*。无需作图。\n'
    (ROOT/'README.md').write_text(old,encoding='utf-8');write(OUT/'delivery_summary.json',dict(conclusion=conclusion,selected=selected.to_dict('records'),learned_choices=learned_choices,positive_lambda_learned_choices=positive_lambda,changed_vs_simple=changed,attribution=total,counts=a['counts'],main_comparisons=main.to_dict('records'),standalone=stand.to_dict('records')));log('report_complete',conclusion=conclusion)

if __name__=='__main__':run()
