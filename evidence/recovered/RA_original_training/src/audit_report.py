"""Independent count/constraint/numeric audit and descriptive paired analysis."""
import sys
sys.dont_write_bytecode=True
import json, hashlib, math, html, itertools
from pathlib import Path
import torch  # load one OpenMP runtime before NumPy/SciPy on Windows
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs';CODE=Path('E:/MSA-DTI/code')
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def corr(a,b):
    r=float(spearmanr(a,b).statistic)
    return r if np.isfinite(r) else None
def avg(x):return float(np.mean([a for a in x if a is not None]))

def main():
    cfg=read(OUT/'config.json');bank=cfg['bank'];caps=cfg['caps']
    decisions=read(OUT/'final_selections.json');scores=read(OUT/'scores.json');hist=read(OUT/'historical_experience.json')
    stages={s:read(CODE/'protocol'/s/'cases.json') for s in ['C','D','E','azure']}
    checks={}
    checks['counts']=len(decisions)==5040 and len(scores)==5040
    checks['unique_decisions']=len({(r['stage'],r['slug'],r['budget'],r['method']) for r in decisions})==5040
    checks['matrix_complete']=all(len(hist[s])==len(stages[s]) and all(set(p)==set(map(str,bank)) for p in hist[s].values()) for s in stages)
    sets={s:{c['VM'] for c in v} for s,v in stages.items()}
    checks['task_VM_disjoint']=all(not(sets[a]&sets[b]) for a,b in itertools.combinations(sets,2))
    seals=['config','preparation_complete','training_complete','provisional_selections','final_selections','scores']
    checks['seals']=all(sha(OUT/(n+'.json'))==read(OUT/(n+'.sha256.json'))['sha256'] for n in seals)
    checks['historical_experience_seal']=sha(OUT/'historical_experience.json')==read(OUT/'preparation_complete.json')['historical_sha256']
    checks['source_files_unchanged']=all(sha(x['path'])==x['sha256'] for x in read(OUT/'input_manifest.json'))
    checks['source_contract_unchanged']=all(sha(x['path'])==x['sha256'] for x in read(OUT/'source_contract_manifest.json'))
    checks['metric_checkpoints']=all(sha(OUT/'checkpoints'/(hk+'.pt'))==v['sha256'] for hk,v in read(OUT/'training_complete.json').items())
    unique={r['state_path']:r['state_sha256'] for r in decisions}
    checks['all_adapted_state_hashes']=all(sha(p)==v for p,v in unique.items())
    provisional=read(OUT/'provisional_selections.json')
    pmap={(r['stage'],r['slug'],r['budget']):r for r in provisional}
    checks['deployment_filter']=all(r['arch'] in pmap[(r['stage'],r['slug'],r['budget'])]['feasible'] for r in decisions)
    sys.path.insert(0,str(CODE/'native/src'))
    from msa_dti import runtime as u
    profiles={h:{i:tuple(u.profile_arch(u.ARCH[i],96,25,h)) for i in bank} for h in [1,4]}
    checks['capacity_bounds_recomputed']=all(all(a<=b for a,b in zip(profiles[r['H']][r['arch']],caps[r['budget']])) for r in decisions)
    # Rebuild reported numeric metrics from saved predictions, independent of runner.metrics.
    cache={};maxerr=0.;forecast_count=0
    for r in scores:
        k=(r['stage'],r['slug'],r['arch'])
        if k not in cache:
            p=OUT/'predictions'/k[0]/k[1]/f'A{k[2]}.npz'
            with np.load(p) as f:
                delta=f['prediction'].astype(np.float64)-f['truth'].astype(np.float64)
                losses=(delta*delta).mean(1)
                cache[k]={'MSE':float(losses.mean()),'MAE':float(np.abs(delta).mean()),
                          'Worst10':float(np.sort(losses)[-max(1,round(len(losses)/10)):].mean())}
                forecast_count+=len(losses)
        maxerr=max(maxerr,max(abs(cache[k][v]-r[v]) for v in ['MSE','MAE','Worst10']))
    checks['metrics_recomputed']=maxerr<1e-12
    # Temporal barrier: evaluation begins only after global selection seal event.
    events=[json.loads(x) for x in (OUT/'logs/events.jsonl').read_text(encoding='utf-8').splitlines()]
    sealidx=[i for i,e in enumerate(events) if e['event']=='all_selections_sealed']
    evalidx=[i for i,e in enumerate(events) if e['event']=='evaluation_opened_after_global_seal']
    checks['future_opening_barrier']=bool(sealidx and evalidx and max(sealidx)<min(evalidx))
    # All prefix carriers are hashed against the original frozen task identities.
    checks['prefixes']=all(sha(OUT/'prefixes'/s/(c['slug']+'.bin'))==c.get('prefix_hash',c.get('prefix_sha256')) for s,cc in stages.items() for c in cc)
    recs=read(OUT/'adaptation_records.json')
    drift=np.array([r['validation_abs_drift'] for r in recs])
    # Numerical drift is reported, not hidden behind a permissive correctness flag.
    audit=dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,decisions=len(scores),
        unique_fresh_target_adaptations=len(unique),new_C_adaptations=len(list((OUT/'new_C_experience').rglob('*.json'))),
        unique_prediction_records=forecast_count,max_metric_recompute_error=maxerr,
        archived_vs_fresh_validation=dict(max_absolute=float(drift.max()),median_absolute=float(np.median(drift)),
             count_gt_1e_6=int((drift>1e-6).sum()),count_gt_1e_4=int((drift>1e-4).sum())),
        limitation='This is a static protocol and artifact audit, not independent reproduction of all source training or author results.')
    write(OUT/'audit.json',audit)
    if audit['status']!='PASS':raise RuntimeError(audit)
    df=pd.DataFrame(scores);df.to_csv(OUT/'scores.csv',index=False,encoding='utf-8-sig')
    summary=df.groupby(['stage','budget','method'])[['MSE','MAE','Worst10']].mean().reset_index()
    summary.to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
    training=[]
    for hk,v in read(OUT/'training_complete.json').items():
        training.append(dict(setting=hk,best_epoch=v['best_epoch'],epochs_executed=v['trace'][-1]['epoch'],
            initial_D_NDCG5=v['trace'][0]['dev_ndcg5'],best_D_NDCG5=v['best_dev_ndcg5']))
    conditional=read(OUT/'conditional_support_diagnostic.json')
    rankability=read(OUT/'rankability_diagnostic.json')
    support=[]
    for stage in ['E','azure']:
        for tier in caps:
            rr=[v for v in conditional['selected'] if v['stage']==stage and v['budget']==tier]
            zero=[v for v in rr if v['chosen_all_horizons_zero_overlap']]
            support.append(dict(stage=stage,budget=tier,decisions=len(rr),chosen_zero_overlap=len(zero),
                zero_overlap_worse_than_best_validation=sum(v['validation_gap_to_best']>1e-12 for v in zero)))
    # Pair at VM level: average the four HK settings; budgets are separate.
    comparisons=[];rng=np.random.default_rng(20261115)
    for (stage,tier),part in df.groupby(['stage','budget']):
        pivot=part.pivot_table(index='VM',columns='method',values='MSE',aggfunc='mean')
        for ref in ['MSA-original','Full-validation','Raw-MMD','Source-prior','Reference']:
            for method in ['RA-direct','RA-guard']:
                delta=(pivot[method]-pivot[ref]).to_numpy()
                boots=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
                comparisons.append(dict(stage=stage,budget=tier,method=method,reference=ref,n_vms=len(delta),
                    mean_MSE_difference=float(delta.mean()),ci95_descriptive=list(map(float,np.quantile(boots,[.025,.975]))),
                    better_vms=int((delta < -1e-12).sum()),worse_vms=int((delta > 1e-12).sum()),
                    relative_mean_change=float(pivot[method].mean()/pivot[ref].mean()-1)))
    write(OUT/'paired_comparisons.json',comparisons)
    rank=read(OUT/'ranking_diagnostics.json');rankrows=[]
    for r in rank:
        loss=np.array(r['assessment'] if r['assessment'] is not None else r['validation'])
        for mode in ['learned','raw']:
            dd=np.array(r[mode]);j=int(np.argmin(dd))
            rankrows.append(dict(stage=r['stage'],slug=r['slug'],H=r['H'],K=r['K'],mode=mode,
                correlation=corr(dd,loss),loss_gap_to_best=float(loss[j]-loss.min()),chosen=bank[j],
                target='historical assessment MSE' if r['assessment'] is not None else 'prefix validation MSE'))
    rankdf=pd.DataFrame(rankrows)
    ranksummary=rankdf.groupby(['stage','mode'])[['correlation','loss_gap_to_best']].mean().reset_index()
    rankdf.to_csv(OUT/'ranking_diagnostics.csv',index=False,encoding='utf-8-sig')
    # Do nearby source-output specifications imply similar adaptation performance?
    # Report every pair rather than choosing a favorable example.
    pairs=[]
    for h in [1,4]:
        with np.load(OUT/f'specs/source_H{h}.npz') as f:ys=f['model_y'].astype(np.float64);beta=f['beta'].astype(np.float64)
        for a,b in itertools.combinations(range(len(bank)),2):
            rms=float(np.sqrt((np.square(ys[a]-ys[b]).mean(1)*beta).sum()))
            for stage in ['C','D']:
                cc=[c for c in stages[stage] if c['H']==h]
                la=np.array([hist[stage][c['slug']][str(bank[a])]['assessment_mse'] for c in cc])
                lb=np.array([hist[stage][c['slug']][str(bank[b])]['assessment_mse'] for c in cc])
                pairs.append(dict(H=h,stage=stage,a=bank[a],b=bank[b],source_output_rmse=rms,
                    a_20pct_better=int((la<.8*lb).sum()),b_20pct_better=int((lb<.8*la).sum()),
                    mean_abs_adapted_gap=float(np.abs(la-lb).mean()),
                    both_directions=bool(np.any(la<.8*lb) and np.any(lb<.8*la))))
    write(OUT/'all_specification_pairs.json',pairs)
    switch=[]
    for (stage,tier),part in df.groupby(['stage','budget']):
        pp=part.pivot(index='slug',columns='method',values='arch')
        switch.append(dict(stage=stage,budget=tier,guard_changed=int((pp['RA-direct']!=pp['RA-guard']).sum()),
            raw_different=int((pp['RA-direct']!=pp['Raw-MMD']).sum()),
            source_prior_different=int((pp['RA-direct']!=pp['Source-prior']).sum()),
            original_different=int((pp['RA-direct']!=pp['MSA-original']).sum())))
    write(OUT/'selection_changes.json',switch)
    # Traceable digital-twin model instances, with an honest VM-proxy boundary.
    instances=[dict(object_id=r['VM'],dataset=r['stage'],proxy_object='VM trajectory, not verified physical center',
        H=r['H'],K=r['K'],budget=r['budget'],method=r['method'],architecture_id=r['arch'],
        adapted_state=r['state_path'],adapted_state_sha256=r['state_sha256'],input_shape=[96,25],
        normalization_file=str(CODE/'protocol/E/normalization.json'),normalization_sha256=sha(CODE/'protocol/E/normalization.json'),
        scope='behavior-model instance for offline verification; not a deployed service') for r in decisions if r['method'] in ['RA-direct','RA-guard']]
    write(OUT/'twin_model_instances.json',instances)
    def table(frame):return frame.to_html(index=False,border=0,float_format=lambda x:f'{x:.6g}',escape=True)
    compare=pd.DataFrame(comparisons)
    selected=compare[(compare['reference']=='MSA-original')][['stage','budget','method','relative_mean_change','better_vms','worse_vms']]
    text='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Reuse-Aware 完整迁移首轮</title>
    <style>body{max-width:1200px;margin:35px auto;font:16px/1.65 system-ui;color:#20303c;padding:0 20px}table{border-collapse:collapse;width:100%;font-size:14px;margin:15px 0}td,th{padding:7px 10px;border-bottom:1px solid #dbe4eb;text-align:right}th{background:#eaf1f5}h1,h2{line-height:1.35}code{background:#eef2f5;padding:2px 5px}.note{border-left:4px solid #d39632;background:#fff7e8;padding:15px}</style>
    <h1>Reuse-Aware 与第一篇框架：完整迁移首轮</h1>
    <p>研究问题：部署限制下，从已有模型库为接入的计算中心选择并适配行为模型，以构建其数字孪生。预测是本轮验证手段。</p>
    <p class="note">这是已执行的迁移版与诊断，不是已证实的新算法贡献。未采用能力代理；保留原数据处理、模型库、部署过滤和少样本适配。实际数据以 VM 轨迹代理中心任务，未部署生产孪生服务。</p>
    <h2>执行与审计</h2>'''
    text+=f'<pre>{html.escape(json.dumps(audit,ensure_ascii=False,indent=2))}</pre>'
    text+='<h2>匹配学习是否有效</h2><p>三组最佳检查点为初始化，说明本轮默认迁移的学习收益不足。不能用已跑通代码替代有效性证据，也不能直接把迁移中的问题归为作者方法的一般缺陷。</p>'+table(pd.DataFrame(training))
    text+='<h2>相对原 MSA 的配对结果</h2><p>relative_mean_change 为 MSE 相对变化，负值较好。每档预算 30 个 VM，每 VM 先平均四个 H/K 设置；不是把 120 行当独立中心。</p>'+table(selected)
    text+='<h2>全部方法</h2><p>E 为 Bitbrains 目标组。RA-direct 是匹配后直接适配所选模型；RA-guard 再使用原 A57/20% 保护。Full-validation 是按验证误差选择的对照，不是知道未来的最优模型。</p>'+table(summary)
    text+='<h2>排序诊断</h2><p>C/D 对照历史后续评估；E/Azure 此表只对照选型前缀验证。两者不是同一种“未来最优”标签，不应混作泛化性能。</p>'+table(ranksummary)
    text+='<h2>保护与普通替代方案是否改变选择</h2>'+table(pd.DataFrame(switch))
    text+='<h2>已有输出信息在匹配中被跳过的情况</h2><p>源模型输出与目标标签的分位数区间完全没有共同样本时，作者条件距离跳过对应项。共享输入规格下，边际距离不能区分候选；条件项为零的候选会获得较小距离。表中是本轮实际入选情况；验证评分较差不是未来最优性的完整判断。</p>'+table(pd.DataFrame(support))
    text+='<h2>历史复用排序能否由当前距离表达</h2><p>仅用 C/D：将“后续评估误差至少低 20%，且绝对差大于 1e-8”视作明确排序要求。条件项为零的候选已达到共同边际项；其他候选的非负条件项无法使距离更小。因此部分正确排序要求在当前共享规格接口下无法严格实现，训练至多压到并列。这定位了匹配函数的一个结构限制，尚未量化它对所有最终误差的贡献。</p>'+table(pd.DataFrame(rankability['summary']))
    text+='''<h2>机制判断边界</h2><p>同源候选共享 Z 和 beta，因此边际 MMD 对各候选相同，候选排序依赖预测条件部分。这是当前接口的结构事实，尚不等于导致错选的原因。all_specification_pairs.json 保存所有候选对的源输出接近程度与 C/D 适配表现差异，避免只挑例子。</p>
    <p>经验覆盖：需要同样规格/规则下受控改变历史任务覆盖。规格信息：需要同样经验/规则下替换规格并检查排序变化。匹配利用：需要在相同规格和经验下比较匹配规则。首轮的相关性和对照结果可帮助确定优先项，不能一次确证三种缺陷。</p>
    <h2>复现与局限</h2><p>详细模块、命令和迁移差异见同目录 README.md；配置、哈希、训练曲线、逐任务决策、适配状态和逐点预测均在 outputs。作者核心数学经过前向/梯度核对；源模型训练和原论文结果未独立完整重现。代表真实窗口替代 synthetic RKME、历史中心任务替代模型留一任务，均需保留为迁移假设。当前仅一个匹配器训练种子、19 候选，不能声称已验证大库扩展性或稳定创新。</p></html>'''
    (ROOT/'report.html').write_text(text,encoding='utf-8')
    write(OUT/'report_summary.json',dict(audit=audit,relative_to_original=selected.to_dict('records'),
        ranking=ranksummary.to_dict('records'),selection_changes=switch,training=training,conditional_support=support,
        rankability=rankability['summary']))
    print(json.dumps(read(OUT/'report_summary.json'),ensure_ascii=True,indent=2))

if __name__=='__main__':main()
