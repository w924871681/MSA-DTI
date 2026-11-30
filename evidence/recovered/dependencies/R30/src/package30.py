from common30 import *
import pandas as pd,collections,tarfile
def run():
    assert read(OUT/'post_status.json')['status']=='COMPLETE'
    evaluation=read(OUT/'evaluation.json');audits=[read(OUT/f'audit_{sh}.json') for sh in range(4)]
    assert all(a['status']=='PASS' for a in audits)
    initial={Path(r['path']).name:r['sha256'] for r in read(OUT/'execution_manifest.json')['files']}
    for name in ['protocol.json','common30.py','model30.py','train30.py','preflight30.py']:
        path=ROOT/name if name=='protocol.json' else ROOT/'src'/name
        assert sha(path)==initial[name],('Core changed after freeze',name)
    sources=read(OUT/'source_manifest.json');weights={}
    for sh in range(4):
        for stage in ['C','D','E','azure']:
            for row in load_data(sh,stage):
                for candidate in read(row['receipt']['path'])['candidates']:
                    if 'source' in candidate:weights[candidate['source']['path']]=candidate['source']
    for r in sources+list(weights.values()):assert sha(r['path'])==r['sha256']
    fits=[]
    for sh in range(4):fits+=read(OUT/f'training_{sh}.json')+read(OUT/f'tuning_{sh}.json')
    unique=list({f['checkpoint']:f for f in fits}.values())
    for f in unique:assert sha(f['checkpoint'])==f['checkpoint_sha256']
    main=[f for f in fits if f['tag']=='main'];nulls=collections.Counter(f['kind'] for f in main if f['best_epoch']==-1)
    picks=[dict(shard=f['shard'],kind=f['kind'],seed=f['seed'],epoch=f['best_epoch'],params=f['params']) for f in main]
    exposure={stage:sorted({str(r['VM']) for sh in range(4) for r in load_data(sh,stage)}) for stage in ['C','D','E','azure']}
    write(OUT/'exposure_and_confirmation.json',dict(status=evaluation['independent_confirmation'],objects=exposure,independent_outcomes_opened=0))
    comparisons=pd.read_csv(OUT/'tables/comparisons.csv');maincomparisons=comparisons[comparisons.variant=='main/PairBias'].to_dict('records')
    oldcost=read(R29/'outputs/final_summary.json')
    summary=dict(status='COMPLETE_AUDITED_DEVELOPMENT_GATE_FAILED' if not(evaluation['primary_pass'] and evaluation['secondary_pass']) else 'COMPLETE_AUDITED_DEVELOPMENT_GATE_PASSED',
        primary_pass=evaluation['primary_pass'],secondary_pass=evaluation['secondary_pass'],formula_preflight=read(OUT/'preflight.json')['status'],
        fits_unique=len(unique),training_seconds_sum=sum(f['seconds'] for f in unique),main_seconds_sum=sum(f['seconds'] for f in main),selected_zero_correction=dict(nulls),selected=picks,
        target_objects=60,task_configuration_budget_seed_not_independent=True,selected_instances=len(read(OUT/'twin_instance_replay.json')),comparisons=maincomparisons,audits=audits,diagnostics=read(OUT/'diagnosis.json'),
        verified_sources=len(sources),verified_source_weights=len(weights),cost_inheritance=dict(prior_response_and_adaptation_cost=oldcost.get('online_cost'),source_pretraining='not remeasured; not zero',historical_U50='cached original costs not fully recoverable',selector='R30 separate cached selector timings; nonzero branch measured even for zero endpoint, conservative'),
        independent_confirmation=evaluation['independent_confirmation'],no_automatic_next_mechanism=True)
    write(OUT/'final_summary.json',summary)
    write(OUT/'final_audit.json',dict(status='PASS',formula_implemented=True,obsolete_forward_not_used=True,original_sources_unchanged=True,production_core_unchanged=True,all_selected_scores_independently_checked=True,all_checkpoint_states_independently_checked=True,metrics_recomputed_from_actual_frozen_predictions=True,zero_target_outcome_access_before_global_seal=True,independent_outcomes_opened=0))
    lines=['# R30 执行结果与判断','','## Material Passport','第一篇 MSA-DTI；机制一候选的开发期比较。研究问题：部署限制和有限目标数据下选择适用模型，经适配实例化数字孪生行为模型。E/Azure均已暴露；第二篇Gecko不改。','',
        '## 设计落实','主方法采用当前响应首选参考、35维成对响应条件、同历史成对偏差、无空项归一化权重和独立幅度。原响应缓存/真实U50只读复用；原ListMLE为约定保留的公共训练项。详见公式与代码对应.md。','',
        f"## 结果\n主验收通过：{evaluation['primary_pass']}；次要指标边界通过：{evaluation['secondary_pass']}。独立确认状态：{evaluation['independent_confirmation']}。",
        f"唯一训练拟合{len(unique)}组；学习拟合累计{summary['training_seconds_sum']:.2f}秒（并行累计，非墙钟）。主方法零校正端点{nulls.get('PairBias',0)}/12。",
        '','| 对照 | 主指标改善% | 对象聚类95%区间% | 改判好/坏 |','|---|---:|---|---|']
    for v in maincomparisons:lines.append(f"| {v['reference']} | {100*v['gain']:.6f} | [{100*v['ci_low']:.6f}, {100*v['ci_high']:.6f}] | {int(v['future_better'])}/{int(v['future_worse'])} |")
    lines+=['','## 核验与边界',
        f"48组公式预检通过；独立复算{sum(a['selected_score_vectors'] for a in audits)}个评分向量、{sum(a['validation_states'] for a in audits)}个检查点验证状态；所有选型逐项一致。",
        '四指标由冻结实际U50预测重新计算；按60个对象聚类，不把预算、H/K、种子当独立样本。共同学习目标、幅度网格、检查点与强对照在目标结果打开前冻结。结果未用于修改公式。',
        '历史关联置乱、同幅度均匀权重、非零D最佳状态与参考敏感性均为封存后的诊断，不进入部署选择。检查点非零分支由D选定，未用目标后验挑选。',
        '响应探测和历史标签获取不免费；新增计时仅对应缓存上的选择器，完整旧探测开销单独继承。新方法并未证明降低整体构建成本。',
        '状态：探索。主判据失败时不打开独立确认、不自动扩展新结构；保留所有较小、条件性或简单方法的正向结果。',
        '','## 依赖与归档','依赖R28合法响应和R24实际U50；R29仅冻结参考。outputs/source_manifest.json与预测回执保留源路径和SHA-256，旧输入不复制。发布前需确认原始数据授权和下载路径，本轮不上传。','']
    (ROOT/'本轮结果与贡献判断.md').write_text('\n'.join(lines),encoding='utf-8')
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name not in ['results.tar.gz','delivery_manifest.json','file_manifest.json','transport.py'])
    write(ROOT/'file_manifest.json',dict(files=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in files]))
    arc=ROOT/'results.tar.gz'
    with tarfile.open(arc,'w:gz') as tf:
        for p in files+[ROOT/'file_manifest.json']:tf.add(p,arcname=p.relative_to(ROOT).as_posix())
    write(ROOT/'delivery_manifest.json',dict(sha256=sha(arc),bytes=arc.stat().st_size,files=len(files)+1,status=summary['status']))
    log('packaged',status=summary['status'],bytes=arc.stat().st_size)
if __name__=='__main__':run()

