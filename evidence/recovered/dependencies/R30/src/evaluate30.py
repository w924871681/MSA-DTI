from common30 import *
import pandas as pd
def run():
    tic=time.time();assert read(OUT/'training_status.json')['status']=='COMPLETE'
    raw=[]
    for sh in range(4):
        seal=read(OUT/f'sealed_{sh}.json');assert sha(seal['source']['path'])==seal['source']['sha256'];raw+=read(seal['source']['path'])
    # Historical outputs are immutable references, never current hyperparameter candidates.
    for sh in range(4):
        for x in read(R29/'outputs'/f'scores_{sh}.json'):
            if x['tag']=='main' and x['method'] in ['JointBias','IndependentBias','DirectScore','KNNBias','KNNQuality','MeanBias']:
                raw.append(dict(x,tag='reference',method='R29-'+x['method']))
        for x in read(R28/'outputs'/f'raw_scores_{sh}.json'):
            if x['tag']=='main' and x['method'] in ['ResponseJoint-P','PolyJoint-P']:
                raw.append(dict(x,tag='reference',method='R28-'+x['method'],VM=str(x['VM']),scores=[x['scores']]*3,choices=[choose(x['scores'],x['H'],b) for b in CAPS]))
    write(OUT/'all_scores_sealed.json',raw)
    write(OUT/'global_score_seal.json',dict(status='SEALED',source=receipt(OUT/'all_scores_sealed.json'),time=time.time(),target_outcomes_not_yet_opened=True))
    records=[]
    for x in raw:
        for seed in ([0,1,2] if x['seed']==-1 else [x['seed']]):
            for bi,b in enumerate(CAPS):
                chosen=choose(x['scores'][bi],x['H'],b);assert chosen==x['choices'][bi]
                records.append({k:x[k] for k in ['stage','slug','VM','H','K','tag','method']}|dict(seed=seed,budget=b,arch=chosen,deterministic=x['seed']==-1))
    target=[r for r in records if r['stage'] in ['E','azure']];sources={};cases={}
    for sh in range(4):
        for stage in ['E','azure']:
            cases.update({(stage,r['slug']):r['case'] for r in load_data(sh,stage)})
            sources.update({(stage,v['slug'],v['arch']):v for v in read(old.R24/'outputs'/f'quality_receipts_{stage}_{sh}.json')})
    metrics={};truths={};used=[];error=0.
    for key,rec in sorted(sources.items()):
        stage,slug,i=key
        assert sha(rec['prediction'])==rec['prediction_sha256'];assert sha(rec['state'])==rec['state_sha256']
        if (stage,slug) not in truths:
            carrier=old.BO/'future_carriers'/stage/(slug+'.bin');assert sha(carrier)==rec['future_sha256']
            truths[stage,slug]=old.base.truth(cases[stage,slug],carrier.read_bytes())[0]
        with np.load(rec['prediction']) as z:
            assert np.array_equal(z['truth'],truths[stage,slug]);err=z['prediction'].astype(float)-z['truth'].astype(float)
        pt=np.square(err).reshape(len(err),-1).mean(1)
        m=dict(MSE=float(np.mean(err*err)),MAE=float(np.mean(abs(err))),Worst10=float(np.sort(pt)[-max(1,round(.1*len(pt))):].mean()))
        error=max(error,max(abs(m[k]-rec['metrics'][k]) for k in m));metrics[key]=m;used.append(rec)
    assert error<1e-8
    df=pd.DataFrame([r|metrics[r['stage'],r['slug'],r['arch']] for r in target]);df['variant']=df.tag+'/'+df.method
    assert not df.duplicated(['stage','slug','seed','budget','variant']).any()
    prior=pd.read_csv(R28/'outputs/tables/all_task_metrics.csv')
    scales=prior[prior.variant=='main/NTK-Q'].groupby(['stage','H','K','budget']).MSE.mean().rename('normscale').reset_index()
    df=df.merge(scales,on=['stage','H','K','budget']);df['risk']=df.MSE/df.normscale
    for name in ['NTK-P','JointRefresh-P']:
        z=df[df.variant=='main/'+name].merge(prior[prior.variant=='main/'+name],on=['stage','slug','seed','budget'],suffixes=('_new','_old'))
        assert len(z)==2160 and (z.arch_new==z.arch_old).all() and abs(z.MSE_new-z.MSE_old).max()<1e-8
    tab=OUT/'tables';tab.mkdir(exist_ok=True)
    df.to_csv(tab/'all_task_metrics.csv',index=False)
    write(OUT/'candidate_metrics.json',[dict(stage=s,slug=t,arch=i,**m) for (s,t,i),m in metrics.items()])
    write(OUT/'prediction_receipts.json',used)
    cells=[]
    for keys,g in df.groupby(['variant','tag','method','stage','seed','budget']):
        assert len(g)==120
        cells.append(dict(zip(['variant','tag','method','stage','seed','budget'],keys))|dict(MSE=float(g.MSE.mean()),MAE=float(g.MAE.mean()),Worst10=float(g.Worst10.mean()),CVaR10=float(g.MSE.nlargest(12).mean()),risk=float(g.risk.mean())))
    cells=pd.DataFrame(cells);cells.to_csv(tab/'metrics_by_seed_budget.csv',index=False)
    platform=cells.groupby(['variant','tag','method','stage'])[['MSE','MAE','Worst10','CVaR10','risk']].mean().reset_index();platform.to_csv(tab/'platform_metrics.csv',index=False)
    pairs=[('main/PairBias',v) for v in df.variant.unique() if v!='main/PairBias']+[(v,'main/NTK-P') for v in df.variant.unique() if v!='main/NTK-P']
    comparisons=[];objects=[];changes=[]
    for va,vb in dict.fromkeys(pairs):
        z=df[df.variant==va].merge(df[df.variant==vb],on=['stage','slug','VM','H','K','seed','budget'],suffixes=('_a','_b'));assert len(z)==2160
        ob=z.groupby(['stage','VM'])[['risk_a','risk_b']].mean().reset_index()
        a=ob.groupby('stage').risk_a.mean().mean();b=ob.groupby('stage').risk_b.mean().mean()
        rng=np.random.default_rng(20261130);ra=[];rb=[]
        for stage in ['E','azure']:
            g=ob[ob.stage==stage].sort_values('VM');ii=rng.integers(0,len(g),(2000,len(g)))
            ra.append(g.risk_a.to_numpy()[ii].mean(1));rb.append(g.risk_b.to_numpy()[ii].mean(1))
        ci=np.quantile(1-np.mean(ra,0)/np.mean(rb,0),[.025,.975])
        sg=[1-g.groupby('stage').risk_a.mean().mean()/g.groupby('stage').risk_b.mean().mean() for _,g in z.groupby('seed')]
        ob['improvement']=ob.risk_b-ob.risk_a;best=ob.sort_values('improvement',ascending=False).iloc[0];rest=ob[~((ob.stage==best.stage)&(ob.VM==best.VM))]
        leave=1-rest.groupby('stage').risk_a.mean().mean()/rest.groupby('stage').risk_b.mean().mean();ch=z[z.arch_a!=z.arch_b]
        tol=64*np.finfo(float).eps*np.maximum(1.,np.maximum(abs(ch.MSE_a),abs(ch.MSE_b)))
        comparisons.append(dict(variant=va,reference=vb,gain=float(1-a/b),ci_low=float(ci[0]),ci_high=float(ci[1]),seed_gains=[float(x) for x in sg],positive_seeds=sum(x>0 for x in sg),changed=len(ch),future_better=int(((ch.MSE_b-ch.MSE_a)>tol).sum()),future_worse=int(((ch.MSE_a-ch.MSE_b)>tol).sum()),improved_objects=int((ob.improvement>1e-12).sum()),harmed_objects=int((ob.improvement< -1e-12).sum()),leave_best_out_gain=float(leave)))
        objects+=ob.assign(variant=va,reference=vb).to_dict('records')
        changes+=ch[['stage','slug','VM','H','K','seed','budget','arch_a','arch_b','MSE_a','MSE_b','risk_a','risk_b']].assign(variant=va,reference=vb).to_dict('records')
    pd.DataFrame(comparisons).to_csv(tab/'comparisons.csv',index=False);pd.DataFrame(objects).to_csv(tab/'object_effects.csv',index=False);pd.DataFrame(changes).to_csv(tab/'changed_choices.csv',index=False)
    refs=['NTK-P','JointRefresh-P']+CFG['ordinary_methods']+[m for m in CFG['learned_methods'] if m!='PairBias'];primary=[];secondary=[]
    for ref in refs:
        v=next(x for x in comparisons if x['variant']=='main/PairBias' and x['reference']=='main/'+ref)
        primary.append(v|dict(pass_=v['gain']>=.01 and v['ci_low']>0 and v['positive_seeds']>=2 and v['leave_best_out_gain']>0))
        for stage in ['E','azure']:
            aa=platform[(platform.variant=='main/PairBias')&(platform.stage==stage)].iloc[0];bb=platform[(platform.variant=='main/'+ref)&(platform.stage==stage)].iloc[0]
            for name in ['MAE','Worst10','CVaR10']:secondary.append(dict(reference=ref,stage=stage,metric=name,change=float(aa[name]/bb[name]-1),pass_=bool(aa[name]/bb[name]-1<=.05)))
    verdict=dict(status='PASS_NUMERICAL',primary_pass=all(x['pass_'] for x in primary),secondary_pass=all(x['pass_'] for x in secondary),primary=primary,secondary=secondary,rows=len(df),objects=60,predictions=len(metrics),metric_error=error,seconds=time.time()-tic)
    verdict['independent_confirmation']='ELIGIBILITY_REVIEW_REQUIRED' if verdict['primary_pass'] and verdict['secondary_pass'] else 'NOT_OPENED_DEVELOPMENT_GATE_FAILED'
    write(OUT/'evaluation.json',verdict)
    hist=old.c.hist()
    pd.DataFrame([r|dict(MSE=hist[r['stage']][r['slug']][str(r['arch'])]['assessment_mse']) for r in records if r['stage'] in ['C','D']]).to_csv(tab/'historical_choices.csv',index=False)
    lookup={(r['stage'],r['slug'],r['arch']):r for r in used}
    instances=[]
    for r in target:
        if r['tag']=='main' and r['method']=='PairBias':
            v=lookup[r['stage'],r['slug'],r['arch']]
            instances.append(r|dict(adapted_state=v['state'],adapted_state_sha256=v['state_sha256'],prediction_sha256=v['prediction_sha256'],adaptation='frozen actual U50',role='exposed development replay'))
    write(OUT/'twin_instance_replay.json',instances)
    lines=['# R30 完整四指标与对象配对结果','','E/Azure均为已暴露开发数据。种子、预算和H/K不计作独立对象；对象级分层bootstrap。Worst10为任务内最差10%点平方误差，CVaR10为平台/预算/种子内最差12/120任务MSE，之后平均。','']
    for stage in ['E','azure']:
        lines+=['## '+stage,'','| 方法 | MSE | MAE | Worst10 | CVaR10 |','|---|---:|---:|---:|---:|']
        for _,r in platform[platform.stage==stage].iterrows():lines.append('| '+r.variant+' | '+' | '.join(f'{r[k]:.10g}' for k in ['MSE','MAE','Worst10','CVaR10'])+' |')
        lines+=['']
    lines+=['## PairBias 的额外收益','','| 对照 | 改善% | 对象95%区间% | 正种子 | 改判好/坏 | 去最大受益对象% |','|---|---:|---|---|---|---:|']
    for r in comparisons:
        if r['variant']=='main/PairBias':lines.append(f"| {r['reference']} | {100*r['gain']:.6f} | [{100*r['ci_low']:.6f}, {100*r['ci_high']:.6f}] | {r['positive_seeds']}/3 | {r['future_better']}/{r['future_worse']} | {100*r['leave_best_out_gain']:.6f} |")
    (OUT/'完整四指标表.md').write_text('\n'.join(lines),encoding='utf-8');log('evaluation_complete',primary=verdict['primary_pass'],secondary=verdict['secondary_pass'])
if __name__=='__main__':run()

