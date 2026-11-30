from common34 import *
import pandas as pd

def compare(df,a,b):
    keys=['stage','slug','VM','H','K','budget'];z=df[df.method==a].merge(df[df.method==b],on=keys,suffixes=('_a','_b'),validate='one_to_one');ob=z.groupby(['stage','VM'])[['risk_a','risk_b']].mean().reset_index();av=ob.groupby('stage').risk_a.mean().mean();bv=ob.groupby('stage').risk_b.mean().mean();rng=np.random.default_rng(20261134);aa=[];bb=[]
    for st in ['E','azure']:
        g=ob[ob.stage==st].sort_values('VM');ii=rng.integers(0,len(g),(10000,len(g)));aa.append(g.risk_a.to_numpy()[ii].mean(1));bb.append(g.risk_b.to_numpy()[ii].mean(1))
    ci=np.quantile(1-np.mean(aa,0)/np.mean(bb,0),[.025,.975]);ob['benefit']=ob.risk_b-ob.risk_a;best=ob.sort_values('benefit',ascending=False).iloc[0];rest=ob[~((ob.stage==best.stage)&(ob.VM==best.VM))];ch=z[z.arch_a!=z.arch_b];tol=64*np.finfo(float).eps*np.maximum(1.,np.maximum(abs(ch.MSE_a),abs(ch.MSE_b)))
    summary=dict(method=a,reference=b,gain=float(1-av/bv),ci_low=float(ci[0]),ci_high=float(ci[1]),changed=len(ch),better=int((ch.MSE_b-ch.MSE_a>tol).sum()),worse=int((ch.MSE_a-ch.MSE_b>tol).sum()),improved_objects=int((ob.benefit>1e-12).sum()),harmed_objects=int((ob.benefit< -1e-12).sum()),leave_best_out_gain=float(1-rest.groupby('stage').risk_a.mean().mean()/rest.groupby('stage').risk_b.mean().mean()))
    return summary,ob.assign(method=a,reference=b),ch.assign(method=a,reference=b)

def run():
    tic=time.time();assert read(OUT/'run_status.json')['status']=='COMPLETE';raw=[]
    for sh in range(4):
        seal=read(OUT/f'sealed_{sh}.json')
        for k in ['scores','details']:assert sha(seal[k]['path'])==seal[k]['sha256']
        raw+=read(seal['scores']['path'])
    for sh in range(4):
        old=read(R33/'outputs'/f'sealed_{sh}.json');assert sha(old['scores']['path'])==old['scores']['sha256']
        for r in read(old['scores']['path']):
            if r['method'] in ('SimpleSelector','JointRelation'):
                raw.append(dict(r,method='Legacy33Simple' if r['method']=='SimpleSelector' else 'Legacy33Joint',pair_lambda=0.))
    write(OUT/'all_scores_sealed.json',raw);write(OUT/'global_seal.json',dict(status='SEALED',source=receipt(OUT/'all_scores_sealed.json'),time=time.time(),exposed_development_only=True))
    ql={(r['stage'],r['slug'],r['arch']):r for r in read(R30/'outputs/candidate_metrics.json')};receipts=read(R30/'outputs/prediction_receipts.json');errmax=0.;used=[]
    for r in receipts:
        assert sha(r['state'])==r['state_sha256'] and sha(r['prediction'])==r['prediction_sha256']
        with np.load(r['prediction']) as z:e=z['prediction'].astype(float)-z['truth'].astype(float)
        pt=(e*e).reshape(len(e),-1).mean(1);mm=dict(MSE=float((e*e).mean()),MAE=float(abs(e).mean()),Worst10=float(np.sort(pt)[-max(1,round(.1*len(pt))):].mean()))
        for k in mm:errmax=max(errmax,abs(mm[k]-r['metrics'][k]))
        used.append(dict(state=r['state'],state_sha256=r['state_sha256'],prediction=r['prediction'],prediction_sha256=r['prediction_sha256']))
    assert errmax<1e-8;prior=pd.read_csv(R30/'outputs/tables/all_task_metrics.csv');scales=prior[['stage','H','K','budget','normscale']].drop_duplicates();hist=source.c.hist();records=[];drows=[];instances=[];rp={(r['stage'],r['slug'],r['arch']):r for r in receipts}
    for r in raw:
        for bi,budget in enumerate(CAPS):
            choice=choose(r['scores'][bi],r['H'],budget);assert choice==r['choices'][bi];row={k:r[k] for k in ['stage','slug','VM','H','K','method','origin']};theta=r.get('theta');row.update(budget=budget,arch=choice,alpha=r['effective_alpha'],anisotropic=bool(theta is not None and not(theta[0]==theta[1]==theta[2])))
            if r['stage']=='D':drows.append(row|dict(MSE=hist['D'][r['slug']][str(choice)]['assessment_mse']));continue
            row.update({k:ql[r['stage'],r['slug'],choice][k] for k in ['MSE','MAE','Worst10']});records.append(row)
            if r['method']=='FullSelector':
                v=rp[r['stage'],r['slug'],choice];instances.append(row|dict(state=v['state'],state_sha256=v['state_sha256'],prediction_sha256=v['prediction_sha256'],role='frozen actual U50 replay'))
    df=pd.DataFrame(records).merge(scales,on=['stage','H','K','budget'],validate='many_to_one');df['risk']=df.MSE/df.normscale;assert len(df)==8640 and not df.duplicated(['stage','slug','budget','method']).any()
    for name in ['NTK-P','Response']:
        p=prior[(prior.variant=='main/'+('JointRefresh-P' if name=='Response' else name))&(prior.seed==0)];z=df[df.method==name].merge(p,on=['stage','slug','budget'],suffixes=('_n','_o'));assert len(z)==720 and (z.arch_n==z.arch_o).all()
    tab=OUT/'tables';tab.mkdir(exist_ok=True);df.to_csv(tab/'all_task_metrics.csv',index=False);pd.DataFrame(drows).to_csv(tab/'D_choices.csv',index=False);cells=[]
    for (method,stage,budget),g in df.groupby(['method','stage','budget']):
        assert len(g)==120;cells.append(dict(method=method,stage=stage,budget=budget,MSE=g.MSE.mean(),MAE=g.MAE.mean(),Worst10=g.Worst10.mean(),CVaR10=g.MSE.nlargest(12).mean(),risk=g.risk.mean()))
    cells=pd.DataFrame(cells);cells.to_csv(tab/'budget_metrics.csv',index=False);plat=cells.groupby(['method','stage'])[['MSE','MAE','Worst10','CVaR10','risk']].mean().reset_index();plat.to_csv(tab/'platform_metrics.csv',index=False);comps=[];objects=[];changes=[]
    methods=['NTK-P','Response']+CFG['methods']+['Legacy33Simple','Legacy33Joint']
    for aa in ['FullSelector','SimpleSelector','JointPair','IsotropicPair','AmplitudeOnly','TargetBlindPair']:
        for bb in methods:
            if aa==bb:continue
            x,ob,ch=compare(df,aa,bb);comps.append(x);objects.append(ob);changes.append(ch)
    pd.DataFrame(comps).to_csv(tab/'comparisons.csv',index=False);pd.concat(objects).to_csv(tab/'object_effects.csv',index=False);pd.concat(changes).to_csv(tab/'changed_choices.csv',index=False);primary=[];secondary=[]
    for c in comps:
        if c['method']!='FullSelector' or c['reference'] not in CFG['references']:continue
        primary.append(c|dict(pass_=c['gain']>=.01 and c['ci_low']>0 and c['leave_best_out_gain']>0))
        for st in ['E','azure']:
            a=plat[(plat.method==c['method'])&(plat.stage==st)].iloc[0];b=plat[(plat.method==c['reference'])&(plat.stage==st)].iloc[0]
            for k in ['MAE','Worst10','CVaR10']:
                change=float(a[k]/b[k]-1);secondary.append(dict(reference=c['reference'],stage=st,metric=k,change=change,pass_=change<=.05))
    keys=['stage','slug','VM','H','K','budget'];full=df[df.method=='FullSelector'];simple=df[df.method=='SimpleSelector'];base=df[df.method=='Response'];z=full.merge(simple,on=keys,suffixes=('_full','_simple')).merge(base[keys+['risk','MSE','arch']],on=keys).rename(columns={'risk':'risk_base','MSE':'MSE_base','arch':'arch_base'})
    z['total_reduction']=z.risk_base-z.risk_full;z['simple_reduction']=z.risk_base-z.risk_simple;z['learned_increment']=z.risk_simple-z.risk_full;assert abs(z.total_reduction-z.simple_reduction-z.learned_increment).max()<1e-12;z.to_csv(tab/'attribution_events.csv',index=False);attribution=[]
    for stage,g in z.groupby('stage'):
        changed=g[g.arch_full!=g.arch_simple];attribution.append(dict(stage=stage,base_risk=g.risk_base.mean(),total_reduction=g.total_reduction.mean(),simple_reduction=g.simple_reduction.mean(),learned_increment=g.learned_increment.mean(),total_gain_common_base=g.total_reduction.mean()/g.risk_base.mean(),simple_gain_common_base=g.simple_reduction.mean()/g.risk_base.mean(),increment_common_base=g.learned_increment.mean()/g.risk_base.mean(),changed_vs_simple=len(changed),better_vs_simple=int((changed.MSE_full<changed.MSE_simple-1e-12).sum()),worse_vs_simple=int((changed.MSE_full>changed.MSE_simple+1e-12).sum()),selected_learned_decisions=int((g.origin_full=='JointPair').sum()),nonzero_anisotropic_learned=int(((g.origin_full=='JointPair')&g.anisotropic_full&(g.alpha_full>0)).sum())))
    selected=[dict(shard=sh,**read(OUT/f'final_{sh}.json')) for sh in range(4)];attr=pd.DataFrame(attribution);positive_increment=bool(attr.learned_increment.mean()>0);relation_used=bool(attr.nonzero_anisotropic_learned.sum()>0);overall=(z.groupby('stage')[['risk_base','risk_full','risk_simple','total_reduction','simple_reduction','learned_increment']].mean()).mean().to_dict();overall.update(total_gain_common_base=overall['total_reduction']/overall['risk_base'],simple_gain_common_base=overall['simple_reduction']/overall['risk_base'],increment_common_base=overall['learned_increment']/overall['risk_base'])
    control_positive=all(next(x for x in comps if x['method']=='FullSelector' and x['reference']==ref)['gain']>0 for ref in ['AmplitudeOnly','TargetBlindPair'])
    write(OUT/'evaluation.json',dict(status='PASS_NUMERICAL',primary_pass=all(x['pass_'] for x in primary),secondary_pass=all(x['pass_'] for x in secondary),relation_attribution_positive=positive_increment and relation_used and control_positive,development_contribution_pass=all(x['pass_'] for x in primary) and all(x['pass_'] for x in secondary) and positive_increment and relation_used and control_positive,primary=primary,secondary=secondary,attribution=attribution,overall_attribution=overall,selected=selected,objects=60,decisions_per_method=720,prediction_files=len(receipts),metric_error=errmax,independent_confirmation='NOT_OPENED_THIS_ROUND',seconds=time.time()-tic));write(OUT/'prediction_receipts.json',used);write(OUT/'twin_instance_replay.json',instances);log('evaluation_complete',primary=all(x['pass_'] for x in primary),attribution=overall,seconds=time.time()-tic)

if __name__=='__main__':run()

