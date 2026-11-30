from ctx28 import *
import pandas as pd

def raw_references(sh):
    ca_lookup={(s,r['slug']):r for s in ['E','azure'] for r in cases(sh,s)};rows=[]
    for x in read(R25/'outputs'/f'raw_scores_{sh}.json'):
        if x['method'] not in ['Response-select','Score-select','Readout-select']:continue
        if (x['stage'],x['slug']) not in ca_lookup:continue
        rows.append(x|dict(method='R25-'+x['method']+'-Q',tag='reference'))
    for (stage,slug),ca in ca_lookup.items():
        rr=read(R27/'outputs/cases'/stage/(slug+'.json'))
        for x in rr['scores']:
            if x['measure']!='full_prefix':continue
            if x['method']=='L0D0C1':method='R25-Response-P-frozen'
            elif x['method']=='L1D1C0' and x['seed']==0:method='Exhaustive-U50-P'
            else:continue
            rows.append({k:ca[k] for k in ['slug','VM','H','K']}|dict(stage=stage,method=method,seed=-1 if method=='Exhaustive-U50-P' else x['seed'],tag='reference',scores=x['scores']))
    return rows

def run():
    tic=time.time();raw=[];sources=[];inputs=[]
    for sh in range(4):
        seal=read(OUT/f'sealed_selection_{sh}.json');assert seal['status']=='SEALED'
        for x in [seal['scores'],seal['choices']]:assert sha(x['path'])==x['sha256'];sources.append(x)
        raw+=read(seal['scores']['path']);raw+=raw_references(sh)
    # Frozen-coefficient interventions are constructed before any target assessment metrics are read.
    interventions=[]
    for x in raw:
        if x['tag']!='main' or x['method']!='ResponseJoint-P':continue
        rr=read(OUT/'cases'/x['stage']/(x['slug']+'.json'));p=np.array([v['polynomial'] for v in rr['candidates']]);q=np.array([v['q_polynomial'] for v in rr['candidates']]);a=np.array(x['control'])
        interventions.append(x|dict(method='Joint-alpha-at-Q',tag='diagnostic',scores=(q[:,0]+q[:,1]*a+q[:,2]*a*a).tolist()))
        interventions.append(x|dict(method='Joint-alpha-on-End',tag='diagnostic',scores=(p[:,0]+p[:,3]*a+p[:,4]*a*a).tolist()))
    raw+=interventions;write(OUT/'all_scores_sealed.json',raw);write(OUT/'all_scores_seal.json',dict(status='SEALED',source=receipt(OUT/'all_scores_sealed.json'),time=time.time(),target_assessment_loaded=False))
    records=[]
    for x in raw:
        for sid in ([0,1,2] if x['seed']==-1 else [x['seed']]):
            for b in CAPS:
                records.append({k:x[k] for k in ['stage','slug','VM','H','K','method','tag']}|dict(seed=sid,budget=b,arch=choose(x['scores'],x['H'],b),deterministic=x['seed']==-1))
    targets=[x for x in records if x['stage'] in ['E','azure']]
    receipts={};casemap={}
    for sh in range(4):
        for stage in ['E','azure']:
            casemap.update({(stage,v['slug']):v for v in cases(sh,stage)})
            for v in read(R24/'outputs'/f'quality_receipts_{stage}_{sh}.json'):receipts[stage,v['slug'],v['arch']]=v
    truths={};metrics={};max_error=0.;used=[]
    for stage,slug,i in sorted({(x['stage'],x['slug'],x['arch']) for x in targets}):
        rec=receipts[stage,slug,i]
        assert sha(rec['prediction'])==rec['prediction_sha256'] and sha(rec['state'])==rec['state_sha256']
        if (stage,slug) not in truths:
            carrier=BO/'future_carriers'/stage/(slug+'.bin');assert sha(carrier)==rec['future_sha256'];truths[stage,slug]=base.truth(casemap[stage,slug],carrier.read_bytes())[0]
        with np.load(rec['prediction']) as z:
            assert np.array_equal(z['truth'],truths[stage,slug]);err=z['prediction'].astype(float)-z['truth'].astype(float)
        point=np.square(err).reshape(len(err),-1).mean(1);m=dict(MSE=float(np.square(err).mean()),MAE=float(abs(err).mean()),Worst10=float(np.sort(point)[-max(1,round(.1*len(point))):].mean()))
        max_error=max(max_error,max(abs(m[k]-rec['metrics'][k]) for k in m));metrics[stage,slug,i]=m;used.append(rec)
    assert max_error<1e-8
    df=pd.DataFrame([x|metrics[x['stage'],x['slug'],x['arch']] for x in targets]);df['variant']=df['tag']+'/'+df['method']
    assert not df.duplicated(['stage','slug','seed','budget','variant']).any()
    prior=pd.read_csv(R27/'outputs/tables/all_task_metrics.csv')
    for method,measure,pm in [('NTK-Q','weighted_Q','L0D0C0'),('NTK-P','full_prefix','L0D0C0'),('R25-Response-select-Q','weighted_Q','L0D0C1'),('R25-Response-P-frozen','full_prefix','L0D0C1'),('Exhaustive-U50-P','full_prefix','L1D1C0')]:
        a=df[df.method==method];b=prior[(prior.measure==measure)&(prior.method==pm)];z=a.merge(b,on=['stage','slug','seed','budget'],suffixes=('_new','_old'));assert len(z)==2160 and (z.arch_new==z.arch_old).all(),method
    scales=df[df.method=='NTK-Q'].groupby(['stage','H','K','budget']).MSE.mean().rename('normscale').reset_index();df=df.merge(scales,on=['stage','H','K','budget']);df['risk']=df.MSE/df.normscale
    tab=OUT/'tables';tab.mkdir(exist_ok=True);df.to_csv(tab/'all_task_metrics.csv',index=False)
    cells=[]
    for keys,g in df.groupby(['variant','tag','method','stage','seed','budget']):
        assert len(g)==120;cells.append(dict(zip(['variant','tag','method','stage','seed','budget'],keys))|dict(MSE=float(g.MSE.mean()),MAE=float(g.MAE.mean()),Worst10=float(g.Worst10.mean()),CVaR10=float(g.MSE.nlargest(12).mean()),risk=float(g.risk.mean())))
    cells=pd.DataFrame(cells);cells.to_csv(tab/'metrics_by_seed_budget.csv',index=False);platform=cells.groupby(['variant','tag','method','stage'])[['MSE','MAE','Worst10','CVaR10','risk']].mean().reset_index();platform.to_csv(tab/'platform_metrics.csv',index=False)
    pairs=[]
    allvariants=list(df.variant.unique())
    for v in allvariants:pairs.append((v,'main/NTK-Q','vs_original'))
    for v in allvariants:pairs.append((v,'main/NTK-P','vs_full_NTK'))
    for b in ['main/ScoreJoint-P','main/PolyJoint-P','main/GlobalJoint-P','main/JointRefresh-P','main/EndFinite-P','main/ResponseEnd-P','main/ResponseJoint-Q','reference/R25-Response-select-Q','reference/R25-Response-P-frozen','reference/Exhaustive-U50-P']:
        pairs.append(('main/ResponseJoint-P',b,'mechanism'))
    for v,b in [('main/JointRefresh-P','main/EndFinite-P'),('diagnostic/Joint-alpha-at-Q','main/ResponseJoint-P'),('diagnostic/Joint-alpha-on-End','main/ResponseJoint-P')]:pairs.append((v,b,'intervention'))
    for b in ['ScoreJoint-P','PolyJoint-P','ResponseEnd-P']:pairs.append(('matched/ResponseJoint-P','matched/'+b,'matched_learning'))
    comparisons=[];objects=[];changes=[]
    for va,vb,kind in pairs:
        z=df[df.variant==va].merge(df[df.variant==vb],on=['stage','slug','VM','H','K','seed','budget'],suffixes=('_a','_b'));assert len(z)==2160,(va,vb,len(z))
        ob=z.groupby(['stage','VM'])[['risk_a','risk_b']].mean().reset_index();a=ob.groupby('stage').risk_a.mean().mean();b=ob.groupby('stage').risk_b.mean().mean();gain=1-a/b
        rng=np.random.default_rng(20261128);ra=[];rb=[]
        for stage in ['E','azure']:
            g=ob[ob.stage==stage].sort_values('VM');ii=rng.integers(0,30,(2000,30));ra.append(g.risk_a.to_numpy()[ii].mean(1));rb.append(g.risk_b.to_numpy()[ii].mean(1))
        ci=np.quantile(1-np.mean(ra,0)/np.mean(rb,0),[.025,.975]);sg=[1-g.groupby('stage').risk_a.mean().mean()/g.groupby('stage').risk_b.mean().mean() for _,g in z.groupby('seed')]
        ob['improvement']=ob.risk_b-ob.risk_a;best=ob.sort_values('improvement',ascending=False).iloc[0];rest=ob[~((ob.stage==best.stage)&(ob.VM==best.VM))];leave=1-rest.groupby('stage').risk_a.mean().mean()/rest.groupby('stage').risk_b.mean().mean()
        ch=z[z.arch_a!=z.arch_b];comparisons.append(dict(variant=va,reference=vb,kind=kind,gain=float(gain),ci_low=float(ci[0]),ci_high=float(ci[1]),seed_gains=[float(s) for s in sg],positive_seeds=sum(s>0 for s in sg),changed=len(ch),future_better=int((ch.MSE_a<ch.MSE_b).sum()),future_worse=int((ch.MSE_a>ch.MSE_b).sum()),improved_objects=int((ob.improvement>1e-12).sum()),harmed_objects=int((ob.improvement< -1e-12).sum()),leave_best_out_gain=float(leave),best_object=str(best.VM),best_stage=best.stage))
        objects+=ob.assign(variant=va,reference=vb,kind=kind).to_dict('records');changes+=ch[['stage','slug','VM','H','K','seed','budget','arch_a','arch_b','MSE_a','MSE_b']].assign(variant=va,reference=vb,kind=kind).to_dict('records')
    pd.DataFrame(comparisons).to_csv(tab/'comparisons.csv',index=False);pd.DataFrame(objects).to_csv(tab/'object_effects.csv',index=False);pd.DataFrame(changes).to_csv(tab/'changed_choices.csv',index=False)
    # Historical fitting and validation choices are a separate bridge, never independent target validation.
    hist=c.hist();bridge=[]
    for x in records:
        if x['stage'] not in ['C','D']:continue
        q=hist[x['stage']][x['slug']][str(x['arch'])]['assessment_mse'];bridge.append(x|dict(MSE=q))
    pd.DataFrame(bridge).to_csv(tab/'historical_choices.csv',index=False)
    write(OUT/'evaluated_candidate_metrics.json',[dict(stage=s,slug=t,arch=i,**m) for (s,t,i),m in metrics.items()])
    write(OUT/'prediction_receipts.json',used);write(OUT/'metrics_summary.json',dict(status='PASS',tasks=240,objects=60,rows=len(df),variants=df.variant.nunique(),predictions=len(metrics),metric_error=max_error,original_references_exact=True,comparisons=comparisons,seconds=time.time()-tic,new_actual_U50=0))
    print('R28_METRICS_PASS',flush=True)

if __name__=='__main__':run()
