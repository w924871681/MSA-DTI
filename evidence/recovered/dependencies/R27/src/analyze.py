from context import *
import itertools,pandas as pd

def key(row):return row['stage'],row['slug'],int(row['seed']),row['measure'],row['method']

def analyze():
    tic=time.time();assert read(OUT/'production_complete.json')['status']=='COMPLETE'
    write(OUT/'analysis_execution.json',source_receipt(__file__))
    tables=OUT/'tables';tables.mkdir(exist_ok=True)
    cases=[];scores=[];choices=[];fidelity=[];checked={};receipts={};rawerr=0.;identityerr=0.;numerical_q=[];partial_derivatives=[]
    def verify(p,expected):
        p=str(p)
        if p not in checked:checked[p]=sha(p)
        assert checked[p]==expected,p
    for sh in range(4):
        completed=read(OUT/f'completed_{sh}.json');assert completed['status']=='PASS'
        for stage in ['E','azure']:
            cas,rows,zs,look=prepare(sh,stage);receipts.update({(stage,sl,i):v for (sl,i),v in look.items()})
            for ti,(ca,row) in enumerate(zip(cas,rows)):
                p=OUT/'cases'/stage/(ca['slug']+'.json');entry=next(x for x in completed['cases'] if x['path']==str(p));verify(p,entry['sha256']);rec=read(p);assert rec['status']=='PASS';cases.append(rec)
                for v in rec['inputs']:verify(v['path'],v['sha256'])
                arrays={name:[] for name in ['source','actual','ntk','calibrated','linear']}
                for v in rec['responses']:
                    verify(v['path'],v['sha256'])
                    for x in [v['source'],v['adapted']]:verify(x['path'],x['sha256'])
                    with np.load(v['path']) as z:
                        for name in arrays:arrays[name].append(z[name])
                    if v['audit'] is not None:partial_derivatives.append(dict(stage=stage,slug=ca['slug'],arch=v['arch'],**v['audit']))
                arrays={name:np.stack(v) for name,v in arrays.items()};arrays['calibrated']=np.moveaxis(arrays['calibrated'],1,0)
                sp=c.spec(stage,ca['slug']);ix=sp['indices'];h=ca['H'];nq=len(ix)*h;pre=base.prefix(stage,ca)
                full={name:v.reshape((3,len(BANK),-1) if name=='calibrated' else (len(BANK),-1)) for name,v in arrays.items()}
                qq=dict(source=sp['y'].reshape(1,-1)-zs[0]['rq'][ti,:,:nq],actual=zs[0]['actual_delta'][ti,:,:nq],ntk=zs[0]['delta0'][ti,:,:nq],calibrated=np.stack([z['delta'][ti,:,:nq] for z in zs]),linear=arrays['linear'][:,ix].reshape(len(BANK),-1))
                sl={key(x):x for x in rec['scores']}
                for measure in CFG['measures']:
                    z=full if measure=='full_prefix' else qq;y=pre['yv'].reshape(-1) if measure=='full_prefix' else sp['y'].reshape(-1)
                    w=np.ones(len(y))/len(y) if measure!='weighted_Q' else np.repeat(sp['beta'].astype(float)/h,h)
                    for sid in range(3):
                        u=z['calibrated'][sid]-z['ntk'];a=z['actual']-z['linear'];b=z['linear']-z['ntk']
                        identityerr=max(identityerr,float(abs(z['actual']-z['calibrated'][sid]-a-b+u).max()))
                        for l,d,cal in itertools.product([0,1],repeat=3):
                            # Independent affine form of the response intervention.
                            response=(1-d-cal)*z['ntk']+(d-l)*z['linear']+l*z['actual']+cal*z['calibrated'][sid]
                            sc=np.einsum('ij,j->i',(y[None,:]-z['source']-response)**2,w)
                            expected=sl[stage,ca['slug'],sid,measure,f'L{l}D{d}C{cal}']['scores'];rawerr=max(rawerr,float(abs(sc-expected).max()))
                            assert np.allclose(sc,expected,rtol=0,atol=1e-9)
                for sid in range(3):
                    for cal in [0,1]:
                        de=arrays['calibrated'][sid,:,ix] if False else arrays['calibrated'][sid][:,ix]
                        if not cal:de=arrays['ntk'][:,ix]
                        err=sp['y'][None]-arrays['source'][:,ix]-de;w=np.repeat(sp['beta'].astype(float)/h,h);ds=(err.reshape(len(BANK),-1)**2*w).sum(1)
                        cached=np.array(sl[stage,ca['slug'],sid,'weighted_Q',f'L0D0C{cal}']['scores'])
                        numerical_q.append(dict(stage=stage,slug=ca['slug'],seed=sid,calibration=cal,error=float(abs(ds-cached).max()),changed_budgets=sum(choose(ds,h,b)!=choose(cached,h,b) for b in CAPS)))
                for x in rec['choices']:
                    assert x['arch']==choose(sl[key(x)]['scores'],h,x['budget'])
                scores+=rec['scores'];choices+=rec['choices'];fidelity+=rec['fidelity']
        log('audit_responses',shard=sh,cases=len(cases))
    assert len(cases)==240 and identityerr<1e-12 and rawerr<1e-9
    # Verify parent selection endpoints exactly, before reading assessment scores.
    selected=pd.DataFrame(choices);parent=pd.read_csv(R26/'outputs/tables/all_task_metrics.csv')
    for method,pm in [('L0D0C0','NTK-fixed'),('L0D0C1','A-ref')]:
        a=selected[(selected.method==method)&(selected.measure=='weighted_Q')];b=parent[parent.method==pm]
        on=['stage','slug','budget']+(['seed'] if pm=='A-ref' else [])
        zz=a.merge(b,on=on,suffixes=('_new','_old'));assert len(zz)==2160 and (zz.arch_new==zz.arch_old).all()
    write(OUT/'response_audit.json',dict(status='PASS',cases=len(cases),factor_score_error=rawerr,response_sum_error=identityerr,partial_derivatives=partial_derivatives,numerical_Q=numerical_q,original_Q_choices_exact=True))
    # Recompute all used assessment metrics from immutable saved predictions.
    future={};mets={};used=[];truths={};maxmet=0.;casemap={(x['scores'][0]['stage'],x['task']['slug']):x['task'] for x in cases}
    for stage,slug,i in sorted({(x['stage'],x['slug'],x['arch']) for x in choices}):
        rec=receipts[stage,slug,i];verify(rec['prediction'],rec['prediction_sha256']);verify(rec['state'],rec['state_sha256'])
        if (stage,slug) not in truths:
            ca=casemap[stage,slug];p=BO/'future_carriers'/stage/(slug+'.bin');verify(p,rec['future_sha256']);truths[stage,slug]=base.truth(ca,p.read_bytes())[0]
        with np.load(rec['prediction']) as z:
            assert np.array_equal(z['truth'],truths[stage,slug]);error=z['prediction'].astype(float)-z['truth'].astype(float)
        point=np.square(error).reshape(len(error),-1).mean(1)
        m=dict(MSE=float(np.square(error).mean()),MAE=float(abs(error).mean()),Worst10=float(np.sort(point)[-max(1,round(.1*len(point))):].mean()))
        maxmet=max(maxmet,max(abs(m[k]-rec['metrics'][k]) for k in m));mets[stage,slug,i]=m;used.append(rec)
    assert maxmet<1e-8
    df=pd.DataFrame([x|mets[x['stage'],x['slug'],x['arch']] for x in choices]);df['variant']=df.measure+'/'+df.method
    reference=df[(df.measure=='weighted_Q')&(df.method=='L0D0C0')]
    scales=reference.groupby(['stage','H','K','budget']).MSE.mean().rename('normscale').reset_index()
    df=df.merge(scales,on=['stage','H','K','budget']);df['risk']=df.MSE/df.normscale
    df.to_csv(tables/'all_task_metrics.csv',index=False);pd.DataFrame(scores).to_json(tables/'scores.json',orient='records');pd.DataFrame(fidelity).to_csv(tables/'response_fidelity.csv',index=False)
    cells=[]
    for keys,g in df.groupby(['variant','measure','method','seed','stage','budget']):
        assert len(g)==120;cells.append(dict(zip(['variant','measure','method','seed','stage','budget'],keys))|dict(MSE=g.MSE.mean(),MAE=g.MAE.mean(),Worst10=g.Worst10.mean(),CVaR10=g.MSE.nlargest(12).mean(),risk=g.risk.mean()))
    cells=pd.DataFrame(cells);cells.to_csv(tables/'metrics_by_seed_budget.csv',index=False);platform=cells.groupby(['variant','measure','method','stage'])[['MSE','MAE','Worst10','CVaR10','risk']].mean().reset_index();platform.to_csv(tables/'platform_metrics.csv',index=False)
    sl={key(x):np.asarray(x['scores']) for x in scores};index={i:j for j,i in enumerate(BANK)}
    contrasts=[]
    for measure in CFG['measures']:
        for bits in itertools.product([0,1],repeat=3):
            m='L%dD%dC%d'%bits;contrasts.append((measure+'/'+m,'weighted_Q/L0D0C0','vs_original_NTK'))
        for factor in range(3):
            rest=[j for j in range(3) if j!=factor]
            for bb in itertools.product([0,1],repeat=2):
                lo=[0,0,0];hi=[0,0,0];hi[factor]=1
                for j,b in zip(rest,bb):lo[j]=hi[j]=b
                contrasts.append((measure+'/L%dD%dC%d'%tuple(hi),measure+'/L%dD%dC%d'%tuple(lo),'toggle_'+'LDC'[factor]))
    for bits in itertools.product([0,1],repeat=3):
        method='L%dD%dC%d'%bits
        for a,b in [('full_prefix','weighted_Q'),('uniform_Q','weighted_Q'),('full_prefix','uniform_Q')]:contrasts.append((a+'/'+method,b+'/'+method,'score_measure'))
    comparison=[];objectrows=[];changedrows=[]
    for va,vb,kind in contrasts:
        aa=df[df.variant==va];bb=df[df.variant==vb]
        z=aa.merge(bb,on=['stage','slug','VM','H','K','seed','budget'],suffixes=('_a','_b'));assert len(z)==2160
        ob=z.groupby(['stage','VM'])[['risk_a','risk_b']].mean().reset_index();gain=1-ob.groupby('stage').risk_a.mean().mean()/ob.groupby('stage').risk_b.mean().mean();diff=ob.groupby('stage').risk_b.mean().mean()-ob.groupby('stage').risk_a.mean().mean()
        rng=np.random.default_rng(20261127);na=[];nb=[]
        for stage in ['E','azure']:
            g=ob[ob.stage==stage].sort_values('VM');ii=rng.integers(0,30,(2000,30));na.append(g.risk_a.to_numpy()[ii].mean(1));nb.append(g.risk_b.to_numpy()[ii].mean(1))
        na=np.mean(na,0);nb=np.mean(nb,0);ci=np.quantile(1-na/nb,[.025,.975]);dci=np.quantile(nb-na,[.025,.975]);sg=[1-g.groupby('stage').risk_a.mean().mean()/g.groupby('stage').risk_b.mean().mean() for _,g in z.groupby('seed')]
        ch=z[z.arch_a!=z.arch_b].copy();qbetter=fullbetter=qfuturebad=fullfuturebad=0
        for row in ch.to_dict('records'):
            si=stage=row['stage'];slug=row['slug'];ni=index[row['arch_a']];oi=index[row['arch_b']]
            qgap=float(sl[stage,slug,0,'weighted_Q','L1D1C0'][ni]-sl[stage,slug,0,'weighted_Q','L1D1C0'][oi]);fgap=float(sl[stage,slug,0,'full_prefix','L1D1C0'][ni]-sl[stage,slug,0,'full_prefix','L1D1C0'][oi])
            qbetter+=qgap<0;fullbetter+=fgap<0;bad=row['MSE_a']>row['MSE_b'];qfuturebad+=bad and qgap>0;fullfuturebad+=bad and fgap>0
            changedrows.append({k:row[k] for k in ['stage','slug','VM','H','K','seed','budget','arch_a','arch_b','MSE_a','MSE_b']}|dict(variant=va,reference=vb,kind=kind,true_Q_gap=qgap,true_full_gap=fgap))
        comparison.append(dict(variant=va,reference=vb,kind=kind,gain=float(gain),ci_low=float(ci[0]),ci_high=float(ci[1]),normalized_risk_drop=float(diff),drop_ci_low=float(dci[0]),drop_ci_high=float(dci[1]),seed_gains=[float(v) for v in sg],positive_seeds=int(sum(v>0 for v in sg)),changed=len(ch),future_better=int((ch.MSE_a<ch.MSE_b).sum()),future_worse=int((ch.MSE_a>ch.MSE_b).sum()),true_Q_better=int(qbetter),true_full_better=int(fullbetter),future_and_Q_worse=int(qfuturebad),future_and_full_worse=int(fullfuturebad),improved_objects=int((ob.risk_a<ob.risk_b-1e-12).sum()),harmed_objects=int((ob.risk_a>ob.risk_b+1e-12).sum()),deterministic=va.endswith('C0') and vb.endswith('C0')))
        objectrows+=ob.assign(variant=va,reference=vb,kind=kind).to_dict('records')
    pd.DataFrame(comparison).to_csv(tables/'comparisons.csv',index=False);pd.DataFrame(changedrows).to_csv(tables/'changed_choices.csv',index=False);pd.DataFrame(objectrows).to_csv(tables/'object_effects.csv',index=False)
    # Exact telescoping score-gap attribution for original-to-calibrated selection.
    led=[];pairsummary=[]
    for rec in cases:
        ca=rec['task'];stage=rec['scores'][0]['stage'];slug=ca['slug'];h=ca['H']
        for measure in CFG['measures']:
            tru=sl[stage,slug,0,measure,'L1D1C0'];lin=sl[stage,slug,0,measure,'L0D1C0'];ntk=sl[stage,slug,0,measure,'L0D0C0']
            for sid in range(3):
                cal=sl[stage,slug,sid,measure,'L0D0C1']
                for budget in CAPS:
                    ni=index[choose(cal,h,budget)];oi=index[choose(ntk,h,budget)];gap=lambda x:float(x[ni]-x[oi])
                    values=dict(true_gap=gap(tru),linearization_score_gap=gap(lin-tru),recurrence_score_gap=gap(ntk-lin),calibration_score_gap=gap(cal-ntk));assert abs(sum(values.values())-gap(cal))<1e-9
                    led.append(dict(stage=stage,slug=slug,VM=ca['VM'],H=h,K=ca['K'],seed=sid,measure=measure,budget=budget,old_arch=BANK[oi],new_arch=BANK[ni],changed=ni!=oi,initial_gap=gap(ntk),final_gap=gap(cal),old_MSE=mets[stage,slug,BANK[oi]]['MSE'],new_MSE=mets[stage,slug,BANK[ni]]['MSE'],**values))
                    ids=[index[i] for i in c.c.feasible(h,budget)];pairs=list(itertools.combinations(ids,2));nwrong=lwrong=cwrong=corrected=damaged=0
                    for i,j in pairs:
                        sign=np.sign(tru[i]-tru[j]);nw=(ntk[i]-ntk[j])*sign<0;lw=(lin[i]-lin[j])*sign<0;cw=(cal[i]-cal[j])*sign<0
                        nwrong+=nw;lwrong+=lw;cwrong+=cw;corrected+=nw and not lw;damaged+=lw and not nw
                    pairsummary.append(dict(stage=stage,slug=slug,seed=sid,measure=measure,budget=budget,pairs=len(pairs),ntk_wrong=int(nwrong),linear_wrong=int(lwrong),calibrated_wrong=int(cwrong),recurrence_replacement_corrected=int(corrected),recurrence_replacement_damaged=int(damaged)))
    pd.DataFrame(led).to_csv(tables/'score_gap_decomposition.csv',index=False);pd.DataFrame(pairsummary).to_csv(tables/'pair_order_summary.csv',index=False)
    # Paired difference-in-differences explicitly reports factor interactions.
    ob=df.groupby(['stage','VM','variant']).risk.mean().unstack('variant');inter=[]
    for measure in CFG['measures']:
        for i,j in [(0,1),(0,2),(1,2)]:
            k=next(x for x in range(3) if x not in [i,j])
            for bit in [0,1]:
                values=[]
                for bi,bj in [(0,0),(1,0),(0,1),(1,1)]:
                    bits=[0,0,0];bits[k]=bit;bits[i]=bi;bits[j]=bj;values.append(ob[measure+'/L%dD%dC%d'%tuple(bits)])
                effects=values[3]-values[1]-values[2]+values[0];rng=np.random.default_rng(20261127);boot=[]
                for stage in ['E','azure']:
                    v=effects.loc[stage].sort_index().to_numpy();ii=rng.integers(0,30,(2000,30));boot.append(v[ii].mean(1))
                ci=np.quantile(np.mean(boot,0),[.025,.975]);inter.append(dict(measure=measure,factors='LDC'[i]+'LDC'[j],fixed_factor='LDC'[k],fixed_value=bit,interaction=float(effects.groupby(level='stage').mean().mean()),ci_low=float(ci[0]),ci_high=float(ci[1])))
    pd.DataFrame(inter).to_csv(tables/'interactions.csv',index=False)
    for x in read(OUT/'execution.json'):verify(x['path'],x['sha256'])
    write(OUT/'verified_inputs.json',[dict(path=p,sha256=h) for p,h in checked.items()]);write(OUT/'prediction_receipts.json',used)
    summary=dict(status='PASS',tasks=240,candidates=240*len(BANK),choices=len(df),variants=df.variant.nunique(),seed_values=[0,1,2],predictions=len(mets),metric_error=maxmet,factor_score_error=rawerr,response_sum_error=identityerr,numerical_Q_max_error=max(x['error'] for x in numerical_q),numerical_Q_changed=sum(x['changed_budgets'] for x in numerical_q),original_Q_choices_exact=True,new_U50=0,comparisons=comparison,interactions=inter,seconds=time.time()-tic,role='exposed diagnostics; oracle factors are not deployment algorithms',next_round=False)
    write(OUT/'summary.json',summary);write(OUT/'status.json',dict(status='COMPLETE',audit='PASS',new_U50=0,next_round=False));print('R27_ANALYSIS_PASS',flush=True)

if __name__=='__main__':analyze()
