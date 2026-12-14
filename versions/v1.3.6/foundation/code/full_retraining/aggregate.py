"""Build paper-compatible tables solely from this run's new predictions and selections."""
from common import *
from select_core import feasible_order
from statistics_math import paired_summary,bootstrap
import pandas as pd
from functools import lru_cache
DATA=OUT/'publication_data'
ADAPT={'StandardFT':'StandardFT','BackboneState':'EarlyAdapt','OutputCalibration':'OutputCalib','ExternalBypass':'ExternalBypass','Unrestricted':'unrestricted_full','FullAdaptation':'SPA','MarginalVariance':'MarginalVariance','FixedChannel0':'FixedChannel0','NoResponseReconstruction':'NoResponseReconstruction'}
SELECT={'RA':'RA','ZeroStep':'ZeroStep','RefMargin':'MSA','FullVal':'FullVal','NTKP':'NTK','PairKNN':'Pair','RGMS':'RGMS'}
EXT={'ZeroStep':'ZeroStep','RefMargin':'MSA','FullVal':'FullVal','NTKQ':'NTKQ','NTKP':'NTKP','PairKNN':'PairKNN','RGMS':'RGMS'}
BUDGETS=list(FROZEN['deployment_budgets']);METRICS=['MSE','MAE','Worst10']

def csv(name,data):
    DATA.mkdir(parents=True,exist_ok=True);frame=data if isinstance(data,pd.DataFrame) else pd.DataFrame(data);frame.to_csv(DATA/name,index=False);return frame

@lru_cache(maxsize=300)
def bank(stage,slug):return {r['arch']:r for r in read(OUT/'all_bank_evaluation'/stage/slug/'complete.json')['rows']}

def metric_summary(frame,center='VM'):
    return {m:float(frame.groupby(center)[m].mean().mean()) for m in METRICS}|dict(CVaR10=float(frame.MSE.nlargest(max(1,round(.1*len(frame)))).mean()))

def wide_events():
    events=[];decisions=[]
    for stage in ('E','azure','ufcg'):
        for c in cases(stage):
            s=read(OUT/'selection'/stage/c['slug']/'complete.json');e=read(OUT/'evaluation'/stage/c['slug']/'future_complete.json')
            by={(r['arch'],r['adaptation']):r for r in e['rows']};sc=by[-1,'StandaloneCPU']
            if stage=='ufcg':
                with np.load(OUT/'evaluation'/stage/c['slug']/'predictions.npz') as z:n_valid=len(z['truth'])
            for bi,r in enumerate(s['rows']):
                row={k:c[k] for k in ('slug','VM','H','K')};row.update(stage=stage,budget=r['budget'],normalization_NTKQ_arch=r['choices']['NTKQ'],normalization_NTKQ_MSE=bank(stage,c['slug'])[r['choices']['NTKQ']]['MSE'])
                if stage=='ufcg':row.update(cohort='ufcg',project=c['project'],intake=c.get('intake',0),n_valid=n_valid)
                for m in METRICS:row[m+'_standalone_cpu']=sc[m]
                for method,key in (EXT if stage=='ufcg' else SELECT).items():
                    i=r['choices'][method];row['arch_'+key]=i
                    for method_a,key_a in ADAPT.items():
                        v=by[i,method_a]
                        for m in METRICS:row[f'{m}_{key}__{key_a}']=v[m]
                for extra in ('RefreshedVal','UngatedConsensus'):
                    row[f'MSE_{extra}__StandardFT']=bank(stage,c['slug'])[r['choices'][extra]]['MSE']
                events.append(row)
                if stage!='ufcg':
                    decisions.append(dict(sh=[(1,10),(1,20),(4,10),(4,20)].index((c['H'],c['K'])),stage=stage,slug=c['slug'],bi=bi,scope='full',VM=c['VM'],arm='Match',orig=r['rgms']['initial_arch'],top=r['rgms']['consensus_arch'],margin=r['rgms']['direct_margin'],pick=r['choices']['RGMS']))
    frame=pd.DataFrame(events);dev=frame[frame.stage!='ufcg'].copy();ext=frame[frame.stage=='ufcg'].copy()
    keys=['stage','H','K','budget'];dev['normscale']=dev.groupby(keys).normalization_NTKQ_MSE.transform('mean')
    den=ext.groupby(['cohort','H','K','budget','project']).normalization_NTKQ_MSE.mean().groupby(['cohort','H','K','budget']).mean().rename('normscale').reset_index()
    ext=ext.merge(den,on=['cohort','H','K','budget'],validate='many_to_one')
    for df,mapping in ((dev,SELECT),(ext,EXT)):
        assert (df.normscale>0).all();df['standalone_cpu']=df.MSE_standalone_cpu/df.normscale
        for key in mapping.values():
            for a in ADAPT.values():df[key+'__'+a]=df['MSE_'+key+'__'+a]/df.normscale
        for extra in ('RefreshedVal','UngatedConsensus'):df[extra+'__StandardFT']=df['MSE_'+extra+'__StandardFT']/df.normscale
    assert len(dev)==720 and len(ext)==144
    csv('deployment_events_720.csv.gz',dev);csv('external_deployments.csv.gz',ext);csv('selection_decisions.csv.gz',decisions)
    csv('normalization_denominators.csv',pd.concat([dev[['stage','H','K','budget','normscale']],ext[['stage','H','K','budget','normscale']]]).drop_duplicates())
    return dev,ext

def coupling(dev):
    rows=[];comparisons=[]
    for s in SELECT.values():
        for a in ('StandardFT','EarlyAdapt','OutputCalib','ExternalBypass','unrestricted_full','SPA'):
            name=s+'__'+a;v=dev.groupby(['stage','VM'])[name].mean();ra=paired_summary(dev,name,'RA__StandardFT');cpu=paired_summary(dev,name,'standalone_cpu')
            rows.append(dict(selector=s,instantiation=a,dev_risk=float(v.groupby(level=0).mean().mean()),E_risk=float(v.loc['E'].mean()),azure_risk=float(v.loc['azure'].mean()),gain_vs_RA_StandardFT_pct=ra['gain_pct'],dejump_vs_RA_StandardFT_pct=ra['dejump_pct'],gain_vs_standalone_cpu_pct=cpu['gain_pct'],dejump_vs_standalone_cpu_pct=cpu['dejump_pct']))
        if s!='RGMS':
            for a,group in (('SPA','Selector_under_SPA'),('StandardFT','M1_under_StandardFT')):
                comparisons.append(dict(group=group,new='RGMS+'+a,ref=s+'+'+a,**paired_summary(dev,'RGMS__'+a,s+'__'+a)))
        for a in ('StandardFT','EarlyAdapt','OutputCalib','ExternalBypass','unrestricted_full'):
            comparisons.append(dict(group='M2_across_selectors',new=s+'+SPA',ref=s+'+'+a,**paired_summary(dev,s+'__SPA',s+'__'+a)))
        comparisons.append(dict(group='M2_vs_standalone_cpu',new=s+'+SPA',ref='standalone_cpu',**paired_summary(dev,s+'__SPA','standalone_cpu')))
    # Preserve all 62 original paired comparisons, including their original CIs.
    for col,label in [('RA__StandardFT','RA-direct+StandardFT'),('ZeroStep__StandardFT','Zero-step-val+StandardFT'),
                      ('MSA__StandardFT','MSA-original+StandardFT'),('FullVal__StandardFT','Full-val+StandardFT'),
                      ('NTK__StandardFT','NTK-P+StandardFT'),('Pair__StandardFT','PairKNN+StandardFT'),
                      ('RGMS__StandardFT','RGMS+StandardFT'),('standalone_cpu','standalone_cpu')]:
        comparisons.append(dict(group='EndToEnd_MSA_DTI',new='RGMS+SPA',ref=label,**paired_summary(dev,'RGMS__SPA',col)))
    assert len(comparisons)==62
    csv('coupling_matrix_risk.csv',rows);csv('pairwise_comparisons.csv',comparisons)

def baselines(dev,ext):
    records=[];native=[];filtered=[];unified=[];same_bank=[]
    names={'PTFT':'PT-FT','TNAS':'T-NAS-style','HMetaNAS':'H-Meta-NAS-style（修正）','PAVE':'PAVE-style','LEAD':'LEAD-style（完整NTK）','RA':'Reuse-Aware-style','ZeroStep':'零步验证选型','FullVal':'全部适配后验证'}
    unified_names={'PTFT':'PT-FT','TNAS':'T-NAS-style','HMetaNAS':'H-Meta-NAS-shared','PAVE':'PAVE-formula',
                   'LEAD':'LEAD-full-NTK','RA':'Reuse-Aware (RA-direct)','FullVal':'Full-validation (StandardFT)'}
    for stage in ('E','azure'):
        for c in cases(stage):
            s=read(OUT/'selection'/stage/c['slug']/'complete.json');d=read(OUT/'baseline_evaluation'/stage/c['slug']/'future_complete.json')
            with np.load(OUT/'baseline_evaluation'/stage/c['slug']/'predictions.npz') as arrays:n_valid=len(arrays['truth'])
            for r in d['rows']:
                if r['method'] in ('PAVE','LEAD'):
                    raw=bank(stage,c['slug'])[r['native_arch']]
                else:raw=r
                identity={k:c[k] for k in ('slug','VM','H','K')}|dict(stage=stage,budget=r['budget'],method=r['method'],n_valid=n_valid)
                records.append(identity|dict(arch=r['native_arch'],feasible=r['native_feasible'],params=PROFILE[c['H'],r['native_arch']][0],mops=PROFILE[c['H'],r['native_arch']][1],**{m:raw[m] for m in METRICS}))
                filtered.append(identity|dict(arch=r['arch'],feasible=r['native_feasible'],**{m:r[m] for m in METRICS}))
            for r in s['rows']:
                for method in ('RA','ZeroStep','FullVal'):
                    i=r['choices'][method];native_i=i
                    if method=='RA':
                        values=s['scores']['RA'];native_i=min(FROZEN['candidate_bank'],key=lambda q:(values[FROZEN['candidate_bank'].index(q)],*PROFILE[c['H'],q],q))
                    cap=FROZEN['deployment_budgets'][r['budget']];feasible=PROFILE[c['H'],native_i][0]<=cap['max_parameters'] and PROFILE[c['H'],native_i][1]<=cap['max_operations']
                    ident={k:c[k] for k in ('slug','VM','H','K')}|dict(stage=stage,budget=r['budget'],method=method,n_valid=n_valid)
                    records.append(ident|dict(arch=native_i,feasible=feasible,params=PROFILE[c['H'],native_i][0],mops=PROFILE[c['H'],native_i][1],**{m:bank(stage,c['slug'])[native_i][m] for m in METRICS}))
                    filtered.append(ident|dict(arch=i,feasible=feasible,**{m:bank(stage,c['slug'])[i][m] for m in METRICS}))
    raw=pd.DataFrame(records);flt=pd.DataFrame(filtered);saved=raw.copy();saved['method']=saved.method.map(names);csv('primary_task_scores.csv',saved)
    cn={'tight':'紧','medium':'中','loose':'宽'}
    for method in names:
        for budget in BUDGETS:
            nr=dict(method=names[method],budget=cn[budget]);fr=nr.copy()
            for stage,label in (('E','bitbrains'),('azure','azure')):
                g=raw[(raw.method==method)&(raw.budget==budget)&(raw.stage==stage)];f=flt[(flt.method==method)&(flt.budget==budget)&(flt.stage==stage)];assert len(g)==len(f)==120
                n=int(g.feasible.sum());a=metric_summary(g);b=metric_summary(f)
                nr[label+'_feasible']=f'{n}/120';fr[label+'_feasible']='120/120'
                for metric in (*METRICS,'CVaR10'):
                    nr[label+'_'+metric.lower()+'_x1000']=1000*a[metric] if n==120 else 'N/F';fr[label+'_'+metric.lower()+'_x1000']=1000*b[metric]
                if method in unified_names:
                    unified.append(dict(stage=stage,budget=budget,method=unified_names[method],feasible=n,**(a if n==120 else {m:float('nan') for m in (*METRICS,'CVaR10')})))
                if method in ('RA','PAVE','LEAD'):unified.append(dict(stage=stage,budget=budget,method=names[method]+' (budget-filtered)',feasible=120,**b))
            native.append(nr)
            if method not in ('PTFT','TNAS','HMetaNAS'):same_bank.append(fr)
    csv('primary_baselines.csv',native);csv('same_bank_control.csv',same_bank)
    for (stage,budget),g in dev.groupby(['stage','budget']):
        for col,label in [('MSA__StandardFT','Original MSA-DTI'),('ZeroStep__StandardFT','Zero-step-val (StandardFT)'),
                          ('NTK__StandardFT','NTK-P (StandardFT)'),('Pair__StandardFT','PairKNN (StandardFT)'),
                          ('RGMS__StandardFT','RGMS + Standard-FT'),('RA__SPA','Reuse-Aware + SPA'),
                          ('ZeroStep__SPA','Zero-step-Val + SPA'),('MSA__SPA','Ref-Margin + SPA'),
                          ('FullVal__SPA','Full-Val + SPA'),('NTK__SPA','NTK-P + SPA'),('Pair__SPA','Pair-kNN + SPA'),
                          ('RGMS__OutputCalib','RGMS + Output-Calib-Only'),('RGMS__ExternalBypass','RGMS + External-Bypass'),
                          ('RGMS__SPA','MSA-DTI (Full)'),('standalone_cpu','Standalone-CPU')]:
            f=pd.DataFrame({'VM':g.VM,**{m:g[m+'_'+col] for m in METRICS}})
            unified.append(dict(stage=stage,budget=budget,method=label,feasible=120,**metric_summary(f)))
    csv('unified_benchmark_summary.csv',unified)
    erows=[];labels={'NTKQ':'NTK-Q (StandardFT)','ZeroStep':'Zero-step-val (StandardFT)','MSA':'Original MSA-DTI (StandardFT)','FullVal':'Full-validation (StandardFT)','NTKP':'NTK-P (StandardFT)','PairKNN':'PairKNN (StandardFT)','RGMS':'RGMS + Standard-FT'}
    for budget,g in ext.groupby('budget'):
        for col,label in [('standalone_cpu','standalone_cpu'),('RGMS__SPA','MSA-DTI (Full)'),('RGMS__OutputCalib','RGMS + Output-Calib-Only'),('RGMS__ExternalBypass','RGMS + External-Bypass')]+[(k+'__StandardFT',label) for k,label in labels.items()]:
            f=pd.DataFrame({'project':g.project,**{m:g[m+'_'+col] for m in METRICS}})
            erows.append(dict(cohort='ufcg',budget=budget,n_tasks=len(g),n_projects=g.project.nunique(),method=label,**metric_summary(f,'project'),norm_risk=float(g.groupby('project')[col].mean().mean())))
    csv('external_prospective_summary.csv',erows)

def sensitivity(dev):
    scale=dev.set_index(['stage','slug','budget']).normscale.to_dict();chosen=[]
    for sh in range(4):chosen.extend(read(OUT/'sensitivity'/f'choices_{sh}.json')['rows'])
    hist=[];caps=[]
    for r in chosen:
        if r['kind']=='routing_population':continue
        v=bank(r['stage'],r['slug'])[r['arch']]['MSE'];row=r|dict(MSE=v,risk=v/scale[r['stage'],r['slug'],r['budget']])
        (hist if r['kind']=='history' else caps).append(row)
    hf=csv('history_sensitivity_events.csv',hist);cf=csv('single_cap_events.csv',caps);hr=[]
    for n,g in hf.groupby('n_hist',sort=True):
        records=[]
        for rep,f in g.groupby('rep'):
            risk=f.groupby(['stage','VM']).risk.mean().groupby('stage').mean();med=f[(f.stage=='E')&(f.budget=='medium')].groupby('VM').MSE.mean().mean()*1000
            records.append(dict(E_risk=risk['E'],A_risk=risk['azure'],dev_risk=risk.mean(),E_med_mse=med))
        frame=pd.DataFrame(records);hr.append(dict(n_hist=int(n),runs=len(records),**{k:[float(frame[k].mean()),float(frame[k].std(ddof=0))] for k in frame}))
    cr=[]
    for b in BUDGETS:
        cap=FROZEN['deployment_budgets'][b];g=cf[cf.budget==b];both=g[g.cap_mode=='both'].set_index('slug').arch.to_dict()
        for mode,label in [('both','Both limits'),('operations','Operations limit only'),('parameters','Parameters limit only')]:
            f=g[g.cap_mode==mode];par=np.array([PROFILE[r.H,r.arch][0]<=cap['max_parameters'] for r in f.itertuples()]);ops=np.array([PROFILE[r.H,r.arch][1]<=cap['max_operations'] for r in f.itertuples()])
            cr.append(dict(budget=b.capitalize(),mode=label,feas=len(feasible_order(1,b,mode)),compliant=int((par&ops).sum()),viol_p=int((~par).sum()),viol_f=int((~ops).sum()),changed=sum(r.arch!=both[r.slug] for r in f.itertuples()),mse=float(f.groupby('VM').MSE.mean().mean()*1000)))
    controls=[('OutputCalib','Output Calib. only (w/o channel)'),('NoResponseReconstruction','No response reconstruction'),('FixedChannel0','Fixed channel index 0'),('MarginalVariance','Marginal-variance channel'),('ExternalBypass','External bypass (+params/ops)')]
    names=['RGMS__SPA']+['RGMS__'+a for a,_ in controls];centers=dev.groupby(['stage','VM'])[names].mean();draws=bootstrap(centers);mean=centers.groupby(level='stage').mean().mean();criteria=[]
    for a,label in controls:
        ref='RGMS__'+a;lo,hi=np.quantile(100*(1-draws.RGMS__SPA/draws[ref]),[.025,.975]);criteria.append(dict(label=label,ctrl_risk=float(mean[ref]),ours_risk=float(mean.RGMS__SPA),gain_pct=float(100*(1-mean.RGMS__SPA/mean[ref])),lo=float(lo),hi=float(hi)))
    routing=read(OUT/'routing/summary.json')
    write(DATA/'sensitivity_summary.json',dict(hist_sensitivity=hr,single_cap=cr,family_fidelity=routing['family_fidelity'],channel_criteria=criteria,CI_protocol=dict(main='4000 paired center bootstrap, seed 20261123',routing_controls='Original 10000 multinomial stratified center bootstrap, seed 62011')))

def diagnostic_tables(dev):
    scale=dev[(dev.stage=='E')&(dev.budget=='medium')].set_index('slug').normscale.to_dict()
    for kind in ('B','A1','A2_A3_A4'):
        rows=[]
        for c in cases('E'):
            folder=OUT/'diagnostics'/kind/c['slug'];meta=read(folder/'future_complete.json')
            for r in meta['rows']:
                rows.append({k:c[k] for k in ('slug','VM','H','K')}|r|dict(stage='E',budget='medium',normscale=scale[c['slug']],norm_risk=r['MSE']/scale[c['slug']]))
        df=csv('diagnostic_'+kind+'_events.csv',rows);summary=[]
        columns=['V_requested','selector','adaptation'] if kind=='A1' else ['name']
        for keys,g in df.groupby(columns,sort=False):
            keys=keys if isinstance(keys,tuple) else (keys,)
            summary.append(dict(zip(columns,keys))|metric_summary(g)|dict(n_tasks=len(g),n_centers=g.VM.nunique(),norm_risk=float(g.groupby('VM').norm_risk.mean().mean())))
        csv('diagnostic_'+kind+'_summary.csv',summary)

def main():
    dev,ext=wide_events();coupling(dev);baselines(dev,ext);sensitivity(dev);diagnostic_tables(dev)
    import diagnostic_reports
    diagnostic_reports.build(dev,ext)
    timing=read(OUT/'timing/summary118.json');write(DATA/'timing_summary.json',timing)
    profiles={str(h):{str(i):dict(parameters=PROFILE[h,i][0],operations=PROFILE[h,i][1]) for i in FROZEN['candidate_bank']} for h in (1,4)};write(DATA/'budget_resource_profiles.json',profiles)
    files={p.name:file_hash(p) for p in DATA.iterdir() if p.is_file()};write(OUT/'publication_data_receipt.json',dict(status='GENERATED_FROM_NEW_RESULTS',files=files,frozen_results_used_as_inputs=False,time=time.time()))
    print('FRESH_PUBLICATION_DATA_COMPLETE',len(files),flush=True)

if __name__=='__main__':main()
