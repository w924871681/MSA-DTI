"""Summarize all prespecified diagnostics; no new fitting or algorithm selection."""
from diagnostics import *
import pandas as pd

def main():
    for sh in range(4):assert read(OUT/f'audit_{sh}.json')['status']=='PASS'
    dest=OUT/'tables';dest.mkdir(exist_ok=True);reachrows=[];repair=[];sharing=[];sharedcases=[];cvrows=[];kp=[];history=[];noise=[]
    previous=pd.read_csv(R23/'outputs/tables/target_transfer_cases.csv');previous=previous[(previous.later_gap>1e-14)&previous.method.isin(['Response-decision-new__B5-strict__all-D','Response-decision-new__B50-strict__all-D'])]
    relevant={(int(r.H),int(r.K),*sorted([int(r.old_arch),int(r.new_arch)])) for r in previous.itertuples()}
    for sh,(h,k) in enumerate(HK):
        meta={};arrays={}
        for stage in ['E','azure']:
            p=OUT/'reach'/f'{stage}_{sh}.json';m=read(p);a=np.load(p.with_suffix('.npz'));meta[stage]=m;arrays[stage]=a
            fi,fq=selected(a['fixed'],a['quality'],h);wi,wq=selected(a['scores'],a['quality'],h);oi,oq=selected(a['quality'],a['quality'],h)
            for i,slug in enumerate(m['slugs']):
                vm=next(c['VM'] for c in cases(stage) if c['slug']==slug)
                for bi,budget in enumerate(CAPS):reachrows.append(dict(stage=stage,VM=vm,slug=slug,H=h,K=k,budget=budget,fixed_arch=BANK[fi[i,bi]],witness_arch=BANK[wi[i,bi]],oracle_arch=BANK[oi[i,bi]],fixed_MSE=fq[i,bi],witness_MSE=wq[i,bi],library_MSE=oq[i,bi],gain=fq[i,bi]-wq[i,bi],origin=m['origin'][i]))
            for r in previous[(previous.stage==stage)&(previous.H==h)&(previous.K==k)].itertuples():
                i=m['slugs'].index(r.slug);bi=list(CAPS).index(r.budget);j=BANK.index(r.new_arch);old=BANK.index(r.old_arch);yy=a['quality'][i]
                repair.append(dict(stage=stage,VM=r.VM,slug=r.slug,H=h,K=k,budget=r.budget,previous_method=r.method,seed=r.seed,old_arch=r.old_arch,wrong_arch=r.new_arch,witness_arch=BANK[wi[i,bi]],old_MSE=yy[old],wrong_MSE=yy[j],witness_MSE=wq[i,bi],better_than_wrong=bool(wq[i,bi]<yy[j]-1e-12),no_worse_than_original=bool(wq[i,bi]<=yy[old]+1e-12)))
        for p in sorted((OUT/'shared').glob(f'*_{sh}_*.json')):
            m=read(p);a=np.load(p.with_suffix('.npz'));stages=m['pool'].split('+');fixed=np.concatenate([arrays[s]['fixed'] for s in stages]);y=a['quality'];fi,fq=selected(fixed,y,h);si,sq=selected(a['scores'],y,h);wi,wq=selected(a['target'],y,h)
            sharing.append(dict(pool=m['pool'],H=h,K=k,start=m['start'],optimizer=m['optimizer'],matches=m['matches'],total=m['total'],match_fraction=m['matches']/m['total'],fixed_MSE=float(fq.mean()),witness_MSE=float(wq.mean()),shared_MSE=float(sq.mean()),initial_loss=m['trace'][0]['loss'],lowest_recorded_loss=min(t['loss'] for t in m['trace']),chosen_loss=next(t['loss'] for t in m['trace'] if t['matches']==m['matches'] and abs(t['quality']-m['attained']['mean'])<1e-12),seconds=m['seconds'],evaluations=m['evaluations']))
            ix=0
            for stage in stages:
                for slug in meta[stage]['slugs']:
                    vm=next(c['VM'] for c in cases(stage) if c['slug']==slug)
                    for bi,budget in enumerate(CAPS):sharedcases.append(dict(pool=m['pool'],stage=stage,VM=vm,slug=slug,H=h,K=k,start=m['start'],optimizer=m['optimizer'],budget=budget,fixed_MSE=fq[ix,bi],witness_MSE=wq[ix,bi],shared_MSE=sq[ix,bi],matches=bool(si[ix,bi]==wi[ix,bi])))
                    ix+=1
        cv=read(OUT/f'coverage_{sh}.json');y=np.asarray(cv['quality']);ca=[v for v in cases('C') if (v['H'],v['K'])==(h,k)]
        fixed=np.stack([enrich(read_cache('C',v),h)['d0'].cpu().numpy() for v in ca]);_,fq=selected(fixed,y,h)
        for family,items in [('response',cv['fits']),('closed_form',cv['closed_form'])]:
            for item in items:
                va=item['heldout_indices'];choices=np.array(item['fit']['last']['D']['choices'] if family=='response' else item['heldout']['choices']);q=np.take_along_axis(y[va],choices,axis=1)
                for ii,i in enumerate(va):
                    for bi,budget in enumerate(CAPS):
                        cvrows.append(dict(family=family,H=h,K=k,VM=ca[i]['VM'],slug=ca[i]['slug'],fold=item['fold'],coverage=item['coverage'],feature=item['feature'],seed=item.get('seed',-1),budget=budget,MSE=q[ii,bi],fixed_MSE=fq[i,bi],gain=(fq[i,bi]-q[ii,bi])/max(float(fq[:,bi].mean()),1e-12),source_objects='|'.join(ca[j]['VM'] for j in item['source_indices'])))
        rows=read(OUT/f'historical_windows_{sh}.json');slugs=sorted(set(v['slug'] for v in rows))
        for slug in slugs:
            items=sorted([v for v in rows if v['slug']==slug],key=lambda v:BANK.index(v['arch']));q=np.array([v['mse'] for v in items]);future=np.array([v['assessment'] for v in items])
            for mi,m in enumerate(BANK):
                for ni,n in enumerate(BANK[mi+1:],mi+1):
                    budgets=[b for b,ids in zip(CAPS,legal(h)) if mi in ids and ni in ids]
                    if not budgets:continue
                    gap=q[ni]-q[mi];tol=np.maximum(1e-10,.01*(q[ni]+q[mi])/2);sign=np.where(gap>tol,1,np.where(gap<-tol,-1,0));fg=future[ni]-future[mi];ft=max(1e-10,.01*(future[ni]+future[mi])/2);fs=int(1 if fg>ft else -1 if fg<-ft else 0)
                    typ='reversing' if 1 in sign and -1 in sign else 'stable' if bool((sign==sign[0]).all()) and sign[0]!=0 else 'ambiguous'
                    record=dict(VM=items[0]['VM'],slug=slug,H=h,K=k,arch_a=m,arch_b=n,budgets='|'.join(budgets),type=typ,sign0=int(sign[0]),sign1=int(sign[1]),sign2=int(sign[2]),gap0=gap[0],gap1=gap[1],gap2=gap[2],assessment_sign=fs,assessment_gap=fg,stable_prefix_then_assessment_reversal=bool(typ=='stable' and fs!=0 and fs!=sign[0]),R23_harmful_pair=(h,k,m,n) in relevant)
                    noise.append(record)
            for bi,(budget,ids) in enumerate(zip(CAPS,legal(h))):
                winners=[choose(q[:,j],h,budget) for j in range(3)];history.append(dict(VM=items[0]['VM'],slug=slug,H=h,K=k,budget=budget,winner0=winners[0],winner1=winners[1],winner2=winners[2],same_winner=len(set(winners))==1,assessment_winner=choose(future,h,budget)))
    frames={'reachability_cases':pd.DataFrame(reachrows),'R23_harmful_repair':pd.DataFrame(repair),'shared_fits':pd.DataFrame(sharing),'shared_cases':pd.DataFrame(sharedcases),'input_coverage_cases':pd.DataFrame(cvrows),'historical_pairs':pd.DataFrame(noise),'historical_winners':pd.DataFrame(history)}
    for name,df in frames.items():df.to_csv(dest/(name+'.csv'),index=False)
    reachdf=frames['reachability_cases'];summ=[]
    for stage,g in reachdf.groupby('stage'):
        byobj=g.groupby('VM').gain.mean();summ.append(dict(stage=stage,tasks=g.slug.nunique(),configurations=len(g),fixed_MSE=g.fixed_MSE.mean(),witness_MSE=g.witness_MSE.mean(),library_MSE=g.library_MSE.mean(),better=int((g.gain>1e-12).sum()),worse=int((g.gain<-1e-12).sum()),objects_improved=int((byobj>1e-12).sum()),objects_worse=int((byobj<-1e-12).sum())))
    pd.DataFrame(summ).to_csv(dest/'reachability_summary.csv',index=False)
    frames['shared_fits'].groupby(['pool','start','optimizer']).agg(matches=('matches','sum'),total=('total','sum'),fixed_MSE=('fixed_MSE','mean'),witness_MSE=('witness_MSE','mean'),shared_MSE=('shared_MSE','mean'),seconds=('seconds','sum')).reset_index().to_csv(dest/'shared_summary.csv',index=False)
    cdf=frames['input_coverage_cases'];contrasts=[];effects=[];rng=np.random.default_rng(20261124)
    for family,df in cdf.groupby('family'):
        for (cover,feat),g in df.groupby(['coverage','feature']):
            obj=g.groupby('VM').gain.mean();boots=obj.to_numpy()[rng.integers(0,len(obj),size=(2000,len(obj)))].mean(1)
            effects.append(dict(family=family,coverage=cover,feature=feat,gain=float(obj.mean()),ci_low=float(np.quantile(boots,.025)),ci_high=float(np.quantile(boots,.975)),objects_positive=int((obj>1e-12).sum()),objects_negative=int((obj<-1e-12).sum()),MSE=float(g.MSE.mean()),configurations=len(g)))
        pv=df.pivot(index=['VM','H','K','seed','budget'],columns=['coverage','feature'],values='gain')
        terms={'input_main':.5*((pv['hash','finite']-pv['hash','old'])+(pv['matched','finite']-pv['matched','old'])),'coverage_main':.5*((pv['matched','old']-pv['hash','old'])+(pv['matched','finite']-pv['hash','finite'])),'interaction':(pv['matched','finite']-pv['matched','old'])-(pv['hash','finite']-pv['hash','old'])}
        for name,s in terms.items():
            obj=s.groupby('VM').mean();boots=obj.to_numpy()[rng.integers(0,len(obj),size=(2000,len(obj)))].mean(1)
            contrasts.append(dict(family=family,effect=name,gain=float(obj.mean()),ci_low=float(np.quantile(boots,.025)),ci_high=float(np.quantile(boots,.975)),objects_positive=int((obj>1e-12).sum()),objects_negative=int((obj<-1e-12).sum())))
    pd.DataFrame(effects).to_csv(dest/'input_coverage_summary.csv',index=False);pd.DataFrame(contrasts).to_csv(dest/'input_coverage_contrasts.csv',index=False)
    frames['historical_pairs'].groupby(['R23_harmful_pair','type']).agg(configurations=('slug','size'),objects=('VM','nunique'),assessment_reversals=('stable_prefix_then_assessment_reversal','sum')).reset_index().to_csv(dest/'historical_stability_summary.csv',index=False)
    frames['historical_pairs'][frames['historical_pairs'].R23_harmful_pair].groupby(['H','K','arch_a','arch_b','type']).agg(objects=('VM','nunique'),assessment_reversals=('stable_prefix_then_assessment_reversal','sum')).reset_index().to_csv(dest/'relevant_pair_stability.csv',index=False)
    outputs={n:len(df) for n,df in frames.items()};write(OUT/'summary_complete.json',dict(status='COMPLETE',rows=outputs,scope='descriptive exposed-data diagnosis; object clustered exploratory intervals, no accepted algorithm'))
    sections=['# R24 四项诊断数据表','全部为已暴露数据的诊断。使用目标标签的局部系数及共享网络不得作为部署结果。区间为探索性对象聚类区间，不是独立新数据确认。']
    for name in ['reachability_summary','shared_summary','input_coverage_summary','input_coverage_contrasts','historical_stability_summary','relevant_pair_stability']:
        sections += ['\n## '+name,pd.read_csv(dest/(name+'.csv')).to_markdown(index=False,floatfmt='.8g')]
    (ROOT/'四项诊断表.md').write_text('\n\n'.join(sections),encoding='utf-8')
    print('R24_SUMMARY_COMPLETE',flush=True)
if __name__=='__main__':main()
