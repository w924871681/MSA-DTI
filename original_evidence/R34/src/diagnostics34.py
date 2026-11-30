from common34 import *
import pandas as pd

def run():
    assert read(OUT/'evaluation.json')['status']=='PASS_NUMERICAL';raw=read(OUT/'all_scores_sealed.json');df=pd.read_csv(OUT/'tables/all_task_metrics.csv');qm={(r['stage'],r['slug'],r['arch']):r['MSE'] for r in read(R30/'outputs/candidate_metrics.json')};base={(r['stage'],r['slug']):r for r in raw if r['method']=='Response'};norm=df[['stage','slug','budget','normscale']].drop_duplicates();norm={(r.stage,r.slug,r.budget):r.normscale for r in norm.itertuples()};out=[]
    for r in raw:
        if r['stage']=='D':continue
        q=np.array([qm[r['stage'],r['slug'],m] for m in BANK]);br=base[r['stage'],r['slug']]
        for bi,budget in enumerate(CAPS):
            ids=legal(r['H'])[bi];s=np.array(r['scores'][bi]);a=BANK.index(br['choices'][bi]);ii,jj=np.triu_indices(len(ids),1);g=q[ids[ii]]-q[ids[jj]];gh=s[ids[ii]]-s[ids[jj]];scale=norm[r['stage'],r['slug'],budget]
            others=ids[ids!=a];true=q[others]-q[a];pred=s[others]-s[a];positive=true>1e-12;negative=true< -1e-12
            out.append({k:r[k] for k in ['stage','slug','VM','H','K','method','origin']}|dict(budget=budget,pair_mse=float(np.mean(((gh-g)/scale)**2)) if len(g) else 0.,wrong_pair_count=int(((g*gh)<0).sum()),pair_count=len(g),false_better_than_anchor=int((positive&(pred<0)).sum()),missed_better_than_anchor=int((negative&(pred>=0)).sum()),missed_gap=float((-true[negative&(pred>=0)]).sum()/scale),false_gap=float(true[positive&(pred<0)].sum()/scale),alpha=r.get('effective_alpha',0),pair_lambda=r.get('pair_lambda',0)))
    dg=pd.DataFrame(out);dg.to_csv(OUT/'tables/pair_diagnostics.csv',index=False);summary=dg.groupby(['method','stage'])[['pair_mse','wrong_pair_count','false_better_than_anchor','missed_better_than_anchor','missed_gap','false_gap','alpha']].mean().reset_index();summary.to_csv(OUT/'tables/pair_diagnostics_summary.csv',index=False)
    outer=[];folds=[]
    for sh in range(4):
        rr=read(OUT/f'outer_{sh}.json');names=list(rr[0]['methods'])
        for name in names:
            risk=float(np.mean([x['methods'][name]['risk'] for x in rr]));base_r=float(np.mean([x['methods']['Response']['risk'] for x in rr]));simple=float(np.mean([x['methods']['SimpleSelector']['risk'] for x in rr]));outer.append(dict(shard=sh,H=HK[sh][0],K=HK[sh][1],method=name,risk=risk,gain_vs_response=1-risk/base_r,gain_vs_simple=1-risk/simple))
        for r in rr:
            for name,p in r['methods'].items():folds.append(dict(shard=sh,VM=r['object'],method=name,origin=p.get('origin',name),pair_lambda=p['spec']['pair_lambda'],alpha=p['spec']['alpha'],index=p['spec']['index'],theta=p['spec']['theta'],risk=p['risk'],pair=p['pair'],choices=p['choices']))
    pd.DataFrame(outer).to_csv(OUT/'tables/outer_summary.csv',index=False);pd.DataFrame(folds).to_csv(OUT/'tables/outer_folds.csv',index=False)
    concentration=[];ob=pd.read_csv(OUT/'tables/object_effects.csv')
    for (method,ref),g in ob.groupby(['method','reference']):
        pos=g[g.benefit>0].sort_values('benefit',ascending=False);neg=g[g.benefit<0].sort_values('benefit');concentration.append(dict(method=method,reference=ref,gross_benefit=float(pos.benefit.sum()),gross_harm=float(-neg.benefit.sum()),largest_beneficiary=None if len(pos)==0 else str(pos.iloc[0].VM),largest_benefit_share=0. if len(pos)==0 else float(pos.iloc[0].benefit/pos.benefit.sum()),largest_harmed=None if len(neg)==0 else str(neg.iloc[0].VM)))
    # Post-seal diagnostic of the EXACT previously observed tie set. Not used by fitting.
    from bank34 import BankModel,theta_grid
    sh=1;held=11;old=read(R33/'outputs/calibration'/f'sh{sh}_outer{held}.json');ids=old['fit_indices'];f=read(OUT/'fits'/f'sh{sh}'/(key(ids)+'.json'));rows=load_rows(sh,'C');q=quality_C(rows);m=BankModel(rows,q,ids).restore(OUT/'models'/f'sh{sh}'/(key(ids)+'.npz'));pred=m.all_slopes(rows[held]);cs=constants(q,rows);ties=[];minimum=min(x['risk'] for x in old['calibrations']['kernel'])
    for k,cal in enumerate(old['calibrations']['kernel']):
        if cal['risk']!=minimum:continue
        A,B,C=f['calibrations']['kernel'][k]['ABC'];a=cal['alpha'];scores=np.tile(rows[held]['b'],(3,1))+a*pred['kernel'][k];choices=[BANK.index(choose(scores[b],HK[sh][0],CAPS[b])) for b in range(3)]
        ties.append(dict(index=k,theta=theta_grid()[k],old_alpha=a,old_inner_risk=cal['risk'],pair_at_old_alpha=A*a*a-2*B*a+C,old_held_choices=[BANK[i] for i in choices],old_held_risk=float(np.mean(q[held,choices]/cs)),new_solutions=f['calibrations']['kernel'][k]['solutions']))
    write(OUT/'diagnostics.json',dict(status='ANALYZED',outer_summary=outer,concentration=concentration,tie_case=dict(shard=sh,heldout=held,object=str(rows[held]['VM']),ties=ties,new_fit_winners=f['winners']['JointPair'],new_outer=next(r for r in read(OUT/f'outer_{sh}.json') if r['query']==held)),pair_summary=summary.to_dict('records'),limits='All pair and anchor counts are correlated within centers; diagnostics do not establish extra independent samples or causal effects. No target-based tuning.'))
    log('diagnostics_complete',rows=len(dg),ties=len(ties))

if __name__=='__main__':run()
