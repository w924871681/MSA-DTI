from ctx28 import *
import pandas as pd


def run():
    tic=time.time();tab=OUT/'tables';p=pd.read_csv(tab/'platform_metrics.csv');comp=pd.read_csv(tab/'comparisons.csv');hist=pd.read_csv(tab/'historical_choices.csv');cross=pd.concat([pd.read_csv(tab/f'crossings_{sh}.csv') for sh in range(4)]);fid=pd.concat([pd.read_csv(tab/f'fidelity_{sh}.csv') for sh in range(4)])
    summaries=[];witnesses=[];teachers=[];training=[]
    for sh in range(4):
        assert read(OUT/f'diagnosis_{sh}.json')['status']=='PASS'
        assert read(OUT/f'learning_audit_{sh}.json')['status']=='PASS'
        assert read(OUT/f'cache_audit_{sh}.json')['status']=='PASS'
        for w in read(OUT/f'witnesses_{sh}.json'):
            rr=read(OUT/'cases'/w['stage']/(w['slug']+'.json'));p0=np.array([z['polynomial'][0] for z in rr['candidates']]);ix=[BANK.index(choose(p0,w['H'],b)) for b in CAPS];q=np.array(w['quality']);cs=np.array(w['group_scales'])
            witnesses.append({k:w[k] for k in ['stage','slug','VM','H','K']}|dict(ntk_risk=float(np.mean(q[ix]/cs)),witness_risk=w['witness']['risk'],lower_risk=w['witness']['independent_lower_risk'],reachable_counts=[len(z) for z in w['witness']['independent_reachable']]))
        for f in read(OUT/f'teacher_{sh}.json')['fits']:
            teachers.append(dict(shard=sh,group=f['group'],objective=f['objective'],start=f['start'],ntk=f['ntk']['risk'],teacher=f['teacher']['risk'],learned_best=f['best']['risk'],matched=f['best']['matched'],decisions=f['best']['decisions'],initial=f['trace'][0]['risk'],last=f['trace'][-1]['risk'],best_step=f['best']['step']))
        for tag,fn in [('main','training'),('matched','matched_training')]:
            for f in read(OUT/f'{fn}_{sh}.json'):
                training.append(dict(shard=sh,tag=tag,method=f['kind'],seed=f['seed'],epoch=f['best_epoch'],C_initial=f['trace'][0]['C']['risk'],D_initial=f['trace'][0]['D']['risk'],C_selected=f['best']['C']['risk'],D_selected=f['best']['D']['risk'],C_final=f['trace'][-1]['C']['risk'],D_final=f['trace'][-1]['D']['risk'],params=f['params'],seconds=f['seconds']))
    ws=pd.DataFrame(witnesses);ts=pd.DataFrame(teachers);tr=pd.DataFrame(training)
    ws.to_csv(tab/'attainable_witnesses.csv',index=False);ts.to_csv(tab/'teacher_summary.csv',index=False);tr.to_csv(tab/'training_summary.csv',index=False);cross.to_csv(tab/'all_crossings.csv',index=False);fid.to_csv(tab/'all_fidelity.csv',index=False)
    for keys,g in cross.groupby(['stage','method']):
        changes=g[g.changed];harms=changes[changes.new_q>changes.old_q];wins=changes[changes.new_q<changes.old_q]
        summaries.append(dict(stage=keys[0],method=keys[1],changed=len(changes),better=len(wins),worse=len(harms),harm_already_prefix_worse=int((harms.true_prefix_gap>0).sum()),benefit_already_prefix_better=int((wins.true_prefix_gap<0).sum()),old_mean=float(g.old_q.mean()),new_mean=float(g.new_q.mean()),witness_mean=float(g.witness_q.mean()),max_gap_identity_error=float(abs((g.old_gap+g.correction_difference)-g.new_gap).max())))
    pd.DataFrame(summaries).to_csv(tab/'crossing_summary.csv',index=False)
    costs=[]
    for stage in ['C','D','E','azure']:
        for cp in (OUT/'cases'/stage).glob('*.json'):
            r=read(cp);costs.append(dict(stage=stage,slug=r['task']['slug'],seconds=r['seconds'],candidate_seconds=sum(v['seconds'] for v in r['candidates'])))
    pd.DataFrame(costs).to_csv(tab/'probe_costs.csv',index=False)
    # No selection on target results. This reports the prespecified complete mechanism's acceptance only.
    claim=comp[(comp.variant=='main/ResponseJoint-P')&comp.reference.isin(['main/NTK-P','main/ScoreJoint-P','main/PolyJoint-P','main/GlobalJoint-P'])].copy()
    claim['primary_pass']=(claim.gain>=.01)&(claim.ci_low>0)&(claim.positive_seeds>=2)&(claim.leave_best_out_gain>0)
    sec=[]
    for ref in ['NTK-P','ScoreJoint-P','PolyJoint-P','GlobalJoint-P']:
        for stage in ['E','azure']:
            a=p[(p.tag=='main')&(p.method=='ResponseJoint-P')&(p.stage==stage)].iloc[0];b=p[(p.tag=='main')&(p.method==ref)&(p.stage==stage)].iloc[0]
            for m in ['MAE','Worst10','CVaR10']:sec.append(dict(reference=ref,stage=stage,metric=m,change=float(a[m]/b[m]-1),pass_=bool(a[m]/b[m]-1<=.05)))
    verdict=dict(primary=claim.to_dict('records'),secondary=sec,primary_pass=bool(claim.primary_pass.all()),secondary_pass=all(x['pass_'] for x in sec),independent_confirmation=False,causal=[dict(x) for x in summaries],cost_scope='Concurrent GPU wall time for probes, not isolated deployment latency. No new real U50 training.',seconds=time.time()-tic)
    write(OUT/'analysis_summary.json',verdict)
    lines=['# R28 complete numerical tables','', 'All values are from exposed diagnostic objects; not independent confirmation. Deterministic references are repeated across seed slots only for pairing, not treated as independent training seeds.','']
    for stage in ['E','azure']:
        lines+=['## '+stage,'','| Variant | MSE | MAE | Worst-10% | CVaR-10% |','|---|---:|---:|---:|---:|']
        for _,r in p[p.stage==stage].iterrows():lines.append('| '+r.variant+' | '+' | '.join(f'{r[m]:.9g}' for m in ['MSE','MAE','Worst10','CVaR10'])+' |')
        lines.append('')
    lines+=['## Paired normalized selection gain','','| Method | Reference | Gain % | 95% object CI % | Positive seeds | Changed: better / worse | Leave best object out % |','|---|---|---:|---|---:|---|---:|']
    for _,r in comp[(comp.kind.isin(['mechanism','intervention','matched_learning']))|((comp.kind=='vs_full_NTK')&(comp.variant.isin(['main/ResponseJoint-P','main/JointRefresh-P','main/EndFinite-P','main/ScoreJoint-P','main/PolyJoint-P'])))].iterrows():lines.append(f'| {r.variant} | {r.reference} | {100*r.gain:.6f} | [{100*r.ci_low:.6f}, {100*r.ci_high:.6f}] | {r.positive_seeds}/3 | {r.changed}: {r.future_better} / {r.future_worse} | {100*r.leave_best_out_gain:.6f} |')
    lines+=['','## Witness scope','','Independent-budget minimum is a relaxation. Joint witness uses one candidate coefficient vector across all three budgets and is verified by actual selection. Diagnostic labels are never used by deployed main methods.','']
    (OUT/'完整数值表.md').write_text('\n'.join(lines),encoding='utf-8')
    write(OUT/'summary_status.json',dict(status='PASS',seconds=time.time()-tic));print('R28_SUMMARY_PASS',flush=True)

if __name__=='__main__':run()
