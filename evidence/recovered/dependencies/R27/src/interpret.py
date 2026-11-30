from pathlib import Path
import pandas as pd,numpy as np,json
r=Path(__file__).resolve().parents[1];o=r/'outputs';t=o/'tables'
assert json.loads((o/'summary.json').read_text())['status']=='PASS'
f=pd.read_csv(t/'response_fidelity.csv');com=pd.read_csv(t/'comparisons.csv');ch=pd.read_csv(t/'changed_choices.csv');objects=pd.read_csv(t/'object_effects.csv');ledger=pd.read_csv(t/'score_gap_decomposition.csv')
energies=[]
for (measure,stage),g in f[f.seed==0].groupby(['measure','stage']):
    den=g.linearization_error+g.recurrence_error
    energies.append(dict(measure=measure,stage=stage,candidate_tasks=len(g),linearization_mean=float(g.linearization_error.mean()),recurrence_mean=float(g.recurrence_error.mean()),cross_mean=float(g.linear_recurrence_cross.mean()),initial_mean=float(g.initial_error.mean()),opposite=int((g.linear_recurrence_cross< -1e-12).sum()),nonzero=int((den>1e-12).sum()),aggregate_cancellation=float(1-g.initial_error.sum()/den.sum())))
cal=[]
for (measure,stage),g in f.groupby(['measure','stage']):
    identity=g.calibrated_error-g.initial_error-(g.calibration_energy-2*g.initial_calibration_alignment)
    assert abs(identity).max()<1e-9
    cal.append(dict(measure=measure,stage=stage,rows=len(g),initial_error=float(g.initial_error.mean()),calibrated_error=float(g.calibrated_error.mean()),error_reduced=int((g.calibrated_error<g.initial_error-1e-12).sum()),error_increased=int((g.calibrated_error>g.initial_error+1e-12).sum())))
selected=[];witnesses=[]
for v in com.to_dict('records'):
    if v['kind']=='vs_original_NTK':continue
    oo=objects[(objects.variant==v['variant'])&(objects.reference==v['reference'])&(objects.kind==v['kind'])].copy()
    oo['gain']=oo.risk_b-oo.risk_a;best=oo.sort_values('gain',ascending=False).iloc[0];rest=oo[~((oo.stage==best.stage)&(oo.VM==best.VM))]
    selected.append(dict(variant=v['variant'],reference=v['reference'],kind=v['kind'],leave_best_out_gain=float(1-rest.groupby('stage').risk_a.mean().mean()/rest.groupby('stage').risk_b.mean().mean()),best_object=str(best.VM),best_stage=best.stage))
    cc=ch[(ch.variant==v['variant'])&(ch.reference==v['reference'])&(ch.kind==v['kind'])].copy();cc['gain']=cc.MSE_b-cc.MSE_a
    for direction in ['better','worse']:
        ordered=cc.sort_values('gain',ascending=direction=='worse').drop_duplicates(['stage','VM'])
        if len(ordered):
            x=ordered.iloc[0].to_dict();x['direction']=direction;witnesses.append(x)
ld=[]
for (measure,stage),g in ledger.groupby(['measure','stage']):
    changed=g[g.changed];bad=changed[changed.new_MSE>changed.old_MSE]
    ld.append(dict(measure=measure,stage=stage,changed=len(changed),future_better=int((changed.new_MSE<changed.old_MSE).sum()),future_worse=len(bad),true_prefix_worse=int((changed.true_gap>0).sum()),future_and_prefix_worse=int((bad.true_gap>0).sum())))
def save(name,x):(o/name).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
save('component_energy_summary.json',energies);save('calibration_fidelity_summary.json',cal);save('leave_best_object_out.json',selected);save('witnesses.json',witnesses);save('calibration_choice_paths.json',ld)
allrows=pd.read_csv(t/'all_task_metrics.csv');previous=pd.read_csv(r.parent/'r26_20261117/outputs/supplement/task_metrics.csv')
new=allrows[(allrows.measure=='full_prefix')&(allrows.method=='L1D1C0')&(allrows.seed==0)]
old=previous[previous.method=='Oracle-full-prefix'];joined=new.merge(old,on=['stage','slug','budget'],suffixes=('_new','_old'));assert len(joined)==720
different=joined[joined.arch_new!=joined.arch_old]
save('r26_full_prefix_replay.json',dict(cases=len(joined),changed=len(different),records=different[['stage','slug','budget','arch_new','arch_old','MSE_new','MSE_old']].to_dict('records'),note='Recomputed full-prefix scores from frozen U50 states; previous round used historical validation table. No original weighted-Q baseline or actual adaptation changed.'))
inventory=json.loads((o/'historical_state_label_inventory.json').read_text());actual={}
bank=[0,6,8,13,27,31,32,35,40,45,46,47,50,54,55,57,58,61,63]
for casepath in (o/'cases').rglob('*.json'):
    case=json.loads(casepath.read_text());assert [x['arch'] for x in case['responses']]==bank
    v=next(x for x in case['scores'] if x['measure']=='full_prefix' and x['method']=='L1D1C0' and x['seed']==0)
    for i,value in zip(bank,v['scores']):actual[v['stage'],v['slug'],i]=value
errs=[]
for x in inventory['records']:
    v=actual[x['stage'],x['slug'],x['arch']];error=abs(v-x['receipt_value']);assert error<1e-6+abs(x['receipt_value'])*1e-4
    errs.append(error)
save('frozen_state_validation_audit.json',dict(status='PASS',records=len(errs),max_error=max(errs),historical_label_discrepancies=inventory['different'],new_U50=0))
print('R27_INTERPRETATION_COMPLETE')
