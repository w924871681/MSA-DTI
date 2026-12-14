"""Assemble the published diagnostic comparisons from this run's new predictions."""
from common import OUT,read,rt
import numpy as np
import pandas as pd
DATA=OUT/'publication_data'
REFERENCE='Frozen R44 + SPA, original windows'
EXTRA={
 'A2_RGMS_sgd50':('A2','R44 + full-prefix SGD50'),
 'A2_RGMS_sgd50_es':('A2','R44 + full-prefix SGD50 with early stopping'),
 'A2_RGMS_adam20_es':('A2','R44 + full-prefix Adam 20 epochs with early stopping'),
 'A2_A39_sgd50':('A2','A39 + full-prefix SGD50'),
 'A2_A39_sgd50_es':('A2','A39 + full-prefix SGD50 with early stopping'),
 'A2_A39_adam20_es':('A2','A39 + full-prefix Adam 20 epochs with early stopping'),
 'Reference_A39_Ksupport_StdFT':('A2','Live A39 + U50, original K support'),
 'A3_RidgeCPU4':('A3','Full-prefix four-statistic ridge'),
 'A3_RidgeAR96':('A3','Full-prefix AR(96) ridge'),
 'A3_StandaloneCPU':('A3','Full-prefix Standalone-CPU menu'),
 'A4_RecentSupport_StdFT':('A4','R44 + U50, recent support'),
 'A4_RecentSupport_SPA':('A4','R44 + SPA, recent support'),
}


def compare(sub,ref,tag,label):
    left=sub.set_index('slug').sort_index();right=ref.set_index('slug').sort_index()
    assert left.index.equals(right.index) and len(left)==120
    assert left.VM.equals(right.VM)
    delta=right.MSE-left.MSE;risk_delta=right.norm_risk-left.norm_risk
    mse=left.MSE.mean();risk=left.norm_risk.mean()
    return dict(task_id=tag,V_requested=left.V_requested.iloc[0],method=left.method.iloc[0],
        comparison=label,n_tasks=len(left),n_centers=left.VM.nunique(),MSE=mse,
        MAE=left.MAE.mean(),Worst10=left.Worst10.mean(),CVaR10=np.sort(left.MSE)[-12:].mean(),
        norm_risk=risk,paired_MSE_gain=delta.mean(),pct_MSE_gain=100*(1-mse/right.MSE.mean()),
        paired_norm_risk_gain=risk_delta.mean(),pct_risk_gain=100*(1-risk/right.norm_risk.mean()),
        task_wins=int((delta>1e-12).sum()),task_losses=int((delta<-1e-12).sum()),
        center_wins=int((delta.groupby(left.VM).mean()>1e-12).sum()))


def build_a(dev):
    limited=pd.read_csv(DATA/'diagnostic_A1_events.csv',dtype={'V_requested':str})
    limited['task_id']='A1'
    limited['method']=[('Standalone-CPU' if r.selector=='StandaloneCPU' else
        r.selector+'+'+{'StandardFT':'StdFT_U50','FullSPA':'Full_SPA'}[r.adaptation]) for r in limited.itertuples()]
    extra=pd.read_csv(DATA/'diagnostic_A2_A3_A4_events.csv')
    assert set(extra.name)==set(EXTRA)
    extra['task_id']=[EXTRA[x][0] for x in extra.name];extra['method']=[EXTRA[x][1] for x in extra.name]
    extra['V_requested']=''
    group=dev[(dev.stage=='E')&(dev.budget=='medium')]
    refs=[]
    for tag,label,col in [('A2',REFERENCE,'RGMS__SPA'),('A2','Frozen R44 + U50, original windows','RGMS__StandardFT'),('A3','Frozen Standalone-CPU, original windows','standalone_cpu')]:
        part=group[['stage','VM','slug','H','K','budget','normscale']].copy()
        for metric in ('MSE','MAE','Worst10'):part[metric]=group[metric+'_'+col]
        part['norm_risk']=part.MSE/part.normscale;part['method']=label;part['task_id']=tag;part['V_requested']=''
        refs.append(part)
    extra=pd.concat([extra,*refs],ignore_index=True);total=pd.concat([limited,extra],ignore_index=True)
    assert len(total)==6120 and not total.duplicated(['slug','task_id','method','V_requested']).any()
    # Legacy labels identify the comparison arm; every value here is newly computed.
    total['result_origin']='fresh_run'
    total.to_csv(DATA/'A_TASK_RESULTS_fresh.csv.gz',index=False)
    rows=[]
    for value,frame in limited.groupby('V_requested',sort=False):
        for method,sub in frame.groupby('method',sort=False):
            rows.append(compare(sub,frame[frame.method=='MSA-DTI+Full_SPA'],'A1','MSA-DTI+Full_SPA at same V'))
            rows.append(compare(sub,limited[(limited.V_requested=='full')&(limited.method==method)],'A1','same method at original full V'))
    original=extra[extra.method==REFERENCE]
    for (tag,name),sub in extra.groupby(['task_id','method'],sort=False):
        rows.append(compare(sub,original,tag,REFERENCE))
        label=None
        if tag=='A2' and 'full-prefix' in name:label='Live A39 + U50, original K support' if name.startswith('A39') else 'Frozen R44 + U50, original windows'
        if tag=='A3' and 'Full-prefix' in name:label='Frozen Standalone-CPU, original windows'
        if tag=='A4':label=REFERENCE if '+ SPA' in name else 'Frozen R44 + U50, original windows'
        if label:rows.append(compare(sub,extra[extra.method==label],tag,label))
    assert len(rows)==98
    pd.DataFrame(rows).to_csv(DATA/'A_SUMMARY_fresh.csv',index=False)


def build_b(dev):
    frame=pd.read_csv(DATA/'diagnostic_B_events.csv')
    cols=['slug','VM','H','K','normscale'];wide=frame[cols].drop_duplicates().set_index('slug')
    assert len(wide)==120
    for name,g in frame.groupby('name'):
        g=g.set_index('slug')
        for metric in ('MSE','MAE','Worst10','norm_risk'):wide[name+'_'+('risk' if metric=='norm_risk' else metric)]=g[metric]
    base=dev[(dev.stage=='E')&(dev.budget=='medium')].set_index('slug')
    wide['ref_R117_standalone_MSE']=base.MSE_standalone_cpu
    wide.reset_index().to_csv(DATA/'B_TASK_RESULTS_fresh.csv',index=False)
    pairs=[('SPA_lr01','StdFT_lr01','Matched lr=0.01: SPA vs Standard FT'),
        ('SPA_lr02','StdFT_lr02','Matched lr=0.02: SPA vs Standard FT'),
        ('SPA_lr02','StdFT_lr01','Original paper pair: SPA(0.02) vs Standard FT(0.01)'),
        ('StdFT_lr02','StdFT_lr01','LR effect on Standard FT: 0.02 vs 0.01'),
        ('Early5_lr02','Early5_lr01','LR effect on EarlyStop-5: 0.02 vs 0.01'),
        ('SPA_lr02','SPA_lr01','LR effect on Full SPA: 0.02 vs 0.01'),
        ('SPA_lr01','ref_R117_standalone','SPA(0.01) vs Standalone-CPU'),
        ('SPA_lr02','ref_R117_standalone','SPA(0.02) vs Standalone-CPU')]
    rows=[]
    for new,ref,label in pairs:
        x,y=wide[new+'_MSE'],wide[ref+'_MSE'];diff=y-x
        mx=x.groupby(wide.VM).mean().mean();my=y.groupby(wide.VM).mean().mean()
        rx=(x/wide.normscale).groupby(wide.VM).mean().mean();ry=(y/wide.normscale).groupby(wide.VM).mean().mean()
        vm=diff.groupby(wide.VM).mean();wins=int((diff>1e-12).sum());losses=int((diff< -1e-12).sum())
        rows.append(dict(comparison=label,mse_new=mx,mse_ref=my,mse_reduction_pct=100*(1-mx/my),
            risk_new=rx,risk_ref=ry,risk_reduction_pct=100*(1-rx/ry),task_wins=wins,task_losses=losses,
            task_ties=len(diff)-wins-losses,vm_wins=int((vm>1e-12).sum()),vm_losses=int((vm< -1e-12).sum())))
    pd.DataFrame(rows).to_csv(DATA/'B_PAIRED_COMPARISONS_fresh.csv',index=False)


def build_d(ext):
    replay=read(OUT/'routing/ufcg_reload.json');assert replay['status']=='PASS'
    keys={(r['slug'],r['arch']) for r in replay['rows']};rows=[]
    for r in ext.itertuples():
        i=int(r.arch_RGMS);assert (r.slug,i) in keys
        meta=read(OUT/'instantiation/ufcg'/r.slug/f'A{i}'/'complete.json')
        entry=next(x for x in meta['rows'] if x['method']=='FullAdaptation')
        family=rt.ARCH[i].family
        rows.append(dict(cohort='ufcg',project=r.project,slug=r.slug,H=r.H,K=r.K,budget=r.budget,
            arch_R44=i,family=family,selected_body=entry['body'],is_routed_gru=int(family=='GRU' and entry['body'] in ('low1','low5')),
            mse_native_channel=r.MSE_RGMS__SPA,mse_orig_full_rows=r.MSE_RGMS__OutputCalib,
            norm_risk_native=r.RGMS__SPA,norm_risk_orig=r.RGMS__OutputCalib,
            physical_forward_status='new_weights_reloaded_predictions_bitwise_equal'))
    frame=pd.DataFrame(rows);frame.to_csv(DATA/'D_UFCG_ROUTING_fresh.csv',index=False)
    # The project was identified in the original diagnostic, not selected anew
    # by its current outcomes. Include every freshly routed deployment there.
    group=frame[(frame.project.str.startswith('806d9d4e0ed6'))&(frame.is_routed_gru==1)]
    x,y=group.mse_native_channel,group.mse_orig_full_rows
    summary=dict(project=group.project.iloc[0],n_routed_gru=len(group),n_worse=int((x>y).sum()),
        mean_deployment_pct_change=float(100*(x/y-1).mean()),pooled_mean_mse_pct_change=float(100*(x.mean()/y.mean()-1)))
    pd.DataFrame([summary]).to_csv(DATA/'D_UFCG_ROUTING_SUMMARY_fresh.csv',index=False)


def build(dev,ext):
    build_a(dev);build_b(dev);build_d(ext)
