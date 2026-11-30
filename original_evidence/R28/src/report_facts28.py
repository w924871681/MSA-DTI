from ctx28 import *
import pandas as pd

tab=OUT/'tables';mode=pd.concat([pd.read_csv(tab/f'mode_choices_{s}.csv') for s in range(4)]);main=pd.read_csv(tab/'all_task_metrics.csv');sc=main[main.method=='NTK-Q'].groupby(['stage','H','K','budget']).MSE.mean().rename('scale').reset_index();mode=mode.merge(sc,on=['stage','H','K','budget']);mode['r_train']=mode.train_quality/mode.scale;mode['r_eval']=mode.eval_quality/mode.scale
ms=[]
for name,g in mode.groupby('method'):
    a=g.groupby('stage').r_train.mean().mean();b=g.groupby('stage').r_eval.mean().mean();ch=g[g.train_arch!=g.eval_arch];ms.append(dict(method=name,train_risk=float(a),eval_risk=float(b),eval_gain=float(1-b/a),changed=len(ch),eval_better=int((ch.eval_quality<ch.train_quality).sum()),eval_worse=int((ch.eval_quality>ch.train_quality).sum())))
mode.to_csv(tab/'mode_interventions.csv',index=False)
f=pd.read_csv(tab/'all_fidelity.csv');fn=f[f.method!='learned'].pivot_table(index=['stage','VM','slug','arch'],columns='method',values='error').groupby(['stage','VM']).mean();fobjs=[]
for s,g in fn.groupby('stage'):fobjs.append(dict(stage=s,objects=len(g),joint_improves=int((g.joint<g.ntk).sum()),median_joint_gain=float((1-g.joint/g.ntk).median()),aggregate_joint_gain=float(1-g.joint.mean()/g.ntk.mean())))
mf=pd.concat([pd.read_csv(tab/f'mode_fidelity_{s}.csv') for s in range(4)]);affected=f[f.arch.isin([13,61,63])];mfp=mf[mf.arch.isin([13,61,63])];fmode=[]
for s in ['E','azure']:
    train=affected[(affected.stage==s)&(affected.method=='joint')].error.mean();ev=mfp[mfp.stage==s].error.mean();fmode.append(dict(stage=s,train_error=float(train),eval_error=float(ev),eval_gain=float(1-ev/train)))
m=pd.read_csv(tab/'margin_feasibility.csv').drop_duplicates(['stage','shard','slug','budget','tau']);margins=[]
for s,g in m.groupby('stage'):margins.append(dict(stage=s,total=len(g),impossible=int(g.margin_impossible.sum()),correct_but_margin_impossible=int((g.margin_impossible&g.correct_choice_possible).sum())))
t=pd.read_csv(tab/'target_checkpoint_diagnosis.csv');t=t[t.method=='ResponseJoint-P'];v=t[['initial_target','selected_target','best_target']].mean();hidden=t[t.best_target<t.selected_target-1e-12]
ck=dict(traces=len(t),initial_selected=int((t.selected_epoch==0).sum()),hidden_better=len(hidden),hidden_equal_D=int((abs(hidden.best_target_D-hidden.selected_D)<1e-10).sum()),hidden_worse_D=int((hidden.best_target_D>hidden.selected_D+1e-10).sum()),selected_gain=float(1-v.selected_target/v.initial_target),target_oracle_checkpoint_gain=float(1-v.best_target/v.initial_target))
cost=pd.read_csv(tab/'probe_costs.csv');pc=cost.groupby('stage').seconds.agg(['mean','median','sum']).reset_index().to_dict('records')
raw=pd.read_csv(tab/'platform_metrics.csv');names=['reference/R25-Response-select-Q','reference/R25-Response-P-frozen','main/NTK-Q','main/NTK-P','main/EndFinite-P','main/JointRefresh-P','main/GlobalJoint-P','main/ResponseEnd-P','main/ResponseJoint-Q','main/ScoreJoint-P','main/PolyJoint-P','main/ResponseJoint-P','reference/Exhaustive-U50-P'];lines=[]
for stage in ['E','azure']:
    lines+=['## '+stage,'','|方法|MSE|MAE|Worst-10%|CVaR-10%|','|---|---:|---:|---:|---:|']
    for name in names:
        x=raw[(raw.variant==name)&(raw.stage==stage)].iloc[0];lines.append('|'+name+'|'+'|'.join(f'{x[k]:.8f}' for k in ['MSE','MAE','Worst10','CVaR10'])+'|')
    lines.append('')
(OUT/'主表精确数值.md').write_text('\n'.join(lines),encoding='utf-8')
write(OUT/'report_facts.json',dict(status='PASS',mode=ms,mode_fidelity=fmode,fidelity_objects=fobjs,margin=margins,checkpoint=ck,probe_cost=pc,source=receipt(ROOT/'src/report_facts28.py')))
print('R28_REPORT_FACTS_PASS',flush=True)
