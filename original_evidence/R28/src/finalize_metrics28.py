from ctx28 import *
import pandas as pd,ast

tic=time.time();tab=OUT/'tables';df=pd.read_csv(tab/'all_task_metrics.csv');com=pd.read_csv(tab/'comparisons.csv');prior=pd.read_csv(R27/'outputs/tables/all_task_metrics.csv')
for method,measure,pm in [('NTK-Q','weighted_Q','L0D0C0'),('NTK-P','full_prefix','L0D0C0'),('R25-Response-select-Q','weighted_Q','L0D0C1'),('R25-Response-P-frozen','full_prefix','L0D0C1'),('Exhaustive-U50-P','full_prefix','L1D1C0')]:
    a=df[df.method==method];b=prior[(prior.measure==measure)&(prior.method==pm)];z=a.merge(b,on=['stage','slug','seed','budget'],suffixes=('_new','_old'));assert len(z)==2160 and (z.arch_new==z.arch_old).all()
evaluated=read(OUT/'evaluated_candidate_metrics.json');lookup={(x['stage'],x['slug'],x['arch']):x for x in evaluated};receipts=read(OUT/'prediction_receipts.json');error=0.
for x in receipts:
    m=lookup[x['stage'],x['slug'],x['arch']];error=max(error,max(abs(m[k]-x['metrics'][k]) for k in ['MSE','MAE','Worst10']))
assert error<1e-8;records=[]
for x in com.to_dict('records'):
    x['seed_gains']=ast.literal_eval(x['seed_gains']);x['positive_seeds']=int(x['positive_seeds']);records.append(x)
write(OUT/'metrics_summary.json',dict(status='PASS',tasks=240,objects=60,rows=int(len(df)),variants=int(df.variant.nunique()),predictions=len(lookup),metric_error=error,original_references_exact=True,comparisons=records,new_actual_U50=0,serialization_repair=True,recovery_seconds=time.time()-tic))
write(OUT/'summary_serialization_recovery.json',dict(reason='metrics28 completed scores, prediction audit and all CSV tables, then failed to JSON-serialize numpy int64 positive_seeds. Recovered metadata from unchanged completed tables; no experiment rerun and no selector/metric changed.',inputs=[receipt(tab/n) for n in ['all_task_metrics.csv','comparisons.csv']],source=receipt(ROOT/'src/finalize_metrics28.py'),original_failure=receipt(OUT/'metrics.log')))
print('R28_METRICS_METADATA_RECOVERED',flush=True)
