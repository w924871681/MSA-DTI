"""Aggregate saved outcomes only. No experiment or model execution locally."""
import json,hashlib,math,html
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs';R2=R.parent/'20261115_R02_近邻对照与匹配机制核验';R1=R.parent/'20261115_R01_ReuseAware完整迁移'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
new=read(O/'scores.json');selections=read(O/'selections.json');cfg=read(R1/'outputs/config.json')
checks={'VM_smoke':read(O/'smoke.json')['status']=='PASS','row_count':len(new)==len(selections)==2160,'unique_choices':len({(x['stage'],x['slug'],x['method'],x['budget']) for x in new})==2160,'selection_seal':sha(O/'selections.json')==read(O/'selections.sha256.json')['sha256'],'R02_audit':read(R2/'outputs/audit.json')['status']=='PASS'}
sel={(x['stage'],x['slug'],x['method'],x['budget']):x['arch'] for x in selections}
feas={(x['stage'],x['slug'],x['budget']):x['feasible'] for x in read(R1/'outputs/provisional_selections.json')}
checks['selection_matches']=all(x['arch']==sel[x['stage'],x['slug'],x['method'],x['budget']] for x in new)
checks['resource_bounds']=all(x['arch'] in feas[x['stage'],x['slug'],x['budget']] for x in new)
cache={};err=0.;overlap=0;overlaperr=0.;finite=True
for x in new:
    key=x['stage'],x['slug'],x['arch']
    if key not in cache:
        p=O/'predictions'/key[0]/key[1]/f'A{key[2]}.npz'
        with np.load(p) as z:
            pred=z['prediction'];truth=z['truth'];finite=finite and bool(np.isfinite(pred).all() and np.isfinite(truth).all());d=pred.astype(float)-truth.astype(float);w=(d*d).mean(1)
            cache[key]=dict(MSE=float(w.mean()),MAE=float(abs(d).mean()),Worst10=float(np.sort(w)[-max(1,round(.1*len(w))):].mean()))
            for old in [R2,R1]:
                op=old/'outputs/predictions'/key[0]/key[1]/f'A{key[2]}.npz'
                if op.exists():
                    with np.load(op) as zz:
                        assert np.array_equal(truth,zz['truth']);overlaperr=max(overlaperr,float(abs(pred-zz['prediction']).max()));overlap+=1
                    break
    err=max(err,max(abs(x[m]-cache[key][m]) for m in ['MSE','MAE','Worst10']))
checks.update(finite=finite,metric_recompute=err<1e-12,overlap=overlaperr<1e-6)
fits=[x for j in range(4) for x in read(O/f'adapt_{j}.json')]
checks['adapted_hashes']=all(sha(O/'adapted'/x['stage']/x['slug']/f"A{x['arch']}.pt")==x['sha256'] for x in fits)
checks['validation_drift']=all(x['validation_abs_drift']<1e-6 for x in fits)
events=[]
for p in O.glob('*.log'):
    for l in p.read_text(encoding='utf-8',errors='replace').splitlines():
        try:v=json.loads(l)
        except ValueError:continue
        if 'event' in v:events.append(v)
sealed=[e['time'] for e in events if e['event']=='all_new_choices_sealed'];evaluated=[e['time'] for e in events if e['event']=='evaluation_after_seal']
checks['seal_before_future']=len(sealed)==1 and len(evaluated)==4 and sealed[0]<min(evaluated)
audit=dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,rows=len(new),new_fits=len(fits),unique_predictions=len(cache),metric_error=err,overlap_predictions=overlap,overlap_error=overlaperr,max_validation_drift=max([x['validation_abs_drift'] for x in fits],default=0))
write(O/'audit.json',audit);assert audit['status']=='PASS',audit
old=pd.read_csv(R2/'outputs/all_scores.csv');nf=pd.DataFrame(new);nf['feasible']=True;nf['provenance']='R04 VM迁移版实际运行'
allf=pd.concat([old,nf],ignore_index=True);assert len(allf)==18720 and allf.method.nunique()==26
assert np.isfinite(allf[['MSE','MAE','Worst10']]).all().all()
allf.to_csv(O/'all_task_scores.csv',index=False,encoding='utf-8-sig')
names={'MSA-original':'原MSA-DTI','Full-validation':'完整适配后验证','Reference':'固定参考A57','RA-direct':'Reuse-Aware迁移','RA-guard':'Reuse-Aware迁移＋原保护','Raw-MMD':'原条件MMD（无学习）','Source-prior':'历史复用均值','RA-bandwidth':'RA原距离调参','RA-completebins':'RA补计单边区间','RA-complete-trained':'RA补计区间＋重训','RA-complete-trained+guard':'RA修正重训＋保护（派生）','Joint-MMD':'普通联合核MMD','PAVE-formula':'PAVE迁移','TEMPLATE-code-ext':'TEMPLATE源码路线迁移','TEMPLATE-paper-ext':'TEMPLATE论文路线迁移','Zero-step-validation':'零步验证后适配','PT-FT':'PT-FT迁移','MeDeT-style':'MeDeT迁移','Scratch50':'Scratch50','Meta+NAS-lite':'Meta＋NAS-lite迁移','Zero-shot NAS':'Zero-shot NAS迁移','Zero-shot NAS+FT':'Zero-shot NAS＋FT迁移','H-Meta-NAS-based':'H-Meta-NAS迁移','LEAD-style':'LEAD迁移','ITM-style':'ITM迁移','IBFS-style':'IBFS迁移'}
order=list(names);metrics=['MSE','MAE','Worst10','CVaR10'];summary=[];bootcache={};indices=np.random.default_rng(20261115).integers(0,30,(5000,30))
for method in order:
    for stage in ['E','azure']:
        for budget in ['tight','medium','loose']:
            g=allf[(allf.method==method)&(allf.stage==stage)&(allf.budget==budget)]
            assert len(g)==120
            row=dict(method=method,方法=names[method],stage=stage,budget=budget,n_tasks=len(g),feasible_tasks=int(g.feasible.sum()))
            if not g.feasible.all():
                row.update({m:None for m in metrics});row['状态']='超操作数上限，非合法同预算对照'
            else:
                assert g.VM.nunique()==30 and g.groupby('VM').size().eq(4).all()
                mats={m:g.pivot(index='VM',columns=['H','K'],values=m).sort_index().to_numpy() for m in metrics[:3]};boots={}
                for m in metrics[:3]:
                    row[m]=float(mats[m].mean(1).mean());boots[m]=mats[m][indices].mean((1,2))
                values=np.sort(mats['MSE'].ravel());row['CVaR10']=float(values[-12:].mean());row['tail_count']=12
                boots['CVaR10']=np.sort(mats['MSE'][indices].reshape(5000,120),axis=1)[:,-12:].mean(1)
                for m in metrics:
                    lo,hi=np.quantile(boots[m],[.025,.975]);row[m+'_CI_lo']=float(lo);row[m+'_CI_hi']=float(hi)
                bootcache[method,stage,budget]=boots;row['状态']='完成（场景迁移／对照）'
            summary.append(row)
sf=pd.DataFrame(summary);sf.to_csv(O/'four_metric_summary.csv',index=False,encoding='utf-8-sig');write(O/'four_metric_summary.json',summary)
pairs=[];lookup={(x['method'],x['stage'],x['budget']):x for x in summary}
for x in summary:
    if x['MSE'] is None:continue
    for ref in ['MSA-original','Full-validation']:
        if x['method']==ref:continue
        r=lookup[ref,x['stage'],x['budget']]
        for m in metrics:
            delta=bootcache[x['method'],x['stage'],x['budget']][m]-bootcache[ref,x['stage'],x['budget']][m]
            lo,hi=np.quantile(delta,[.025,.975]);pairs.append(dict(method=x['method'],reference=ref,stage=x['stage'],budget=x['budget'],metric=m,relative_change=x[m]/r[m]-1,difference=x[m]-r[m],descriptive_ci=[float(lo),float(hi)]))
write(O/'four_metric_paired.json',pairs)
wide=[]
for method in order:
    row=dict(method=method,方法=names[method])
    for stage in ['E','azure']:
        for budget in ['tight','medium','loose']:
            x=lookup[method,stage,budget]
            for m in metrics:row[f'{stage}_{budget}_{m}']=x[m]
    wide.append(row)
pd.DataFrame(wide).to_csv(O/'complete_four_metric_table.csv',index=False,encoding='utf-8-sig')
display=sf[['方法','stage','budget','MSE','MAE','Worst10','CVaR10','状态']].copy()
display[metrics]=display[metrics]*1000;display=display.rename(columns={'stage':'平台','budget':'预算','Worst10':'Worst-10%','CVaR10':'CVaR-10%（CVaR90）'})
for m in ['MSE','MAE','Worst-10%','CVaR-10%（CVaR90）']:display[m]=display[m].map(lambda x:'不可行' if pd.isna(x) else f'{x:.4f}')
table=display.to_html(index=False,border=0)
body='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>第一篇：完整场景迁移对照与四指标</title><style>body{font:15px/1.65 system-ui;margin:28px;color:#243340}table{border-collapse:collapse;font-size:13px;width:100%}td,th{border:1px solid #ccd5df;padding:8px;text-align:right}td:first-child,th:first-child{text-align:left}th{position:sticky;top:0;background:#e8f0f8}tr:nth-child(even){background:#f5f8fb}select,input{padding:8px;margin:8px}pre{white-space:pre-wrap}.note{background:#fff4db;padding:14px}</style><h1>第一篇：完整场景迁移对照与四指标</h1><p>在部署限制下，从模型库为目标计算中心选择适用行为模型并实例化数字孪生。所有新增实验在VM执行。</p><p class="note">26个方法／版本，两个平台、三档预算。迁移版保留核心机制，允许输入、输出、损失与设置适配。MeDeT和TEMPLATE均计为已完成迁移，不另列作者原版空行。原PT-FT紧预算仍因部署不可行而明确标出。全部数值×1000，越低越好。</p><p>Worst-10%：任务内最差10%窗口MSE；CVaR-10%（原稿CVaR90）：120任务中最差12个任务MSE。四个H/K先在VM内平均，再跨30VM平均；CVaR直接跨120任务取尾部。未将两种尾部指标混同。</p><label>平台<select id="stage"><option value="">全部</option><option>E</option><option>azure</option></select></label><label>预算<select id="budget"><option value="">全部</option><option>tight</option><option selected>medium</option><option>loose</option></select></label><input id="query" placeholder="筛选方法"><div id="table">'''+table+'</div>'
body+='<h2>迁移逻辑与设置</h2><pre>'+html.escape((R/'README.md').read_text(encoding='utf-8'))+'</pre><h2>数值与执行核验</h2><pre>'+html.escape(json.dumps(audit,ensure_ascii=False,indent=2))+'</pre>'
body+='''<p>结果为探索性比较；目标组已用于前轮研究。区间以VM为配对单位，5000次重采样，描述性而非多重比较校正后的显著性结论。旧NAS的候选库和源训练不同，不能归因全部差异于选型器。</p><script>function update(){let s=document.querySelector('#stage').value,b=document.querySelector('#budget').value,q=document.querySelector('#query').value.toLowerCase();document.querySelectorAll('#table tbody tr').forEach(r=>{r.hidden=(s&&r.cells[1].innerText!==s)||(b&&r.cells[2].innerText!==b)||!r.cells[0].innerText.toLowerCase().includes(q)})}document.querySelectorAll('select,input').forEach(e=>e.oninput=update);update()</script></html>'''
(R/'完整迁移对照_四指标.html').write_text(body,encoding='utf-8')
newfacts=[]
for method in ['LEAD-style','ITM-style','IBFS-style']:
    rr=[x for x in pairs if x['method']==method and x['reference']=='MSA-original'];newfacts.append(dict(method=method,better_than_MSA=sum(x['relative_change']<-1e-10 for x in rr),ties=sum(abs(x['relative_change'])<=1e-10 for x in rr),total_comparisons=len(rr)))
write(O/'new_method_comparison_counts.json',newfacts)
print(json.dumps(dict(audit=audit,new_comparisons=newfacts,lead_tuning=read(O/'lead_tuning.json')),ensure_ascii=False,indent=2))
