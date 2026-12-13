from analysis import *
import re
tables=out/'tables';tables.mkdir(parents=True,exist_ok=True)
def load(fn):
 global name,lines
 name=fn+'.tex';lines=(root/'manuscript/tables'/name).read_text(encoding='utf8').splitlines()
def save():(tables/name).write_text('\n'.join(lines)+'\n',encoding='utf8')
def bold(v):return r'\textbf{'+v+'}'
def row(idx,fields):lines[idx]=' & '.join(fields)+r' \\'
def start(prefix):return next(i for i,x in enumerate(lines) if x.startswith(prefix))
def nums(vals,fmt,mark=True):
 return [bold(s) if mark else s for s in [f'{x:.{p}f}' for x,p in zip(vals,fmt)]]
z=pd.read_csv(data/'deployment_events_720.csv.gz');u=pd.read_csv(data/'external_deployments.csv.gz')
e=z[z.stage=='E'];az=z[z.stage=='azure']
for x,n,tab in [(e,'bitbrains','table5_ablation'),(az,'azure','art_table_supp_ablation_azure')]:
 load('art_table_supp_3budgets_'+n)
 for idx,b in zip([i for i,s in enumerate(lines) if 'MSA-DTI (Ours)' in s],tiers,strict=True):
  row(idx,[bold('MSA-DTI (Ours)'),bold('120/120')]+nums(metrics(x[x.budget==b],'RGMS__SPA')*1000,[3]*4))
 save()
 load(tab)
 first=start(bold('MSA-DTI'))
 mat=np.stack([np.r_[metrics(x[x.budget=='medium'],q)*1000,x[q].mean()] for q in ['RGMS__SPA','ZeroStep__SPA','RGMS__OutputCalib','RGMS__EarlyAdapt','RGMS__StandardFT']])
 for i,vals in enumerate(mat):
  row(first+i,[lines[first+i].split(' & ')[0]]+[bold(s) if best else s for s,best in zip(nums(vals,[3,3,3,3,4],False),vals==mat.min(0))])
 save()
load('table6_external')
for idx,x,factors,fmt in zip([i for i,s in enumerate(lines) if 'MSA-DTI (Ours)' in s],[az,u],[[1000]*4,[100,100,1,1]],[[4,3,3,3,3],[4,3,3,4,4]],strict=True):
 vals=nums(np.r_[x.RGMS__SPA.mean(),metrics(x[x.budget=='medium'],'RGMS__SPA')*factors],fmt)
 if len(x)==144:vals[2]=vals[2][8:-1]
 row(idx,[bold('MSA-DTI (Ours)')]+vals)
save()
for tab,x,methods in [('7x6_coupling',z,['StandardFT','EarlyAdapt','OutputCalib','ExternalBypass','SPA']),('ufcg_selectors',u,['StandardFT','OutputCalib','SPA'])]:
 load('art_table_supp_'+tab)
 vals=[x['RGMS__'+m].mean() for m in methods]
 row(start(bold('MSA-DTI Selection')),[bold('MSA-DTI Selection')]+nums(vals,[4]*len(vals),len(x)==720)+[f'{100*(vals[-1]/vals[0]-1):.1f}'+r'\%'])
 save()
load('art_table_supp_hist_sensitivity')
lines[start(r'\caption')]=r'\caption{Sensitivity to the historical pool size for one-step selection.}'
a=pd.read_csv(d/'history_sensitivity_events.csv').query('H==1')
scores=[]
for k,g in a.groupby('n_hist'):
 v=g.groupby(['rep','stage']).risk.mean().unstack()
 v['both']=v.mean(axis=1)
 v['mse']=g.query('stage=="E" & budget=="medium"').groupby('rep').MSE.mean()*1000
 scores.append((k,v.mean().values,v.std().values))
best=np.min([a[1] for a in scores],0)
for i,(k,mu,sd) in enumerate(scores):
 vals=[]
 for j,u0 in enumerate(mu):
  fmt='.3f' if j==3 else '.4f';s=format(u0,fmt)
  if u0==best[j]:s=bold(s)
  if k not in (0,20):s+=r' $\pm$ '+format(sd[j],fmt)
  vals.append(s)
 row(start('0 (Refreshed-Val)')+i,[lines[start('0 (Refreshed-Val)')+i].split(' & ')[0]]+vals)
save()
load('art_table_supp_single_cap')
lines[start(r'\caption')]=r'\caption{Individual deployment limits on one-step Bitbrains E tasks (MSE $\times 10^{-3}$).}'
a=pd.read_csv(d/'single_cap_events.csv').query('H==1')
prof=json.loads((data/'budget_resource_profiles.json').read_text())['1']
for ii,b in enumerate(tiers):
 g=a[a.budget==b];both=g[g.cap_mode=='both'].set_index('slug').arch
 first=next(j for j,s in enumerate(lines) if b.title() in s and 'Both limits' in s)
 for j,mode in enumerate(['both','operations','parameters']):
  q=g[g.cap_mode==mode];assert len(q)==60
  v=sum(prof[str(i)]['parameters']>[30000,100000,500000][ii] for i in q.arch)
  w=sum(prof[str(i)]['operations']>[1500000,5000000,20000000][ii] for i in q.arch)
  diff=sum(q.arch.to_numpy()!=both.loc[q.slug].to_numpy())
  row(first+j,lines[first+j].split(' & ')[:3]+[f'{60-v-w}/60',f'{v} / {w}',str(diff),f'{1000*q.MSE.mean():.3f}'])
save()
load('art_table_supp_routing_fidelity')
lines[start(r'\multicolumn{6}{l}{\textbf{(a)')]=r'\multicolumn{6}{l}{\textbf{(a) Routing MSE and cached-state readout checks on the reference panel}} \\'
idx=start('Output Calib. only')
for j,key in enumerate(['OutputCalib','NoResponseReconstruction','FixedChannel0','MarginalVariance','ExternalBypass']):
 col='RGMS__'+key;g,lo,hi=paired(z,col,seed=62011,n=10000)
 row(idx+j,[lines[idx+j].split(' & ')[0],f'{z[col].mean():.4f}',f'{z.RGMS__SPA.mean():.4f}',f'{g:+.2f}',r'\multicolumn{2}{r}{['+f'{lo:+.2f}, {hi:+.2f}'+']}'])
save()
load('table4_feasibility_cost')
t=pd.read_csv(out/'timing.csv')
lines=lines[:start(r'\begin{tabular}')]+[r'\begin{tabular}{lrrrrrrr}',r'\toprule',r'& \multicolumn{3}{c}{Selection (s)} & \multicolumn{3}{c}{Selection and adaptation (s)} & \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',r'Budget & Zero-step & Full-Val & MSA-DTI & Zero-step & Full-Val & MSA-DTI & Saving (95\% CI) \\',r'\midrule']
lines[start(r'\caption')]=r'\caption{Mean CPU time on 24 VMs. Savings compare total MSA-DTI time with Full-Val.}'
for b in tiers+['overall']:
 g=t[t.budget==b] if b!='overall' else t
 s,lo,hi=boot([g.groupby('unit')[['proposed_total','full_total']].mean()])
 if b=='overall':lines.append(r'\midrule')
 lines.append(' & '.join([b.title()]+[f'{g[col].mean():.3f}' for col in ['zero_select','full_select','proposed_select','zero_total','full_total','proposed_total']]+[f'{s:.2f}\\% [{lo:.2f}, {hi:.2f}]'])+r' \\')
lines[start(r'\setlength')]=r'\setlength{\tabcolsep}{2.7pt}'
lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}']);save()
