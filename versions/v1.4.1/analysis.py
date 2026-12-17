"""Recalculate clustered effects, paired wall times and manuscript table inputs."""
from reproduce import *
def boot(groups,seed=20261123,n=4000):
 rng=np.random.default_rng(seed);s=[];avg=[]
 for g in groups:
  x=np.array(g);avg.append(x.mean(0));s.append(x[rng.integers(len(x),size=(n,len(x)))].mean(1))
 a,b=np.mean(avg,0);u,v=np.mean(s,0).T
 return np.r_[100*(1-a/b),np.percentile(100*(1-u/v),[2.5,97.5])]
def paired(z,ref,alt='RGMS__SPA',unit='VM',seed=20261123,n=4000):
 return boot([a.groupby(unit)[[alt,ref]].mean() for _,a in z.groupby('stage')],seed,n)
def timing():
 rec=[]
 for f in sorted((d/'timing').glob('*.json')):
  j=json.loads(f.read_text());row={k:j[k] for k in ['slug','H','K','budget']}
  row['unit']=row['slug'].split('_')[0]
  for name,q in j['result'].items():
   row.update({name+'_'+k:q[k] for k in ['arch','select','adapt','total']})
   assert abs(q['select']+q['adapt']-q['total'])<1.e-8
  zero=json.loads((d/'zero'/f.name).read_bytes())
  assert zero['slug']==j['slug'] and zero['budget']==j['budget']
  row.update({'zero_'+k:zero[k] for k in ['arch','select','adapt','total']})
  rec.append(row)
 check=pd.read_csv(d/'decision_check.csv').query('panel=="timing"')
 t=pd.DataFrame(rec).merge(check,validate='one_to_one')
 assert len(t)==288 and t.unit.nunique()==24
 assert (t.proposed_arch==t.optimized).all() and (t.full_arch==t.exhaustive).all()
 print('agreement',sum(t.proposed_arch==t.optimized),sum(t.full_arch==t.exhaustive))
 t.to_csv(out/'timing.csv',index=False)
 groups={**{b:t[t.budget==b] for b in tiers},'H1':t[t.H==1],'H4':t[t.H==4],'All':t}
 for b,g in groups.items():
  vals=g[['proposed_select','proposed_total','full_select','full_total']].mean()
  print(b,np.round(np.r_[vals,boot([g.groupby('unit')[['proposed_total','full_total']].mean()])],3))
def summarize():
 z=pd.read_csv(data/'deployment_events_720.csv.gz');u=pd.read_csv(data/'external_deployments.csv.gz')
 e=z[z.stage=='E'];az=z[z.stage=='azure']
 t=pd.read_csv(data/'primary_task_scores.csv').query('method=="PT-FT"')[['slug','budget','MSE']].rename(columns={'MSE':'PT'})
 med=e[e.budget=='medium'].merge(t);assert len(med)==120
 for col in ['PT','MSE_FullVal__StandardFT','MSE_standalone_cpu']:
  print(col,paired(med,col,'MSE_RGMS__SPA').round(4),sum(med.MSE_RGMS__SPA<med[col]))
 print('tail',100*(1-med.MSE_RGMS__SPA.nlargest(12).mean()/med.PT.nlargest(12).mean()),sum(med.MSE_RGMS__SPA<1.05e-8))
 print('primary SPA vs FT and Full+SPA',paired(z,'RGMS__StandardFT'),paired(z,'FullVal__SPA'))
 for k in ['OutputCalib','NoResponseReconstruction','FixedChannel0','MarginalVariance','ExternalBypass']:
  print(k,round(z['RGMS__'+k].mean(),5),paired(z,'RGMS__'+k,seed=62011,n=10000).round(4))
 for x in [e,az,u]:
  a=x.query('budget=="medium"');key='project' if len(x)==144 else 'VM'
  print(x.stage.iloc[0],metrics(a,'RGMS__SPA')*1000,'wins',sum(x.MSE_RGMS__SPA<x.MSE_standalone_cpu))
  print('FT to SPA',paired(x,'RGMS__StandardFT',unit=key).round(3))
  g=x.groupby(key)[['RGMS__StandardFT','RGMS__OutputCalib','RGMS__SPA']].mean()
  print('median',np.median(100*(1-g.RGMS__SPA/g.RGMS__StandardFT)),sum(g.RGMS__SPA<g.RGMS__StandardFT),'vs calib',sum(g.RGMS__SPA<g.RGMS__OutputCalib),sum(g.RGMS__SPA>g.RGMS__OutputCalib))
 print('UFCG',u[['RGMS__SPA','RGMS__OutputCalib','RGMS__StandardFT']].mean().to_dict())
 for b,g in e.groupby('budget'):
  prof=json.loads((data/'budget_resource_profiles.json').read_text());j=tiers.index(b)
  print(b,np.max([[prof[str(x.H)][str(int(x.arch_RGMS))][k]/l for k,l in [('operations',[1.5e6,5e6,20e6][j]),('parameters',[3e4,1e5,5e5][j])]] for x in g.itertuples()],0))
if __name__=='__main__':timing();summarize()

