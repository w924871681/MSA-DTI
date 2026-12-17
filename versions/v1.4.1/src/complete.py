"""Evaluate zero-step timing and fit the selected external models from sealed decisions."""
from run import *
def zero(c,pre,b):
 ids=feasible(c,b)
 def score(j):
  m=source(c,bank[j])
  return co.mse(co.infer(m,pre['Xv'],bank[j]),pre['yv'])
 return bank[min(ids,key=score)],[bank[j] for j in ids]
def run(j,n):
 jobs=a.read(root/'inputs/timing.json')
 cases=sorted([(c,b) for c in jobs for b in tiers],key=lambda v:(v[0]['VM'],v[0]['K'],v[0]['H'],v[1]))
 for c in co.cases('ufcg')[j::n]:
  path=root/'records/external'/(c['slug']+'_all.json')
  dest=root/'rerun/fit'/path.name
  if dest.exists():continue
  file=root/'inputs'/(c['slug']+'.bin')
  assert digest(file)==c['prefix_hash']==a.read(path)['prefix']
  pre=a.prefix_selection(c,file,norm)
  arms=a.read(path)['result']['actions']
  states={str(i):spa(c,i,pre,'ufcg') for i in sorted({v['selected_arch'] for v in arms.values()})}
  co.write(dest,dict(slug=c['slug'],selection_sha256=digest(path),weights=states))
  print('fit',dest.name,digest(dest),flush=True)
 for idx in range(j,len(cases),n):
  c,b=cases[idx];dest=root/'rerun/zero'/(c['slug']+'_'+b+'.json')
  if dest.exists():continue
  f=Path(os.environ.get('PREFIX_ROOT',root/'inputs/timing'))/c['slug']/'prefix.bin'
  assert digest(f)==c['prefix_hash']
  pre=a.prefix_selection(c,f,norm)
  if idx==j:ft(c,bank[0],pre)
  t=clock();i,ids=zero(c,pre,b);u=clock()
  state=spa(c,i,pre,'E',timing=True);v=clock()
  co.write(dest,dict(slug=c['slug'],budget=b,arch=i,select=u-t,adapt=v-u,total=v-t,identity=state))
  print('zero',dest.name,digest(dest),flush=True)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
