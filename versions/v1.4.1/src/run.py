"""Single-thread selection benchmark and prefix-only external decisions."""
import os,sys,json,hashlib,time
from pathlib import Path
from types import SimpleNamespace
for name in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS'.split():os.environ[name]='1'
os.environ.update(MSADTI_DEVICE='cpu',CUDA_VISIBLE_DEVICES='',MSADTI_RAW_BITBRAINS='not_used')
root=Path(__file__).resolve().parents[1]
code=root/'runtime'
sys.path[:0]=[str(root),str(code)]
import numpy as np, torch
import run_targets as a,common as co,response_math as rm,causal_inputs as ci
from msa_dti_v13 import selection as sel,probes as probe,config as cfg
torch.set_num_threads(1)
clock=time.perf_counter
bank=cfg.CANDIDATE_BANK
profiles=cfg.load_resource_profiles(a.DATA_DIR/'budget_resource_profiles.json')
norm=a.read(code/'protocol/E/normalization.json')
tiers=list(cfg.DEPLOYMENT_BUDGETS)
def source(c,i):
 sd,_,_=a.load_source_state_verified(a.DATA_DIR/'checkpoints',c['H'],i,profiles)
 return co.rt.build(i,c['H'],sd,c['seed'])
rm.source_model=source
original=rm.virtual_block
def block(m,x,y,steps):
 if not hasattr(m,'rnn') and not hasattr(m,'blocks'):return original(m,x,y,steps)
 return probe.virtual_block_fast(m,x,y,steps)
rm.virtual_block=block
def jac(m,x,g):return probe.support_jacobian_blocks(m,x,g,rm.jacobian_blocks)
def ctx(i):return co.rt.candidate_backend_context(co.rt.ARCH[i],co.DEV,'gru-native')
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def feasible(c,b):return cfg.feasible_candidates(profiles,c['H'],*cfg.DEPLOYMENT_BUDGETS[b])
def loss(f,y):return np.square(f.astype(float)-y.astype(float)).mean(1)
def blocks(e):return np.array([x.mean() for x in np.array_split(e,4)])
def ft(c,i,pre):
 m=co.adapt(source(c,i),c,i,pre)
 return co.mse(co.infer(m,pre['Xv'],i),pre['yv'])
def fast(c,i,pre):
 m=source(c,i)
 with ctx(i):
  y=probe.compressed_directional_probe(m,torch.as_tensor(pre['Xs']),torch.as_tensor(pre['ys']),pre['Xv'],lambda model,x:co.infer(model,x,i))
 return co.mse(y,pre['yv'])
from msa_dti_v13 import adaptation_reference as reference_menu
def spa(c,i,pre,stage,*,timing=False):
 m=source(c,i);us,uv=ci.prefix_levels(stage,pre)
 with ctx(i):
  nm,body,_=a.early_stop_base02(m,co.cpu_state(m),torch.from_numpy(pre['Xs']),torch.from_numpy(pre['ys']),torch.from_numpy(pre['Xv']),pre['yv'],seed=c['seed'])
  res=(reference_menu.adapt_model_spa if timing else a.adapt_model_spa)(m,co.rt.ARCH[i].family,body,pre['Xs'],pre['ys'],pre['Xv'],pre['yv'],device=co.DEV,us_np=us,uv_np=uv)
 assert res['topology_invariant']
 return a.tensor_state_sha(res['deployed_state_dict'])
def single(c,pre,b):
 feas=feasible(c,b)
 sh=0 if c['K']==10 else 1
 h=a.read(a.DATA_DIR/'rgms_dev_meta.json')['shards'][str(sh)]
 with np.load(a.DATA_DIR/'rgms_dev_cache.npz') as z:hist=tuple(z[f'sh{sh}_C_'+k] for k in ('x','b','q','qold','feat'))
 k,alpha=h['final_k'],h['final_alpha']
 ix=np.asarray(c['indices']);sp=dict(indices=ix,beta=np.asarray(c['beta'],np.float32),y=pre['yv'][ix])
 x,y=pre['Xv'],pre['yv']; saved={}
 lin=np.zeros(len(bank));feat=np.zeros((len(bank),17));bf=np.zeros((len(bank),8))
 for j in feas:
  _,f,_=rm.joint_path(c,bank[j],pre);e=loss(f,y);lin[j]=e.mean();saved[j]=(f,blocks(e))
 keep,anchor=sel.optimistic_lower_bound_screen(lin,hist[1],hist[2],feas,k,alpha)
 kern=rm.kernels(c,pre,sp,SimpleNamespace(jacobian_blocks=jac))
 for j in keep:
  i=bank[j];f,e=saved[j];m=source(c,i);m.eval()
  with ctx(i):
   dirs,_,_=rm.directions(m,torch.as_tensor(pre['Xs']),kern['rs'][j],kern['kss'][j],kern['mask'][j].unsqueeze(0),m.state_dict())
   dirs=[v[0] for v in dirs]
   src,n=probe.forward_jvp_batch(m,x,dirs,co.DEV)
   with torch.no_grad():
    for par,delta in zip(m.parameters(),dirs):par.add_(delta)
   v=probe.forward_eval_batch(m,x,co.DEV)
  z=dict(source=src,ntk=n,joint=f-src,end=v-src,parameters=sum(p.numel() for p in m.parameters()))
  feat[j]=rm.stats(c,j,kern,pre,sp,z)['feature'];bf[j]=np.r_[-e,blocks(loss(src,y))-e]
 ans=sel.select_candidate(feat,lin,bf,*hist,feas,k,alpha,hist_loo_k=[v['loo_k'] for v in h['C']],hist_loo_alpha=[v['loo_alpha'] for v in h['C']])
 return int(ans['selected_arch']),[int(bank[j]) for j in keep]
def multi(c,pre,b):
 ids=feasible(c,b)
 scores={j:fast(c,bank[j],pre) for j in ids}
 a1=sel.select_multistep_candidate(scores,ids,lambda j:ft(c,bank[j],pre))
 return a1['selected_arch'],a1['shortlist_archs']
def full(c,pre,b):
 ids=feasible(c,b);return bank[min(ids,key=lambda j:ft(c,bank[j],pre))],[bank[j] for j in ids]
def ufcg(c,pre):
 scores={j:fast(c,i,pre) for j,i in enumerate(bank)}
 vals={}
 def verify(j):
  if j not in vals:vals[j]=ft(c,bank[j],pre)
  return vals[j]
 actions={b:sel.select_multistep_candidate(scores,feasible(c,b),verify) for b in tiers}
 return dict(actions=actions,probe={bank[j]:v for j,v in scores.items()})
def measure(c,pre,b,rev):
 log={};order=['proposed','full']
 if rev:order.reverse()
 for name in order:
  start=clock()
  fn=full if name=='full' else (single if c['H']==1 else multi)
  i,ids=fn(c,pre,b)
  now=clock()
  state=spa(c,i,pre,'E',timing=True);end=clock()
  log[name]=dict(arch=i,ids=ids,select=now-start,adapt=end-now,total=end-start,identity=state)
 return log
def main(mode,worker,n):
 ext=mode=='external'
 cases=[c for c in co.cases('ufcg') if c['H']==4] if ext else a.read(root/'inputs/timing.json')
 assert len(cases)==(24 if ext else 96)
 work=[(c,b) for c in cases for b in (['all'] if ext else tiers)]
 if not ext:
  work=sorted(work,key=lambda v:(v[0]['VM'],v[0]['K'],v[0]['H'],v[1]))
 for idx in range(worker,len(work),n):
  c,b=work[idx];dest=root/'rerun'/mode/(c['slug']+'_'+b+'.json')
  if dest.exists():continue
  file=root/'inputs'/(c['slug']+'.bin') if ext else (root/'inputs/timing')/c['slug']/'prefix.bin'
  assert digest(file)==c['prefix_hash']
  pre=a.prefix_selection(c,file,norm)
  if not ext:
   for k in ('Xv','yv'):assert a.digest(pre[k].tobytes())==c[k.lower()+'_sha']
   if idx==worker:ft(c,bank[0],pre)
  out=ufcg(c,pre) if ext else measure(c,pre,b,(idx//n+worker)%2)
  result=dict(slug=c['slug'],H=c['H'],K=c['K'],budget=b,worker=worker,prefix=c['prefix_hash'],result=out)
  co.write(dest,result)
  print(idx,dest.name,digest(dest),flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
