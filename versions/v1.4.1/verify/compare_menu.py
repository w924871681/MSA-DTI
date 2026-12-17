"""Compare the reference and default readouts on identical inputs. Run without -O."""
import os,sys,json,argparse,subprocess,hashlib
from pathlib import Path
if not __debug__: raise RuntimeError('Assertions required')
root=Path(__file__).resolve().parents[1]
os.environ.update(MKL_THREADING_LAYER="SEQUENTIAL",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
sys.path.insert(0,str(root/'src'))
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--prefix-root',type=Path,help='Directory containing stage/slug/prefix.bin')
parser.add_argument('--workers',type=int,default=1)
parser.add_argument('--worker',type=int)
a=parser.parse_args()
out=root/'build/compact'
out.mkdir(exist_ok=True,parents=True)
evidence=root/'verification/compact'
tasks=json.loads((evidence/'tasks.json').read_bytes())
if a.prefix_root and a.worker is None:
 assert a.workers>=1
 jobs=[subprocess.Popen([sys.executable,'-B',__file__,'--prefix-root',str(a.prefix_root),'--workers',str(a.workers),'--worker',str(i)]) for i in range(a.workers)]
 assert [j.wait() for j in jobs]==[0]*len(jobs)
 rows=[json.loads(l) for i in range(a.workers) for l in (out/f'part{i}.jsonl').read_text().splitlines()]
 rows.sort(key=lambda r:(r['stage'],r['slug'],r['arch']))
 assert len(rows)==504 and sum(len(r['budgets']) for r in rows)==864
 (out/'comparison.json').write_text(json.dumps(rows,indent=1))
 print('Verified',len(rows),'matched fits across 864 budget decisions.')
 sys.exit()
import run as m,numpy as np,torch
from msa_dti_v13 import adaptation_reference as ref,adaptation as live
assert m.a.adapt_model_spa is live.adapt_model_spa
def evaluate(make,sd,family,args,extra):
 results=[]
 for mod in (ref,live):
  counts={}
  callback=mod.multi_scale_calibration
  def wrapper(*args,**kw):
   result=callback(*args,**kw)
   counts[result['body']]=result['n_candidates']
   return result
  mod.multi_scale_calibration=wrapper
  try: ans=mod.adapt_model_spa(make(),family,sd,*args,device='cpu',**extra)
  finally: mod.multi_scale_calibration=callback
  assert counts==dict(orig=1089,low1=928,low5=928) if mod is ref else counts==dict(orig=953,low1=792,low5=792)
  assert ans['topology_invariant']
  results.append(dict(body=ans['selected_body'],actions=ans['winning_actions'],mse=ans['val_mse'],branches=ans['body_val_mses'],sha=m.a.tensor_state_sha(ans['deployed_state_dict'])))
 assert results[0]==results[1],results
 return dict(reference=results[0],default=results[1])
if not a.prefix_root:
 folder=root/'foundation/code/data/spa_fixture'
 rows=[]
 for row in json.loads((folder/'manifest.json').read_bytes()):
  stem=row['stem']
  sd=torch.load(folder/(stem+'_base02.pt'),map_location='cpu',weights_only=True)
  with np.load(folder/(stem+'_data.npz')) as z:args=[z[k] for k in ('Xs','ys','Xv','yv')]
  rec=evaluate(lambda:m.co.rt.build(row['arch_id'],row['H'],sd,row['seed']),sd,row['family'],args,{})
  rows.append(dict(stem=stem,**rec))
 assert len(rows)==3
 (out/'fixtures.json').write_text(json.dumps(rows,indent=2))
 print('3 fixture comparisons passed.')
else:
 with (out/f'part{a.worker}.jsonl').open('w') as f:
  for c in tasks[a.worker::a.workers]:
   p=a.prefix_root/c['stage']/c['slug']/'prefix.bin'
   assert hashlib.sha256(p.read_bytes()).hexdigest()==c['sha'],p
   pre=m.a.prefix_selection(c,p,m.norm)
   us,uv=m.ci.prefix_levels(c['stage'],pre)
   args=[pre[k] for k in ('Xs','ys','Xv','yv')]
   for i in sorted(set(c['choices'].values())):
    model=m.source(c,i)
    with m.ctx(i):
     name,sd,_=live.early_stop_base02(model,m.co.cpu_state(model),torch.from_numpy(args[0]),torch.from_numpy(args[1]),torch.from_numpy(args[2]),args[3],seed=c['seed'])
     rec=evaluate(lambda:m.source(c,i),sd,m.co.rt.ARCH[i].family,args,dict(us_np=us,uv_np=uv))
    print(json.dumps(dict(stage=c['stage'],slug=c['slug'],arch=i,budgets=[k for k,v in c['choices'].items() if i==v],**rec)),file=f,flush=True)
