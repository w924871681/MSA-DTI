"""Seal choices, reuse exact original-U state/predictions, evaluate once."""
from common import *
import argparse
CACHE_ROUNDS=['r01_20261115_0412','r02_20261115','r04_20261115','r05_20261115','r06_20261115','r08_20261115']
def seal_all():
    rows=[]
    for sh in range(4):verify(O/f'selections_{sh}.json');rows+=read(O/f'selections_{sh}.json')
    rows=[r for r in rows if r['stage'] in ['E','azure']]
    assert len(rows)==10080 and len({(r['stage'],r['slug'],r['method'],r['seed'],r['budget']) for r in rows})==len(rows)
    seal(O/'selections.json',rows)
def existing(stage,slug,i):
    # Only fixed-bank, original U rounds. Architecture-search / MeDeT weights excluded.
    for name in CACHE_ROUNDS:
        root=P/name/'outputs';pt=root/'adapted'/stage/slug/f'A{i}.pt';pp=root/'predictions'/stage/slug/f'A{i}.npz'
        if pt.exists() and pt.with_suffix('.json').exists():
            meta=read(pt.with_suffix('.json'));dig=meta.get('state_sha256',meta.get('sha256'))
            if dig and sha(pt)==dig:
                h=int(slug.split('_H')[-1].split('_')[0]);expected=sha(BO/f'weights/H{h}_A{i}.pt')
                if meta.get('source_sha256') is not None:assert meta['source_sha256']==expected,(pt,'source mismatch')
                return pt,pp,meta
    return None,None,None
def main(sh):
    verify(O/'selections.json');allrows=read(O/'selections.json');out=[];receipts=[]
    for stage in ['E','azure']:
        for ca in cases(stage):
            if HK.index((ca['H'],ca['K']))!=sh:continue
            chosen=[r for r in allrows if r['stage']==stage and r['slug']==ca['slug']]
            future=BO/'future_carriers'/stage/(ca['slug']+'.bin');assert sha(future)==ca['future_hash'];raw=future.read_bytes();y,valid=c.truth(ca,raw);x=None
            for i in sorted({r['arch'] for r in chosen}):
                tic=time.time();pt,pp,meta=existing(stage,ca['slug'],i);reused_state=pt is not None
                if pt is None:
                    pre=c.prefix(stage,ca);m=u.build(i,ca['H'],state(ca['H'],i),ca['seed']);xs=torch.tensor(pre['Xs'],device=DEV);ys=torch.tensor(pre['ys'],device=DEV)
                    with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
                        seed(ca['seed']);opt=torch.optim.SGD(m.parameters(),lr=.01)
                        for _ in range(50):
                            m.train();opt.zero_grad(set_to_none=True);((m(xs)-ys)**2).mean().backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                    vp=c.infer(m,pre['Xv'],i);v=float(((vp.astype(float)-pre['yv'].astype(float))**2).mean());old=hist()[stage][ca['slug']][str(i)]['validation_mse'];assert abs(v-old)<1e-6+abs(old)*1e-4
                    pt=O/'adapted'/stage/ca['slug']/f'A{i}.pt';pt.parent.mkdir(parents=True,exist_ok=True);torch.save(m.state_dict(),pt);meta=dict(state_sha256=sha(pt),source_sha256=sha(BO/f"weights/H{ca['H']}_A{i}.pt"),validation_mse=v,steps=50,seed=ca['seed']);write(pt.with_suffix('.json'),meta);pp=O/'predictions'/stage/ca['slug']/f'A{i}.npz'
                reused_prediction=pp.exists()
                if reused_prediction:
                    with np.load(pp) as z:pred=z['prediction'];assert np.array_equal(z['truth'],y)
                else:
                    if x is None:
                        a=np.frombuffer(raw,dtype=c.DTYPE);f=c.causal_features(a['timestamp'],a['raw'],c.NORM);x=np.stack([f[o-95:o+1] for o in range(ca['T'],ca['T']+ca['B'])])
                    m=u.build(i,ca['H'],load(pt),ca['seed']);pred=c.infer(m,x,i)[valid];pp=O/'predictions'/stage/ca['slug']/f'A{i}.npz';pp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(pp,prediction=pred,truth=y)
                met=c.metrics(pred,y)
                for row in chosen:
                    if row['arch']==i:out.append(row|met)
                receipts.append(dict(stage=stage,slug=ca['slug'],H=ca['H'],K=ca['K'],VM=ca['VM'],arch=i,state=str(pt),state_sha256=sha(pt),prediction=str(pp),prediction_sha256=sha(pp),future_sha256=sha(future),reused_state=reused_state,reused_prediction=reused_prediction,seconds=time.time()-tic,metrics=met))
            log('evaluated',shard=sh,stage=stage,slug=ca['slug'],models=len({r['arch'] for r in chosen}))
    seal(O/f'scores_{sh}.json',out);seal(O/f'prediction_receipts_{sh}.json',receipts)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seal',action='store_true');p.add_argument('--shard',type=int,default=0);a=p.parse_args()
    if a.seal:seal_all()
    else:main(a.shard)
