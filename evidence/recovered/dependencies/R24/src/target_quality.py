"""Complete missing library quality labels using unchanged U50; diagnostics only."""
from bootstrap import *
ROUNDS=['r24_20261116','r23_20261116','r22_20261116','r21_20261116','r20_20261116','r18_20261116','r16_20261116','r17_20261116','r15_20261116','r14_20261116','r01_20261115_0412','r02_20261115','r04_20261115','r05_20261115','r06_20261115','r08_20261115']
def existing(stage,ca,i):
    expected=sha(BO/f"weights/H{ca['H']}_A{i}.pt")
    for name in ROUNDS:
        root=P/name/'outputs';pt=root/'adapted'/stage/ca['slug']/f'A{i}.pt';pp=root/'predictions'/stage/ca['slug']/f'A{i}.npz'
        if pt.exists() and pt.with_suffix('.json').exists():
            meta=read(pt.with_suffix('.json'));dig=meta.get('state_sha256',meta.get('sha256'))
            if dig and sha(pt)==dig:
                if meta.get('source_sha256') is not None:assert meta['source_sha256']==expected
                return pt,pp,meta
    return None,None,None
def ensure_quality(sh,stage,cas):
    dest=OUT/'quality'/f'{stage}_{sh}.npz';mp=dest.with_suffix('.json')
    if mp.exists():assert sha(dest)==read(mp)['sha256'];return np.load(dest)['mse']
    values=[];records=[]
    for ca in cas:
        tic=time.time();pre=None;x=None;row=[]
        fp=BO/'future_carriers'/stage/(ca['slug']+'.bin');assert sha(fp)==ca['future_hash'];raw=fp.read_bytes();y,valid=base.truth(ca,raw)
        for i in BANK:
            pt,pp,meta=existing(stage,ca,i);new_state=pt is None
            if pt is None:
                if pre is None:pre=base.prefix(stage,ca)
                m=u.build(i,ca['H'],state(ca['H'],i),ca['seed']);xs=torch.as_tensor(pre['Xs'],device=DEV);ys=torch.as_tensor(pre['ys'],device=DEV)
                with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
                    seed(ca['seed']);opt=torch.optim.SGD(m.parameters(),lr=.01)
                    for _ in range(50):
                        m.train();opt.zero_grad(set_to_none=True);((m(xs)-ys)**2).mean().backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                vp=base.infer(m,pre['Xv'],i);v=float(((vp.astype(float)-pre['yv'].astype(float))**2).mean());old=hist()[stage][ca['slug']][str(i)]['validation_mse'];assert abs(v-old)<1e-6+abs(old)*1e-4
                pt=OUT/'adapted'/stage/ca['slug']/f'A{i}.pt';pt.parent.mkdir(parents=True,exist_ok=True);torch.save(m.state_dict(),pt)
                meta=dict(state_sha256=sha(pt),source_sha256=sha(BO/f"weights/H{ca['H']}_A{i}.pt"),validation_mse=v,steps=50,seed=ca['seed']);write(pt.with_suffix('.json'),meta)
                pp=OUT/'predictions'/stage/ca['slug']/f'A{i}.npz'
            reused=pp.exists()
            if reused:
                with np.load(pp) as z:pred=z['prediction'];assert np.array_equal(z['truth'],y)
            else:
                if x is None:
                    a=np.frombuffer(raw,dtype=base.DTYPE);f=base.causal_features(a['timestamp'],a['raw'],base.NORM);x=np.stack([f[o-95:o+1] for o in range(ca['T'],ca['T']+ca['B'])])
                m=u.build(i,ca['H'],load(pt),ca['seed']);pred=base.infer(m,x,i)[valid]
                pp=OUT/'predictions'/stage/ca['slug']/f'A{i}.npz';pp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(pp,prediction=pred,truth=y)
            met=base.metrics(pred,y);row.append(met['MSE'] if 'MSE' in met else met['mse'])
            records.append(dict(stage=stage,slug=ca['slug'],arch=i,state=str(pt),state_sha256=sha(pt),prediction=str(pp),prediction_sha256=sha(pp),future_sha256=sha(fp),new_state=new_state,reused_prediction=reused,metrics=met))
        values.append(row);log('library_quality',shard=sh,stage=stage,slug=ca['slug'],seconds=time.time()-tic,new_states=sum(x['new_state'] for x in records if x['slug']==ca['slug']))
    dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,mse=np.array(values))
    seal(OUT/f'quality_receipts_{stage}_{sh}.json',records);write(mp,dict(sha256=sha(dest),slugs=[c['slug'] for c in cas],bank=BANK,records=len(records),new_states=sum(v['new_state'] for v in records),role='all-candidate exposed target labels for diagnostic oracle only'))
    return np.array(values)
