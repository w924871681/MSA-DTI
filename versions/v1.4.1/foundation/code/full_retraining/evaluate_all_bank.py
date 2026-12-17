"""Evaluate every newly fine-tuned bank model after main/sensitivity decisions are sealed."""
from common import *
import argparse

def run(worker,workers):
    seal=OUT/'evaluation/all_prefix_sealed.json';assert read(seal)['status']=='SEALED'
    assert read(OUT/'sensitivity/choice_seal.json')['status']=='SEALED'
    norm=read(CODE/'protocol/E/normalization.json')
    for n,(stage,c) in enumerate((s,c) for s in ('E','azure','ufcg') for c in cases(s)):
        if n%workers!=worker:continue
        dest=OUT/'all_bank_evaluation'/stage/c['slug'];done=dest/'complete.json'
        if done.exists():continue
        response=OUT/'responses'/stage/c['slug'];meta=read(response/'complete.json');assert [r['arch'] for r in meta['records']]==FROZEN['candidate_bank']
        x,y,valid,carrier_sha=after_seal_inputs(stage,c,norm,seal)
        if stage=='ufcg':x=x[valid];valid=np.ones(len(x),dtype=bool)
        pred={'truth':y};rows=[]
        for r in meta['records']:
            i=r['arch'];cp=response/f'A{i}_U50.pt';assert file_hash(cp)==r['state_sha256']
            m=rt.build(i,c['H'],torch.load(cp,map_location='cpu',weights_only=True),c['seed']);p=infer(m,x,i)[valid];del m
            pred[f'A{i}']=p;rows.append(dict(arch=i,state_sha256=r['state_sha256'],**metrics(p,y)))
        dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'predictions.npz',**pred)
        write(done,dict(stage=stage,case=c,rows=rows,future_carrier_sha256=carrier_sha,prefix_seal_sha256=file_hash(seal),prediction_sha256=file_hash(dest/'predictions.npz')))
        print('ALL_BANK_FUTURE',stage,c['slug'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args();run(a.worker,a.workers)
