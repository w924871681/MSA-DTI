"""Recreate the 66-candidate C-group PT-FT selection, including legacy A57 order."""
from common import *
import argparse,random,statistics
from msa_dti_native import source_training as st
PTOUT=OUT/'baselines/ptft'

def special_source(h):
    path=PTOUT/'source'/f'H{h}_A57.pt'
    if path.exists():return path
    s=2904+101*h+57;m=rt.build(57,h,s=s)
    with np.load(st.REAL/'bitbrains/data/bitbrains_dataset.npz') as z:
        xs=[torch.from_numpy(z[f'X_source_{c}_H{h}'].copy()) for c in range(20)]
        ys=[torch.from_numpy(z[f'y_source_{c}_H{h}'].copy()) for c in range(20)]
    with rt.candidate_backend_context(rt.ARCH[57],DEV,'gru-native'):
        opt=torch.optim.Adam(m.parameters(),lr=.001)
        for epoch in range(50):
            order=list(range(20));random.Random(2904+10007*h+epoch).shuffle(order)
            for cid in order:
                shuffle=torch.randperm(100,generator=torch.Generator().manual_seed(2904+101*h+1009*cid+epoch))
                for left in (0,64):st.step(m,opt,xs[cid][shuffle[left:left+64]],ys[cid][shuffle[left:left+64]],clip=float('inf'))
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state_dict=cpu_state(m),epochs=50,updates=2000,source_only=True,seed=s,recipe='original C-selection PT A57 center/sample order'),path)
    return path

def path(h,i):return special_source(h) if i==57 else source_path(h,i)

def model(c,i):return rt.build(i,c['H'],torch.load(path(c['H'],i),map_location='cpu',weights_only=False)['state_dict'],c['seed'])

def run(worker,workers):
    for h in (1,4):special_source(h)
    for pos,c in enumerate(cases('C')):
        if pos%workers!=worker:continue
        folder=PTOUT/'selection'/c['slug'];done=folder/'complete.json'
        if done.exists():continue
        start=time.time();pre,pp,norm=prefix('C',c);rows=[];states=[];validation=[]
        for i in range(66):
            m=adapt(model(c,i),c,i,pre);pred=infer(m,pre['Xv'],i,batch_size=None)
            states.append(cpu_state(m));validation.append(pred);del m
            rows.append(dict(arch=i,validation_mse=mse(pred,pre['yv']),source_sha256=file_hash(path(c['H'],i))))
        seal=folder/'prefix_seal.json';write(seal,dict(case=c,prefix_sha256=file_hash(pp),rows=rows,future_read=False))
        x,y,valid,full_sha=after_seal_inputs('C',c,norm,seal);predictions=[]
        for i,(sd,row) in enumerate(zip(states,rows)):
            m=rt.build(i,c['H'],sd,c['seed']);pred=infer(m,x,i,batch_size=None)[valid];del m
            predictions.append(pred);row['assessment_mse']=mse(pred,y)
        np.savez_compressed(folder/'predictions.npz',validation=validation,validation_truth=pre['yv'],assessment=predictions,assessment_truth=y)
        write(done,dict(case=c,rows=rows,seconds=time.time()-start,source='fresh source and adaptation'))
        print('PT_C',pos,c['slug'],time.time()-start,flush=True)

def summarize():
    allrows=[read(PTOUT/'selection'/c['slug']/'complete.json') for c in cases('C')]
    ranking=[]
    for i in range(66):
        vm={}
        for r in allrows:vm.setdefault(str(r['case']['VM']),[]).append(r['rows'][i]['assessment_mse'])
        assert len(vm)==20 and all(len(v)==4 for v in vm.values())
        ranking.append(dict(arch=i,mean_heldout_mse=statistics.mean(statistics.mean(v) for v in vm.values()),max_parameters=max(PROFILE[h,i][0] for h in (1,4)),max_operations=max(PROFILE[h,i][1] for h in (1,4))))
    ranking.sort(key=lambda r:(r['mean_heldout_mse'],r['max_parameters'],r['max_operations'],r['arch']))
    write(PTOUT/'selection.json',dict(selected=ranking[0]['arch'],expected=39,match=ranking[0]['arch']==39,ranking=ranking))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['source','select','summarize']);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.mode=='source':
        for h in (1,4):special_source(h)
    elif a.mode=='select':run(a.worker,a.workers)
    else:summarize()
