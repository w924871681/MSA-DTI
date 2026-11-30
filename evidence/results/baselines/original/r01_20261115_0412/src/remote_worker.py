"""Portable GPU workers for the frozen R01 target stages; no selector retraining."""
import sys,os,json,time,hashlib,argparse
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs';CODE=ROOT/'code'
sys.path.insert(0,str(CODE));sys.path.insert(0,str(CODE/'native/src'))
from inputs import cases,read,file_hash,digest,truth,metrics
from msa_dti import runtime as u
from msa_dti.prefix import prefix_selection,DTYPE
from msa_dti.features import causal_features
from functools import lru_cache
NORM=read(CODE/'protocol/E/normalization.json');CFG=read(OUT/'config.json');DEVICE=u.DEVICE
LOCAL_ROOT=read(ROOT/'transfer.json')['local_root']

def write(p,v):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def seal(name,v):
    write(OUT/name,v);write((OUT/name).with_suffix('.sha256.json'),dict(file=name,sha256=file_hash(OUT/name)))
def log(event,**kw):
    row=dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),event=event,**kw)
    print(json.dumps(row),flush=True)
    with (OUT/'remote_logs'/f'{ARGS.mode}_{ARGS.shard}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
def modelpath(stage,c,i):return OUT/'adapted'/stage/c['slug']/f'A{i}.pt'
@lru_cache(maxsize=38)
def source(h,i):return torch.load(OUT/f'weights/H{h}_A{i}.pt',map_location='cpu',weights_only=True)['state_dict']
def infer(m,x,i):
    m.eval();v=[]
    with u.candidate_backend_context(u.ARCH[i],DEVICE,'gru-native'),torch.no_grad():
        for k in range(0,len(x),256):v.append(m(x[k:k+256]).cpu().numpy())
    return np.concatenate(v)
def fit(stage,c,i):
    prefix=OUT/'prefixes'/stage/(c['slug']+'.bin');assert file_hash(prefix)==c['prefix_hash']
    d=prefix_selection(c,prefix,NORM);xs,ys,xv=[torch.tensor(d[k],device=DEVICE) for k in ['Xs','ys','Xv']]
    m=u.build(i,c['H'],source(c['H'],i),c['seed'])
    with u.candidate_backend_context(u.ARCH[i],DEVICE,'gru-native'):
        u.seed(c['seed']);opt=torch.optim.SGD(m.parameters(),lr=.01)
        for _ in range(50):
            m.train();opt.zero_grad(set_to_none=True);((m(xs)-ys)**2).mean().backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    p=infer(m,xv,i);loss=float(np.square(p.astype(np.float64)-d['yv'].astype(np.float64)).mean())
    return m,p,loss
def adapt():
    provisional=read(OUT/'provisional_selections.json');hist=read(OUT/'historical_experience.json');done=0;new=0
    for pos,(stage,c) in enumerate([(s,c) for s in ['E','azure'] for c in cases(s)]):
        if pos%ARGS.shards!=ARGS.shard:continue
        rr=[r for r in provisional if r['stage']==stage and r['slug']==c['slug']]
        ids=sorted({i for r in rr for i in r['provisional'].values()})
        for i in ids:
            pt=modelpath(stage,c,i);meta=pt.with_suffix('.json')
            if meta.exists():assert file_hash(pt)==read(meta)['state_sha256'];continue
            tic=time.perf_counter();m,p,v=fit(stage,c,i);pt.parent.mkdir(parents=True,exist_ok=True)
            torch.save({k:x.detach().cpu() for k,x in m.state_dict().items()},pt);np.save(pt.with_name(pt.stem+'_validation.npy'),p)
            old=hist[stage][c['slug']][str(i)]['validation_mse']
            write(meta,dict(stage=stage,slug=c['slug'],arch=i,validation_mse=v,archived_validation_mse=old,
                validation_abs_drift=abs(v-old),seconds=time.perf_counter()-tic,
                state_path=LOCAL_ROOT+'/outputs/adapted/'+stage+'/'+c['slug']+f'/A{i}.pt',
                state_sha256=file_hash(pt),source_sha256=file_hash(OUT/f"weights/H{c['H']}_A{i}.pt"),
                execution='vm1',gpu=torch.cuda.get_device_name(),torch_version=torch.__version__))
            new+=1
        done+=1;log('case_adapted',stage=stage,slug=c['slug'],cases=done,new_models=new)
    write(OUT/f'adapt_{ARGS.shard}.done.json',dict(cases=done,new_models=new))
def finalize():
    assert all((OUT/f'adapt_{s}.done.json').exists() for s in range(ARGS.shards))
    provisional=read(OUT/'provisional_selections.json');final=[];records={}
    for row in provisional:
        chosen=dict(row['provisional']);stage=row['stage'];c={'slug':row['slug']}
        rr={i:read(modelpath(stage,c,i).with_suffix('.json')) for i in set(chosen.values())}
        for i,v in rr.items():
            assert file_hash(modelpath(stage,c,i))==v['state_sha256'];records[stage+'/'+row['slug']+'/'+str(i)]=v
        a=chosen['RA-direct'];chosen['RA-guard']=a if rr[a]['validation_mse']<=.8*rr[57]['validation_mse'] else 57
        for method,i in chosen.items():
            final.append({k:row[k] for k in ['stage','slug','VM','H','K','budget']}|dict(method=method,arch=i,
                state_path=rr[i]['state_path'],state_sha256=rr[i]['state_sha256'],fresh_validation_mse=rr[i]['validation_mse'],
                selection_basis='fresh top1/reference validation' if method=='RA-guard' else
                  ('archived full-bank prefix validation' if method in ['MSA-original','Full-validation'] else 'frozen prefix selector')))
    write(OUT/'adaptation_records.json',list(records.values()));seal('final_selections.json',final)
    log('all_selections_sealed',decisions=len(final),unique_fresh_adaptations=len(records))
def evaluate():
    decisions=read(OUT/'final_selections.json');assert file_hash(OUT/'final_selections.json')==read(OUT/'final_selections.sha256.json')['sha256']
    log('evaluation_opened_after_global_seal',selection_sha256=file_hash(OUT/'final_selections.json'))
    scores=[];count=0
    for pos,(stage,c) in enumerate([(s,c) for s in ['E','azure'] for c in cases(s)]):
        if pos%ARGS.shards!=ARGS.shard:continue
        raw=(OUT/'future_carriers'/stage/(c['slug']+'.bin')).read_bytes();y,valid=truth(c,raw)
        rows=np.frombuffer(raw,dtype=DTYPE);f=causal_features(rows['timestamp'],rows['raw'],NORM)
        origins=np.arange(c['T'],c['T']+c['B']);x=torch.tensor(np.stack([f[o-95:o+1] for o in origins]),device=DEVICE)
        rr=[r for r in decisions if r['stage']==stage and r['slug']==c['slug']];sc={}
        for row in rr:
            i=row['arch']
            if i not in sc:
                pt=modelpath(stage,c,i);assert file_hash(pt)==row['state_sha256']
                m=u.build(i,c['H'],torch.load(pt,map_location='cpu',weights_only=True),c['seed']);p=infer(m,x,i)[valid]
                sc[i]=metrics(p,y);dest=OUT/'predictions'/stage/c['slug'];dest.mkdir(exist_ok=True,parents=True)
                np.savez_compressed(dest/f'A{i}.npz',prediction=p,truth=y,origins=origins[valid])
            scores.append(row|sc[i]|dict(n_valid=len(y)))
        count+=1
        if count%10==0:log('evaluation_progress',cases=count)
    write(OUT/f'scores_{ARGS.shard}.json',scores);write(OUT/f'evaluate_{ARGS.shard}.done.json',dict(cases=count,rows=len(scores)))
def merge():
    assert all((OUT/f'evaluate_{s}.done.json').exists() for s in range(ARGS.shards))
    v=[r for s in range(ARGS.shards) for r in read(OUT/f'scores_{s}.json')];assert len(v)==5040
    seal('scores.json',v);log('all_remote_evaluation_complete',rows=len(v))
def smoke():
    c=cases('E')[0];i=57;m,p,v=fit('E',c,i)
    old=read(modelpath('E',c,i).with_suffix('.json'))['validation_mse'];err=abs(v-old)
    write(OUT/'vm_numeric_smoke.json',dict(stage='E',slug=c['slug'],arch=i,local_validation=old,remote_validation=v,
        absolute_difference=err,torch=torch.__version__,gpu=torch.cuda.get_device_name(),status='PASS' if err<1e-6 else 'FAIL'))
    assert err<1e-6,err;log('numeric_smoke_pass',absolute_difference=err)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['adapt','finalize','evaluate','merge','smoke']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4);ARGS=p.parse_args()
    (OUT/'remote_logs').mkdir(exist_ok=True,parents=True)
    log('remote_worker_started',mode=ARGS.mode,shard=ARGS.shard,torch=torch.__version__,source_sha256=file_hash(Path(__file__)))
    globals()[ARGS.mode]()
