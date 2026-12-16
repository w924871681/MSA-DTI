"""Original PAVE probe training, using new source weights and predictions."""
from common import *
import ra
u=rt;BANK=ra.BANK;I=ra.OUT;NORM=ra.NORM;O=ra.OUT/'pave';O.mkdir(exist_ok=True,parents=True)
def model(h,i):return rt.build(i,h,ra.source_state(h,i),20261115)
def log(event,**kw):print(json.dumps(dict(event=event,time=time.time(),**kw)),flush=True)
def score_case(stage,c):
    p=O/'scores'/stage/(c['slug']+'.json')
    if p.exists():return read(p)
    pv=torch.load(O/f"pave_source_H{c['H']}.pt",map_location='cpu',weights_only=True)
    base={n:v.to(DEV) for n,v in pv['base'].items()};mv=pv['vectors'].to(DEV)
    d=prefix(stage,c)[0]
    _,tv,loss=fit_probe(base,d['Xv'],d['yv'],c['H'],200,c['seed'])
    cosine=torch.nn.functional.cosine_similarity(mv,tv[None],dim=1,eps=1e-12)
    result=dict(stage=stage,case=c,scores=(-cosine).cpu().tolist(),fit_mse=loss,vector_norm=float(tv.norm()),future_read=False)
    write(p,result);return result

def source():
    records=read(CODE/'native/protocol/source_development.json')['machines']
    for h in [1,4]:
        xs=[];ys=[]
        for m in records:
            if m['group']!='source':continue
            raw=np.genfromtxt(I/'source_raw'/Path(m['member']).name,delimiter=';',skip_header=1)
            raw=raw[(raw[:,0]>=m['source_first_seconds'])&(raw[:,0]<m['source_end_exclusive_seconds'])]
            f=causal_features(raw[:,0].astype(np.int64),raw[:,1:],NORM);orig=np.arange(95,len(raw)-h)
            y=raw[orig[:,None]+np.arange(1,h+1),4];valid=np.isfinite(y).all(1)&(y>=0).all(1)
            xs.append(np.stack([f[o-95:o+1] for o in orig[valid]]));ys.append((y[valid]/100).astype(np.float32))
        x,y=np.concatenate(xs),np.concatenate(ys);pred=np.stack([infer(model(h,i),x,i) for i in BANK])
        with np.load(I/f'specs/source_H{h}.npz') as z:
            assert np.array_equal(x[z['indices']].reshape(len(z['indices']),-1),z['Z'])
            drift=float(np.max(np.abs(pred[:,z['indices']]-z['model_y'])));assert drift<1e-5,drift
        np.savez_compressed(O/f'source_full_H{h}.npz',x=x,y=y,model_y=pred)
        log('source_full',H=h,n=len(x),representative_output_drift=drift)
    write(O/'source.done.json',dict(status='PASS'))

class Probe(torch.nn.Module):
    def __init__(self,h):super().__init__();self.net=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(2400,64),torch.nn.ReLU(),torch.nn.Linear(64,h))
    def forward(self,x):return self.net(x)

def fit_probe(base,x,y,h,steps,seed):
    u.seed(seed);m=Probe(h).to(DEV)
    if base is not None:m.load_state_dict(base)
    xx=torch.as_tensor(x,device=DEV);yy=torch.as_tensor(y,device=DEV);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=0)
    gen=torch.Generator(device=DEV).manual_seed(seed)
    for j in range(steps):
        ids=torch.randint(len(xx),(min(128,len(xx)),),generator=gen,device=DEV);opt.zero_grad(set_to_none=True)
        loss=((m(xx[ids])-yy[ids])**2).mean();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    with torch.no_grad():error=float(((m(xx)-yy)**2).mean())
    state={n:p.detach().clone() for n,p in m.state_dict().items()}
    delta=None if base is None else torch.cat([(state[n]-base[n]).flatten() for n in state])
    return state,delta,error

def pave_source():
    for h in [1,4]:
        with np.load(O/f'source_full_H{h}.npz') as z:x,y,pred=z['x'],z['y'],z['model_y']
        base,_,err=fit_probe(None,x,y,h,600,20261115+h)
        vs=[];errs=[]
        for j,i in enumerate(BANK):
            _,v,e=fit_probe(base,x,pred[j],h,200,20261115+h);vs.append(v);errs.append(e)
        torch.save(dict(base=base,vectors=torch.stack(vs)),O/f'pave_source_H{h}.pt')
        write(O/f'pave_source_H{h}.json',dict(base_pretrain_mse=err,model_fit_mse=errs,vector_norms=[float(v.norm()) for v in vs],steps=200,base_steps=600))
        log('pave_source',H=h,fit_mse_max=max(errs))
