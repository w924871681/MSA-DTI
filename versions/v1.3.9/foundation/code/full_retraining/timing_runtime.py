"""Original R118 timing operations using only this run's newly trained weights."""
from common import *
from types import SimpleNamespace
import sys
from causal_inputs import prefix_levels
core=SimpleNamespace(torch=torch,np=np,u=rt,clone_state=cpu_state)
s=sys.modules[__name__]
u=rt;jread=read
def science():assert DEV.type=='cuda'
def source(h,i):
    p=source_path(h,i);obj=torch.load(p,map_location='cpu',weights_only=False)
    assert obj['source_only'] and obj['updates']==2000
    return obj['state_dict'],file_hash(p)
def prefix_data(task,norm):
    pre,_,_=prefix(task['stage'],task['c'])
    # R118 loads R63 raw-CPU causal means, exported as float32 and promoted
    # to float64. Rebuild that same input here rather than reading old caches.
    us,uv=prefix_levels(task['stage'],pre)
    return dict(xs=torch.as_tensor(pre['Xs'],device=DEV),xv=torch.as_tensor(pre['Xv'],device=DEV),ys=pre['ys'],yv=pre['yv'],us=us,uv=uv)
def decisions():
    import pandas as pd
    rows=[]
    for stage in ('E','azure'):
        for c in cases(stage):
            d=read(OUT/'selection'/stage/c['slug']/'complete.json')
            for r in d['rows']:rows.append(dict(stage=stage,**{k:c[k] for k in ('slug','VM','H','K')},budget=r['budget'],R44=r['choices']['RGMS']))
    return pd.DataFrame(rows)
def equal_midpoint(original,b50):
    return {k:(original[k]*.5+x*.5 if x.is_floating_point() else x) for k,x in b50.items()}

def actual_control(c,i,original,xs,ys):
    torch=core.torch;u=core.u
    model=u.build(i,c["H"],original,c["seed"])
    snapshots={}
    with u.candidate_backend_context(u.ARCH[i],u.DEVICE,"gru-native"):
        u.seed(c["seed"])
        opt=torch.optim.SGD(model.parameters(),lr=.02)
        for step in range(1,51):
            model.train()
            opt.zero_grad(set_to_none=True)
            ((model(xs)-ys)**2).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step in (10,25,50):
                snapshots[f"b{step}"]=core.clone_state(model)
    return model,snapshots

def head_ref(model):
    found=[(k,m) for k,m in model.named_modules() if isinstance(m,core.torch.nn.Linear)]
    assert found
    name,m=found[-1]
    assert m.bias is not None
    return name,m

def extract(model,i,x,ix=slice(None)):
    """Run the actual net and attest that its last affine output is its public prediction."""
    np,torch=core.np,core.torch
    name,head=head_ref(model)
    features,outputs=[],[]
    def hook(layer,inputs,y):
        assert len(inputs)==1 and inputs[0].ndim==2 and y.ndim==2
        features.append(inputs[0].detach().cpu().numpy())
        outputs.append(y.detach())
    handle=head.register_forward_hook(hook)
    predictions=[]
    model.eval()
    try:
        with core.u.candidate_backend_context(core.u.ARCH[i],core.u.DEVICE,"gru-native"),torch.no_grad():
            for start in range(0,len(x),256):
                p=model(x[start:start+256])
                assert len(outputs)==1 and torch.equal(outputs.pop(),p)
                predictions.append(p.detach().cpu().numpy())
    finally:
        handle.remove()
    h,p=np.concatenate(features)[ix],np.concatenate(predictions)[ix]
    W,b=head.weight.detach().cpu().numpy().copy(),head.bias.detach().cpu().numpy().copy()
    assert h.dtype==p.dtype==W.dtype==b.dtype==np.dtype("float32") and p.shape==(len(h),len(b))
    assert np.isfinite(h).all() and np.isfinite(p).all()
    rec=h.astype(np.float64)@W.astype(np.float64).T+b.astype(np.float64)
    err=np.abs(p-rec)
    scale=np.abs(h).astype(np.float64)@np.abs(W).astype(np.float64).T+np.abs(b)
    assert np.all(err<=(h.shape[1]+3)*np.finfo(np.float32).eps*(scale+1e-7)+2e-7)
    return name,h,p,W,b,float(err.max())

def scores(hv,ref):
    """Use actual leave-one-coordinate-out ridge residuals. Only unlabeled h and the frozen head enter."""
    np=core.np
    x=hv.astype(np.float64)
    x-=x.mean(axis=0)
    C=x.T@x/len(x)
    d=C.shape[0]
    weights=np.square(ref.astype(np.float64)).sum(axis=0)
    assert len(weights)==d
    variance=np.square(x).mean(axis=0)
    if d==1: return weights*variance,weights*variance,np.zeros(1)
    residual_map=np.eye(d)
    lambdas=[]
    for j in range(d):
        keep=np.arange(d)!=j
        part=C[np.ix_(keep,keep)].copy()
        lam=.01*max(float(np.trace(part))/(d-1),1.e-12)
        lambdas.append(lam)
        part.flat[::d]=part.flat[::d]+lam
        beta=np.linalg.solve(part,C[keep,j])
        residual_map[keep,j]=-beta
    residual=x@residual_map
    return weights*np.square(residual).mean(axis=0),weights*variance,np.asarray(lambdas)

def topology(model):
    torch=core.torch
    ops=[];mac=0
    for name,layer in model.named_modules():
        if isinstance(layer,torch.nn.Linear):
            cost=layer.in_features*layer.out_features
            ops.append([name,"Linear",layer.in_features,layer.out_features,cost]);mac+=cost
        elif isinstance(layer,torch.nn.Conv1d):
            cost=96*layer.out_channels*(layer.in_channels//layer.groups)*layer.kernel_size[0]
            ops.append([name,"Conv1d",layer.in_channels,layer.out_channels,layer.kernel_size[0],layer.groups,layer.stride[0],layer.dilation[0],cost]);mac+=cost
        elif isinstance(layer,torch.nn.GRU):
            assert not layer.bidirectional
            cost=sum(96*3*layer.hidden_size*((layer.input_size if l==0 else layer.hidden_size)+layer.hidden_size) for l in range(layer.num_layers))
            ops.append([name,"GRU",layer.input_size,layer.hidden_size,layer.num_layers,cost]);mac+=cost
        elif not list(layer.children()):
            ops.append([name,type(layer).__name__])
    shapes=[[n,list(t.shape),str(t.dtype)] for n,t in model.named_parameters()]
    desc=dict(operations=ops,parameters=shapes,numel=sum(t.numel() for t in model.parameters()),
              denseMultiplyAccumulates=int(mac),sequenceLength=96)
    desc["sha"]=hashlib.sha256(json.dumps(desc,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return desc

def possible(model,family,d,feature):
    torch=core.torch
    if family=="MLP":
        hidden=[m.out_features for m in model.net if isinstance(m,torch.nn.Linear)][:-1]
        assert hidden
        return list(range(min(*hidden,d))) if len(hidden)>1 else list(range(min(hidden[0],d)))
    if family=="GRU":
        return list(range(min(d,model.rnn.hidden_size)))
    assert family=="TCN"
    count=min([d]+[b.out_ch for b in model.blocks])
    if isinstance(model.blocks[0].res,torch.nn.Identity):
        assert feature<count,"Original first residual identity cannot transport this input channel"
        return [feature]
    return list(range(count))

def rewrite(model,original,family,j,feature):
    """Edit only designated existing rows. Keep native forwards, output head, all other rows and all buffers exactly."""
    torch=core.torch
    p=dict(model.named_parameters())
    changes={}
    model.load_state_dict(original,strict=True)
    def row(key,ix,values=()):
        target=p[key][ix]
        target.zero_()
        for position,value in values:
            if position is None: target.fill_(value)
            else: target[position]=value
        changes.setdefault(key,[]).append(dict(row=ix,afterZero=[[pos,v] for pos,v in values]))
    with torch.no_grad():
        if family=="MLP":
            hidden=[(f"net.{n}",m) for n,m in enumerate(model.net) if isinstance(m,torch.nn.Linear)][:-1]
            assert hidden[0][1].in_features==96*25
            for n,(path,m) in enumerate(hidden):
                row(path+".weight",j,(((95*25+feature if n==0 else j),1.),))
                row(path+".bias",j)
        elif family=="TCN":
            for n,block in enumerate(model.blocks):
                prefix=f"blocks.{n}."
                row(prefix+"conv2.weight",j)
                row(prefix+"conv2.bias",j)
                src=feature if n==0 else j
                if isinstance(block.res,torch.nn.Conv1d):
                    assert block.res.kernel_size==(1,)
                    row(prefix+"res.weight",j,(((src,0),1.),))
                    row(prefix+"res.bias",j)
                else: assert isinstance(block.res,torch.nn.Identity) and src==j
        else:
            assert family=="GRU"
            gru=model.rnn
            d=gru.hidden_size
            for l in range(gru.num_layers):
                for g in range(3):
                    ix=g*d+j
                    iv=[((feature if l==0 else j),(.05 if l==0 else 1.))] if g==2 else []
                    row(f"rnn.weight_ih_l{l}",ix,iv)
                    row(f"rnn.weight_hh_l{l}",ix)
                    row(f"rnn.bias_ih_l{l}",ix,[(None,-20.)] if g==1 else [])
                    row(f"rnn.bias_hh_l{l}",ix)
    state=core.clone_state(model)
    count=0
    for name,after in state.items():
        before=original[name]
        if name not in changes:
            assert torch.equal(before,after),name
            continue
        mask=torch.ones(len(before),dtype=torch.bool)
        for edit in changes[name]:
            ix=edit["row"]
            assert mask[ix]
            mask[ix]=False
        assert torch.equal(before[mask],after[mask]),name
        count+=int(torch.count_nonzero(before!=after))
    head=s.head_ref(model)[0]
    assert head+".weight" not in changes and head+".bias" not in changes
    return state,changes,count
