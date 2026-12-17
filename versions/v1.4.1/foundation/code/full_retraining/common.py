"""Runtime for fresh-result production. Frozen result files are not training inputs."""
from pathlib import Path
import hashlib,json,os,sys,time
CODE=Path(__file__).resolve().parents[1]
PACKAGE=CODE.parent
OUT=PACKAGE/'work/full_retraining'
NATIVE=PACKAGE/'work/training/original'
RAW=Path(os.environ['MSADTI_RAW_BITBRAINS'])
sys.path.insert(0,str(CODE))
sys.path.insert(0,str(NATIVE/'src'))
os.environ['MSADTI_OUTPUT']=str(NATIVE/'results')
from msa_dti_native import runtime as rt
from msa_dti_native.prefix import prefix_selection,DTYPE
from msa_dti_native.features import causal_features
from inputs import cases as public_cases,carrier as public_carrier,read,file_hash,metrics
import numpy as np
import torch
DEV=rt.DEVICE
FROZEN=read(CODE/'protocol/frozen_config.json')
PROFILE={(h,i):rt.profile_arch(a,96,25,h) for h in (1,4) for i,a in enumerate(rt.ARCH)}

def cases(stage):
    if stage!='ufcg':return public_cases(stage)
    import csv
    rows=[]
    with (CODE/'protocol/ufcg_cases.csv').open(newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['eligible'].lower()!='true':continue
            for k in ('H','K','T','B','seed','n_support','n_val','n_future'):row[k]=int(row[k])
            rows.append(row)
    rows.sort(key=lambda r:(r['cohort'],r['project'],r['slug']))
    assert len(rows)==48 and len({r['project'] for r in rows})==12
    return rows

def carrier(stage,c,raw_path,*,prefix=False,allow_future=False):
    if stage!='ufcg':return public_carrier(stage,c,raw_path,prefix=prefix,allow_future=allow_future)
    assert prefix or allow_future,'Future carrier requires a sealed evaluation phase'
    key='prefix' if prefix else 'future';root=PACKAGE/'evidence/recovered/R119'
    p=(root/c[key+'_path']).resolve();assert p.is_relative_to(root.resolve())
    data=p.read_bytes();assert hashlib.sha256(data).hexdigest()==c[key+'_hash']
    return data

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.pending')
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x).__name__)
    temp.write_text(json.dumps(value,indent=2,allow_nan=False,default=convert));os.replace(temp,path)

def source_path(h,i):return NATIVE/'results/source_assets/paper'/f'H{h}'/f'strong_H{h}_A{i}.pt'

def source_model(c,i):
    p=source_path(c['H'],i)
    d=torch.load(p,map_location='cpu',weights_only=False)
    assert d['source_only'] and d['epochs']==50 and d['updates']==2000
    return rt.build(i,c['H'],d['state_dict'],c['seed'])

def prefix(stage,c):
    dest=OUT/'prefixes'/stage/(c['slug']+'.bin')
    payload=carrier(stage,c,RAW,prefix=True)
    expected=(read(CODE/'protocol/A/sha256.json')['prefixes/'+c['slug']+'.bin'] if stage=='A'
              else c.get('prefix_hash',c.get('prefix_sha256')))
    assert hashlib.sha256(payload).hexdigest()==expected,(stage,c['slug'])
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():assert dest.read_bytes()==payload
    else:dest.write_bytes(payload)
    norm_stage='E' if stage in ('azure','ufcg') else stage
    norm=read(CODE/'protocol'/norm_stage/('source_normalization.json' if stage=='B' else 'normalization.json'))
    return prefix_selection(c,dest,norm),dest,norm

def infer(model,x,i,batch_size=256):
    model.eval();out=[]
    with rt.candidate_backend_context(rt.ARCH[i],DEV,'gru-native'),torch.no_grad():
        step=len(x) if batch_size is None else batch_size
        for j in range(0,len(x),step):
            out.append(model(torch.as_tensor(x[j:j+step],device=DEV)).cpu().numpy())
    return np.concatenate(out)

def adapt(model,c,i,pre):
    xs,ys=[torch.as_tensor(pre[k],device=DEV) for k in ('Xs','ys')]
    with rt.candidate_backend_context(rt.ARCH[i],DEV,'gru-native'):
        rt.seed(c['seed']);opt=torch.optim.SGD(model.parameters(),lr=.01)
        for _ in range(50):
            model.train();opt.zero_grad(set_to_none=True)
            ((model(xs)-ys)**2).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
    return model

def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def mse(p,y):return float(np.square(p.astype(np.float64)-y.astype(np.float64)).mean(axis=1).mean())

def after_seal_inputs(stage,c,norm,seal_path):
    assert Path(seal_path).is_file(),'Validation/model decisions must be sealed first'
    payload=carrier(stage,c,RAW,allow_future=True)
    expected=c.get('check_sha256',c.get('future_hash'))
    if expected:assert hashlib.sha256(payload).hexdigest()==expected
    else:
        pre=carrier(stage,c,RAW,prefix=True)
        assert hashlib.sha256(payload[len(pre):]).hexdigest()==c['post_sha256']
    rows=np.frombuffer(payload,dtype=DTYPE);t=c['T']
    origins=np.arange(t,t+c['B'])
    y=rows['raw'][origins[:,None]+np.arange(1,c['H']+1),3]
    valid=np.all(np.isfinite(y)&(y>=0),axis=1)
    f=causal_features(rows['timestamp'],rows['raw'],norm)
    x=np.stack([f[o-95:o+1] for o in origins]).astype(np.float32)
    return x,(y[valid]/100).astype(np.float32),valid,hashlib.sha256(payload).hexdigest()
