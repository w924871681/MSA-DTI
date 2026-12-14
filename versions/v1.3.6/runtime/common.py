import json, numpy as np, torch,sys,hashlib,os
from pathlib import Path
from msa_dti_native import runtime as rt
from msa_dti_v13.config import CANDIDATE_BANK
DEV=rt.DEVICE
def cases(stage):
 assert stage=='ufcg'
 return json.loads((Path(__file__).resolve().parent/'protocol/external.json').read_bytes())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.pending')
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x).__name__)
    temp.write_text(json.dumps(value,indent=2,allow_nan=False,default=convert));os.replace(temp,path)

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
