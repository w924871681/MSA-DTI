"""VM numerical smoke check for batched training; no optimizer steps or checkpoints."""
from common import *
_ts=importlib.util.spec_from_file_location('r14_training',R/'src/train.py')
_tm=importlib.util.module_from_spec(_ts);_ts.loader.exec_module(_tm)
model,forward,pack=_tm.model,_tm.forward,_tm.pack

ca=[x for x in cases('C') if (x['H'],x['K'])==(4,20) and cachepath('C',x['slug']).exists()][:2]
assert len(ca)==2
rows=[read_cache('C',x) for x in ca];b=pack(rows)
f=torch.cat([r['feat'][r['mask'].bool()] for r in rows]);mu=f.mean(0);sd=f.std(0,unbiased=False).clamp_min(1e-4)
y=torch.tensor([[hist()['C'][x['slug']][str(i)]['assessment_mse'] for i in BANK] for x in ca],dtype=torch.float64,device=DEV)
criterion=c.ListMLELoss(top_k=5,higher_is_better=True);ans=[]
fixed,_=response(b['kss'],b['kqs'],b['rs'],b['mask']);expected=scores(b['rq'],fixed,b['w'])
for kind in CFG['variants']:
    seed(20261116);net=model(kind);d,de,a=forward(net,kind,b,mu,sd);loss=criterion(-d,-y)
    if de is not None:
        assert torch.max(abs(d-expected)).item()<1e-12
        loss=loss+.1*((de-b['delta']).square()*b['w']).sum(-1).mean()
    assert torch.isfinite(loss);loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    ans.append(dict(method=kind,finite=True,loss=float(loss),initial_response_score_error=None if de is None else float(torch.max(abs(d-expected)))))
write(O/'training_preflight.json',dict(status='PASS',cases=[x['slug'] for x in ca],checks=ans,optimizer_steps=0))
print(json.dumps(read(O/'training_preflight.json')),flush=True)
