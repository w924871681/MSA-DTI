"""Current-run I/O for the original outer-clock timing functions."""
from common import *
import diagnostic_math as dm
from diagnostic_math import *
from functools import lru_cache
from msa_dti.config import feasible_candidates
from select_core import history
import pandas as pd
FRC=OUT/'timing/full_outer'
R118=OUT/'timing'
R01=OUT/'timing/prefix_view'
DEVICE=DEV
HORIZON_SUPPORT_GRID=[(1,10),(1,20),(4,10),(4,20)]
DEPLOYMENT_BUDGETS={b:(v['max_operations'],v['max_parameters']) for b,v in FROZEN['deployment_budgets'].items()}
sha256_file=file_hash
source_uncached=dm.load_source_state
load_source_state=lru_cache(maxsize=132)(source_uncached)
dm.load_source_state=load_source_state

def sync():
    torch.cuda.synchronize()

def load_profiles():
    return {str(h):{str(i):dict(parameters=PROFILE[h,i][0],operations=PROFILE[h,i][1]) for i in CANDIDATE_BANK} for h in (1,4)}

def load_norm():return read(CODE/'protocol/E/normalization.json')
def load_bitbrains_e_cases():return cases('E')
def load_azure_cases():return cases('azure')

@lru_cache(maxsize=4)
def load_c20_donors(sh):
    h=history(sh)
    return dict(C_x=h['x'],C_b=h['b'],C_q=h['q'],C_qold=h['qold'],C_feat=h['feat'],final_k=h['k'],final_alpha=h['alpha'],loo_k=h['loo_k'],loo_alpha=h['loo_alpha'])

def record_device_snapshot(snapshot):
    p=FRC/'outputs/device_snapshots.jsonl'
    with p.open('a') as f:f.write(json.dumps(dict(time=time.time(),**snapshot))+'\n')

def prepare_run():
    import shutil
    (FRC/'outputs').mkdir(parents=True,exist_ok=True);(FRC/'logs').mkdir(exist_ok=True)
    (R118/'outputs').mkdir(exist_ok=True)
    shutil.copyfile(R118/'selection_timing.csv',R118/'outputs/selection_timing.csv')
    frame=pd.read_csv(R118/'selection_timing.csv');refs=[]
    for stage,slug in frame[['stage','slug']].drop_duplicates().itertuples(index=False,name=None):
        c=next(c for c in cases(stage) if c['slug']==slug)
        _,path,_=prefix(stage,c)
        dest=R01/'outputs/prefixes'/stage/path.name;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert dest.read_bytes()==path.read_bytes()
        else:shutil.copyfile(path,dest)
        for r in read(OUT/'selection'/stage/slug/'complete.json')['rows']:
            q=r['choices'];refs.append(dict(stage=stage,slug=slug,budget=r['budget'],zero_ref=q['ZeroStep'],full_ref=q['FullVal'],msa_ref=q['RGMS'],r49_full=q['FullVal']))
    pd.DataFrame(refs).to_csv(FRC/'outputs/C_REFERENCE_SELECTIONS.csv',index=False)

def ntk_dual(kss: torch.Tensor, rs: torch.Tensor, a: torch.Tensor, dev: torch.device = DEVICE, steps: int = 50):
    ss = torch.einsum("bg,gij->bij", a, kss)
    v = torch.zeros((len(a), len(rs)), device=dev, dtype=torch.float64)
    for _ in range(steps):
        q = torch.einsum("bij,bj->bi", ss, v) - rs
        norm = (2.0 / len(rs)) * torch.sqrt((q * torch.einsum("bij,bj->bi", ss, q)).sum(-1).clamp_min(1e-24))
        cl = (1.0 / (norm + 1e-6)).clamp(max=1.0)
        v = v - (0.02 / len(rs)) * cl[:, None] * q
    return v

def jvp_single_dir(model: torch.nn.Module, xx: torch.Tensor, dirs: list[torch.Tensor], dev: torch.device = DEVICE):
    params = list(model.parameters())
    out = model(xx)
    dummy = torch.zeros_like(out, requires_grad=True)
    gs = torch.autograd.grad(out, params, grad_outputs=dummy, create_graph=True)
    products = sum((g.unsqueeze(0) * v).flatten(1).sum(1) for g, v in zip(gs, dirs))
    eye = torch.eye(len(products), device=dev, dtype=products.dtype)
    value = torch.autograd.grad(products, dummy, grad_outputs=eye, is_grads_batched=True)[0]
    return out.detach(), value.detach()

def virtual_block(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int, dev: torch.device = DEVICE):
    model.train()
    params = list(model.parameters())
    f = model(x).reshape(-1)
    n = f.numel()
    eye = torch.eye(n, device=dev, dtype=f.dtype)
    jac = torch.autograd.grad(f, params, grad_outputs=eye, is_grads_batched=True)
    j = torch.cat([g.reshape(n, -1) for g in jac], 1).double()
    k = j @ j.T
    r = y.reshape(-1).double() - f.detach().double()
    v = torch.zeros_like(r)
    for _ in range(steps):
        e = k @ v - r
        norm = (2.0 / n) * torch.sqrt((e @ (k @ e)).clamp_min(1e-24))
        cl = torch.minimum(torch.ones_like(norm), 1.0 / (norm + 1e-6))
        v = v - (0.02 / n) * cl * e
    delta = j.T @ v
    pos = 0
    with torch.no_grad():
        for par in params:
            size = par.numel()
            par.add_(delta[pos : pos + size].reshape_as(par).to(par.dtype))
            pos += size
