"""Deterministic runtime shared by source and target experiments."""
import os,sys,random,hashlib
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from .io import *
import numpy as np
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
from core.config import load_and_merge
from core.space import build_model,profile_arch,enumerate_A_base
from core.methods.ours.stage2_runtime import candidate_backend_context,configure_stage2_runtime
DEVICE=torch.device(os.environ.get('MSADTI_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu'))
configure_stage2_runtime(DEVICE,'gru-native')
CFG=load_and_merge('ours',main_module='configs.main_cfg',methods_pkg='configs.methods',smoke=False)
CFG.main.sim.seed=2904
ARCH=enumerate_A_base(CFG.main.arch)
assert len(ARCH)==66
def seed(s):
    random.seed(s);np.random.seed(s%(2**32-1));torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)

def build(idx,H,state=None,s=2904,device=None):
    dev=DEVICE if device is None else torch.device(device)
    seed(s);m=build_model(ARCH[idx],input_dim=25,H=H,L=96,device=str(dev))
    if state is not None:m.load_state_dict(state,strict=True)
    return m
