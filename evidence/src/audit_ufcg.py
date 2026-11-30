"""Verify original R119 manifests/carriers; reconstruct routed hashes in RAM only."""
from pathlib import Path
import sys,os,json,hashlib,collections,importlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['MSADTI_DEVICE']='cpu'
import torch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/ufcg';OUT.mkdir(parents=True,exist_ok=True)
OLD=Path('/dev/shm/msa_dti_paper1_r18_20261116');R=OLD/'r119_external_confirm_20261123'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
for name in ['r58_adapt_20261120','r59_terminal_update_20261120','r62_readout_20261121','r63_causal_level_20261121','r64_native_channel_20261121']:
    sys.path.insert(0,str(OLD/name/'src'))
import states58 as s58
import readout62 as r62
import route64 as r64
# Hash-only reconstruction uses the original CPU model definitions; science()
# is a CUDA experiment initializer and is deliberately not called.
import numpy as np
s58.torch=torch;s58.np=np;s58.u=importlib.import_module('msa_dti.runtime')
def protect(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
        if p.is_relative_to(OLD) and ((isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))):
            raise PermissionError('Original evidence write denied: '+str(p))
sys.addaudithook(protect)
seal=read(R/'outputs/prefix_seal.json');rows=[];errors=[];counts=collections.Counter();deployments=collections.Counter()
for rel,expected in sorted(seal['tasks'].items()):
    p=R/rel;meta=read(p);cohort=meta['cohort'];counts[cohort]+=1
    if sha(p)!=expected:errors.append(rel+': manifest hash mismatch')
    for a,v in meta['archs'].items():
        arch=int(a);original,source_sha=s58.source(meta['H'],arch)
        checks={'manifest':sha(p)==expected,'source_sha':source_sha==v['source_sha']}
        for path_key,hash_key in [('base_pt','base_sha'),('u50_pt','u50_sha'),('r64_npz','r64_sha')]:checks[hash_key]=sha(R/v[path_key])==v[hash_key]
        base=torch.load(R/v['base_pt'],map_location='cpu',weights_only=True)
        checks['base_tensor_sha']=r62.tensor_hash(base)==v['base_tensor_sha']
        model=s58.u.build(arch,meta['H'],original,meta['seed']);family=s58.u.ARCH[arch].family
        model.load_state_dict(torch.load(R/v['u50_pt'],map_location='cpu',weights_only=True),strict=True)
        for bn,rm in v['routed'].items():
            rebuilt,_,_=r64.rewrite(model,base,family,int(rm['j']),int(rm['feature']))
            checks['routed_'+bn]=r62.tensor_hash(rebuilt)==rm['state_sha']
        if not all(checks.values()):errors.append([cohort,meta['slug'],arch,checks])
        rows.append(dict(cohort=cohort,slug=meta['slug'],arch=arch,checks=checks,status='PASS' if all(checks.values()) else 'FAIL'))
    for budget,selectors in meta['selections'].items():
        deployments[cohort]+=1
        assert all(str(arch) in meta['archs'] for arch in selectors.values())
    print(cohort,meta['slug'],'verified',len(meta['archs']),flush=True)
source=(R/'src/run119.py').read_text();log=(R/'outputs/master.log').read_text()
summary=dict(status='PASS' if not errors else 'FAIL',tasks=dict(counts),deployments=dict(deployments),
             model_instances=len(rows),errors=errors,seal_sha256=sha(R/'outputs/prefix_seal.json'),
             protocol_hash_matches=sha(R/'protocol.md')==seal['protocol_sha'],source_hash_matches=sha(R/'src/run119.py')==seal['script_sha'],
             evaluation_complete_lines=sum('EVALUATION COMPLETE' in l for l in log.splitlines()),
             original_loading_order='task_meta hash -> future carrier -> source/U50/base/R64 hashes -> forward; source states are checked after future opens in the historical runner',
             limitations='Saved decision/scoring path only; does not prove arbitrary processes never accessed future. Routed hashes reconstructed in memory, never saved as historical state.',
             records=rows)
if not summary['protocol_hash_matches'] or not summary['source_hash_matches'] or summary['evaluation_complete_lines']!=1:summary['status']='FAIL'
(OUT/'UFCG_ORIGINAL_SEAL_AUDIT.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
print({k:v for k,v in summary.items() if k!='records'},flush=True)
