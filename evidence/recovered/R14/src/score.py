from common import *
_ts=importlib.util.spec_from_file_location('r14_training',R/'src/train.py')
_tm=importlib.util.module_from_spec(_ts);_ts.loader.exec_module(_tm)
model,forward,pack=_tm.model,_tm.forward,_tm.pack
import argparse

def main(sh):
    h,k=HK[sh];rows=[];sels=[];diag=[];trained={}
    verify(O/f'training_{sh}.json')
    for kind in CFG['variants']:
        for seedid in CFG['seeds']:
            p=O/'checkpoints'/f'{kind}_H{h}_K{k}_s{seedid}.pt';d=load(p);net=model(kind);net.load_state_dict(d['state']);net.eval();trained[kind,seedid]=(net,d['mean'].to(DEV),d['std'].to(DEV))
    for stage in ['C','D','E','azure']:
        for ca in cases(stage):
            if (ca['H'],ca['K'])!=(h,k):continue
            a=read_cache(stage,ca);b=pack([a]);modes={('Target-static',-1):(a['pre_q'],torch.zeros_like(a['rq']))}
            with torch.no_grad():
                de,_=response(a['kss'],a['kqs'],a['rs'],a['mask']);modes['NTK-fixed',-1]=(scores(a['rq'],de,a['w']),de)
                for (kind,s),(net,mu,sd) in trained.items():
                    sc,de,coeff=forward(net,kind,b,mu,sd);modes[kind,s]=(sc[0],None if de is None else de[0])
            meta=dict(stage=stage,slug=ca['slug'],VM=ca['VM'],H=h,K=k)
            for (kind,s),(sc,de) in modes.items():
                v=sc.cpu().numpy();assert np.isfinite(v).all();rows.append(meta|dict(method=kind,seed=s,scores=v.tolist()))
                for budget in CAPS:sels.append(meta|dict(method=kind,seed=s,budget=budget,arch=choose(v,h,budget)))
                if stage in ['C','D']:
                    dq=a['delta'].cpu().numpy();rq=a['rq'].cpu().numpy();w=a['w'].cpu().numpy();actual=a['post_q'].cpu().numpy();pv=a['pre_q'].cpu().numpy()
                    er=None if de is None else (((de.cpu().numpy()-dq)**2)*w).sum(-1)
                    for j,i in enumerate(BANK):diag.append(meta|dict(method=kind,seed=s,arch=i,predicted_score=float(v[j]),actual_post_q=float(actual[j]),pre_q=float(pv[j]),response_mse=None if er is None else float(er[j]),response_energy=float((dq[j]**2*w[j]).sum())))
            log('scored',shard=sh,stage=stage,slug=ca['slug'])
    seal(O/f'raw_scores_{sh}.json',rows);seal(O/f'selections_{sh}.json',sels);write(O/f'response_diagnostics_{sh}.json',diag)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);main(p.parse_args().shard)
