"""Small VM-only isolated timing study; does not change any performance result."""
from common import *
_bs=importlib.util.spec_from_file_location('r14_build_cache',R/'src/build_cache.py')
_bm=importlib.util.module_from_spec(_bs);_bs.loader.exec_module(_bm)
jacobian_blocks=_bm.jacobian_blocks
_ts=importlib.util.spec_from_file_location('r14_training',R/'src/train.py')
_tm=importlib.util.module_from_spec(_ts);_ts.loader.exec_module(_tm)
model,forward,pack=_tm.model,_tm.forward,_tm.pack
import argparse

def sync():torch.cuda.synchronize()
def main(sh):
    stage,hk=[('E',(1,10)),('E',(4,20)),('azure',(1,10)),('azure',(4,20))][sh]
    ca=next(x for x in cases(stage) if (x['H'],x['K'])==hk);h,k=hk;pre=c.prefix(stage,ca);spc=spec(stage,ca['slug'])
    X=torch.tensor(np.concatenate([pre['Xs'],pre['Xv'][spc['indices']]]),device=DEV);xs=torch.tensor(pre['Xs'],device=DEV);ys=torch.tensor(pre['ys'],device=DEV);n=len(xs)*h
    rows=[]
    for i in BANK:
        # Warm both forward/backward implementations with no mutation of source weights.
        m=u.build(i,h,state(h,i),ca['seed'])
        with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
            m.eval();m(xs).sum().backward();m.zero_grad(set_to_none=True);sync();t=time.perf_counter()
            f,blocks=jacobian_blocks(m,X,extract_groups(m))
            for J in blocks:
                js=J[:n].double();jq=J[n:].double();ss=js@js.T;qs=jq@js.T;qq=jq.square().sum(1)
            sync();jac=time.perf_counter()-t
        del m,blocks
        m=u.build(i,h,state(h,i),ca['seed']);seed(ca['seed']);opt=torch.optim.SGD(m.parameters(),lr=.01)
        with u.candidate_backend_context(u.ARCH[i],DEV,'gru-native'):
            sync();t=time.perf_counter()
            for _ in range(50):
                m.train();opt.zero_grad(set_to_none=True);((m(xs)-ys)**2).mean().backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            sync();adapt=time.perf_counter()-t
        rows.append(dict(stage=stage,slug=ca['slug'],H=h,K=k,arch=i,jacobian_kernel_seconds=jac,original_U_seconds=adapt));del m
    a=pack([read_cache(stage,ca)]);d=load(O/'checkpoints'/f'Mechanism-A_H{h}_K{k}_s0.pt');net=model('Mechanism-A');net.load_state_dict(d['state']);net.eval()
    with torch.no_grad():
        sc,_,_=forward(net,'Mechanism-A',a,d['mean'].to(DEV),d['std'].to(DEV))
        original=next(r['scores'] for r in read(O/f'raw_scores_{HK.index(hk)}.json') if r['stage']==stage and r['slug']==ca['slug'] and r['method']=='Mechanism-A' and r['seed']==0)
        replay_error=float(np.max(abs(sc[0].cpu().numpy()-np.array(original))));assert replay_error<1e-12
        sync();t=time.perf_counter()
        for _ in range(20):forward(net,'Mechanism-A',a,d['mean'].to(DEV),d['std'].to(DEV))
        sync();match=(time.perf_counter()-t)/20
    selections=read(O/'selections.json');sums=[]
    for budget,cap in CAPS.items():
        legal=[i for i in BANK if all(x<=y for x,y in zip(u.profile_arch(u.ARCH[i],96,25,h),cap))]
        win=next(r['arch'] for r in selections if r['stage']==stage and r['slug']==ca['slug'] and r['method']=='Mechanism-A' and r['seed']==0 and r['budget']==budget)
        jac=sum(r['jacobian_kernel_seconds'] for r in rows if r['arch'] in legal);totalu=sum(r['original_U_seconds'] for r in rows if r['arch'] in legal);chosen=next(r['original_U_seconds'] for r in rows if r['arch']==win)
        sums.append(dict(stage=stage,slug=ca['slug'],H=h,K=k,budget=budget,feasible_models=len(legal),selected=win,jacobian_seconds=jac,matching_all19_seconds=match,selected_U_seconds=chosen,response_plus_selected_U_seconds=jac+match+chosen,all_candidate_U_seconds=totalu,response_over_all_U=(jac+match)/totalu))
    write(O/f'benchmark_{sh}.json',dict(status='PASS',rows=rows,summary=sums,device=torch.cuda.get_device_name(),checkpoint_score_replay_error=replay_error,limits='One warmed pass per architecture on four predefined task configurations; excludes IO and preprocessing, no deployment latency claim; all19 matching time is a conservative budget estimate'))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--shard',type=int,required=True);main(a.parse_args().shard)
