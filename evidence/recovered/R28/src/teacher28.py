from learn28 import *
import argparse


def run(sh):
    tic=time.time();ww=read(OUT/f'witnesses_{sh}.json');wmap={(x['stage'],x['slug']):x for x in ww}
    data={s:load_rows(sh,s) for s in ['C','D','E','azure']};C=data['C'];mu,sd=norm(C)
    trained=next(x for x in read(OUT/f'training_{sh}.json') if x['kind']=='ResponseJoint-P' and x['seed']==0)
    parent=load(trained['checkpoint']);results=[]
    for group,rows in [('C',data['C']),('D',data['D']),('target_exposed',data['E']+data['azure'])]:
        y=np.array([wmap[r['stage'],r['slug']]['quality'] for r in rows]);target=np.array([wmap[r['stage'],r['slug']]['witness']['scores'] for r in rows]);index=np.array([wmap[r['stage'],r['slug']]['witness']['indices'] for r in rows]);sc=np.array([wmap[r['stage'],r['slug']]['group_scales'] for r in rows])
        bs=batch(rows);ts=torch.as_tensor(target,device=DEV,dtype=torch.float64);ix=torch.as_tensor(index,device=DEV);scales=torch.as_tensor(sc,device=DEV,dtype=torch.float64)
        def result(d):
            chosen=np.array([[BANK.index(choose(v,HK[sh][0],b)) for b in CAPS] for v in d]);quality=np.take_along_axis(y,chosen,1)
            return dict(risk=float(np.mean(quality/sc)),matched=int((chosen==index).sum()),decisions=index.size,choices=chosen.tolist())
        teacher_result=result(target);base_result=result(np.stack([r['poly'][:,0] for r in rows]))
        for objective in ['score_fit','decision_region']:
            for start in range(3):
                prev.old.seed(20261128+sh*100+start);net=Learner('ResponseJoint-P')
                if start==0:net.load_state_dict(parent['state'])
                opt=torch.optim.Adam(net.parameters(),lr=.01);best=None;beststate=None;trace=[]
                def lossfn():
                    d,_=net(bs,mu,sd)
                    if objective=='score_fit':return ((d-ts)/bs['scale'][:,None]).square().mean()
                    vals=[]
                    for bi,ids in enumerate(prev.old.legal(HK[sh][0])):
                        now=(d[:,ids]-d.gather(1,ix[:,bi,None]))/scales[:,bi,None]
                        wanted=((ts[:,ids]-ts.gather(1,ix[:,bi,None]))/scales[:,bi,None]).clamp(0,.1)
                        vals.append(torch.relu(wanted-now).square().mean())
                    return torch.stack(vals).mean()
                def check(step,loss):
                    nonlocal best,beststate
                    with torch.no_grad():d,a=net(bs,mu,sd);z=result(d.cpu().numpy())
                    rec=dict(step=step,loss=float(loss),**z);trace.append(rec)
                    if best is None or z['risk']<best['risk']-1e-12 or (abs(z['risk']-best['risk'])<1e-12 and z['matched']>best['matched']):
                        best=rec;beststate={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                check(0,lossfn().detach())
                for ep in range(1,1501):
                    opt.zero_grad(set_to_none=True);loss=lossfn();assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
                    if ep%50==0:check(ep,loss.detach())
                opt2=torch.optim.LBFGS(net.parameters(),lr=.5,max_iter=150,line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-12)
                def closure():
                    opt2.zero_grad(set_to_none=True);v=lossfn();v.backward();return v
                opt2.step(closure);check(1650,lossfn().detach());name=f'teacher_{sh}_{group}_{objective}_{start}'
                dest=OUT/'fits'/(name+'.pt');torch.save(dict(state=beststate,mean=mu.cpu(),std=sd.cpu()),dest)
                results.append(dict(group=group,objective=objective,start=start,best=best,trace=trace,teacher=teacher_result,ntk=base_result,checkpoint=receipt(dest),diagnostic_only=True))
                write(OUT/f'teacher_progress_{sh}.json',dict(completed=len(results),total=18,seconds=time.time()-tic));log('teacher_fit_done',shard=sh,group=group,objective=objective,start=start,matched=best['matched'],decisions=best['decisions'])
    write(OUT/f'teacher_{sh}.json',dict(status='PASS',fits=results,seconds=time.time()-tic,scope='in-sample expressibility and bounded optimizer diagnostic only; no main scores modified'))
    print('R28_TEACHER_PASS',sh,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--shard',type=int,required=True);run(a.parse_args().shard)
