"""Rerun all published validation-size, matched-LR and prefix-budget diagnostics."""
from common import *
import diagnostic_math as dm
from select_core import history,feasible_order
from msa_dti.adaptation import adapt_model_spa,early_stop_base02,clone_state_dict
import argparse

def folder(c,kind):return OUT/'diagnostics'/kind/c['slug']
def selected(c):
    p=OUT/'selection/E'/c['slug']/'complete.json';s=read(p)
    return next(r['choices']['RGMS'] for r in s['rows'] if r['budget']=='medium'),file_hash(p)

def checkpoint(root,name,i,state,**extra):
    p=root/(name+'.pt');p.parent.mkdir(parents=True,exist_ok=True);torch.save(state,p)
    return dict(name=name,kind='network',arch=i,path=p.name,sha256=file_hash(p),**extra)

def stable_loss_guard(events,c):
    # This is the same recorded finite-SSE fallback used by the original closure.
    import msa_dti.adaptation as module
    original=module.per_horizon_mse
    def stable(h_aug,y,original_pred,ref_w,ref_b,weights,biases):
        try:return original(h_aug,y,original_pred,ref_w,ref_b,weights,biases)
        except ArithmeticError:
            arrays=(h_aug,y,original_pred,ref_w,ref_b,weights,biases)
            if not all(np.isfinite(x).all() for x in arrays):raise
            h=h_aug.astype(np.float64);base=original_pred.astype(np.float64)-y
            dw=weights.astype(np.float64)-ref_w;db=biases.astype(np.float64)-ref_b;result=np.empty(db.shape)
            for j in range(db.shape[1]):
                residual=base[:,[j]]+h@dw[:,j,:].T+db[:,j];result[:,j]=np.square(residual).mean(axis=0)
            assert np.isfinite(result).all()
            events.append(dict(slug=c['slug'],validation_windows=len(h),rows=len(result),horizons=result.shape[1],max_head_abs=float(np.max(np.abs(weights))),minimum_direct_mse=float(result.min())))
            return result
    module.per_horizon_mse=stable
    return module,original

def prefix_a1(c):
    root=folder(c,'A1');done=root/'prefix_complete.json'
    if done.exists():return
    pre,pp,_=prefix('E',c);fixed,selection_hash=selected(c);h,k=c['H'],c['K'];hist=history([(1,10),(1,20),(4,10),(4,20)].index((h,k)))
    donors=dict(C_x=hist['x'],C_b=hist['b'],C_q=hist['q'],C_qold=hist['qold'],C_feat=hist['feat'],final_k=hist['k'],final_alpha=hist['alpha'],loo_k=hist['loo_k'],loo_alpha=hist['loo_alpha'])
    response=OUT/'responses/E'/c['slug'];bank=[]
    with np.load(response/'prefix_features.npz') as z:
        desc=z['x'].copy();actual=z['validation_predictions'].copy();full_spec={k:z[k].copy() for k in ('indices','beta')}
    for j,i in enumerate(FROZEN['candidate_bank']):
        with np.load(response/f'A{i}_response.npz') as z:bank.append(tuple(z[k].astype(float) for k in ('source','ntk','end','joint'))+(actual[j].astype(float),))
    xs,ys,xv,yv=[pre[k] for k in ('Xs','ys','Xv','yv')];xs_t=torch.as_tensor(xs,device=DEV);ys_t=torch.as_tensor(ys,device=DEV)
    trajectories={};rows=[];choices=[];guards=[];module,original=stable_loss_guard(guards,c)
    try:
        for value in (50,100,300,'full'):
            n=len(xv) if value=='full' else value;start=len(xv)-n;vx,vy=xv[start:],yv[start:]
            score=dm.score_validation_slice(bank,desc,vx,vy,start,h,c['seed'],50,full_spec if value=='full' else None)
            chosen=dm.decision_policies(score,donors,feasible_order(h,'medium'),fixed)
            if value=='full':assert chosen['MSA-DTI']==fixed,(c['slug'],chosen,fixed)
            adapted={}
            for i in sorted(set(chosen.values())):
                if i not in trajectories:
                    trajectories[i]=dm.prepare_adaptation(i,h,c['seed'],xs_t,ys_t)
                    checkpoint(root,f'A{i}_StandardFT',i,trajectories[i][1])
                m,_,early=trajectories[i];state,ename,body=dm.choose_spa(m,early,i,vx,vy,xs,ys)
                adapted[i]=checkpoint(root,f'V{value}_A{i}_SPA',i,state,early_state=ename,body=body)
            for selector,i in chosen.items():
                for method in ('StandardFT','FullSPA'):
                    rec=adapted[i].copy() if method=='FullSPA' else dict(kind='network',arch=i,path=f'A{i}_StandardFT.pt',sha256=file_hash(root/f'A{i}_StandardFT.pt'))
                    rows.append(rec|dict(selector=selector,adaptation=method,V_requested=value,name=f'V{value}_{selector}_{method}'))
            coeff,actions=dm.fit_standalone_cpu_menu(dm.causal_load_summaries(xs),dm.causal_load_summaries(vx),ys.astype(float),vy.astype(float))
            rows.append(dict(kind='cpu_menu',name=f'V{value}_StandaloneCPU',selector='StandaloneCPU',adaptation='None',V_requested=value,weights=coeff,actions=actions))
            choices.append(dict(V_requested=value,choices=chosen,nonempty_clusters=score['nonempty_clusters'],block_sizes=score['block_sizes']))
    finally:module.per_horizon_mse=original
    write(done,dict(case=c,rows=rows,choices=choices,finite_sse_events=guards,prefix_sha256=file_hash(pp),selection_sha256=selection_hash,future_read=False))

def prefix_b(c):
    root=folder(c,'B');done=root/'prefix_complete.json'
    if done.exists():return
    pre,pp,_=prefix('E',c);i,selection_hash=selected(c);xs,ys,xv,yv=[pre[k] for k in ('Xs','ys','Xv','yv')]
    xt=torch.as_tensor(xs,device=DEV);yt=torch.as_tensor(ys,device=DEV);vt=torch.as_tensor(xv,device=DEV);sd0=dm.load_source_state(c['H'],i);rows=[]
    for lr,tag in ((.01,'lr01'),(.02,'lr02')):
        m,states=dm.run_sgd_trajectory(i,c['H'],c['seed'],xt,yt,lr=lr,save_steps=(0,10,25,50))
        rows.append(checkpoint(root,'StdFT_'+tag,i,states[50],lr=lr))
        with rt.candidate_backend_context(rt.ARCH[i],DEV,'gru-native'):
            name,early,losses=early_stop_base02(m,sd0,xt,yt,vt,yv,c['seed'],lr=lr,steps=50,grad_clip=1.)
            rows.append(checkpoint(root,'Early5_'+tag,i,early,lr=lr,early_state=name))
            result=adapt_model_spa(m,rt.ARCH[i].family,early,xs,ys,xv,yv,device=DEV);assert result['topology_invariant']
            rows.append(checkpoint(root,'SPA_'+tag,i,result['deployed_state_dict'],lr=lr,body=result['selected_body']))
    write(done,dict(case=c,rows=rows,prefix_sha256=file_hash(pp),selection_sha256=selection_hash,future_read=False))

def prefix_extra(c):
    root=folder(c,'A2_A3_A4');done=root/'prefix_complete.json'
    if done.exists():return
    pre,pp,_=prefix('E',c);i,selection_hash=selected(c);h,k,T,seed=[c[x] for x in ('H','K','T','seed')]
    feat,raw=pre['features'],pre['raw'];origins=np.arange(95,T-h+1,dtype=np.int64)
    yr=raw[origins[:,None]+np.arange(1,h+1),3];valid=np.all(np.isfinite(yr)&(yr>=0),axis=1)
    oo=origins[valid];yy=(yr[valid]/100).astype(np.float32);n=int(.8*len(oo));tr=oo[:n];boundary=int(tr[-1]+h);mask=oo>=boundary;iv=oo[mask]
    assert tr[-1]+h<=iv[0] and iv[-1]+h<=T
    xtr=np.stack([feat[o-95:o+1] for o in tr]).astype(np.float32);xiv=np.stack([feat[o-95:o+1] for o in iv]).astype(np.float32);ytr=yy[:n];yiv=yy[mask];rows=[]
    for tag,arch in (('RGMS',i),('A39',39)):
        result=dm.fit_a2_budgets_on_arch(arch,h,seed,xtr,ytr,xiv,yiv,None,None)
        for key in ('sgd50','sgd50_es','adam20_es'):
            rows.append(checkpoint(root,f'A2_{tag}_{key}',arch,result[key],internal_val_best_step=result['sgd50_best_step'],internal_val_best_epoch=result['adam20_best_ep']))
    _,original_states=dm.run_sgd_trajectory(39,h,seed,torch.as_tensor(pre['Xs'],device=DEV),torch.as_tensor(pre['ys'],device=DEV),save_steps=(50,))
    rows.append(checkpoint(root,'Reference_A39_Ksupport_StdFT',39,original_states[50]))
    us,uv=dm.causal_load_summaries(xtr),dm.causal_load_summaries(xiv)
    for label,xt,xv,features in (('RidgeCPU4',us,uv,'cpu4'),('RidgeAR96',xtr[:,:,3].astype(float),xiv[:,:,3].astype(float),'ar96')):
        coef=dm.fit_ridge_val_select(xt,ytr.astype(float),xv,yiv.astype(float),None)
        rows.append(dict(kind='ridge',name='A3_'+label,features=features,**coef))
    coeff,actions=dm.fit_standalone_cpu_menu(us,uv,ytr.astype(float),yiv.astype(float));rows.append(dict(kind='cpu_menu',name='A3_StandaloneCPU',weights=coeff,actions=actions))
    so=oo[-k:];ys=yy[-k:];vmask=(oo+h)<(so[0]-95);vo=oo[vmask];yv=yy[vmask]
    assert vo[-1]+h<so[0]-95 and so[-1]+h<=T
    xs=np.stack([feat[o-95:o+1] for o in so]).astype(np.float32);xv=np.stack([feat[o-95:o+1] for o in vo]).astype(np.float32)
    xt=torch.as_tensor(xs,device=DEV);yt=torch.as_tensor(ys,device=DEV);vt=torch.as_tensor(xv,device=DEV)
    m,states=dm.run_sgd_trajectory(i,h,seed,xt,yt,save_steps=(50,));rows.append(checkpoint(root,'A4_RecentSupport_StdFT',i,states[50]))
    with rt.candidate_backend_context(rt.ARCH[i],DEV,'gru-native'):
        name,early,_=early_stop_base02(m,dm.load_source_state(h,i),xt,yt,vt,yv,seed,lr=.02,steps=50)
        res=adapt_model_spa(m,rt.ARCH[i].family,early,xs,ys,xv,yv,device=DEV);assert res['topology_invariant']
        rows.append(checkpoint(root,'A4_RecentSupport_SPA',i,res['deployed_state_dict'],early_state=name,body=res['selected_body']))
    write(done,dict(case=c,rows=rows,prefix_sha256=file_hash(pp),selection_sha256=selection_hash,future_read=False,n_training=len(tr),n_internal_validation=len(iv),training_last_label=int(tr[-1]+h),validation_first_origin=int(iv[0]),recent_support_origins=so,recent_validation_origins=vo))

def seal(kind):
    rows=[]
    for c in cases('E'):
        p=folder(c,kind)/'prefix_complete.json';assert read(p)['future_read'] is False
        rows.append(dict(slug=c['slug'],sha256=file_hash(p)))
    assert len(rows)==120;write(OUT/'diagnostics'/kind/'global_seal.json',dict(status='SEALED',rows=rows,future_read=False,time=time.time()))

def future(c,kind):
    root=folder(c,kind);done=root/'future_complete.json'
    if done.exists():return
    lock=OUT/'diagnostics'/kind/'global_seal.json';sealdata=read(lock);expected=next(r['sha256'] for r in sealdata['rows'] if r['slug']==c['slug'])
    assert file_hash(root/'prefix_complete.json')==expected;meta=read(root/'prefix_complete.json')
    norm=read(CODE/'protocol/E/normalization.json');x,y,valid,carrier_sha=after_seal_inputs('E',c,norm,lock);x=x[valid]
    u=dm.causal_load_summaries(x);rows=[];preds={'truth':y};cache={}
    for rec in meta['rows']:
        if rec['kind']=='network':
            cp=root/rec['path'];assert file_hash(cp)==rec['sha256']
            if rec['path'] not in cache:
                state=torch.load(cp,map_location='cpu',weights_only=True);m=rt.build(rec['arch'],c['H'],state,c['seed']);cache[rec['path']]=infer(m,x,rec['arch']);del m
            pred=cache[rec['path']]
        elif rec['kind']=='cpu_menu':pred=u@np.asarray(rec['weights'])[:,:4].T+np.asarray(rec['weights'])[:,-1]
        else:
            v=u if rec['features']=='cpu4' else x[:,:,3].astype(float)
            pred=((v-np.asarray(rec['mu']))/np.asarray(rec['sd']))@np.asarray(rec['weights']).T+np.asarray(rec['intercept'])
        preds[rec['name']]=pred;rows.append({k:v for k,v in rec.items() if k not in ('weights','mu','sd','intercept')}|metrics(pred,y))
    np.savez_compressed(root/'predictions.npz',**preds)
    write(done,dict(case=c,kind=kind,rows=rows,future_carrier_sha256=carrier_sha,seal_sha256=file_hash(lock),predictions_sha256=file_hash(root/'predictions.npz')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['A1','B','A2_A3_A4']);p.add_argument('phase',choices=['prefix','seal','future']);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.phase=='seal':seal(a.kind)
    else:
        for n,c in enumerate(cases('E')):
            if n%a.workers==a.worker:
                if a.phase=='prefix':{'A1':prefix_a1,'B':prefix_b,'A2_A3_A4':prefix_extra}[a.kind](c)
                else:future(c,a.kind)
                print('DIAGNOSTIC',a.kind,a.phase,c['slug'],flush=True)
