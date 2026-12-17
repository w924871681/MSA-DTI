"""Fresh backbone/readout/routing fits with the original R117 menus."""
from common import *
from msa_dti.adaptation import early_stop_base02,extract_hidden_and_pred,head_ref,channel_importance,routable_channels,rewrite_single_channel,topology_signature
import head62 as f62
import head63 as f63
import head64 as h64

def fit_instance(stage,c,i,pre):
    folder=OUT/'instantiation'/stage/c['slug']/f'A{i}';meta=folder/'complete.json'
    if meta.exists():return read(meta)
    start=time.time();m=source_model(c,i);sd0=cpu_state(m);family=rt.ARCH[i].family
    xs=torch.as_tensor(pre['Xs'],device=DEV);ys=torch.as_tensor(pre['ys'],device=DEV);xv=torch.as_tensor(pre['Xv'],device=DEV)
    ys64=pre['ys'].astype(float);yv64=pre['yv'].astype(float)
    from causal_inputs import prefix_levels,contract
    us,uv=prefix_levels(stage,pre)
    with rt.candidate_backend_context(rt.ARCH[i],DEV,'gru-native'):
        base_name,base_sd,base_mses=early_stop_base02(m,sd0,xs,ys,xv,pre['yv'],c['seed'])
        m.load_state_dict(base_sd);topo=topology_signature(m)
        name,hs,ps,W0,b0=extract_hidden_and_pred(m,xs)
        _,hv,pv,W1,b1=extract_hidden_and_pred(m,xv)
        assert np.array_equal(W0,W1) and np.array_equal(b0,b1)
        hs64,hv64,ps64,pv64,W64,b64=[v.astype(float) for v in (hs,hv,ps,pv,W0,b0)]
        fam,act,ww,bb,_=f62.bank_for(hs64,ps64,ys64,hv64,pv64,W64,b64)
        costs=f62.per_horizon(hv64,yv64,pv64,W64,b64,ww,bb)
        ix=f62.pick(costs.mean(1),f62.allowed(fam,f62.MENUS['response']));Wr,br=ww[ix],bb[ix]
        orig=f63.augment_head(W0,b0);resp=f63.augment_head(Wr,br)
        ts=ps64+f63.eval_head(hs64,us,resp-orig);tv=pv64+f63.eval_head(hv64,uv,resp-orig)
        fam,act,par,_=f63.proposals(hs64,hv64,ts,tv,ys64,us,uv,resp)
        costs=f62.per_horizon(np.column_stack((hv64,uv)),yv64,pv64,orig[:,:-1],orig[:,-1],par[:,:,:-1],par[:,:,-1])
        earlier=dict(family=fam,action=act,theta=par,prefix_h=costs)
        low,marginal=channel_importance(hv,Wr);routed={};body_states={'orig':base_sd,'external':base_sd}
        features={'orig':(hs64,hv64,pv64),'external':(hs64,hv64,pv64)}
        for width,col in ((1,3),(5,10)):
            valid=routable_channels(m,family,hv.shape[1],col)
            rules={'low':min(valid,key=lambda j:(float(low[j]),j)),'marginal':min(valid,key=lambda j:(float(marginal[j]),j)),'fixed':0 if 0 in valid else valid[0]}
            seen={}
            for rule,j in rules.items():
                bn=f'{rule}{width}'
                if j in seen:
                    same=seen[j];body_states[bn]=body_states[same];features[bn]=features[same];routed[bn]=routed[same];continue
                sd,scale=rewrite_single_channel(m,base_sd,family,j,col);m.load_state_dict(sd)
                _,rhs,_,_,_=extract_hidden_and_pred(m,xs);_,rhv,rpv,_,_=extract_hidden_and_pred(m,xv)
                body_states[bn]=sd;features[bn]=tuple(v.astype(float) for v in (rhs,rhv,rpv));seen[j]=bn
                routed[bn]=dict(j=int(j),width=width,feature_col=col,scale=float(scale))
        banks={};diagnostics={}
        for body in ('orig','external','low1','low5','marginal1','marginal5','fixed1','fixed5'):
            hs1,hv1,pv1=features[body];r=routed.get(body,{})
            banks[body]=h64.geometric_menus(body,hs1,hv1,us,uv,ys64,yv64,ts,tv,pv1,resp,orig,earlier,r.get('j'),r.get('scale',1.),r.get('width',0))
            diagnostics[body]=banks[body][-1]
        folder.mkdir(parents=True,exist_ok=True)
        torch.save(base_sd,folder/'BackboneState.pt')
        rows=[dict(method='BackboneState',body='orig',val_mse=min(base_mses.values()),path='BackboneState.pt',sha256=file_hash(folder/'BackboneState.pt'))]
        configurations={'OutputCalibration':['orig'],'ExternalBypass':['external'],'Unrestricted':['orig','external'],'FullAdaptation':['orig','low1','low5'],'MarginalVariance':['orig','marginal1','marginal5'],'FixedChannel0':['orig','fixed1','fixed5'],'NoResponseReconstruction':['orig','low1','low5']}
        for method,bodies in configurations.items():
            options=[]
            for body in bodies:
                fam,lab,par,sc,_=banks[body];ids,val=h64.best_heads(h64.eligible(fam,'unrepaired' if method=='NoResponseReconstruction' else 'full',body in ('orig','external')),sc,'rows')
                options.append((body,ids,val))
            lowval=min(o[2] for o in options);body,ids,val=next(o for o in options if o[2]<=lowval+1e-14)
            par=banks[body][2];theta=par[ids,np.arange(c['H'])];d=hv.shape[1]
            state={k:v.detach().cpu().clone() for k,v in body_states[body].items()}
            state[name+'.weight']=torch.from_numpy(theta[:,:d].astype(np.float32));state[name+'.bias']=torch.from_numpy(theta[:,-1].astype(np.float32))
            extra=theta[:,d:-1].astype(np.float32);assert body=='external' or not np.any(extra)
            m.load_state_dict(state);after=topology_signature(m);assert topo==after
            dest=folder/(method+'.pt');torch.save(dict(state_dict=state,external=extra),dest)
            rows.append(dict(method=method,body=body,rows=ids.tolist(),val_mse=val,path=dest.name,sha256=file_hash(dest),topology_invariant=True))
    result=dict(stage=stage,case=c,arch=i,base_name=base_name,base_state_mses=base_mses,routed=routed,body_diagnostics=diagnostics,rows=rows,future_read=False,seconds=time.time()-start,source_sha256=file_hash(source_path(c['H'],i)),causal_input_contract=contract(stage))
    write(meta,result);return result
