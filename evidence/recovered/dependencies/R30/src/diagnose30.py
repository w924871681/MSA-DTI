from model30 import *
from train30 import pick_trace
import pandas as pd,copy
def run():
    tic=time.time();assert read(OUT/'global_score_seal.json')['status']=='SEALED'
    cm={(x['stage'],x['slug'],x['arch']):x['MSE'] for x in read(OUT/'candidate_metrics.json')}
    rows=[];weights=[];costs=[]
    for sh in range(4):
        data={s:load_data(sh,s) for s in ['C','D','E','azure']};h=HK[sh][0];C=data['C'];fits=[f for f in read(OUT/f'training_{sh}.json') if f['kind']=='PairBias' and f['tag']=='main']
        for f in fits:
            ck=load_checkpoint(f['checkpoint']);mem=Data(C,ck['mu'],ck['sd']);q=torch.as_tensor(ck['q'],device=DEV,dtype=torch.float64);net=Model('PairBias',f['params']['amplitude'])
            nonzero=pick_trace([t for t in f['trace'] if t['epoch']>=0]);nonstate=next(s for s in ck['states'] if s['epoch']==nonzero['epoch'])
            options=[('selected',ck['best']),('best_nonzero_D',nonstate)]
            for state_name,st in options:
                net.load_state_dict(st['state'])
                for stage in ['D','E','azure']:
                    rr=data[stage];query=Data(rr,ck['mu'],ck['sd'])
                    y=quality(sh,stage,rr) if stage=='D' else np.asarray([[cm[stage,r['slug'],i] for i in BANK] for r in rr])
                    cs=constants(y,rr,h)
                    base=np.repeat(query.b.cpu().numpy()[:,None],3,1)
                    native=base if st['null'] else predict(net,query,mem,q,ck['cs'])
                    controls=[('native',native),('uniform_same_amplitude',base if st['null'] else predict(net,query,mem,q,ck['cs'],override='uniform'))]
                    rng=np.random.default_rng(20261130)
                    for rep in range(20):
                        perm=rng.permutation(len(C))
                        controls.append((f'perm_{rep:02}',base if st['null'] else predict(net,query,mem,q,ck['cs'],perm=perm)))
                    # Frozen alternative reference determined solely by uncorrected response scores.
                    alt=Data(rr,ck['mu'],ck['sd'])
                    for bi,ids in enumerate(legal(h)):
                        aa=[]
                        for j in range(len(rr)):
                            scores=query.b[j].cpu().numpy().copy();scores[int(query.anchors[bi][j])]=np.inf
                            aa.append(BANK.index(choose(scores,h,list(CAPS)[bi])))
                        alt.anchors[bi]=torch.as_tensor(aa,device=DEV)
                    controls.append(('runnerup_anchor_diagnostic',base if st['null'] else predict(net,alt,mem,q,ck['cs'])))
                    native_ix=actual(native,y,h,cs)['indices']
                    for name,scores in controls:
                        ar=actual(scores,y,h,cs);changed=int(np.sum(np.asarray(ar['indices'])!=native_ix))
                        rows.append(dict(shard=sh,seed=f['seed'],stage=stage,state=state_name,epoch=st['epoch'],zero=st['null'],amplitude=f['params']['amplitude'],control=name,risk=ar['risk'],changed=changed))
                    with torch.no_grad():
                        for bi,ids in enumerate(legal(h)):
                            _,d=net(query,mem,q,bi,float(ck['cs'][bi]));w=d['weights'].cpu().numpy()
                            for ti,r in enumerate(rr):
                                a=int(d['a'][ti]);aarch=BANK[a]
                                for m in ids:
                                    if m==a:continue
                                    est=float(d['correction'][ti,m]);true=float((y[ti,m]-y[ti,a])-(query.b[ti,m]-query.b[ti,a]).item())
                                    weights.append(dict(shard=sh,seed=f['seed'],stage=stage,state=state_name,epoch=st['epoch'],zero=st['null'],slug=r['slug'],VM=str(r['VM']),budget=list(CAPS)[bi],anchor=aarch,candidate=BANK[m],effective_histories=float(1/np.sum(w[ti,:,m]**2)),max_weight=float(w[ti,:,m].max()),mass=float(w[ti,:,m].sum()),estimated_bias=est,true_bias=true,applied_correction=0. if st['null'] else net.amplitude*est))
            net.load_state_dict(ck['best']['state']);query=Data(data['E'][:1],ck['mu'],ck['sd'])
            for _ in range(3):predict(net,query,mem,q,ck['cs'])
            if torch.cuda.is_available():torch.cuda.synchronize()
            t0=time.perf_counter()
            for _ in range(20):predict(net,query,mem,q,ck['cs'])
            if torch.cuda.is_available():torch.cuda.synchronize()
            costs.append(dict(shard=sh,seed=f['seed'],selector_seconds=(time.perf_counter()-t0)/20,parameters=sum(p.numel() for p in net.parameters()),zero_selected=ck['best']['null'],scope='three-budget cached selector only; acquisition and adaptation excluded'))
    pd.DataFrame(rows).to_csv(OUT/'tables/interventions.csv',index=False);ww=pd.DataFrame(weights);ww.to_csv(OUT/'tables/pair_history_weights.csv',index=False)
    agg=ww.groupby(['state','stage'])[['effective_histories','max_weight','mass']].mean().reset_index()
    agg.to_csv(OUT/'tables/weight_summary.csv',index=False)
    pd.DataFrame(costs).to_csv(OUT/'tables/selector_costs.csv',index=False)
    dd=pd.DataFrame(rows);summary=dd.groupby(['state','stage','control'])[['risk','changed']].mean().reset_index();summary.to_csv(OUT/'tables/intervention_summary.csv',index=False)
    write(OUT/'diagnosis.json',dict(status='PASS',rows=len(rows),pair_records=len(weights),weights=agg.to_dict('records'),costs=costs,scope='Post-seal diagnostics only, no target-selected settings; nonzero state selected by D only',seconds=time.time()-tic))
    log('diagnosis_complete',pairs=len(weights))
if __name__=='__main__':run()

