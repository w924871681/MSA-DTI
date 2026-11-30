from ctx28 import *
from learn28 import load_rows,constants,actual
import pandas as pd

tic=time.time();tab=OUT/'tables';hist=c.hist();wrows=[];alpha=[];learning=[];objective=[];margin=[]
for sh in range(4):
    ws=read(OUT/f'witnesses_{sh}.json');wm={(x['stage'],x['slug']):x for x in ws}
    for x in ws:
        rr=read(OUT/'cases'/x['stage']/(x['slug']+'.json'));d=np.array([v['polynomial'][0] for v in rr['candidates']]);q=np.array(x['quality']);cs=np.array(x['group_scales']);ids=[BANK.index(choose(d,x['H'],b)) for b in CAPS]
        wrows.append(dict(stage=x['stage'],shard=sh,slug=x['slug'],ntk=float(np.mean(q[ids]/cs)),witness=x['witness']['risk'],lower=x['witness']['independent_lower_risk'],reachable=[len(i) for i in x['witness']['independent_reachable']]))
    for x in read(OUT/f'raw_scores_{sh}.json'):
        if x['tag']=='main' and x['method']=='ResponseJoint-P':
            a=np.array(x['control']);alpha.append(dict(stage=x['stage'],shard=sh,seed=x['seed'],slug=x['slug'],mean=float(a.mean()),max_abs=float(abs(a).max()),zero=int((abs(a)<1e-12).sum()),positive=int((a>1e-12).sum()),negative=int((a< -1e-12).sum()),candidates=len(a)))
    for f in read(OUT/f'training_{sh}.json'):
        if f['kind']!='ResponseJoint-P':continue
        for stage in ['C','D']:
            rows=load_rows(sh,stage);y=np.array([wm[stage,r['slug']]['quality'] for r in rows]);cs=constants(y,rows,HK[sh][0]);p=np.stack([r['poly'] for r in rows]);w=np.array([wm[stage,r['slug']]['witness']['scores'] for r in rows]);yt=torch.as_tensor(y,device=DEV,dtype=torch.float64);crit=c.c.ListMLELoss(top_k=5,higher_is_better=True)
            ds={'NTK':p[:,:,0],'Joint1':p[:,:,0]+p[:,:,1]+p[:,:,2],'witness':w,'selected':np.array(f['best'][stage+'_scores']),'final':np.array(f['trace'][-1][stage+'_scores'])}
            for kind,d in ds.items():
                dt=torch.as_tensor(d,device=DEV,dtype=torch.float64);rank=float(crit(-dt,-yt));aux=float(prev.old.selection_aux(dt,yt,HK[sh][0],cs,f['params']['tau']));z=actual(d,y,HK[sh][0],cs)
                objective.append(dict(shard=sh,seed=f['seed'],stage=stage,point=kind,rank=rank,aux=aux,total=rank+f['params']['lambda']*aux,risk=z['risk'],lambda_=f['params']['lambda'],tau=f['params']['tau']))
            for ri,r in enumerate(rows):
                lo=np.array(wm[stage,r['slug']]['witness']['score_min']);hi=np.array(wm[stage,r['slug']]['witness']['score_max'])
                for bi,ids in enumerate(prev.old.legal(HK[sh][0])):
                    best=BANK.index(choose(y[ri],HK[sh][0],list(CAPS)[bi]));others=[j for j in ids if y[ri,j]>y[ri,best]]
                    bound=min([(hi[j]-lo[best])/cs[bi] for j in others],default=float('inf'))
                    margin.append(dict(shard=sh,seed=f['seed'],stage=stage,slug=r['slug'],budget=list(CAPS)[bi],max_gap_upper=None if not np.isfinite(bound) else float(bound),tau=f['params']['tau'],margin_impossible=bool(bound<f['params']['tau']),correct_choice_possible=best in wm[stage,r['slug']]['witness']['independent_reachable'][bi]))
        learning.append(dict(shard=sh,seed=f['seed'],epoch=f['best_epoch'],C_initial=f['trace'][0]['C']['risk'],D_initial=f['trace'][0]['D']['risk'],C_selected=f['best']['C']['risk'],D_selected=f['best']['D']['risk'],C_final=f['trace'][-1]['C']['risk'],D_final=f['trace'][-1]['D']['risk']))
wdf=pd.DataFrame(wrows);adf=pd.DataFrame(alpha);odf=pd.DataFrame(objective);mdf=pd.DataFrame(margin);ldf=pd.DataFrame(learning)
for name,df in [('witness_extras',wdf),('alpha_summary',adf),('objective_diagnosis',odf),('margin_feasibility',mdf),('response_learning',ldf)]:df.to_csv(tab/(name+'.csv'),index=False)
trs=pd.concat([pd.read_csv(tab/f'target_trajectories_{sh}.csv') for sh in range(4)]);trs.to_csv(tab/'all_target_trajectories.csv',index=False);ts=[]
for (sh,kind,sid),g in trs.groupby(['shard','method','seed']):
    v=g.groupby('epoch')[['risk','D_risk','C_risk']].mean();selected=int(g[g.selected].epoch.iloc[0]);best=int(v.risk.idxmin())
    ts.append(dict(shard=sh,method=kind,seed=sid,selected_epoch=selected,best_target_epoch=best,initial_target=float(v.loc[0,'risk']),selected_target=float(v.loc[selected,'risk']),best_target=float(v.loc[best,'risk']),best_target_D=float(v.loc[best,'D_risk']),initial_D=float(v.loc[0,'D_risk']),selected_D=float(v.loc[selected,'D_risk'])))
pd.DataFrame(ts).to_csv(tab/'target_checkpoint_diagnosis.csv',index=False)
out=dict(witness=wdf.groupby('stage')[['ntk','witness','lower']].mean().reset_index().to_dict('records'),alpha=adf.groupby('stage')[['mean','max_abs','zero','positive','negative','candidates']].mean().reset_index().to_dict('records'),learning=ldf.to_dict('records'),objective=odf.groupby(['stage','point'])[['rank','aux','total','risk']].mean().reset_index().to_dict('records'),margin=mdf.groupby('stage')[['margin_impossible','correct_choice_possible']].mean().reset_index().to_dict('records'),trajectory=[x for x in ts if x['method']=='ResponseJoint-P'],seconds=time.time()-tic)
write(OUT/'analysis_extras.json',out);print('R28_ANALYSIS_EXTRAS_PASS',flush=True)
