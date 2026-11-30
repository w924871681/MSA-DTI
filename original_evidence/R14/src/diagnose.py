"""Post-fit diagnostics only; never feeds back into training or selection."""
from common import *
import pandas as pd
_ts=importlib.util.spec_from_file_location('r14_training',R/'src/train.py')
_tm=importlib.util.module_from_spec(_ts);_ts.loader.exec_module(_tm)
model=_tm.model

def relation(x,y):
    eps=1e-10+1e-6*max(abs(x),abs(y))
    return 1 if x>y+eps else -1 if x<y-eps else 0

def main():
    T=O/'tables';T.mkdir(exist_ok=True)
    dd=pd.DataFrame([x for j in range(4) for x in read(O/f'response_diagnostics_{j}.json')])
    pairrows=[];decisions=[];history=hist()
    for (stage,slug,method,seedid),g in dd.groupby(['stage','slug','method','seed'],sort=False):
        g=g.set_index('arch').loc[BANK];h=int(g.H.iloc[0]);k=int(g.K.iloc[0]);vm=str(g.VM.iloc[0])
        pre=g.pre_q.to_numpy();post=g.actual_post_q.to_numpy();pred=g.predicted_score.to_numpy()
        val=np.array([history[stage][slug][str(i)]['assessment_mse'] for i in BANK])
        for budget in CAPS:
            cap=CAPS[budget];ids=[j for j,i in enumerate(BANK) if all(x<=y for x,y in zip(u.profile_arch(u.ARCH[i],96,25,h),cap))]
            rev=hit=miss=tie=correct=wrong=tied=0;total=0;assess_correct=0;assess_wrong=0;oracle_assess_correct=0;oracle_assess_wrong=0
            for p,j in enumerate(ids):
                for l in ids[p+1:]:
                    old=relation(pre[j],pre[l]);truth=relation(post[j],post[l]);est=relation(pred[j],pred[l]);av=relation(val[j],val[l])
                    if truth:
                        total+=1;correct+=est==truth;wrong+=est==-truth;tied+=est==0
                        if old and old!=truth:rev+=1;hit+=est==truth;miss+=est==-truth;tie+=est==0
                    if av:
                        assess_correct+=est==av;assess_wrong+=est==-av
                        oracle_assess_correct+=truth==av;oracle_assess_wrong+=truth==-av
            pairrows.append(dict(stage=stage,slug=slug,VM=vm,H=h,K=k,method=method,seed=int(seedid),budget=budget,post_q_pairs=total,post_q_correct=correct,post_q_wrong=wrong,post_q_tied=tied,reversal_pairs=rev,reversal_recovered=hit,reversal_wrong=miss,reversal_tied=tie,assessment_correct=assess_correct,assessment_wrong=assess_wrong,oracle_q_assessment_correct=oracle_assess_correct,oracle_q_assessment_wrong=oracle_assess_wrong))
            for mode,d in [(method,pred),('Oracle-Q-diagnostic',post),('Oracle-V-diagnostic',val)]:
                if mode.startswith('Oracle') and (method!='NTK-fixed' or seedid!=-1):continue
                winner=choose(d,h,budget);j=BANK.index(winner)
                decisions.append(dict(stage=stage,slug=slug,VM=vm,H=h,K=k,method=mode,seed=int(seedid),budget=budget,arch=winner,post_q=float(post[j]),assessment=float(val[j]),assessment_regret=float(val[j]-val[ids].min())))
    pr=pd.DataFrame(pairrows);pr.to_csv(T/'adaptation_rank_diagnostics.csv',index=False)
    num=[x for x in pr if x not in ['stage','slug','VM','H','K','method','seed','budget']]
    pr.groupby(['stage','method','seed','budget'])[num].sum().reset_index().to_csv(T/'adaptation_rank_summary.csv',index=False)
    de=pd.DataFrame(decisions);de.to_csv(T/'dev_selected_risk.csv',index=False)
    de.groupby(['stage','method','seed','budget'])[['post_q','assessment','assessment_regret']].mean().reset_index().to_csv(T/'dev_selected_risk_summary.csv',index=False)
    fam={}  # Use the actual parameter-block receipts, not an assumed architecture schema.
    for p in (O/'cache/C').glob('*.json'):
        for rec in read(p)['records']:
            names=rec['blocks'];fam[rec['arch']]='GRU' if any(n.startswith('rnn') for n in names) else 'TCN' if any(n.startswith('blocks') for n in names) else 'MLP'
    dd['family']=dd.arch.map(fam)
    z=dd.groupby(['stage','method','seed','family'])[['response_mse','response_energy']].mean().reset_index()
    z['relative_response_error']=z.response_mse/z.response_energy;z.to_csv(T/'response_by_family.csv',index=False)
    coefficients=[]
    for h,k in HK:
        for kind in ['Mechanism-A','Scalar-response','Block-rank-only']:
            for s in CFG['seeds']:
                state0=load(O/'checkpoints'/f'{kind}_H{h}_K{k}_s{s}.pt');net=model(kind);net.load_state_dict(state0['state']);net.eval()
                mu=state0['mean'].to(DEV);sd=state0['std'].to(DEV)
                for stage in ['C','D','E','azure']:
                    for ca in cases(stage):
                        if (ca['H'],ca['K'])!=(h,k):continue
                        a=read_cache(stage,ca)
                        with torch.no_grad():v=net(torch.clamp((a['feat']-mu)/sd,-5,5),a['mask']).cpu().numpy()
                        mask=a['mask'].cpu().numpy().astype(bool)
                        for j,i in enumerate(BANK):
                            w=v[j][mask[j]];coefficients.append(dict(stage=stage,slug=ca['slug'],method=kind,seed=s,arch=i,H=h,K=k,minimum=float(w.min()),maximum=float(w.max()),mean=float(w.mean()),block_std=float(w.std()),mean_abs_departure_from_one=float(abs(w-1).mean()),near_lower=int((w<.26).sum()),near_upper=int((w>3.99).sum()),blocks=len(w)))
    cf=pd.DataFrame(coefficients);cf.to_csv(T/'calibration_coefficients.csv',index=False)
    cf.groupby(['stage','method','seed'])[['minimum','maximum','mean','block_std','mean_abs_departure_from_one','near_lower','near_upper']].mean().reset_index().to_csv(T/'calibration_coefficient_summary.csv',index=False)
    write(O/'diagnostic_audit.json',dict(status='PASS',pair_groups=len(pr),decisions=len(de),coefficient_records=len(cf),limits='C/D Q response and V quality used after fitting only; oracle rows are diagnostics, not deployable target baselines'))

if __name__=='__main__':main()
