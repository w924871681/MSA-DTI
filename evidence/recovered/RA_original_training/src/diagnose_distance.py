"""Check a mathematical boundary case and its incidence in the frozen run.

No retraining, new selection rule, or changed benchmark. The constructed example
is separate from real-data evidence and never enters the experiment matrix.
"""
import sys
sys.dont_write_bytecode=True
import numpy as np
import torch
import run as r

calc=r.MMDDistance(.1,device=r.DEVICE,task_type='regression')
z=torch.linspace(0,1,50,device=r.DEVICE)[:,None]
beta=torch.full((50,),1/50,device=r.DEVICE)
y=torch.linspace(.2,.8,50,device=r.DEVICE)
q=r.StatSpec(z+.5,beta,y)
same=r.StatSpec(z,beta,y)
disjoint=r.StatSpec(z,beta,y+10)
with torch.no_grad():
    marginal=float(calc.total_mmd(r.StatSpec(q.Z,beta,None),r.StatSpec(z,beta,None),batch=False))
    d_same=float(calc.total_mmd(q,[same],batch=True))
    d_disjoint=float(calc.total_mmd(q,[disjoint],batch=True))
toy=dict(scope='Constructed algebraic boundary case, not empirical center data',
    marginal_mmd=marginal,same_label_range_distance=d_same,disjoint_label_range_distance=d_disjoint,
    explanation='The author conditional term skips bins absent on either side. Disjoint output ranges can receive no conditional penalty. Shared input specifications make the marginal term unable to distinguish candidates.',
    claim_limit='This alone does not show causal selection harm on real data, or justify a novel remedy.')

# H=4 extension: average the four unmodified author scalar distances.
q4=r.spec('C',next(c['slug'] for c in r.cases('C') if c['H']==4));s4=r.spec('source',4)
net=r.encoder_new(20261115);net.eval()
with torch.no_grad():
    zq,zs=net(q4['Z']),net(s4['Z']);original=[]
    for h in range(4):
        original.append(calc.total_mmd(r.StatSpec(zq,q4['beta'],q4['y'][:,h]),
            [r.StatSpec(zs,s4['beta'],s4['model_y'][j,:,h]) for j in range(len(r.BANK))],batch=True))
    error=float((torch.stack(original).mean(0)-r.distance(q4,s4,net)).abs().max())
assert error<5e-5,error
out=dict(toy=toy,h4_mean_extension_max_abs_error=error)
if (r.OUT/'ranking_diagnostics.json').exists():
    diag=r.read(r.OUT/'ranking_diagnostics.json');groups={}
    for row in diag:
        cov=np.array(row['overlapping_label_bins_by_model_horizon'])
        zero=np.all(cov==0,axis=1);part=groups.setdefault(row['stage'],[])
        part.append(dict(slug=row['slug'],zero_models=int(zero.sum()),all_models_zero=bool(zero.all()),
                         zero_model_ids=[r.BANK[i] for i in np.flatnonzero(zero)]))
    out['all_cases']=groups
    out['group_summary']={s:dict(cases=len(v),cases_with_any_zero_overlap=sum(x['zero_models']>0 for x in v),
        cases_all_candidates_zero_overlap=sum(x['all_models_zero'] for x in v),
        total_candidate_cases_zero_overlap=sum(x['zero_models'] for x in v)) for s,v in groups.items()}
    mapping={(x['stage'],x['slug']):x for x in diag};selected=[]
    for row in r.read(r.OUT/'provisional_selections.json'):
        d=mapping[(row['stage'],row['slug'])];i=row['provisional']['RA-direct'];j=r.BANK.index(i)
        best=min(d['validation'][r.BANK.index(k)] for k in row['feasible'])
        selected.append(dict(stage=row['stage'],slug=row['slug'],budget=row['budget'],arch=i,
            chosen_all_horizons_zero_overlap=all(x==0 for x in d['overlapping_label_bins_by_model_horizon'][j]),
            validation_gap_to_best=d['validation'][j]-best))
    out['selected']=selected
r.write(r.OUT/'conditional_support_diagnostic.json',out)
print({k:v for k,v in out.items() if k not in ['all_cases','selected']},flush=True)
