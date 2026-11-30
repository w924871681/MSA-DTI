from ctx28 import *

stage='azure';slug='4fdf1fd3da311806_H4_K10';sh=2
rr=read(OUT/'cases'/stage/(slug+'.json'));p=np.array([x['polynomial'][:3] for x in rr['candidates']]);ia=BANK.index(46);ib=BANK.index(47);gap=p[ib]-p[ia]
roots=np.sort(np.roots([gap[2],gap[1],gap[0]])).tolist();true=next(x for x in read(R27/'outputs/cases'/stage/(slug+'.json'))['scores'] if x['measure']=='full_prefix' and x['method']=='L1D1C0' and x['seed']==0)['scores'];q={x['arch']:x['MSE'] for x in read(OUT/f'diagnostic_quality_{sh}.json') if x['stage']==stage and x['slug']==slug}
raw=[x for x in read(OUT/f'raw_scores_{sh}.json') if x['stage']==stage and x['slug']==slug and x['tag']=='main' and x['method']=='ResponseJoint-P'];out=[]
for x in raw:
    a=np.array(x['control']);d=np.array(x['scores'])
    for name,value in [('learned',None),('only_A47_alpha0',0.),('only_A47_alpha1',1.)]:
        ds=d.copy()
        if value is not None:ds[ib]=p[ib,0]+p[ib,1]*value+p[ib,2]*value*value
        chosen=choose(ds,4,'tight');out.append(dict(seed=x['seed'],intervention=name,alpha46=float(a[ia]),alpha47=float(a[ib]) if value is None else value,gap47_minus46=float(ds[ib]-ds[ia]),chosen=chosen,actual_MSE=q[chosen]))
    for value in [0.,.2,1.]:
        ds=p[:,0]+p[:,1]*value+p[:,2]*value*value;chosen=choose(ds,4,'tight');out.append(dict(seed=x['seed'],intervention='common_alpha_'+str(value),alpha46=value,alpha47=value,gap47_minus46=float(ds[ib]-ds[ia]),chosen=chosen,actual_MSE=q[chosen]))
assert all(x['chosen']==46 for x in out if x['intervention'] in ['only_A47_alpha0','only_A47_alpha1'])
assert float(true[ib]-true[ia])>0 and gap[0]>0 and gap.sum()>0
write(OUT/'calibration_crossing_case.json',dict(status='PASS',stage=stage,slug=slug,scope='post-hoc one-coefficient counterfactual for causal attribution; never applied to main choices',polynomial46=p[ia].tolist(),polynomial47=p[ib].tolist(),common_alpha_gap_polynomial=gap.tolist(),common_alpha_crossing_roots=roots,true_U50_prefix_gap=float(true[ib]-true[ia]),actual_quality={'46':q[46],'47':q[47]},interventions=out,source=receipt(ROOT/'src/case28.py')))
print('R28_CROSSING_CASE_PASS',flush=True)
