from ctx28 import *
import argparse


def numpy_score(state,kind,x,poly,qpoly,scale):
    st=state['state'];x=np.clip((x-state['mean'].numpy())/state['std'].numpy(),-5,5);p=qpoly if kind=='ResponseJoint-Q' else poly
    if kind=='GlobalJoint-P':z=np.full(p.shape[:2],float(st['global_logit'][0]))
    else:
        h=np.tanh(x@st['net.0.weight'].numpy().T+st['net.0.bias'].numpy());z=h@st['net.2.weight'].numpy().T+st['net.2.bias'].numpy()
        if kind=='PolyJoint-P':return p[...,0]+p[...,1]*z[...,0]+p[...,2]*z[...,1]
        z=z[...,0]
    if kind=='ScoreJoint-P':return p[...,0]+scale[:,None]*z
    a=np.tanh(z);i,j=(3,4) if kind=='ResponseEnd-P' else (1,2)
    return p[...,0]+p[...,i]*a+p[...,j]*a*a


def run(sh):
    tic=time.time();errors=[];checks=[];ties=[]
    recs=read(OUT/f'training_{sh}.json')+read(OUT/f'matched_training_{sh}.json')+read(OUT/f'tuning_{sh}.json');unique={r['checkpoint']:r for r in recs};rows={}
    for stage in ['C','D','E','azure']:
        for ca in cases(sh,stage):
            z=read(OUT/'cases'/stage/(ca['slug']+'.json'));rows[stage,ca['slug']]=dict(x=np.array([c['feature'] for c in z['candidates']]),poly=np.array([c['polynomial'] for c in z['candidates']]),qpoly=np.array([c['q_polynomial'] for c in z['candidates']]),scale=z['scale'])
    def arrays(stage,slugs):return {key:np.array([rows[stage,s][key] for s in slugs]) for key in ['x','poly','qpoly','scale']}
    for rec in unique.values():
        assert sha(rec['checkpoint'])==rec['checkpoint_sha256'] and sha(rec['all_states'])==rec['all_states_sha256']
        states=load(rec['all_states']);fit=arrays('C',rec['fit_slugs']);valstage='C' if rec['tag']=='inner' else 'D';val=arrays(valstage,rec['validation_slugs']);mu=fit['x'].reshape(-1,17).mean(0);sd=np.maximum(fit['x'].reshape(-1,17).std(0),1e-8)
        assert np.allclose(mu,states[0]['mean'].numpy(),atol=1e-12,rtol=0) and np.allclose(sd,states[0]['std'].numpy(),atol=1e-12,rtol=0)
        best=rec['trace'][0]['D']['risk'];epbest=0
        for ep,(state,tr) in enumerate(zip(states,rec['trace'])):
            assert ep==state['epoch']==tr['epoch']
            for group,arr,yy,sc in [('C',fit,rec['fit_quality'],rec['fit_group_scales']),('D',val,rec['validation_quality'],rec['validation_group_scales'])]:
                d=numpy_score(state,rec['kind'],**arr);stored=np.array(tr[group+'_scores']);err=float(abs(d-stored).max());assert err<1e-8;errors.append(err)
                ids=np.array([[BANK.index(choose(v,HK[sh][0],b)) for b in CAPS] for v in d]);old=np.array(tr[group]['choices'])
                if not np.array_equal(ids,old):
                    for ti,bi in np.argwhere(ids!=old):
                        aa,bb=ids[ti,bi],old[ti,bi];gap=abs(d[ti,aa]-d[ti,bb]);assert gap<1e-10;ties.append(dict(checkpoint=rec['checkpoint'],epoch=ep,group=group,task=int(ti),budget=int(bi),gap=float(gap)))
                quality=np.take_along_axis(np.array(yy),old,1);risk=float((quality/np.array(sc)[None,:]).mean());assert abs(risk-tr[group]['risk'])<1e-12
            if tr['D']['risk']<best-1e-10:best=tr['D']['risk'];epbest=ep
        assert epbest==rec['best_epoch'];ck=load(rec['checkpoint']);assert all(torch.equal(ck['state'][k],states[epbest]['state'][k]) for k in ck['state'])
        checks.append(dict(checkpoint=rec['checkpoint'],kind=rec['kind'],tag=rec['tag'],seed=rec['seed'],states=len(states),selected=epbest))
    raw=read(OUT/f'raw_scores_{sh}.json');finals={(f['kind'],f['seed']):f for f in read(OUT/f'training_{sh}.json')};matched={(f['kind'],f['seed']):f for f in read(OUT/f'matched_training_{sh}.json')};count=0
    for x in raw:
        if x['seed']==-1:continue
        rec=(finals if x['tag']=='main' else matched)[x['method'],x['seed']];state=load(rec['checkpoint']);arr=arrays(x['stage'],[x['slug']])
        ds=numpy_score(state,x['method'],**arr)[0];err=float(abs(ds-np.array(x['scores'])).max());assert err<1e-8;count+=1;errors.append(err)
    write(OUT/f'learning_audit_{sh}.json',dict(status='PASS',fits=len(checks),raw_scores=count,max_error=max(errors),ties=ties,checks=checks,seconds=time.time()-tic,checkpoint_rule_exact=True))
    print('R28_LEARNING_AUDIT_PASS',sh,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);run(p.parse_args().shard)
