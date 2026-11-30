"""Independent saved-result checks on VM; no fitting or adaptation."""
from diagnostics import *

def manual_response(b,a):
    ss=(a[...,None,None]*b['kss']).sum(-3);qs=(a[...,None,None]*b['kqs']).sum(-3)
    r=b['rs'];v=torch.zeros_like(r);n=r.shape[-1]
    for _ in range(50):
        e=(ss@v.unsqueeze(-1)).squeeze(-1)-r
        g2=(e*(ss@e.unsqueeze(-1)).squeeze(-1)).sum(-1).clamp_min(1e-24)
        f=torch.minimum(torch.ones_like(g2),1/(2/n*g2.sqrt()+1e-6))
        v=v-.02/n*f[...,None]*e
    delta=(qs@v.unsqueeze(-1)).squeeze(-1)
    return ((b['rq']-delta).square()*b['w']).sum(-1)

def main(sh):
    assert read(OUT/f'completed_{sh}.json')['status']=='COMPLETE';tic=time.time();data={s:prepare(sh,s) for s in ['C','E','azure']};cc,C,yc=data['C'];h=HK[sh][0]
    amax=0.;replay=0.;states=0;targets=0;score_states=[]
    for stage in ['E','azure']:
        cas,rs,y=data[stage];p=OUT/'reach'/f'{stage}_{sh}.npz';meta=read(p.with_suffix('.json'));assert sha(p)==meta['sha256'];z=np.load(p);b=pack21(rs);a=torch.as_tensor(z['coefficients'],device=DEV)
        assert bool((a[b['mask'].bool()]>=.25-1e-12).all()) and bool((a[b['mask'].bool()]<=4+1e-12).all()) and bool((a[~b['mask'].bool()]==0).all())
        with torch.no_grad():d,_,_=coefficients_score(b,a);ind=manual_response(b,a)
        e=float((d-torch.as_tensor(z['scores'],device=DEV)).abs().max());e2=float((ind-d).abs().max());assert e<1e-10 and e2<1e-8
        amax=max(amax,e2);replay=max(replay,e);assert risk_record(z['scores'],y,h)['choices']==meta['witness']['choices'];targets+=len(rs)
        recs=read(OUT/f'quality_receipts_{stage}_{sh}.json');verify(OUT/f'quality_receipts_{stage}_{sh}.json')
        for rec in recs:
            assert sha(rec['state'])==rec['state_sha256'] and sha(rec['prediction'])==rec['prediction_sha256']
            pp=np.load(rec['prediction']);er=pp['prediction'].astype(float)-pp['truth'].astype(float);v=float((er**2).mean());assert abs(v-rec['metrics']['MSE'])<1e-12
            i=[c['slug'] for c in cas].index(rec['slug']);j=BANK.index(rec['arch']);assert abs(v-y[i,j])<1e-12
            states+=1
    for path in sorted((OUT/'shared').glob(f'*_{sh}_*.json')):
        meta=read(path);ck=load(path.with_suffix('.pt'));assert sha(path.with_suffix('.pt'))==meta['checkpoint_sha256'];assert sha(path.with_suffix('.npz'))==meta['array_sha256']
        stages=meta['pool'].split('+');rs=[r for s in stages for r in data[s][1]];y=np.concatenate([data[s][2] for s in stages]);arr=np.load(path.with_suffix('.npz'))
        net=Net('Response-decision-new');net.load_state_dict(ck['state']);d=predict(net,rs,ck['mean'].to(DEV),ck['std'].to(DEV));e=float(abs(d-arr['scores']).max());assert e<1e-10;replay=max(replay,e)
        ev=risk_record(d,y,h);assert ev['choices']==meta['attained']['choices'];assert int((np.array(ev['choices'])==np.array(meta['desired'])).sum())==meta['matches'];score_states.append(meta['id'])
    cv=read(OUT/f'coverage_{sh}.json');extras=np.load(OUT/'features'/f'C_{sh}.npz')['finite8'];variants={}
    for name in ['old','finite']:
        variants[name]=[dict(r,feature21=torch.cat([r['feature21'],torch.as_tensor(extras[i] if name=='finite' else np.zeros_like(extras[i]),device=DEV)],-1)) for i,r in enumerate(C)]
    folds={}
    for design in cv['design']:
        tr=design['train_pool'];va=design['heldout'];assert not set(tr)&set(va) and len(set(tr+va))==20;folds[design['fold']]=set(va)
        raw=extras.reshape(len(C),-1);x,z=standardized(raw[tr],raw[va]);dist=((x[:,None]-z[None])**2).mean(-1);assert np.max(abs(dist-np.array(design['distances'])))<1e-10
        best=np.full(5,np.inf);picked=[]
        for _ in range(10):
            j=min((i for i in range(15) if i not in picked),key=lambda i:(float(np.minimum(best,dist[i]).mean()),cc[tr[i]]['slug']));picked.append(j);best=np.minimum(best,dist[j])
        assert [tr[i] for i in picked]==design['source_sets']['matched']
    assert set.union(*folds.values())==set(range(20)) and sum(map(len,folds.values()))==20
    for item in cv['fits']:
        sel=item['source_indices'];va=item['heldout_indices'];assert not set(sel)&set(va) and len(sel)==10
        f=item['fit'];ck=load(f['last_checkpoint']);assert sha(f['last_checkpoint'])==f['last_sha256'];rs=variants[item['feature']];net=Net30('Response-decision-new');net.load_state_dict(ck['state'])
        vrows=[rs[j] for j in va];d=predict(net,vrows,ck['mean'].to(DEV),ck['std'].to(DEV));ev=quality(d,yc[va],vrows,h);assert ev['choices']==f['last']['D']['choices'];assert abs(ev['risk']-f['last']['D']['risk'])<1e-10
        for trace in f['accepted'][1:]:assert trace['C']['risk']<=trace['previous_risk']+1e-10
        score_states.append(f['tag']+str(item['seed']))
    for item in cv['closed_form']:
        sel=item['source_indices'];va=item['heldout_indices'];rs=variants[item['feature']];fr=[rs[j] for j in sel];vr=[rs[j] for j in va];x,z=standardized(descriptors(fr),descriptors(vr));dist=((x[:,None]-x[None])**2).mean(-1);k=np.exp(-dist/item['bandwidth']);cross=np.exp(-((z[:,None]-x[None])**2).mean(-1)/item['bandwidth']);basef=np.stack([r['d0'].cpu().numpy() for r in fr]);basev=np.stack([r['d0'].cpu().numpy() for r in vr]);L=np.linalg.cholesky(k+item['ridge']*np.eye(10));coef=np.linalg.solve(L.T,np.linalg.solve(L,yc[sel]-basef));dd=basev+cross@coef
        assert np.max(abs(dd-np.array(item['scores'])))<1e-9;assert risk_record(np.array(item['scores']),yc[va],h)['choices']==item['heldout']['choices']
    windows=read(OUT/f'historical_windows_{sh}.json');verify(OUT/f'historical_windows_{sh}.json');receipts=read(OUT/f'historical_receipts_{sh}.json');lookup={(v['slug'],v['arch']):v for v in windows};qm=0.;infer_err=0.;inferences=0
    for rec in receipts:
        p=OUT/'historical_predictions'/rec['slug']/f"A{rec['arch']}.npz";assert sha(p)==rec['sha256'] and sha(rec['state'])==rec['state_sha256']
        z=np.load(p);orig=z['origins'];edges=z['edges'];h=HK[sh][0];err=z['prediction'].astype(float)-z['truth'].astype(float);v=lookup[rec['slug'],rec['arch']];assert abs(float((err**2).mean())-v['full_validation'])<1e-12
        ids=[np.where((orig-95>=edges[j])&(orig+h<edges[j+1]))[0] for j in range(3)]
        for j,ix in enumerate(ids):qm=max(qm,abs(float((err[ix]**2).mean())-v['mse'][j]));assert len(ix)==v['counts'][j]
        assert qm<1e-12
        if rec['arch'] in [BANK[0],BANK[-1]]:
            ca=next(ca for ca in cc if ca['slug']==rec['slug']);pre=base.prefix('C',ca);m=u.build(rec['arch'],h,load(rec['state']),ca['seed']);pred=base.infer(m,pre['Xv'],rec['arch']);ie=float(abs(pred-z['prediction']).max());assert ie<1e-6;infer_err=max(infer_err,ie);inferences+=1
    write(OUT/f'audit_{sh}.json',dict(status='PASS',shard=sh,target_tasks=targets,library_predictions=states,shared_checkpoints=18,coverage_checkpoints=32,closed_form_probes=16,historical_predictions=len(receipts),historical_weight_reinferences=inferences,coefficient_score_replay_error=replay,independent_recurrence_error=amax,historical_metric_error=qm,historical_inference_error=infer_err,seconds=time.time()-tic))
    log('R24_AUDIT_PASS',shard=sh,seconds=time.time()-tic)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,required=True);main(ap.parse_args().shard)
