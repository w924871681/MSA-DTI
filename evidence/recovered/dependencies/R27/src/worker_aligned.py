from directional import *
import argparse,itertools

def run(sh,part=0,parts=1):
    assert read(OUT/'preflight.json')['status']=='PASS'
    tic=time.time();h,k=HK[sh];records=[]
    for stage in ['E','azure']:
        cas,rows,zs,lookup=prepare(sh,stage)
        for ti,(ca,row) in enumerate(zip(cas,rows)):
            if ti%parts!=part:continue
            existing=OUT/'cases'/stage/(ca['slug']+'.json')
            if existing.exists():
                rr=read(existing);assert rr['status']=='PASS'
                for v in rr['responses']:assert sha(v['path'])==v['sha256']
                records.append(dict(stage=stage,slug=ca['slug'],path=str(existing),sha256=sha(existing)))
                log('reuse_complete_case',shard=sh,part=part,stage=stage,slug=ca['slug'])
                continue
            st=time.time();root=OUT/'responses'/stage/ca['slug'];root.mkdir(parents=True,exist_ok=True)
            pre=base.prefix(stage,ca);spec=c.spec(stage,ca['slug']);ix=spec['indices'];nq=len(ix)*h;crecs=[]
            assert np.array_equal(pre['yv'][ix],spec['y'])
            for ai,i in enumerate(BANK):
                dest=root/f'A{i}.npz';mp=dest.with_suffix('.json')
                if mp.exists():
                    v=read(mp);assert sha(dest)==v['sha256'];crecs.append(v);continue
                coeff=np.vstack([row['mask'][ai].cpu().numpy()]+[z['coefficients'][ti,ai] for z in zs])
                ct=time.time();v=compute_candidate(ca,row,ai,torch.as_tensor(coeff,device=DEV,dtype=torch.float64),pre,lookup[ca['slug'],i],check=ti==0 and i in [0,32,57])
                errors={name:float(abs(v[name][ix].reshape(-1)-zs[0][key][ti,ai,:nq]).max()) for name,key in [('ntk','delta0'),('actual','actual_delta')]}
                errors['calibrated']=max(float(abs(v['calibrated'][s,ix].reshape(-1)-zs[s]['delta'][ti,ai,:nq]).max()) for s in range(3))
                assert max(errors.values())<5e-5,(ca['slug'],i,errors)
                actual=float(np.mean((v['source']+v['actual']-pre['yv'])**2));expected=old.hist()[stage][ca['slug']][str(i)]['validation_mse']
                state_meta_path=Path(lookup[ca['slug'],i]['state']).with_suffix('.json')
                state_meta=read(state_meta_path) if state_meta_path.exists() else {}
                receipt_value=state_meta.get('validation_mse',expected)
                assert abs(actual-receipt_value)<1e-6+abs(receipt_value)*1e-4,(actual,receipt_value,expected)
                if 'source_sha256' in state_meta:assert state_meta['source_sha256']==v['source_receipt']['sha256']
                if abs(actual-expected)>=1e-6+abs(expected)*1e-4:
                    log('historical_label_differs_from_frozen_state_receipt',shard=sh,part=part,stage=stage,slug=ca['slug'],arch=i,actual=actual,historical=expected,state_receipt=receipt_value)
                arrays={name:v[name] for name in ['source','actual','ntk','calibrated','linear','clips']}
                np.savez_compressed(dest,**arrays)
                meta=dict(stage=stage,slug=ca['slug'],arch=i,path=str(dest),sha256=sha(dest),seconds=time.time()-ct,representative_error=errors,full_validation_error=abs(actual-receipt_value),historical_validation_error=abs(actual-expected),historical_validation=expected,state_receipt_validation=receipt_value,full_validation=actual,audit=v['audit'],source=v['source_receipt'],adapted=v['adapted_receipt'],new_U50=0)
                write(mp,meta);crecs.append(meta)
            # Fixed-parent Q endpoints avoid perturbing original baseline with kernel rounding.
            qsource=spec['y'].reshape(1,-1)-zs[0]['rq'][ti,:,:nq]
            full={name:np.stack([np.load(root/f'A{i}.npz')[name] for i in BANK]) for name in ['source','actual','ntk','calibrated','linear']}
            full['calibrated']=np.moveaxis(full['calibrated'],1,0)
            qlinear=full['linear'][:,ix].reshape(len(BANK),-1)
            full={name:v.reshape((3,len(BANK),-1) if name=='calibrated' else (len(BANK),-1)) for name,v in full.items()}
            q=dict(source=qsource,actual=zs[0]['actual_delta'][ti,:,:nq],ntk=zs[0]['delta0'][ti,:,:nq],calibrated=np.stack([z['delta'][ti,:,:nq] for z in zs]),linear=qlinear)
            score_rows=[];fidelity=[];choice_rows=[];endpoint=[]
            for measure in CFG['measures']:
                dd=full if measure=='full_prefix' else q
                truth=pre['yv'].reshape(-1) if measure=='full_prefix' else spec['y'].reshape(-1)
                w=np.ones(len(truth))/len(truth) if measure!='weighted_Q' else row['w'][0].cpu().numpy()
                r=truth[None,:]-dd['source'];n=dd['ntk'];a=dd['actual']-dd['linear'];b=dd['linear']-n
                for sid in range(3):
                    u=dd['calibrated'][sid]-n
                    assert np.max(abs(dd['actual']-dd['calibrated'][sid]-a-b+u))<1e-12
                    for l,d,cal in itertools.product([0,1],repeat=3):
                        delta=n+l*a+d*b+cal*u;score=((r-delta)**2*w).sum(1)
                        method=f'L{l}D{d}C{cal}'
                        info=dict(stage=stage,slug=ca['slug'],VM=ca['VM'],H=h,K=k,seed=sid,measure=measure,method=method,L=l,D=d,C=cal)
                        score_rows.append(info|dict(scores=score.tolist()))
                        for budget in CAPS:choice_rows.append(info|dict(budget=budget,arch=choose(score,h,budget)))
                        if measure=='weighted_Q' and l==d==0:
                            expected=zs[sid]['score' if cal else 'fixed'][ti]
                            error=float(abs(score-expected).max());assert error<1e-9
                            for budget in CAPS:assert choose(score,h,budget)==choose(expected,h,budget)
                            endpoint.append(dict(seed=sid,calibration=cal,error=error))
                    for ai,i in enumerate(BANK):
                        ea=a[ai];eb=b[ai];eu=u[ai];en=dd['actual'][ai]-n[ai];ec=dd['actual'][ai]-dd['calibrated'][sid,ai]
                        dot=lambda x,y:float(np.sum(x*y*w))
                        fidelity.append(dict(stage=stage,slug=ca['slug'],VM=ca['VM'],H=h,K=k,seed=sid,measure=measure,arch=i,linearization_error=dot(ea,ea),recurrence_error=dot(eb,eb),initial_error=dot(en,en),calibrated_error=dot(ec,ec),calibration_energy=dot(eu,eu),linear_recurrence_cross=2*dot(ea,eb),initial_calibration_alignment=dot(en,eu),linear_calibration_alignment=dot(ea,eu),recurrence_calibration_alignment=dot(eb,eu)))
            caseout=OUT/'cases'/stage/(ca['slug']+'.json')
            write(caseout,dict(status='PASS',task=ca,scores=score_rows,choices=choice_rows,fidelity=fidelity,endpoint=endpoint,responses=crecs,seconds=time.time()-st,inputs=[source_receipt(c.cachepath(stage,ca['slug'])),source_receipt(c.OLD/'inputs/specs'/stage/(ca['slug']+'.npz'))]+[source_receipt(R26/'outputs/decomposition'/f'{stage}_{sh}_{s}.npz') for s in range(3)]))
            records.append(dict(stage=stage,slug=ca['slug'],path=str(caseout),sha256=sha(caseout)))
            write(OUT/f'progress_{sh}_{part}.json',dict(shard=sh,part=part,completed=len(records),total=2*len(range(part,30,parts)),seconds=time.time()-tic,stage=stage,slug=ca['slug']))
            log('case_done',shard=sh,part=part,stage=stage,slug=ca['slug'],completed=len(records),seconds=time.time()-st)
    write(OUT/f'completed_{sh}_{part}.json',dict(status='PASS',cases=records,seconds=time.time()-tic,new_U50=0))
    print('R27_WORKER_PASS',sh,part,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);a=p.parse_args();run(a.shard,a.part,a.parts)
