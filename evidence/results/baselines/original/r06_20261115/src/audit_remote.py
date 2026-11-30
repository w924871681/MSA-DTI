"""Independent recomputation from frozen VM outputs. No new fitting."""
from common import *
import tarfile
rows=read(O/'scores.json');choices=read(O/'selections.json');checks={};cache={};maxerr=0.;overlap=0;overlaperr=0.
write(O/'architecture_profiles.json',[dict(H=h,arch=i,family=ARCH[i].family,params=b.u.profile_arch(ARCH[i],96,25,h)[0],operations=b.u.profile_arch(ARCH[i],96,25,h)[1]) for h in [1,4] for i in range(66)])
checks['core_smoke']=read(O/'smoke.json')['status']=='PASS'
checks['rows']=len(rows)==len(choices)==2160
checks['unique']=len({(r['stage'],r['slug'],r['method'],r['budget']) for r in rows})==2160
checks['selection_seal']=b.file_hash(O/'selections.json')==read(O/'selections.sha256.json')['sha256']
checks['weights_seal']=b.file_hash(O/'weight_manifest.json')==read(O/'weight_manifest.sha256.json')['sha256']
checks['weight_hashes']=all(b.file_hash(Path(r['path']))==r['sha256'] for r in read(O/'weight_manifest.json'))
by={(r['stage'],r['slug'],r['method'],r['budget']):r for r in choices}
checks['choices_match']=all(r['arch']==by[r['stage'],r['slug'],r['method'],r['budget']]['arch'] for r in rows)
checks['deployment_status_correct']=all(r['feasible']==(r['arch'] in feasible(r['H'],r['budget'],BANK if r['method']!='H-Meta-NAS-shared' else range(66))) for r in rows)
checks['TNAS_no_added_filter']=all(not r.get('resource_filter',True) and r['candidate_ids']==BANK for r in choices if r['method']=='T-NAS-style')
checks['hmeta_prefetch_replay']=all(read(p).get('prefetch_equivalent',False) for p in (O/'nas_cases').rglob('*.json'))
for r in rows:
    fam='LEAD' if r['method']=='LEAD-full-NTK' else 'NAS';key=r['stage'],r['slug'],fam,r['arch']
    if key not in cache:
        p=O/'predictions'/key[0]/key[1]/f'{fam}_A{key[3]}.npz'
        with np.load(p) as z:
            pr=z['prediction'].astype(float);y=z['truth'].astype(float);assert np.isfinite(pr).all() and np.isfinite(y).all()
            c=next(c for c in b.cases(r['stage']) if c['slug']==r['slug']);raw=(b.BO/'future_carriers'/r['stage']/(r['slug']+'.bin')).read_bytes();assert hashlib.sha256(raw).hexdigest()==c['future_hash'];true,_=b.truth(c,raw);assert np.array_equal(y,true)
            d=pr-y;se=np.square(d).mean(1);cache[key]=dict(MSE=float(se.mean()),MAE=float(abs(d).mean()),Worst10=float(np.sort(se)[-max(1,round(.1*len(se))):].mean()))
            if fam=='LEAD':
                for root in [b.BO,PRE/'outputs',P4/'outputs',P5/'outputs']:
                    op=root/'predictions'/r['stage']/r['slug']/f"A{r['arch']}.npz"
                    if op.exists():
                        with np.load(op) as zz:assert np.array_equal(y,zz['truth']);overlaperr=max(overlaperr,float(abs(pr-zz['prediction']).max()))
                        overlap+=1;break
    maxerr=max(maxerr,max(abs(r[q]-cache[key][q]) for q in ['MSE','MAE','Worst10']))
checks['metrics_independent']=maxerr<1e-12;checks['same_bank_predictions']=overlaperr<1e-6
checks['all_three_methods_complete']=all(sum(r['method']==m for r in rows)==720 for m in ['T-NAS-style','H-Meta-NAS-shared','LEAD-full-NTK'])
checks['source_training_400']=all(read(p)['trace'][-1]['step']==400 for p in (O/'training').glob('*.json')) and len(list((O/'training').glob('*.json')))==4
checks['final_source_400']=all(read(p)['steps']==400 for p in (O/'final_source').glob('*.json'))
checks['source_task_80']=len(read(O/'source_tasks.json'))==80
checks['source_task_hashes']=all(b.file_hash(O/'source_tasks'/f"s{r['cid']}_h{r['H']}_k{r['K']}.npz")==r['sha256'] for r in read(O/'source_tasks.json'))
checks['NTK_execution_equivalence']=read(O/'lead_equivalence.json')['status']=='PASS'
expected_final={(r['H'],r['arch']) for r in choices if r['method']!='LEAD-full-NTK'}
checks['final_source_complete']=all((O/'final_source'/f'H{h}_A{i}.pt').exists() and (O/'final_source'/f'H{h}_A{i}.json').exists() for h,i in expected_final)
checks['final_source_hashes']=all(b.file_hash(O/'final_source'/f'H{h}_A{i}.pt')==read(O/'final_source'/f'H{h}_A{i}.json')['sha256'] for h,i in expected_final)
write(O/'vm_source_manifest_at_audit.json',dict(scope='Files installed at final audit; earlier executed revisions remain in archived execution snapshots.',files=[dict(path=str(p.relative_to(R)),sha256=b.file_hash(p)) for p in sorted((R/'src').glob('*.py'))]))
choices_time=(O/'selections.sha256.json').stat().st_mtime;weights_time=(O/'weight_manifest.sha256.json').stat().st_mtime;first_pred=min(p.stat().st_mtime for p in (O/'predictions').rglob('*.npz'))
checks['seal_precedes_future_outputs']=choices_time<=weights_time<first_pred
audit=dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,metric_error=maxerr,overlap_count=overlap,overlap_error=overlaperr,unique_predictions=len(cache),scores_sha256=b.file_hash(O/'scores.json'))
write(O/'audit.json',audit);assert audit['status']=='PASS',audit
with tarfile.open(R/'compact.tar.gz','w:gz',compresslevel=9) as t:
    for p in O.rglob('*'):
        if p.is_file() and p.suffix in ['.json','.log','.py']:t.add(p,arcname=p.relative_to(R).as_posix(),recursive=False)
p=R/'compact.tar.gz';write(R/'compact_manifest.json',dict(bytes=p.stat().st_size,sha256=b.file_hash(p)))
print(json.dumps(audit))
with tarfile.open(R/'raw_results.tar.gz','w:gz',compresslevel=3) as t:
    for sub in ['src','outputs']:t.add(R/sub,arcname=sub,recursive=True)
    t.add(R/'manifest.json',arcname='initial_or_resume_source_manifest.json')
p=R/'raw_results.tar.gz';write(R/'raw_manifest.json',dict(bytes=p.stat().st_size,sha256=b.file_hash(p)))
