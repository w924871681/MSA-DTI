"""Original evidence checks and bounded regeneration, VM only; no original writes."""
from pathlib import Path
import os,sys,json,hashlib,importlib,ast,itertools,time
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];OLD=Path('/dev/shm/msa_dti_paper1_r18_20261116')
MODE=sys.argv[1];OUT=ROOT/'results/p1'/MODE;OUT.mkdir(parents=True,exist_ok=True)
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def cv(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x).__name__)
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,default=cv,allow_nan=False),encoding='utf8')
def protect(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
        if p.is_relative_to(OLD) and ((isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))):raise PermissionError('Original evidence write denied: '+str(p))
sys.addaudithook(protect)
def module(folder,name):sys.path.insert(0,str(OLD/folder/'src'));return importlib.import_module(name)
def numeric_diff(a,b):return float(np.max(np.abs(np.asarray(a,dtype=float)-np.asarray(b,dtype=float))))
if MODE=='r28_features':
    m=module('r28_20261117','path28');rows=[];worst=0.;count=0
    for sh in range(4):
        for stage in ['C','D','E','azure']:
            for ca in m.cases(sh,stage):
                pre=m.base.prefix(stage,ca);r=m.row(ca,stage);sp=m.c.spec(stage,ca['slug']);record=read(m.OUT/'cases'/stage/(ca['slug']+'.json'))
                for ai,v in enumerate(record['candidates']):
                    with np.load(v['path']) as zz:z={k:zz[k] for k in zz.files}
                    z['parameters']=m.u.profile_arch(m.u.ARCH[v['arch']],96,25,ca['H'])[0]
                    got=m.stats(ca,ai,r,pre,sp,z)
                    for key in ['feature','polynomial','q_polynomial']:worst=max(worst,numeric_diff(got[key],v[key]))
                    assert len(v['trace'])==5 and all(len(t['clips'])==10 for t in v['trace']);count+=1
                assert worst<1e-9,worst
                rows.append(dict(stage=stage,slug=ca['slug'],candidates=len(record['candidates']),prefix_sha256=sha(m.prefix_path(stage,ca))))
        print('features shard',sh,'complete',flush=True)
    write(OUT/'RESULT.json',dict(status='PASS',cases=len(rows),candidate_profiles=count,feature_dimensions=17,virtual_steps=50,refresh_blocks=5,max_error=worst,records=rows))
elif MODE=='r34_targets':
    m=module('r34_20261118','bank34');records=[];maxerr=0.;fits=0;hashes={};cells=0
    def verify_receipt(rec):
        p=rec['path']
        if p not in hashes:hashes[p]=sha(p)
        assert hashes[p]==rec['sha256']
    for sh in range(4):
        for p in (m.OUT/'fits'/f'sh{sh}').glob('*.json'):
            v=read(p);verify_receipt(v['arrays']);fits+=1
            for prov in v['provenance']:
                assert prov['history']==[i for i in v['ids'] if i!=prov['query']];verify_receipt(prov['model'])
                assert read(Path(prov['model']['path']).with_suffix('.json'))['fit_indices']==prov['history']
        rows=m.load_rows(sh,'C');q=m.quality_C(rows);model=m.BankModel(rows,q,range(20));model.restore(m.OUT/'models'/f'sh{sh}'/(m.key(range(20))+'.npz'))
        final=read(m.OUT/f'final_{sh}.json');verify_receipt(final['fit']);verify_receipt(final['tuning']);fit=read(final['fit']['path']);tuning=read(final['tuning']['path'])
        for family in m.FAMILIES:assert final['specs'][family]==fit['winners'][family][tuning['selection'][family]['lambda_index']]
        old={(x['stage'],x['slug'],x['method']):x for x in read(m.OUT/f'scores_{sh}.json')}
        for stage in ['D','E','azure']:
            for row in m.load_rows(sh,stage):
                pred=model.all_slopes(row)
                for family,spec in final['specs'].items():
                    sc=np.tile(row['b'],(3,1))
                    if spec['kind']!='base':sc=sc+spec['alpha']*pred[spec['kind']][spec['index']]
                    ref=old[stage,row['slug'],family];maxerr=max(maxerr,numeric_diff(sc,ref['scores']));cells+=sc.size
                    assert [m.choose(sc[b],row['case']['H'],m.CAPS[b]) for b in range(3)]==ref['choices']
                records.append(dict(stage=stage,slug=row['slug'],shard=sh,methods=len(final['specs'])))
        print('targets',sh,'complete',flush=True)
    assert maxerr<1e-9,maxerr
    write(OUT/'RESULT.json',dict(status='PASS',fit_bundles_verified=fits,original_files_hashed=len(hashes),cases=len(records),score_cells=cells,max_error=maxerr,scope='All nested fit-array/model receipts and history exclusion; all final target scores rebuilt from cached 17D inputs and restored C models; no fitting',records=records))
elif MODE in ('r14_audit','r28_audit'):
    m=module('r14_20261116','audit') if MODE=='r14_audit' else module('r28_20261117','audit_cache28')
    m.write=lambda p,x:write(OUT/Path(p).name,x)
    for sh in range(4):(m.main if MODE=='r14_audit' else m.run)(sh)
    write(OUT/'RESULT.json',dict(status='PASS',shards=4,source_sha256=sha(m.__file__),level='full saved-cache and source hash replay'))
elif MODE=='r34_grid':
    r=OLD/'r34_20261118';cfg=read(r/'protocol.json');ns={'np':np,'LAMBDAS':cfg['grid']['pair_lambda'],'theta_grid':lambda:np.array(list(itertools.product(cfg['grid']['theta_values'],repeat=3)))}
    tree=ast.parse((r/'src/solver34.py').read_text());exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))],type_ignores=[]),str(r/'src/solver34.py'),'exec'),ns)
    pkg=ROOT/'candidate/msa_dti_v1.1_closeout';frozen=read(pkg/'code/protocol/frozen_config.json');prof=read(pkg/'code/data/budget_resource_profiles.json');bank=list(map(int,frozen['candidate_bank']))
    results=[]
    for sh,h in enumerate([1,1,4,4]):
        p=r/'outputs/fits'/f'sh{sh}'/('_'.join(map(str,range(20)))+'.json');saved=read(p);npz=p.with_suffix('.npz');assert sha(npz)==saved['arrays']['sha256']
        orders=[]
        for cap in frozen['deployment_budgets'].values():
            ids=[a for a in bank if prof[str(h)][str(a)]['parameters']<=cap['max_parameters'] and prof[str(h)][str(a)]['operations']<=cap['max_operations']]
            orders.append(np.array([bank.index(a) for a in sorted(ids,key=lambda a:(prof[str(h)][str(a)]['parameters'],prof[str(h)][str(a)]['operations'],a))]))
        maxerr=0.;choices=0;solutions=0;options={}
        with np.load(npz) as z:
            for kind in ('kernel','knn','direct','blind'):
                options[kind]=[]
                for i,sl in enumerate(z[kind]):
                    got=ns['solve'](z['base'],sl,z['quality'],z['scales'],orders);options[kind].append(got);ref=saved['calibrations'][kind][i]
                    for g,s in zip(got['solutions'],ref['solutions']):
                        assert np.array_equal(g['choices'],s['choices']);choices+=np.asarray(g['choices']).size;solutions+=1
                        for key in ('alpha','risk','regret','pair','objective'):maxerr=max(maxerr,numeric_diff(g[key],s[key]))
                print('grid',sh,kind,'complete',flush=True)
        iso=[i for i,t in enumerate(ns['theta_grid']()) if len(set(t))==1];old=ns['pick'](options['kernel'],range(125),0,'kernel')
        wins=[]
        for family,kind,ids in [('JointPair','kernel',range(125)),('IsotropicPair','kernel',iso),('PairKNNPair','knn',range(5)),('DirectBiasPair','direct',range(3)),('AmplitudeOnly','kernel',[old['index']]),('TargetBlindPair','blind',range(125))]:
            for li in range(4):
                g=ns['pick'](options[kind],ids,li,kind);s=saved['winners'][family][li]
                assert g['index']==s['index'] and np.array_equal(g['choices'],s['choices']);maxerr=max(maxerr,abs(g['alpha']-s['alpha']));wins.append(dict(family=family,lambda_index=li,index=g['index'],alpha=g['alpha']))
        assert maxerr<1e-9,maxerr
        results.append(dict(shard=sh,fit_json_sha256=sha(p),arrays_sha256=sha(npz),solutions=solutions,choice_cells=choices,max_error=maxerr,winners=wins))
    write(OUT/'RESULT.json',dict(status='PASS',scope='four full 20-center fits; every saved candidate and lambda recomputed, not just winners; nested 18/19-center fits hash-indexed but not re-solved',records=results,source_sha256=sha(r/'src/solver34.py')))
elif MODE=='r14_regenerate':
    m=module('r14_20261116','build_cache');oldroot=m.O;m.O=OUT;m.cachepath=lambda stage,slug:OUT/'no_existing_cache'/stage/(slug+'.npz')
    rows=[]
    for stage,h in [('E',1),('azure',4)]:
        ca=next(c for c in m.cases(stage) if c['H']==h and c['K']==10);rec=m.build(stage,ca,pilot=True);p=OUT/'pilot'/f"{stage}_{ca['slug']}.npz";ref=oldroot/'cache'/stage/(ca['slug']+'.npz');diff={}
        with np.load(p) as a,np.load(ref) as b:
            ix=[list(b['bank']).index(i) for i in a['bank']]
            for k in a.files:
                if k=='bank':continue
                diff[k]=numeric_diff(a[k],b[k][ix])
        rows.append(dict(stage=stage,slug=ca['slug'],bank=[0,32,57],reference_sha256=sha(ref),generated_sha256=sha(p),max_abs_errors=diff,status='PASS' if max(diff.values())<1e-6 else 'FAIL'))
    write(OUT/'RESULT.json',dict(status='PASS' if all(x['status']=='PASS' for x in rows) else 'FAIL',level='representative Jacobian regenerated from original source weights and prefix; no adaptation on future',tolerance=1e-6,records=rows))
elif MODE=='r28_regenerate':
    m=module('r28_20261117','path28');rows=[]
    for stage,sh in [('E',0),('azure',2)]:
        ca=m.cases(sh,stage)[0];pre=m.base.prefix(stage,ca);r=m.row(ca,stage)
        for arch in [0,32,57]:
            z=m.candidate(ca,arch,m.BANK.index(arch),r,pre,stage);ref=m.OUT/'responses'/stage/ca['slug']/f'A{arch}.npz';meta=read(ref.with_suffix('.json'));assert sha(ref)==meta['sha256'];diff={}
            with np.load(ref) as b:
                for key in ('source','ntk','end','joint','ntk_clips'):diff[key]=numeric_diff(z[key],b[key])
            p=OUT/f'{stage}_{ca["slug"]}_A{arch}.npz';np.savez_compressed(p,**{k:z[k] for k in diff})
            rows.append(dict(stage=stage,slug=ca['slug'],arch=arch,max_abs_errors=diff,reference_sha256=sha(ref),generated_sha256=sha(p),status='PASS' if max(diff.values())<1e-6 else 'FAIL'))
            print(rows[-1],flush=True)
    write(OUT/'RESULT.json',dict(status='PASS' if all(x['status']=='PASS' for x in rows) else 'FAIL',level='representative finite-response regeneration; NTK endpoint reused from verified R27 as in original R28',tolerance=1e-6,records=rows))
elif MODE=='screening':
    r=ROOT/'recovered/screening/timing_s50_ab_20261104';b=r/'B_engine';a=r/'A_fresh';sys.path.insert(0,str(b/'selection'));import screen as m
    orig=m.read;ref=orig(a/'outputs/stage_a_reference.json');protocol=orig(b/'protocol.json');oldref=protocol['screening_reference']['arch_id']
    # Adapter mirrors run_screen.py's actual A-reference resolution, without editing old protocol bytes.
    def adapter(p):
        obj=orig(p)
        if Path(p)==b/'protocol.json':obj['screening_reference']['arch_id']=ref['architecture_index']
        return obj
    m.read=adapter
    got=m.aggregate(b,a,r/'B_fresh/results',OUT)
    assert got['tasks']==80 and got['validation_and_check_rows']==3728 and got['retained_including_comparator_count']==19 and got['threshold_per_evidence_type']==2
    frozen=read(ROOT/'candidate/msa_dti_v1.1_closeout/code/protocol/frozen_config.json');assert got['retained_including_comparator']==frozen['candidate_bank']
    write(OUT/'RESULT.json',dict(status='PASS',cases=80,rows=3728,source_weights=38,bank=got['retained_including_comparator'],threshold=2,historical_static_reference=oldref,actual_A_reference=ref['architecture_index'],adaptation='Audit adapter only: resolve comparator from sealed A output exactly as historical run_screen.py lines275-287; original protocol unchanged',source_runner_sha256=sha(b/'engine/run_screen.py'),source_aggregator_sha256=sha(b/'selection/screen.py'),level='raw archived validation/check predictions and source checkpoints; no training'))
else:raise ValueError(MODE)
print('DONE',MODE,flush=True)
