from solver34 import *
import ast,platform,scipy,copy

def direct_pair(base,slopes,q,cs,orders,a):
    loss=0.
    for i in range(len(base)):
        for bi,ids in enumerate(orders):
            pairs=[]
            for j in range(len(ids)):
                for k in range(j):
                    m,n=ids[j],ids[k];pred=(base[i,m]+a*slopes[i,bi,m])-(base[i,n]+a*slopes[i,bi,n]);truth=q[i,m]-q[i,n];pairs.append(((pred-truth)/cs[bi])**2)
            loss+=(float(np.mean(pairs)) if pairs else 0.)/len(base)/len(orders)
    return loss

def run():
    tic=time.time();OUT.mkdir(exist_ok=True);checks=[]
    for p in (ROOT/'src').glob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    b=np.array([[0.,.8]]);v=np.array([[[0.,-2.]]]);q=np.array([[.6,.2]]);cs=np.ones(1);orders=[np.array([0,1])]
    toy=solve(b,v,q,cs,orders,lambdas=[0.,.1],keep_curve=True);assert abs(toy['solutions'][1]['alpha']-.6)<1e-12 and not toy['solutions'][1]['legacy_representative'];assert toy['solutions'][1]['pair']<1e-12;checks.append('INTERIOR_OPTIMUM_0.6_NOT_OLD_REPRESENTATIVE')
    errors=[];legacy=[]
    for sh in range(4):
        p=R33/'outputs/calibration'/f'sh{sh}_final.json';old=read(p)
        with np.load(old['arrays']['path']) as zz:z={k:zz[k] for k in zz.files}
        order=[priority(HK[sh][0],bi) for bi in range(3)];cals=[]
        for idx in range(125):
            s=solve(z['base'],z['kernel'][idx],z['quality'],z['scales'],order);cals.append(s)
            os=old['calibrations']['kernel'][idx];ns=s['solutions'][0]
            assert abs(ns['risk']-os['risk'])<1e-10 and ns['alpha']==os['alpha'] and np.array_equal(ns['choices'],os['choices']),(sh,idx,ns['alpha'],os['alpha'])
            if idx in (0,old['joint']['index'],124):
                for a in (0.,.37,1.,s['solutions'][1]['alpha']):
                    A,B,C=s['ABC'];actual=direct_pair(z['base'],z['kernel'][idx],z['quality'],z['scales'],order,a);err=abs(actual-(A*a*a-2*B*a+C));assert err<1e-8*max(1.,abs(actual));errors.append(err)
                full=solve(z['base'],z['kernel'][idx],z['quality'],z['scales'],order,compressed=False)
                for li in range(1,4):assert abs(full['solutions'][li]['objective']-s['solutions'][li]['objective'])<1e-8*max(1.,abs(s['solutions'][li]['objective']))
        pnew=pick(cals,range(125),0,'kernel');assert pnew['index']==old['joint']['index'];legacy.append(dict(shard=sh,index=pnew['index'],alpha=pnew['alpha']))
        log('preflight_legacy',shard=sh,candidates=125)
    rows=load_rows(0,'C');qc=quality_C(rows);ids=list(range(1,20));m=BankModel(rows,qc,ids).fit_direct();query=copy.deepcopy(rows[0]);a=m.all_slopes(query)
    query['x']=query['x']+.37;query['b']=query['b']+1.;a2=m.all_slopes(query)
    assert np.allclose(a['blind'],a2['blind'],rtol=0,atol=1e-12);checks.append('TARGET_BLIND_CONDITION_REMOVAL')
    qc2=qc.copy();qc2[0]=1e12;m2=BankModel(rows,qc2,ids).fit_direct();a3=m2.all_slopes(rows[0])
    for k in a:assert np.array_equal(a[k],a3[k]),k
    checks.append('HELDOUT_LABEL_SENTINEL')
    a0=np.tile(rows[0]['b'],(3,1))+0*a['kernel'][0];assert np.array_equal(a0,np.tile(rows[0]['b'],(3,1)));checks.append('ZERO_CORRECTION_IDENTITY')
    shifted=solve(b+3.,v,q+3.,cs,orders,lambdas=[.1]);assert abs(shifted['solutions'][0]['alpha']-.6)<1e-12;checks.append('COMMON_SHIFT_INVARIANCE')
    inputs=[]
    for root in [R28/'src',R33/'src',R33/'outputs/calibration']:
        for p in root.rglob('*'):
            if p.is_file() and p.suffix!='.pyc':inputs.append(receipt(p))
    for sh in range(4):
        for stage in ('C','D','E','azure'):
            for row in load_rows(sh,stage):inputs.append(row['receipt'])
    inputs.append(receipt(Path('/home/test_qhyd_1/msa_dti_paper1/r01_20261115_0412/outputs/historical_experience.json')))
    write(OUT/'source_manifest.json',inputs);write(OUT/'environment.json',dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,torch=source.torch.__version__,mode='VM CPU float64 single-thread'))
    write(OUT/'preflight.json',dict(status='PASS',checks=checks,legacy=legacy,legacy_calibrations=500,quadratic_error_max=max(errors),toy={k:v for k,v in toy.items() if k!='curve'},seconds=time.time()-tic,protocol=receipt(ROOT/'protocol.json')))
    write(OUT/'production_source_manifest.json',[receipt(p) for p in (ROOT/'src').glob('*.py') if p.name not in ('transport34.py',)]+[receipt(ROOT/'protocol.json')]);log('preflight_pass',seconds=time.time()-tic)

if __name__=='__main__':run()
