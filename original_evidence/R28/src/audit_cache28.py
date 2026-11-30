from ctx28 import *
import argparse

def run(sh):
    tic=time.time();checked={};errors=[];checks=[]
    def verify(v):
        path=v['path']
        if path not in checked:checked[path]=sha(path)
        assert checked[path]==v['sha256'],path
    expected={}
    for part in range(4):
        done=read(OUT/f'produced_{sh}_{part}.json');assert done['status']=='PASS'
        for x in done['cases']:expected[x['path']]=x['sha256']
    for stage in ['C','D','E','azure']:
        for ca in cases(sh,stage):
            cp=OUT/'cases'/stage/(ca['slug']+'.json');assert sha(cp)==expected[str(cp)];rr=read(cp);pre=base.prefix(stage,ca);sp=c.spec(stage,ca['slug']);idx=sp['indices'];truth=pre['yv'].astype(float);w=np.repeat(sp['beta'].astype(float)/ca['H'],ca['H'])
            for x in rr['inputs']:verify(x)
            for v in rr['candidates']:
                verify(v);verify(v['source'])
                if v['prior']:verify(v['prior'])
                with np.load(v['path']) as z:
                    r=truth-z['source']-z['ntk'];j=z['joint']-z['ntk'];e=z['end']-z['ntk'];cols=np.stack([r.reshape(-1),j.reshape(-1),e.reshape(-1)])
                    gram=cols@cols.T/cols.shape[1];poly=np.array([gram[0,0],-2*gram[0,1],gram[1,1],-2*gram[0,2],gram[2,2]])
                    q=np.stack([r[idx].reshape(-1),j[idx].reshape(-1),e[idx].reshape(-1)]);gq=(q*w)@q.T;qp=np.array([gq[0,0],-2*gq[0,1],gq[1,1],-2*gq[0,2],gq[2,2]])
                    err=max(float(abs(poly-v['polynomial']).max()),float(abs(qp-v['q_polynomial']).max()));assert err<1e-9;errors.append(err)
                    assert np.allclose(np.asarray(v['feature'])[-5:],np.arcsinh(poly/rr['scale']),rtol=0,atol=1e-9)
            checks.append(dict(stage=stage,slug=ca['slug'],q_error=rr['numerical_Q_error'],q_changed=sum(rr['original_Q_choices'][b]!=rr['numerical_Q_choices'][b] for b in CAPS)))
    write(OUT/f'cache_audit_{sh}.json',dict(status='PASS',cases=len(checks),candidate_tasks=len(errors),max_polynomial_error=max(errors),Q_checks=checks,sources=[dict(path=p,sha256=v) for p,v in checked.items()],seconds=time.time()-tic));print('CACHE_AUDIT_PASS',sh,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);run(p.parse_args().shard)
