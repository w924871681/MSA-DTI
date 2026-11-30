"""Evaluate sealed decisions against the two possible recorded outcomes."""
from decide import *
from itertools import chain

def compare(g,arm,ref):
    b=g.groupby(['stage','VM'])[[arm,ref]].mean()
    vals=b.groupby(level=0).mean().mean().to_numpy()
    rng=np.random.default_rng(4319)
    samples=[]
    for _,sub in b.groupby(level=0):
        x=sub.to_numpy();ix=rng.integers(len(x),size=(10000,len(x)))
        samples.append(x[ix].mean(axis=1))
    ratio=lambda x:100*(1-x[...,0]/x[...,1])
    ci=np.percentile(ratio(np.mean(samples,axis=0)),[2.5,97.5])
    return [ratio(vals),*ci]

def main():
    for f,h in json.loads((OUT/'seal.json').read_text()).items():assert digest(ROOT/f)==h
    df=read(OUT/'decisions.csv.gz')
    target=read(PARENT/'outputs/evaluated.csv.gz')
    join=KEY+['scope','VM']
    base=target[join+['PairKNN','rPairKNN','rOracle','r_oracle','H','K','budget',*ARMS,*['r'+a for a in ARMS]]].copy()
    records=[]
    for arm in ARMS:
        d=df[df.arm==arm].merge(base,on=join,validate='one_to_one')
        assert (d.orig==d.PairKNN).all() and (d.top==d[arm]).all()
        veto=(d.orig!=d.top)&(d.margin<=0)
        assert np.array_equal(d.pick,np.where(veto,d.orig,d.top))
        d['guardrisk']=np.where(veto,d.rPairKNN,d['r'+arm])
        d['oldrisk']=d['r'+arm];d['veto']=veto
        records.append(d)
        base=base.merge(d[join+['guardrisk']].rename(columns={'guardrisk':'g'+arm}),on=join,validate='one_to_one')
    r=pd.concat(records,ignore_index=True)
    r.to_csv(OUT/'events.csv.gz',index=False)
    results=[]; comparisons=[];sensitivity=[]
    for (scope,arm),d in r.groupby(['scope','arm']):
        dev=d[d.stage!='C']
        cc=dev.assign(gain=dev.rPairKNN-dev.guardrisk).groupby(['stage','VM']).gain.mean()
        _,largest=cc.idxmax()
        for name,g in [('dev',dev),('C',d[d.stage=='C']),('E',dev[dev.stage=='E']),('azure',dev[dev.stage=='azure']),('drop_best',dev[dev.VM!=largest]),('drop250',dev[dev.VM!='fastStorage:250'])]:
            oldgain=g.rPairKNN-g.oldrisk
            gain=g.rPairKNN-g.guardrisk
            stat=compare(g,'guardrisk','rPairKNN')
            limit=compare(g,'rOracle','rPairKNN')[0]
            results.append([scope,arm,name,largest,len(g),g.veto.sum(),(g.veto&(oldgain< -1e-12)).sum(),(g.veto&(oldgain>1e-12)).sum(),(gain>1e-12).sum(),(gain< -1e-12).sum(),((g.rPairKNN<=g.r_oracle+1e-12)&(gain< -1e-12)).sum(),*stat,limit,100*stat[0]/limit,*compare(g,'guardrisk','oldrisk')])
        if arm=='Match':
            for name,g in [('dev',dev),('C',d[d.stage=='C']),('drop_best',dev[dev.VM!=largest])]:
                for ref in ['Mean','Direct','Prefix']:
                    z=g[join+['guardrisk']].merge(base[join+['g'+ref]],on=join,validate='one_to_one')
                    comparisons.append([scope,name,ref,*compare(z,'guardrisk','g'+ref)])
            for (st,vm),_ in dev.groupby(['stage','VM']):
                h=dev[dev.VM!=vm].groupby(['stage','VM'])[['guardrisk','rPairKNN']].mean().groupby(level=0).mean().mean()
                sensitivity.append([scope,st,vm,100*(1-h.guardrisk/h.rPairKNN)])
    pd.DataFrame(results,columns=['scope','arm','group','best','n','veto','avoided','forgone','better','worse','optimal_lost','gain','lo','hi','oracle','capture','vs_old','lo_old','hi_old']).to_csv(OUT/'results.csv',index=False)
    pd.DataFrame(comparisons,columns=['scope','group','guarded_control','gain','lo','hi']).to_csv(OUT/'controls.csv',index=False)
    pd.DataFrame(sensitivity,columns=['scope','stage','removed','gain']).to_csv(OUT/'leave_one.csv',index=False)
    main=r[(r.stage!='C')&(r.scope=='full')&(r.arm=='Match')]
    assert (main.veto.sum(),(main.veto&(main.oldrisk>main.rPairKNN+1e-12)).sum(),(main.veto&(main.oldrisk<main.rPairKNN-1e-12)).sum())==(98,83,15)
    assert not ((r.pick!=r.orig)&(r.margin<=0)).any()
    print('verified',len(r),'records; all executed switches have positive head-to-head evidence')
if __name__=='__main__':main()
