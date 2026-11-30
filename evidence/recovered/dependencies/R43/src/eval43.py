"""Read evaluation labels only after verifying the decision seal."""
from select43 import *

EPS=1e-12
def center_av(g,cols):return g.groupby(['stage','VM'])[cols].mean().groupby(level=0).mean().mean()
def compare(g,method,ref):
    cs=g.groupby(['stage','VM'])[[method,ref]].mean()
    rng=np.random.default_rng(4319)
    boot=[]
    for st,block in cs.groupby(level=0):
        ar=block.to_numpy()
        boot.append(ar[rng.integers(len(ar),size=(10000,len(ar)))].mean(axis=1))
    m,r=np.mean(boot,axis=0).T
    lo,hi=np.percentile(100*(r-m)/r,[2.5,97.5])
    m,r=center_av(g,[method,ref])
    return [100*(r-m)/r,lo,hi]
def evaluate():
    verify(ROOT,OUT/'decision_seal.json')
    d=csv(OUT/'decisions.csv');edges=csv(OUT/'edges.csv.gz')
    assert len(d)==1920 and not d.duplicated(KEY+['scope']).any()
    ev=csv(R36/'outputs/tables/events.csv.gz').query("method=='PairKNN'")[KEY+['normscale']]
    ref=csv(ROOT.parent/'r41_pairknn_20261119/outputs/decisions.csv')
    d=d.merge(ev,on=KEY,validate='many_to_one').merge(ref[KEY+['r_pair','r_oracle','pair','first','top72','transition','budget','H','K']],on=KEY,validate='many_to_one')
    met={(r['stage'],r['slug'],r['arch']):r for r in read(ROOT.parent/'r30_20261117/outputs/candidate_metrics.json')}
    hist=old.source.c.hist()['C']
    def quality(st,slug,a,field='MSE'):
        if st=='C':return hist[slug][str(a)]['assessment_mse'] if field=='MSE' else np.nan
        return met[st,slug,a][field]
    for arm in ['PairKNN']+ARMS:
        d['r'+arm]=[quality(v.stage,v.slug,getattr(v,arm))/v.normscale for v in d.itertuples()]
        for metric in ['MAE','Worst10']:
            d[metric+arm]=[quality(v.stage,v.slug,getattr(v,arm),metric)/v.normscale**.5 for v in d.itertuples()]
    for row in d.itertuples():
        opts=list(map(int,row.options.split()))
        assert opts[0]==row.PairKNN==row.pair and all(getattr(row,a) in opts for a in ARMS)
    d['rOracle']=[min(quality(r.stage,r.slug,int(a)) for a in r.options.split())/r.normscale for r in d.itertuples()]
    assert np.allclose(d.rPairKNN,d.r_pair,atol=1e-12,rtol=1e-12)
    d['gain']=d.rPairKNN-d.rMatch
    d['state']=np.select([d.gain>EPS,d.gain< -EPS],['rescue','harm'],default='even')
    d['baseline_top72']=False
    for scope,g in d[d.stage!='C'].groupby('scope'):
        idx=(g.rPairKNN-g.r_oracle).nlargest(72).index;d.loc[idx,'baseline_top72']=True
    d.to_csv(OUT/'evaluated.csv.gz',index=False)
    reports=[];compar=[];impact=[];edge_report=[]
    for scope,data in d.groupby('scope'):
        dev=data[data.stage!='C']
        mx=dev.groupby(['stage','VM']).gain.mean().idxmax()[1]
        for name,g in [('dev',dev),('C',data[data.stage=='C']),('E',dev[dev.stage=='E']),('azure',dev[dev.stage=='azure']),('without_best',dev[dev.VM!=mx]),('no250',dev[dev.VM!='fastStorage:250'])]:
            base=center_av(g,['rPairKNN']).iloc[0]
            oracle=100*(base-center_av(g,['rOracle']).iloc[0])/base
            assert oracle>0
            if name=='dev':assert abs(oracle-({'full':1.974306,'small':1.576519}[scope]))<.00002
            for arm in ARMS:
                v=g['rPairKNN']-g['r'+arm]
                point,lo,hi=compare(g,'r'+arm,'rPairKNN')
                change=g[arm]!=g.PairKNN
                reports.append([scope,name,arm,mx,len(g),int(change.sum()),int((v>EPS).sum()),int((v< -EPS).sum()),int(((g.rPairKNN<=g.r_oracle+EPS)&(v< -EPS)).sum()),point,lo,hi,oracle,100*point/oracle])
            for control in ['Mean','Prefix','Direct']:
                imp=g['r'+control]-g.rMatch
                best=g.assign(dif=imp).groupby(['stage','VM']).dif.mean().idxmax()[1]
                gg=g[g.VM!=best]
                compar.append([scope,name,control,*compare(g,'rMatch','r'+control),best,*compare(gg,'rMatch','r'+control)])
            for group,part in [('all',g),('pair_top72',g[g.baseline_top72]),('stage1_rescue',g[g.transition.isin(['full_rescue','partial_rescue'])])]:
                impact.append([scope,name,group,len(part),(part.gain>EPS).sum(),(part.gain< -EPS).sum(),part.gain.clip(lower=0).sum(),-part.gain.clip(upper=0).sum()])
        # Check the raw estimated pair signs for crossing the frozen default margin, before final projection.
        z=edges.merge(data[KEY+['PairKNN','options']],on=KEY,validate='many_to_one')
        z=z[[int(r.i) in map(int,r.options.split()) and int(r.j) in map(int,r.options.split()) for r in z.itertuples()]].copy()
        z['true']=[quality(r.stage,r.slug,r.j)-quality(r.stage,r.slug,r.i) for r in z.itertuples()]
        for stages,g0 in [('dev',z[z.stage!='C']),('C',z[z.stage=='C'])]:
            for pairtype,g in [('all',g0),('incumbent',g0[(g0.i==g0.PairKNN)|(g0.j==g0.PairKNN)])]:
                for arm in ARMS:
                    pred=np.sign(g[arm]);actual=np.sign(g.true);prior=np.sign(g.base)
                    edge_report.append([scope,stages,pairtype,arm,len(g),((prior!=actual)&(pred==actual)).sum(),((prior==actual)&(pred!=actual)).sum(),(prior!=actual).sum()])
    pd.DataFrame(reports,columns=['scope','group','arm','best_match_center','n','switch','better','worse','optimal_lost','improve_pct','ci_lo','ci_hi','oracle_pct','capture_pct']).to_csv(OUT/'results.csv',index=False)
    pd.DataFrame(compar,columns=['scope','group','control','gap','lo','hi','max_increment','gap_drop','lo_drop','hi_drop']).to_csv(OUT/'controls.csv',index=False)
    pd.DataFrame(impact,columns=['scope','group','subset','n','better','worse','sum_saved','sum_lost']).to_csv(OUT/'impact.csv',index=False)
    pd.DataFrame(edge_report,columns=['scope','group','pairtype','arm','n','rescued','spoiled','initial_wrong']).to_csv(OUT/'pair_signs.csv',index=False)
    # Raw secondary metrics use the same case normalization as the archived evaluator when available separately.
    cols=['stage','VM','H','K','budget','PairKNN','Match','first','rPairKNN','rMatch','r_oracle','gain','transition','baseline_top72']
    dev=d[(d.stage!='C')&(d.scope=='full')]
    pd.concat([dev.nlargest(12,'gain'),dev.nsmallest(12,'gain')])[cols].to_csv(OUT/'examples.csv',index=False)
    print(csv(OUT/'results.csv').query("group=='dev'").to_string(index=False))
if __name__=='__main__':evaluate()
