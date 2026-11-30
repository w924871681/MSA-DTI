"""Independent decision reconstruction and post-seal attribution on the VM."""
from select43 import *
def main():
    verify(ROOT,OUT/'decision_seal.json');verify(ROOT,OUT/'coverage_seal.json');ss=sets()
    d=csv(OUT/'evaluated.csv.gz');ef=csv(OUT/'edges.csv.gz').groupby(KEY)
    edgegroups={k:g for k,g in ef};tested=0;cycles=0
    for t in d.itertuples():
        key=tuple(getattr(t,k) for k in KEY);options=list(map(int,t.options.split()))
        assert set(options)==ss[key][1 if t.scope=='full' else 2]
        vals={a:np.zeros(len(options)) for a in ARMS};pos={m:i for i,m in enumerate(options)}
        if len(options)>1:
            g=edgegroups[key];ct=0
            for p in g.itertuples():
                if p.i not in pos or p.j not in pos:continue
                ct+=1
                for a in ARMS:
                    vals[a][pos[p.i]]+=getattr(p,a);vals[a][pos[p.j]]-=getattr(p,a)
            assert ct==len(options)*(len(options)-1)//2
        for a,s in vals.items():
            best=options[np.flatnonzero(s>=s.max()-1e-12*len(s))[0]]
            assert best==getattr(t,a);tested+=1
    parent=csv(R42/'outputs/decisions.csv')[KEY+['new_gain','old_gain','new_harm']]
    z=d[d.scope=='full'].merge(parent,on=KEY,validate='one_to_one')
    assert np.allclose(z.rPairKNN-z.rOracle,z.new_gain,rtol=1e-11,atol=1e-12)
    out=[];secondary=[];by=[];strict=[]
    quality={(r['stage'],r['slug'],r['arch']):r['MSE'] for r in read(ROOT.parent/'r30_20261117/outputs/candidate_metrics.json')}
    for scope,data in d[d.stage!='C'].groupby('scope'):
        for arm in ARMS:
            for control in (['PairKNN','Mean','Direct'] if arm=='Match' else ['PairKNN']):
                cs=data.assign(g=data['r'+control]-data['r'+arm]).groupby(['stage','VM']).agg(r=('r'+control,'mean'),g=('g','mean'))
                drop=[]
                for k in cs.index:
                    rest=cs.drop(k).groupby(level=0).mean().mean();drop.append((100*rest.g/rest.r,*k))
                v=min(drop)
                out.append([scope,arm,control,*v,int((cs.g>1e-12).sum()),int((cs.g< -1e-12).sum())])
            for st,grp in data.groupby('stage'):
                for ctrl in ['PairKNN','Mean','Direct']:
                    for metric in ['MAE','Worst10','CVaR10']:
                        def stat(g,method):
                            if metric=='CVaR10':
                                mse=g['r'+method]*g.normscale
                                return mse.nlargest(max(1,round(len(mse)*.1))).mean()
                            return (g[metric+method]*np.sqrt(g.normscale)).mean()
                        vv=np.mean([[stat(g,arm),stat(g,ctrl)] for _,g in grp.groupby('bi')],axis=0)
                        secondary.append([scope,st,arm,ctrl,metric,100*(vv[0]/vv[1]-1)])
        worst=np.array([max(quality[r.stage,r.slug,int(m)] for m in r.options.split())/r.normscale for r in data.itertuples()])
        mixed=data[(data.rOracle<data.rPairKNN-1e-12)&(worst>data.rPairKNN+1e-12)]
        if scope=='full':assert len(mixed)==231
        controls=data[['rPairKNN','rMean','rDirect']]
        for label,g in [('strict_win',data[data.rMatch<controls.min(axis=1)-1e-12]),('strict_loss',data[data.rMatch>controls.max(axis=1)+1e-12])]:
            strict.append([scope,label,len(g),g.VM.nunique()])
        for condition,group in [('all',data),('improvement_available',data[data.rOracle<data.rPairKNN-1e-12]),('mixed',mixed),('previously_optimal',data[(data.rPairKNN-data.r_oracle).abs()<=1e-12])]:
            by.append([scope,condition,len(group),(group.gain>1e-12).sum(),(group.gain< -1e-12).sum(),(group.PairKNN==group.Match).sum(),float(group.gain.sum())])
    pd.DataFrame(out,columns=['scope','arm','ref','worst_leave_one_pct','stage','omitted','centers_plus','centers_minus']).to_csv(OUT/'leave_one.csv',index=False)
    pd.DataFrame(by,columns=['scope','condition','n','better','worse','kept','sum_gain']).to_csv(OUT/'conditions.csv',index=False)
    pd.DataFrame(strict,columns=['scope','condition','n','centers']).to_csv(OUT/'strict_controls.csv',index=False)
    pd.DataFrame(secondary,columns=['scope','stage','arm','ref','metric','increase_pct']).to_csv(OUT/'secondary.csv',index=False)
    print('Verified',tested,'arm decisions and',len(z),'full-set oracle losses against R42')
if __name__=='__main__':main()
