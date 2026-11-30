from select43 import *
def main():
    verify(ROOT,OUT/'decision_seal.json')
    d=csv(OUT/'evaluated.csv.gz').query("scope=='full' and stage!='C'").copy()
    edges={k:g for k,g in csv(OUT/'edges.csv.gz').groupby(KEY)}
    cases=[]
    for t in d[d.PairKNN!=d.Match].itertuples():
        key=tuple(getattr(t,k) for k in KEY);g=edges[key]
        w,b=t.Match,t.PairKNN
        e=g[(g.i==min(w,b))&(g.j==max(w,b))].iloc[0]
        sign=1 if w==e.i else -1
        raw=sign*e.Match
        cases.append([*key,t.VM,t.H,t.K,t.budget,b,w,sign*e.base,sign*e.Mean,raw,t.gain*t.normscale/t.scale,t.gain,int(raw<=0)])
    a=pd.DataFrame(cases,columns=KEY+['VM','H','K','budget','base_model','selected','base_edge','mean_edge','match_edge','true_edge','gain','raw_favors_keep'])
    a.to_csv(OUT/'switch_margins.csv',index=False)
    a['better']=a.gain>0
    print(a.groupby(['better','raw_favors_keep']).size().to_string())
    print(a.nlargest(1,'gain').to_string(index=False));print(a.nsmallest(1,'gain').to_string(index=False))
if __name__=='__main__':main()
