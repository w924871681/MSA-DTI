"""First-paper R43. Coverage and prediction are separate commands."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import sys, hashlib, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'
R42=ROOT.parent/'r42_proposals_20261119'
R36=ROOT.parent/'r36_20261118'
sys.path.insert(0,str(R36/'src'))
from select36 import old, BankModel, priority

KEY=['sh','stage','slug','bi']
ARMS=['Mean','Prefix','Match','Direct']
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def verify(root,seal):
    for f,d in read(seal).items():assert sha(root/f)==d,f
def seal(files,out):
    with out.open('x') as f:json.dump({str(p.relative_to(ROOT)):sha(p) for p in files},f,indent=2)
def sets():
    for n in ('seal','one_extra_seal'):verify(R42,R42/'outputs'/f'{n}.json')
    for sh in range(4):
        p=read(R36/f'outputs/seal_{sh}.json')['pred']
        assert sha(p['path'])==p['sha256']
    extra=csv(R42/'outputs/one_extra.csv').set_index(KEY)
    result={}
    for key,g in csv(R42/'outputs/proposals.csv.gz').groupby(KEY):
        orig=int(g.origin.iloc[0])
        full={orig,*g.new_winner}
        small={orig,*g.old_winner,int(extra.at[key,'extra'])}
        assert small<=full
        result[key]=(orig,full,small,str(g.VM.iloc[0]))
    assert len(result)==960
    return result
def features(sh,row):
    st=row['stage'];s=row['slug']
    case=read(old.R28/'outputs/cases'/st/(s+'.json'))
    assert sha(case['inputs'][0]['path'])==case['inputs'][0]['sha256']
    pre=old.source.base.prefix(st,row['case'])
    o=pre['origins'];h=row['case']['H']
    assert (np.diff(o)>0).all() and o[-1]+h==row['case']['T']
    y=pre['yv'].astype(float).reshape(len(o),h)
    groups=np.array_split(np.arange(len(o)),4)
    def block(pred):
        v=((pred-y)**2).mean(axis=1)
        return [v[g].mean() for g in groups]
    before=[];after=[]
    for m,item in zip(old.BANK,case['candidates']):
        assert item['arch']==m and sha(item['path'])==item['sha256']
        with np.load(item['path']) as z:
            src=z['source'].astype(float).reshape(y.shape)
            before.append(block(src));after.append(block(src+z['joint'].astype(float).reshape(y.shape)))
    after=np.asarray(after)
    with np.load(R36/'outputs/prefix'/str(sh)/(s+'.npz')) as z:
        assert z['valid'] and np.allclose(after,z['blocks'],atol=1e-13,rtol=1e-11)
    return np.column_stack([-after,np.asarray(before)-after])
def prepare():
    ss=sets();out=[];files=[]
    for sh in range(4):
        hist=old.load_rows(sh,'C');allrows=hist+old.load_rows(sh,'E')+old.load_rows(sh,'azure')
        xx={r['slug']:features(sh,r) for r in allrows}
        assert all(np.isfinite(x).all() for x in xx.values())
        p=OUT/f'prefix_{sh}.npz';np.savez_compressed(p,**xx);files.append(p)
        for row in allrows:
            for bi in range(3):
                key=(sh,row['stage'],row['slug'],bi);orig,full,small,vm=ss[key]
                pool=[r for r in hist if str(r['VM'])!=vm]
                q=old.quality_C(pool)
                for name,options in [('full',full),('small',small)]:
                    for i,j in itertools.combinations(sorted(options),2):
                        ok=np.isfinite(q[:,[old.BANK.index(i),old.BANK.index(j)]]).all(axis=1)
                        reach=sum({i,j}<=ss[sh,'C',r['slug'],bi][1 if name=='full' else 2] for r in pool)
                        out.append([*key,name,i,j,int(ok.sum()),reach])
                        assert ok.all()
    p=OUT/'coverage.csv.gz';pd.DataFrame(out,columns=KEY+['scope','i','j','centers','both_reachable_in_archived_C']).to_csv(p,index=False);files.append(p)
    seal(files,OUT/'coverage_seal.json')
    print(pd.DataFrame(out,columns=KEY+['scope','i','j','centers','reachable']).groupby(['stage','scope']).agg({'centers':['size','min','max'],'reachable':['min','median','max']}).to_string())
def base_score(row,bi,donorrows,q,k,alpha):
    bank=BankModel(donorrows,q,range(len(donorrows)))
    c=bank.context(row,bi);ds=c['dist'];d=(17*ds[:,:,0]+17*ds[:,:,1]+ds[:,:,2])/35
    near=np.argsort(d,axis=0,kind='stable')[:k]
    return row['b']+alpha*(c['c']*np.take_along_axis(c['d'],near,0).mean(axis=0))
def make_node(row,base,feat,legal):
    c=max(float(np.median(row['b'][legal])),1e-12)
    return np.column_stack([-base,feat])/c,c
def record_scores(x,y,target,k):
    mu=x.mean(0);sd=x.std(0);sd=np.where(sd>1e-10,sd,1.)
    z=(x-mu)/sd;t=(target-mu)/sd;r=y-x[:,:,0]
    delta=np.abs(z-t)
    dist=delta[:,:,0]+delta[:,:,1:5].mean(2)
    def knn(d):
        ix=np.argsort(d,axis=0,kind='stable')[:k]
        return target[:,0]+np.take_along_axis(r,ix,0).mean(axis=0)
    n=len(y);bias=y.mean(0)
    mat=np.einsum('hpf,hpg->pfg',z,z)/n+.1*np.eye(x.shape[2])
    rhs=np.einsum('hpf,hp->pf',z,y-bias)/n
    beta=np.linalg.solve(mat,rhs[:,:,None])[:,:,0]
    return np.stack([target[:,0]+r.mean(0),knn(dist),knn(dist+delta[:,:,5:].mean(2)),bias+(beta*t).sum(1)])
def fit():
    verify(ROOT,OUT/'coverage_seal.json');ss=sets();records=[];pairs=[]
    pars=csv(R36/'outputs/tables/parameters.csv').set_index(['sh','heldout'])
    for sh in range(4):
        hist=old.load_rows(sh,'C');dev=old.load_rows(sh,'E')+old.load_rows(sh,'azure')
        with np.load(OUT/f'prefix_{sh}.npz') as z:feat={s:z[s] for s in z.files}
        pred={(r['stage'],r['slug'],r['bi']):r for r in read(R36/f'outputs/pred_{sh}.json') if r['method']=='PairKNN'}
        for hold in [*hist,None]:
            fold=str(hold['VM']) if hold else 'FINAL';pool=[r for r in hist if str(r['VM'])!=fold]
            q=old.quality_C(pool);par=pars.loc[sh,fold];k=int(par.k)
            for bi in range(3):
                order=priority(old.HK[sh][0],bi)
                ids=np.array(sorted(order,key=lambda i:old.BANK[i]));u,v=np.triu_indices(len(ids),1);left,right=ids[u],ids[v]
                train=[];label=[]
                for h,row in enumerate(pool):
                    rest=[i for i in range(len(pool)) if i!=h]
                    spec=par if hold else pars.loc[sh,str(row['VM'])]
                    b=base_score(row,bi,[pool[i] for i in rest],q[rest],int(spec.k),float(spec.alpha))
                    if not hold:
                        archived=pred['C',row['slug'],bi]['scores']
                        assert np.allclose(b[order],np.asarray(archived)[order],rtol=1e-11,atol=1e-13)
                    node,c=make_node(row,b,feat[row['slug']],order)
                    train.append(node[left]-node[right]);label.append((q[h,right]-q[h,left])/c)
                for row in ([hold] if hold else dev):
                    assert str(row['VM']) not in [str(r['VM']) for r in pool]
                    stage=row['stage'];slug=row['slug'];key=(sh,stage,slug,bi)
                    orig,full,small,vm=ss[key]
                    b=np.array(pred[stage,slug,bi]['scores'])
                    assert old.BANK[order[np.argmin(b[order])]]==orig
                    node,c=make_node(row,b,feat[slug],order);x=node[left]-node[right]
                    est=record_scores(np.array(train),np.array(label),x,k)
                    assert np.isfinite(est).all()
                    arch=np.array([old.BANK[i] for i in ids]);matrix=np.zeros((len(ARMS),len(ids),len(ids)))
                    matrix[:,u,v]=est;matrix[:,v,u]=-est
                    for name,options in [('full',full),('small',small)]:
                        alist=[orig]+[old.BANK[i] for i in order if old.BANK[i] in options and old.BANK[i]!=orig]
                        idx=[list(arch).index(a) for a in alist]
                        scores=matrix[:,idx][:,:,idx].mean(axis=2)
                        picks=[alist[np.flatnonzero(s>=s.max()-1e-12)[0]] for s in scores]
                        records.append([*key,vm,name,orig,*picks,' '.join(map(str,alist)),c])
                    for e,(i,j) in enumerate(zip(arch[u],arch[v])):
                        if i in full and j in full:pairs.append([*key,i,j,x[e,0],*est[:,e]])
        print('completed',sh,flush=True)
    p=OUT/'decisions.csv';pd.DataFrame(records,columns=KEY+['VM','scope','PairKNN',*ARMS,'options','scale']).to_csv(p,index=False)
    ep=OUT/'edges.csv.gz';pd.DataFrame(pairs,columns=KEY+['i','j','base',*ARMS]).to_csv(ep,index=False)
    seal([p,ep,Path(__file__),ROOT/'src/eval43.py',OUT/'coverage_seal.json'],OUT/'decision_seal.json')
    print('SEALED',sha(p))
if __name__=='__main__':
    OUT.mkdir(exist_ok=True);{'prepare':prepare,'fit':fit}[sys.argv[1]]()
