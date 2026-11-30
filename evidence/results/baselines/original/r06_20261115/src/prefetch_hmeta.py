"""Overlap completed H-Meta-NAS branch with T-NAS source training.

Same original selection loop, seeds, source checkpoint and source retraining.
The final normal selection loop independently replays its populations and
asserts that all choices/history equal these cached evaluations.
"""
from common import *
from supernet import Supernet
import argparse,random,subprocess

def prefetch(shard):
    h,k=b.HK[shard];ck=b.load(O/'source_models'/f'hmeta_H{h}.pt');sn=Supernet(h);sn.load_state_dict(ck['supernet'])
    for stage in ['E','azure']:
        for c in [c for c in b.cases(stage) if (c['H'],c['K'])==(h,k)]:
            dest=O/'hmeta_prefetch'/stage/(c['slug']+'.json')
            if dest.exists():continue
            start=time.time();d=b.prefix(stage,c);x,y=[torch.tensor(d[q],device=DEV) for q in ['Xs','ys']];out=[];fitness={}
            def loss(i):
                if i not in fitness:
                    b.u.seed(c['seed']);m=b.u.build(i,h,sn.extract(i),c['seed']);adapt(m,x,y,5)
                    pred=b.infer(m,d['Xv'],i);fitness[i]=float(np.square(pred.astype(float)-d['yv'].astype(float)).mean())
                return fitness[i]
            for tier in b.CAPS:
                ids=feasible(h,tier);rng=random.Random(c['seed']+len(ids));pop=rng.sample(ids,min(6,len(ids)));history=[]
                for generation in range(4):
                    ranked=sorted(pop,key=lambda j:(loss(j),*b.u.profile_arch(ARCH[j],96,25,h),j));parents=ranked[:3]
                    history.append(dict(generation=generation,population=pop,losses=[loss(j) for j in pop],parents=parents))
                    if generation==3:break
                    children=[]
                    for _ in range(6):
                        parent=rng.choice(parents);a=ARCH[parent]
                        near=[j for j in ids if ARCH[j].family==a.family and sum(ARCH[j].hparams[q]!=v for q,v in a.hparams.items())==1]
                        children.append(rng.choice(near if near else ids))
                    pop=list(dict.fromkeys(parents+children))
                i=min(pop,key=lambda j:(loss(j),*b.u.profile_arch(ARCH[j],96,25,h),j))
                out.append(dict(stage=stage,slug=c['slug'],VM=c['VM'],H=h,K=k,budget=tier,method='H-Meta-NAS-shared',arch=i,search_loss=loss(i),history=history,candidate_ids=ids,feasible=True,resource_filter=True))
            write(dest,dict(rows=out,shared_fitness={str(i):v for i,v in fitness.items()},seconds=time.time()-start));log('hmeta_prefetch',stage=stage,slug=c['slug'],seconds=time.time()-start)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int);a=p.parse_args();prefetch(a.shard)
