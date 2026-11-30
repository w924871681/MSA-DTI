from path28 import *
import argparse

def run(sh,part=0,parts=4):
    assert read(OUT/'preflight.json')['status']=='PASS';tic=time.time();done=[]
    for stage in ['C','D','E','azure']:
        for ti,ca in enumerate(cases(sh,stage)):
            if ti%parts!=part:continue
            cp=OUT/'cases'/stage/(ca['slug']+'.json')
            if cp.exists():
                rr=read(cp);assert rr['status']=='PASS'
                for v in rr['candidates']:assert sha(v['path'])==v['sha256']
                done.append(receipt(cp));log('case_reused',shard=sh,part=part,stage=stage,slug=ca['slug']);continue
            st=time.time();r=row(ca,stage);pre=base.prefix(stage,ca);sp=c.spec(stage,ca['slug']);assert np.array_equal(pre['yv'][sp['indices']],sp['y'])
            records=[];root=OUT/'responses'/stage/ca['slug'];root.mkdir(exist_ok=True,parents=True)
            for ai,i in enumerate(BANK):
                dest=root/f'A{i}.npz';mp=dest.with_suffix('.json')
                if mp.exists():
                    meta=read(mp);assert sha(dest)==meta['sha256'];records.append(meta);continue
                z=candidate(ca,i,ai,r,pre,stage);ss=stats(ca,ai,r,pre,sp,z)
                save_npz(dest,**{key:z[key] for key in ['source','ntk','end','joint','ntk_clips']})
                meta=receipt(dest)|ss|dict(stage=stage,slug=ca['slug'],arch=i,seconds=z['seconds'],trace=z['trace'],source=receipt(BO/f"weights/H{ca['H']}_A{i}.pt"),prior=z['prior'])
                write(mp,meta);records.append(meta)
            qold=r['d0'].cpu().numpy();qn=np.array([v['q_polynomial'][0] for v in records]);qerr=float(abs(qn-qold).max())
            original_choices={b:choose(qold,ca['H'],b) for b in CAPS};new_choices={b:choose(qn,ca['H'],b) for b in CAPS}
            write(cp,dict(status='PASS',task=ca,stage=stage,candidates=records,original_Q_scores=qold.tolist(),original_Q_choices=original_choices,numerical_Q_choices=new_choices,numerical_Q_error=qerr,scale=float(r['scale']),seconds=time.time()-st,inputs=[receipt(prefix_path(stage,ca)),receipt(c.cachepath(stage,ca['slug'])),receipt(c.OLD/'inputs/specs'/stage/(ca['slug']+'.npz'))]))
            done.append(receipt(cp));write(OUT/f'progress_{sh}_{part}.json',dict(shard=sh,part=part,completed=len(done),total=sum(len(range(part,len(cases(sh,s)),parts)) for s in ['C','D','E','azure']),stage=stage,slug=ca['slug'],seconds=time.time()-tic));log('case_done',shard=sh,part=part,stage=stage,slug=ca['slug'],completed=len(done),seconds=time.time()-st)
    write(OUT/f'produced_{sh}_{part}.json',dict(status='PASS',cases=done,seconds=time.time()-tic));print('R28_PRODUCTION_PASS',sh,part,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=4);a=p.parse_args();run(a.shard,a.part,a.parts)
