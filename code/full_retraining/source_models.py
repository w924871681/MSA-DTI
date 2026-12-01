"""Train each of the 132 paper source models with the unchanged 2000-update recipe."""
from common import *
from msa_dti_native import source_training as st
import argparse,fcntl

def run(worker):
    claims=OUT/'source_training/claims';claims.mkdir(parents=True,exist_ok=True);completed=[]
    for h in (1,4):
        for i in range(66):
            cp=source_path(h,i);manifest=NATIVE/'results/source_assets'/f'paper_H{h}_A{i}.json'
            if cp.exists() and manifest.exists():
                rec=read(manifest);assert rec['checkpoints'][0]['sha256']==file_hash(cp)
                continue
            lock=(claims/f'H{h}_A{i}.json').open('a+')
            try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:lock.close();continue
            if cp.exists() and manifest.exists():
                assert read(manifest)['checkpoints'][0]['sha256']==file_hash(cp)
                lock.close();continue
            lock.seek(0);lock.truncate();json.dump(dict(worker=worker,pid=os.getpid(),time=time.time()),lock);lock.flush()
            old_write,old_finish=st.write,st.finish
            def isolated_write(p,obj):
                p=Path(p)
                if p.name==f'paper_H{h}.json':p=p.with_name(f'paper_H{h}_A{i}.json')
                return old_write(p,obj)
            def isolated_finish(job,outputs,**kwargs):
                paths=[Path(p).with_name(f'paper_H{h}_A{i}.json') if Path(p).name==f'paper_H{h}.json' else p for p in outputs]
                return old_finish(job,paths,**kwargs)
            st.write,st.finish=isolated_write,isolated_finish
            try:st.paper_source(dict(H=h,id=f'paper_H{h}_A{i}',arch_ids=[i]))
            finally:st.write,st.finish=old_write,old_finish;lock.close()
            completed.append(dict(H=h,arch=i,sha256=file_hash(cp)));write(OUT/'source_training'/f'worker_{worker}.json',dict(completed=completed))

def verify():
    rows=[]
    for h in (1,4):
        for i in range(66):
            cp=source_path(h,i);record=read(NATIVE/'results/source_assets'/f'paper_H{h}_A{i}.json');assert record['checkpoints'][0]['sha256']==file_hash(cp)
            obj=torch.load(cp,map_location='cpu',weights_only=False);assert obj['source_only'] and obj['epochs']==50 and obj['updates']==2000
            rows.append(dict(H=h,arch=i,path=cp.relative_to(PACKAGE).as_posix(),sha256=file_hash(cp)))
    write(OUT/'source_training/complete.json',dict(status='PASS',models=132,rows=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--verify',action='store_true');a=p.parse_args()
    verify() if a.verify else run(a.worker)
