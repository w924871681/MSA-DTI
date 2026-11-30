"""Copy original archived bytes and make member-level indexes (no experiment)."""
from pathlib import Path
import csv,hashlib,json,tarfile,os,zipfile
ROOT=Path(__file__).resolve().parents[1]
WORK=Path('E:/MSA-DTI/work')
EXPECTED={'R14':'7c10427a64bcab7f804d5e28071e9c3df56998196ec79d377ed40e2f99cb77bd','R28':'5d94935c9b0040ddd8d51243f24f192fc15a375e8c1f5268b280b878b0b67327','R34':'51272688e680a15ce03f75a59e851385bcd6c727eefa269add176db3639ec76e'}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
results=[]
for rid,expected in EXPECTED.items():
    base=next(WORK.glob('*_'+rid+'_*'));archive=next(base.glob('vm_*.tar.gz'))
    actual=sha(archive)
    assert actual==expected,(rid,actual)
    dest=ROOT/'recovered'/rid;dest.mkdir(parents=True,exist_ok=True)
    index=[];copied=0
    with tarfile.open(archive,'r|gz') as tf:
        for m in tf:
            if not m.isfile():continue
            n=m.name.lstrip('./')
            # Complete response/fit arrays, original source, receipts and decisions.
            # Large model searches remain indexed at the hash-verified external archive.
            take=(n.startswith('src/') and not any(x in n.lower() for x in ('transport','launch','remote','connect')) or
                  rid=='R14' and n.startswith('outputs/cache/') or
                  rid=='R28' and n.startswith(('outputs/responses/','outputs/cases/')) or
                  rid=='R34' and n.startswith(('outputs/fits/','outputs/final_')) or
                  n in ('protocol.json','outputs/all_scores_sealed.json','outputs/global_seal.json','outputs/prediction_receipts.json'))
            row={'archive':str(archive),'archive_sha256':actual,'member':m.name,'bytes':m.size,'mtime':m.mtime,'copied':take,'sha256':''}
            if take:
                out=dest/n
                if not out.resolve().is_relative_to(dest.resolve()):raise ValueError(n)
                out.parent.mkdir(parents=True,exist_ok=True)
                data=tf.extractfile(m).read();out.write_bytes(data);os.utime(out,(m.mtime,m.mtime))
                row['sha256']=hashlib.sha256(data).hexdigest();copied+=1
            index.append(row)
    with (ROOT/'outputs'/f'{rid}_ARCHIVE_INDEX.csv').open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=index[0]);wr.writeheader();wr.writerows(index)
    results.append({'round':rid,'path':str(archive),'bytes':archive.stat().st_size,'sha256':actual,'status':'PASS','members':len(index),'copied':copied})
    print(results[-1],flush=True)
(ROOT/'outputs/ARCHIVE_RECOVERY.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf8')
