"""R63, prefix inputs. Fixed 1/5/20/96 causal means with the original R01 CPU semantics."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs"
BASE=ROOT.parent
R01=BASE/"r01_20261115_0412"
R44=BASE/"r44_direct_check_20261119"/"outputs"
R58=BASE/"r58_adapt_20261120"/"outputs"
R62=BASE/"r62_readout_20261121"
CODE=R01/"code"/"native"/"src"/"msa_dti"
NORM=R01/"code"/"protocol"/"E"/"normalization.json"
WIDTHS=(1,5,20,96)
DTYPE=np.dtype([("timestamp","<i8"),("raw","<f8",(10,))])
PINS={CODE/"features.py":"9a1131dca1dea3154e574a4ace955324e3281767644143333cd6ed2bd631c24f",
      CODE/"prefix.py":"d47c184af406ba70228a4e7023c6b6c3a2ee322b8e865a61fd379bfc594af551",
      R58/"state_requests.json":"8ed3f08bc04eae1acac5db134bb6d335a0664077ec93254ae8cb0ecc62adbc7d",
      R44/"seal.json":"fd5f2791a822ac09fa9848d293ba969a503c7f089ec2fb1c2a1c232259649d02",
      R62/"outputs"/"prefix_index.seal.json":"743cc188c3d3048607dc1403d6128e3d6ed768c1baac717a61373b778af73d43"}

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def put_json(p, obj):
    temp=p.with_name(p.name+f".tmp-{os.getpid()}")
    p.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(obj,allow_nan=False,ensure_ascii=False,indent=2).encode()
    if p.exists():
        assert p.read_bytes()==data, p
    else:
        temp.write_bytes(data);temp.replace(p)

def table(path):
    with path.open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))

def set_prefix_guard():
    active=set(PINS)|{NORM,R44/"decisions.csv.gz",R62/"outputs/prefix_index.csv",Path(__file__).resolve()}
    io_roots=[OUT/"causal_prefix",OUT/"inputs_prefix.csv",OUT/"inputs_prefix.seal.json",
              OUT/"input_extractor_seal.json",OUT/"inputs_prefix.tar.gz"]
    def hook(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.fsdecode(args[0])).resolve()
        if not p.is_relative_to(BASE):return
        if p in active:return
        q=p.with_name(p.name.split(".tmp-")[0])
        if any(q==f or q.is_relative_to(f) for f in io_roots):return
        raise PermissionError(f"R63 prefix blocks {p}")
    sys.addaudithook(hook)
    return active

def load_features():
    # Compile the pinned original without touching experiment-package init or cached bytecode.
    file=CODE/"features.py"
    assert sha(file)==PINS[file]
    ns={"__name__":"r01_cpu_features","__file__":str(file)}
    exec(compile(file.read_bytes(),str(file),"exec"),ns)
    return ns["causal_features"]

def get_population():
    assert all(sha(p)==h for p,h in PINS.items())
    manifest=json.loads((R58/"state_requests.json").read_bytes())
    task={(t["stage"],t["c"]["slug"]):t["c"] for t in manifest["cases"]}
    assert len(task)==320
    prior=json.loads((R44/"seal.json").read_bytes())
    assert sha(R44/"decisions.csv.gz")==manifest["selector"]==prior["outputs/decisions.csv.gz"]
    sel=defaultdict(set);n=0
    with gzip.open(R44/"decisions.csv.gz","rt",newline="") as fp:
        for r in csv.DictReader(fp):
            if r["arm"]=="Match" and r["scope"]=="full":
                sel[r["stage"],r["slug"]].add(int(r["pick"]));n+=1
    assert set(sel)==set(task) and n==960 and sum(map(len,sel.values()))==541
    r62=R62/"outputs"
    ledger=json.loads((r62/"prefix_index.seal.json").read_bytes())
    assert ledger["signature"]["population"]==PINS[R58/"state_requests.json"]
    assert sha(r62/"prefix_index.csv")==ledger["sha256"]
    rows=defaultdict(list)
    for r in table(r62/"prefix_index.csv"):
        rows[r["stage"],r["slug"]].append(r)
    assert set(rows)==set(task) and sum(map(len,rows.values()))==1623
    for key,rr in rows.items():
        assert {(int(r["arch"]),r["anchor"]) for r in rr}=={(a,b) for a in sel[key] for b in ("source","base02","base08")}
    return task,rows,ledger

def npz_addresses(group,keys,expected_dir,allow):
    canonical=None
    for row in group:
        f=(R62/row["path"]).resolve()
        assert f.is_relative_to(expected_dir) and f.suffix==".npz"
        if allow is not None:allow.add(f)
        assert sha(f)==row["sha256"]
        with np.load(f,allow_pickle=False) as z:
            address=tuple(z[s].copy() for s in keys)
            assert all(v.dtype==np.int64 and v.ndim==1 for v in address)
        if canonical is None:canonical=address
        if not all(np.array_equal(a,b) for a,b in zip(canonical,address)):
            raise ValueError("R62 states disagree on exact input addresses")
    return canonical

def make_inputs(rows, origins, norm, causal):
    """Return the means of the carried raw CPU in the same units as features[:,3]."""
    if any(o.ndim!=1 or min(o)<95 or max(o)>=len(rows) or not (np.diff(o)>0).all() for o in origins):
        raise ValueError("invalid origin or absent history")
    time,raw=rows["timestamp"],rows["raw"]
    feats,deps=causal(time,raw,norm,return_dependencies=True)
    assert feats.shape==(len(raw),25) and np.all(deps<=np.arange(len(raw))[:,None])
    cpu=raw[:,3]
    valid=np.isfinite(cpu)&(cpu>=0)
    pos=np.maximum.accumulate(np.where(valid,np.arange(len(cpu)),-1))
    filled=np.where(pos>=0,cpu[np.maximum(0,pos)],0.)
    values=[];max_delta=np.zeros(4)
    for o in origins:
        outputs=[]
        for j,w in enumerate(WIDTHS):
            ix=o[:,None]+np.arange(1-w,1)
            assert (ix<=o[:,None]).all()
            amount=(filled[ix].mean(axis=1)/100.).astype(np.float32)
            check=feats[:,3][ix].mean(axis=1,dtype="float64")
            err=np.abs(amount.astype(np.float64)-check)
            assert np.all(err<=2*np.finfo(np.float32).eps*np.maximum(np.abs(check),np.finfo(np.float32).tiny))
            max_delta[j]=max(max_delta[j],float(err.max()))
            if w==1: assert np.array_equal(amount,feats[o,3])
            if w==5: assert np.array_equal(amount,feats[o,10])
            outputs.append(amount)
        values.append(np.stack(outputs,axis=1))
    return values,max_delta

def npz_write(path, arrays):
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            assert set(z.files)==set(arrays) and all(np.array_equal(z[k],v) for k,v in arrays.items())
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".tmp-{os.getpid()}")
    with tmp.open("wb") as f:np.savez_compressed(f,**arrays)
    tmp.replace(path)

def save_index(path, rows):
    mem=io.StringIO(newline="")
    w=csv.DictWriter(mem,fieldnames=("stage","slug","path","sha256"))
    w.writeheader();w.writerows(rows)
    data=mem.getvalue().encode()
    if path.exists():assert path.read_bytes()==data
    else:path.write_bytes(data)

def bundle(name, files):
    archive=OUT/name
    if not archive.exists():
        temp=archive.with_name(archive.name+f".tmp-{os.getpid()}")
        with tarfile.open(temp,"w:gz",compresslevel=3) as t:
            for p in files:t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
        temp.replace(archive)
    with tarfile.open(archive,"r:gz") as t:
        registered={str(f.relative_to(ROOT)):sha(f) for f in files}
        assert set(t.getnames())==set(registered)
        for m in t:
            assert m.isfile()
            with t.extractfile(m) as f:assert hashlib.file_digest(f,"sha256").hexdigest()==registered[m.name]
    return archive

def main():
    active=set_prefix_guard()
    assert not (OUT/"inputs_prefix.seal.json").exists()
    task,anchors,ledger=get_population()
    fn=load_features();norm=json.loads(NORM.read_bytes())
    entry=OUT/"input_extractor_seal.json"
    put_json(entry,dict(code=sha(Path(__file__)),widths=WIDTHS,dtype="float32",
        pins={str(p):v for p,v in PINS.items()},R62prefix=ledger["sha256"],normalization=sha(NORM),
        scope="R44 inputs, within each origin and its 95 predecessors only; no target columns exported"))
    files=[];stats=defaultdict(lambda:[0,0,0]);max_delta=np.zeros(4)
    for j,(key,c) in enumerate(sorted(task.items()),1):
        stage,slug=key
        blob=(R58/"prefixes_C" if stage=="C" else R01/"outputs"/"prefixes"/stage)/(slug+".bin")
        active.add(blob)
        assert sha(blob)==c.get("prefix_hash",c.get("prefix_sha256"))
        rows=np.frombuffer(blob.read_bytes(),dtype=DTYPE)
        assert len(rows)==c["T"]+1
        so,vo,ts,tv=npz_addresses(anchors[key],("os","ov","ts","tv"),R62/"outputs/cache_prefix",active)
        assert np.array_equal(so,np.arange(95,95+c["K"])) and vo[-1]+c["H"]==c["T"] and so[-1]+c["H"]<vo[0]
        assert np.array_equal(rows["timestamp"][so],ts) and np.array_equal(rows["timestamp"][vo],tv)
        (us,uv),err=make_inputs(rows,(so,vo),norm,fn);max_delta=np.maximum(max_delta,err)
        path=OUT/"causal_prefix"/stage/(slug+".npz")
        npz_write(path,dict(us=us,uval=uv,os=so,ov=vo,ts=ts,tv=tv))
        files.append(dict(stage=stage,slug=slug,path=str(path.relative_to(ROOT)),sha256=sha(path)))
        stats[stage][0]+=1;stats[stage][1]+=len(so);stats[stage][2]+=len(vo)
        if j%40==0:print("inputs prefix",j,"/ 320",flush=True)
    idx=OUT/"inputs_prefix.csv"
    save_index(idx,files)
    pack=bundle("inputs_prefix.tar.gz",[idx,*[ROOT/x["path"] for x in files]])
    seal=OUT/"inputs_prefix.seal.json"
    put_json(seal,dict(status="PASS",utc=datetime.now(timezone.utc).isoformat(),sources=sha(entry),
        sha256=sha(idx),archive=sha(pack),bytes=pack.stat().st_size,rows=len(files),matched_arch_anchors=1623,
        unique_r44_instances=541,stage_case_support_validation=dict(stats),widths=WIDTHS,exact_last_cpu_column3=True,
        exact_mean5_column10=True,max_abs_diff_from_mean_of_rounded_input=max_delta.tolist(),future_inputs=[]))
    print("SEALED INPUTS",sha(seal),seal.read_text(),flush=True)

if __name__=="__main__":
    main()
