"""Preserve each original experiment's causal-load precision contract."""
from common import np, read, carrier, RAW, DTYPE, hashlib
from standalone import causal_cpu_levels


def raw_cpu_levels(raw, origins):
    """R63 input63.make_inputs: carried raw CPU -> means -> /100 -> float32.

    Computing means from already-rounded network feature windows is numerically
    different. No future value is consulted: each mean ends at its own origin.
    """
    origins=np.asarray(origins,dtype=np.int64)
    assert origins.ndim==1 and len(origins) and origins.min()>=95 and origins.max()<len(raw)
    cpu=raw[:,3]
    valid=np.isfinite(cpu)&(cpu>=0)
    pos=np.maximum.accumulate(np.where(valid,np.arange(len(cpu)),-1))
    filled=np.where(pos>=0,cpu[np.maximum(0,pos)],0.)
    outputs=[]
    for width in (1,5,20,96):
        ix=origins[:,None]+np.arange(1-width,1)
        assert (ix<=origins[:,None]).all()
        outputs.append((filled[ix].mean(axis=1)/100.).astype(np.float32))
    return np.stack(outputs,axis=1)


def prefix_levels(stage, pre):
    if stage=='ufcg':
        # R119 and the supplementary closure use the public window adapter.
        return causal_cpu_levels(pre['Xs']),causal_cpu_levels(pre['Xv'])
    assert stage in ('C','E','azure')
    result=[]
    for origins in (pre['support_origins'],pre['origins']):
        values=raw_cpu_levels(pre['raw'],origins)
        assert np.array_equal(values[:,0],pre['features'][origins,3])
        assert np.array_equal(values[:,1],pre['features'][origins,10])
        result.append(values.astype(np.float64))
    return tuple(result)


def future_levels(stage,c,x,valid,seal_path,expected_carrier_sha256):
    assert read(seal_path)['status']=='SEALED'
    if stage=='ufcg':return causal_cpu_levels(x[valid])
    assert stage in ('E','azure')
    payload=carrier(stage,c,RAW,allow_future=True)
    assert hashlib.sha256(payload).hexdigest()==expected_carrier_sha256
    raw=np.frombuffer(payload,dtype=DTYPE)['raw']
    origins=np.arange(c['T'],c['T']+c['B'],dtype=np.int64)[valid]
    return raw_cpu_levels(raw,origins).astype(np.float64)


def contract(stage):
    return ('R119: means from float32 network input windows promoted to float64'
        if stage=='ufcg' else 'R63: raw CPU means /100, float32 export, float64 head fitting')
