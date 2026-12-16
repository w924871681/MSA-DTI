import numpy as np
def causal_cpu_levels(x_arr):

    cpu_seq = x_arr[:, :, 3].astype(np.float64)  # [N, 96]
    u1 = cpu_seq[:, -1]
    u5 = cpu_seq[:, -5:].mean(axis=1)
    u20 = cpu_seq[:, -20:].mean(axis=1)
    u96 = cpu_seq.mean(axis=1)
    return np.column_stack((u1, u5, u20, u96))
def raw_cpu_levels(raw, origins):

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

        return causal_cpu_levels(pre['Xs']),causal_cpu_levels(pre['Xv'])
    assert stage in ('C','E','azure')
    result=[]
    for origins in (pre['support_origins'],pre['origins']):
        values=raw_cpu_levels(pre['raw'],origins)
        assert np.array_equal(values[:,0],pre['features'][origins,3])
        assert np.array_equal(values[:,1],pre['features'][origins,10])
        result.append(values.astype(np.float64))
    return tuple(result)
