"""Reconstruct representative data from the paper's fixed sampling input schedule."""
from common import *
from functools import lru_cache

@lru_cache(maxsize=1)
def protocol():
    obj=read(CODE/'protocol/representative_inputs.json')
    assert obj['schema']==1 and len(obj['records'])==450
    return obj['records']

def reconstruct(key,x,y,prefix_sha256=None):
    record=protocol()[key]
    assert len(x)==len(y)==record['n_full'],(key,'Input window count changed')
    if record['input_prefix_sha256'] is not None:
        assert prefix_sha256==record['input_prefix_sha256'],(key,'Prefix identity changed')
    indices=np.asarray(record['indices'],dtype=np.int64);beta=np.asarray(record['beta'],dtype=np.float32)
    assert indices.max()<len(x) and (indices>=0).all() and len(indices)==len(beta)
    z=x[indices].reshape(len(indices),-1);target=y[indices]
    for name,value in (('Z',z),('y',target)):
        if name+'_sha256' in record:
            assert str(value.dtype)==record[name+'_dtype'] and list(value.shape)==record[name+'_shape']
            assert hashlib.sha256(value.tobytes()).hexdigest()==record[name+'_sha256'],(key,name,'Reconstructed input differs')
    return dict(Z=z,beta=beta,y=target,indices=indices,n_full=np.array(len(x)))

def query(stage,c,pre):
    return reconstruct(stage+'/'+c['slug'],pre['Xv'],pre['yv'],c.get('prefix_hash',c.get('prefix_sha256')))

def source(h,x,y):return reconstruct('source/H'+str(h),x,y)
