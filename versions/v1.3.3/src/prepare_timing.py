"""Reconstruct only the observed prefix of each timing task from the provider ZIP."""
import numpy as np,json,hashlib,sys,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cases=json.loads((root/'inputs/timing.json').read_bytes())
with zipfile.ZipFile(sys.argv[1]) as z:
 for c in cases:
  key=c['VM'].split(':')[-1]
  with z.open('fastStorage/2013-8/'+key+'.csv') as f:
   next(f)
   stream=(line for line in f if line.strip())
   for _ in range(c['native_start']):next(stream)
   x=np.array([[float(v) for v in next(stream).split(b';')] for j in range(c['T']+1)],np.float64)
  a=np.empty(len(x),dtype=[('timestamp','<i8'),('raw','<f8',(10,))])
  a['timestamp']=x[:,0];a['raw']=x[:,1:]
  assert hashlib.sha256(a.tobytes()).hexdigest()==c['prefix_hash']
  dest=root/'inputs/timing'/c['slug']/'prefix.bin'
  dest.parent.mkdir(parents=True,exist_ok=True)
  dest.write_bytes(a.tobytes())
print('Verified',len(cases),'timing prefixes')
