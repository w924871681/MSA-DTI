"""Check cached C/D reuse records against the current fixed-U protocol."""
import sys
sys.dont_write_bytecode=True
import io,zipfile,tarfile,json,time
import numpy as np
import torch
import run as r

records=[]
with tarfile.open(r.BIT) as bt,zipfile.ZipFile(r.SUPPLEMENT) as zz:
    with tarfile.open(fileobj=io.BytesIO(zz.read('pipeline_results.tar'))) as dt:
        for stage,h,k,i in [('C',1,10,57),('C',4,20,31),('D',1,10,0),('D',4,20,57)]:
            c=next(c for c in r.cases(stage) if (c['H'],c['K'])==(h,k))
            d=r.prefix(stage,c);xx,yy,vv=[torch.tensor(d[t],device=r.DEVICE) for t in ['Xs','ys','Xv']]
            if stage=='C':
                j=json.loads(bt.extractfile(f'timing_s50_flow_20261104/C_real/fresh_msa/jobs/msa_A{i}_H{h}/scores.json').read())
                old=next(x['validation_mse'] for x in j['rows'] if x['slug']==c['slug'])
            else:
                j=json.loads(dt.extractfile(f"panels/n20_s2904/D/{c['slug']}.json").read())
                assert j['prefix']==c['prefix_sha256'];old=j['validation']['sgd50'][str(i)]
            m=r.u.build(i,h,r.source_state(h,i),c['seed'])
            with r.u.candidate_backend_context(r.u.ARCH[i],r.DEVICE,'gru-native'):
                r.u.seed(c['seed']);opt=torch.optim.SGD(m.parameters(),lr=.01)
                for _ in range(50):
                    m.train();opt.zero_grad(set_to_none=True);torch.mean((m(xx)-yy)**2).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            y=r.infer(m,vv,i);fresh=float(np.square(y.astype(np.float64)-d['yv'].astype(np.float64)).mean())
            records.append(dict(stage=stage,slug=c['slug'],arch=i,archived=old,fresh=fresh,absolute_drift=abs(old-fresh)))
            print(records[-1],flush=True)
r.write(r.OUT/'reuse_source_protocol_checks.json',dict(records=records,
    status='PASS' if all(x['absolute_drift']<1e-6 for x in records) else 'REVIEW_REQUIRED',
    scope='Four anchor adaptations only; not a fresh reproduction of every archived candidate-task pair.'))
