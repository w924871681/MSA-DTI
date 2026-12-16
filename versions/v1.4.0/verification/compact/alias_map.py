"""Independent candidate selectors for v1.3.9 _proposal_set outputs. Preserve first family priority."""
import numpy as np
from functools import lru_cache
@lru_cache(None)
def pairs(labels):
 # Direct blend grid omega=0 at 0, omega=1 at 4. suffix fast, slow, grid, bias, mixing.
 aliases=[];seen={};ids={s:i for i,s in enumerate(labels)}
 for i,s in enumerate(labels):
  if s.startswith('r_mix_'):
   a,b,_,e,h,t=s[6:]
   if e not in '04':continue
   key=(b if e=='0' else a,h,t)
   if key in seen:aliases.append((i,seen[key],0))
   else:seen[key]=i
  if s.startswith('r_sep0_') and s.endswith('1'):
   aliases.append((i,ids[s.replace('sep0_','mix_')],1))
 assert len(aliases)==136 and sum(k for i,j,k in aliases)==72
 return tuple(np.asarray(x,dtype=int) for x in zip(*aliases))
def reduce_menu(data,mode):
 f,l,p=data
 i,j,k=pairs(tuple(l))
 ok=np.all(p[i].view('u4')==p[j].view('u4'),axis=(1,2))
 if mode=='guarded':
  remove=i[ok]
 elif mode=='algebraic':
  remove=i
 elif mode=='72':
  remove=i[k==1]
 else:raise ValueError(mode)
 keep=np.ones(len(f),bool);keep[remove]=False
 return (f[keep],l[keep],p[keep]),(int((~ok & (k==0)).sum()),int((~ok & (k==1)).sum()),int(len(remove)))

