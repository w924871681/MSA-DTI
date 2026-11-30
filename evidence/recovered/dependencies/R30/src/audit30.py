from preflight30 import numpy_forward
from common30 import *
from model30 import Model
import argparse
def cpu_data(rows,mu,sd):
    d=Data(rows,mu,sd);d.x=d.x.cpu();d.b=d.b.cpu();d.anchors={k:v.cpu() for k,v in d.anchors.items()};return d
def scores_numpy(net,query,mem,q,cs,null=False):
    if null:return np.repeat(query.b.numpy()[:,None],len(CAPS),1)
    return np.stack([numpy_forward(net,query,mem,q,bi,float(cs[bi]))[0] for bi in range(len(CAPS))],1)
def aux_numpy(s,q,h,cs):
    vals=[]
    for bi,ids in enumerate(legal(h)):
        logits=-s[:,bi,ids]/(.1*cs[bi]);pp=np.exp(logits-logits.max(1,keepdims=True));pp/=pp.sum(1,keepdims=True)
        vals.append(float(np.mean(np.sum(pp*(q[:,ids]-q[:,ids].min(1,keepdims=True))/cs[bi],1))))
    return float(np.mean(vals))
def ordinary_numpy(query,mem,q,cs,kind,k,amp):
    x=query.x.numpy();b=query.b.numpy();hx=mem.x.numpy();hb=mem.b.numpy();out=[]
    for bi,ids in enumerate(legal(query.h)):
        rows=[]
        for ti in range(len(x)):
            a=BANK.index(choose(b[ti],query.h,list(CAPS)[bi]));allowed=mem.vm!=query.vm[ti]
            if kind in ['PairKNN','UniformPair']:
                uq=np.concatenate(((x[ti]+x[ti,a])/2,x[ti]-x[ti,a],((b[ti]-b[ti,a])/cs[bi])[:,None]),-1)
                uh=np.concatenate(((hx+hx[:,a,None])/2,hx-hx[:,a,None],((hb-hb[:,a,None])/cs[bi])[:,:,None]),-1)
                dist=np.mean((uq[None]-uh)**2,-1);ee=q-hb;values=ee-ee[:,a,None]
            else:
                qx=np.concatenate((x[ti],x[ti]-x[ti,ids].mean(0)),-1)
                mx=np.concatenate((hx,hx-hx[:,ids].mean(1,keepdims=True)),-1)
                dist=np.mean((qx[None]-mx)**2,-1)
                if kind!='IndependentKNN':dist=np.broadcast_to(dist[:,ids].mean(1)[:,None],dist.shape).copy()
                ee=q if kind=='KNNQuality' else q-hb;values=ee-ee[:,ids].mean(1,keepdims=True)
            dist[~allowed]=np.inf
            if k=='all' or kind=='UniformPair':w=np.broadcast_to((allowed/allowed.sum())[:,None],dist.shape)
            else:
                count=min(int(k),int(allowed.sum()));order=np.argsort(dist,axis=0,kind='stable')[:count];w=np.zeros_like(dist);np.put_along_axis(w,order,1/count,axis=0)
            corr=(w*values).sum(0);rows.append((1-amp)*b[ti]+amp*corr if kind=='KNNQuality' else b[ti]+amp*corr)
        out.append(rows)
    return np.stack(out,1)
def run(sh):
    tic=time.time();data={s:load_data(sh,s) for s in ['C','D','E','azure']};C,D=data['C'],data['D'];yc=quality(sh,'C',C);yd=quality(sh,'D',D);h=HK[sh][0]
    saved=read(OUT/f'scores_{sh}.json');raw={(x['stage'],x['method'],x['tag'],x['seed'],x['slug']):x for x in saved}
    fits=read(OUT/f'training_{sh}.json')+read(OUT/f'tuning_{sh}.json')
    seen=set();states=0;scored=0;maxerr=0.;maxaux=0.
    def check(stage,rows,kind,tag,seed,s):
        nonlocal scored,maxerr
        for i,r in enumerate(rows):
            v=raw[stage,kind,tag,seed,r['slug']];err=float(abs(np.asarray(v['scores'])-s[i]).max());maxerr=max(maxerr,err);assert err<1e-9
            for bi,b in enumerate(CAPS):assert choose(s[i,bi],h,b)==v['choices'][bi],(sh,stage,kind,tag,seed,r['slug'],bi)
            scored+=1
    for f in fits:
        ck=load_checkpoint(f['checkpoint']);rows=[next(r for r in C if r['slug']==slug) for slug in ck['memory_slugs']]
        mu,sd=norm(rows);assert np.array_equal(mu,ck['mu']) and np.array_equal(sd,ck['sd'])
        mem=cpu_data(rows,mu,sd);net=Model(f['kind'],f['params']['amplitude']).cpu()
        if f['checkpoint'] not in seen:
            seen.add(f['checkpoint'])
            if f['tag']=='inner':
                vr=[r for r in C if r['slug'] not in ck['memory_slugs']]
                assert set(mem.vm).isdisjoint(str(r['VM']) for r in vr)
                vy=np.asarray([yc[next(i for i,r0 in enumerate(C) if r0['slug']==r['slug'])] for r in vr])
            else:vr=D;vy=yd
            query=cpu_data(vr,mu,sd);values=[]
            for st in ck['states']:
                net.load_state_dict(st['state']);s=scores_numpy(net,query,mem,ck['q'],ck['cs'],st['null'])
                rr=actual(s,vy,h,f['validation_scales']);aux=aux_numpy(s,vy,h,f['validation_scales'])
                orig=next(t for t in f['trace'] if t['epoch']==st['epoch'])
                assert abs(rr['risk']-orig['D']['risk'])<1e-8,(f['checkpoint'],st['epoch'],'risk',rr['risk'],orig['D']['risk'])
                maxaux=max(maxaux,abs(aux-orig['Daux']));assert abs(aux-orig['Daux'])<1e-8
                values.append((rr['risk'],aux,st['epoch']));states+=1
            low=min(v[0] for v in values);best=min((v for v in values if v[0]<=low+1e-10),key=lambda v:(v[1],v[2]))
            assert best[2]==f['best_epoch'],(f['checkpoint'],best,f['best_epoch'])
        if f['tag']=='inner':continue
        net.load_state_dict(ck['best']['state'])
        for stage,rows in data.items():
            s=scores_numpy(net,cpu_data(rows,mu,sd),mem,ck['q'],ck['cs'],ck['best']['null']);check(stage,rows,f['kind'],f['tag'],f['seed'],s)
    mu,sd=norm(C);mem=cpu_data(C,mu,sd);cs=constants(yc,C,h)
    for name,p in read(OUT/f'picks_{sh}.json')['ordinary'].items():
        for stage,rows in data.items():
            s=ordinary_numpy(cpu_data(rows,mu,sd),mem,yc,cs,p['kind'],p['k'],p['amplitude'])
            check(stage,rows,'PairKNN' if name=='MatchedPairKNN' else name,'matched' if name=='MatchedPairKNN' else 'main',-1,s)
    for kind in CFG['learned_methods']:
        options=[f for f in read(OUT/f'tuning_{sh}.json') if f['kind']==kind]
        low=min(f['best']['D']['risk'] for f in options)
        pick=min(((i,f) for i,f in enumerate(options) if f['best']['D']['risk']<=low+1e-10),key=lambda v:(v[1]['best']['Daux'],v[0]))[1]
        assert pick['params']==read(OUT/f'picks_{sh}.json')['learned'][kind]
    write(OUT/f'audit_{sh}.json',dict(status='PASS',selected_score_vectors=scored,validation_states=states,unique_fits=len(seen),numpy_score_error=maxerr,numpy_aux_error=maxaux,normalization_fit_only=True,all_selected_choices_exact=True,checkpoint_and_hyperparameter_rules=True,seconds=time.time()-tic))
    log('audit_complete',shard=sh,states=states)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);run(p.parse_args().shard)

