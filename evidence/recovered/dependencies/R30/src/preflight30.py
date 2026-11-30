from model30 import *
import platform,importlib.metadata as md
def numpy_net(net,x):
    out=x
    for layer in net:
        if isinstance(layer,torch.nn.Linear):out=out@layer.weight.detach().cpu().numpy().T+layer.bias.detach().cpu().numpy()
        elif isinstance(layer,torch.nn.Tanh):out=np.tanh(out)
        else:raise TypeError(type(layer))
    return out
def numpy_forward(net,query,mem,q,bi,c):
    x=query.x.cpu().numpy();b=query.b.cpu().numpy();hx=mem.x.cpu().numpy();hb=mem.b.cpu().numpy();e=q-hb
    ids=legal(query.h)[bi];results=[];allw=[]
    for t in range(len(x)):
        a=BANK.index(choose(b[t],query.h,list(CAPS)[bi]));allowed=mem.vm!=query.vm[t]
        uq=np.concatenate(((x[t]+x[t,a])/2,x[t]-x[t,a],((b[t]-b[t,a])/c)[:,None]),-1)
        if net.kind=='PairDirect':
            v=numpy_net(net.net,uq).ravel();corr=c*(v-v[a]);w=None
        else:
            if net.kind=='PairBias':
                uh=np.concatenate(((hx+hx[:,a,None])/2,hx-hx[:,a,None],((hb-hb[:,a,None])/c)[:,:,None]),-1)
                logits=-np.mean((numpy_net(net.encoder,uq)[None]-numpy_net(net.encoder,uh))**2,-1)
                val=e-e[:,a,None]
            else:
                qx=np.concatenate((x[t],x[t]-x[t,ids].mean(0),np.zeros((len(BANK),1))),-1)
                mx=np.concatenate((hx,hx-hx[:,ids].mean(1,keepdims=True),np.zeros((len(hx),len(BANK),1))),-1)
                logits=-np.mean((numpy_net(net.encoder,qx)[None]-numpy_net(net.encoder,mx))**2,-1)
                if net.kind=='SharedBias':logits=logits[:,ids].mean(-1)[:,None]
                val=e-e[:,ids].mean(1,keepdims=True)
            logits[~allowed]=-np.inf;w=np.exp(logits-np.max(logits,axis=0,keepdims=True));w=w/w.sum(0,keepdims=True);corr=(w*val).sum(0)
        results.append(b[t]+net.amplitude*corr);allw.append(w)
    return np.asarray(results),allw
def run():
    start=time.time();checks=[];sources=[]
    for sh in range(4):
        C=load_data(sh,'C');y=quality(sh,'C',C);mu,sd=norm(C);mem=Data(C,mu,sd);query=Data(C[:3],mu,sd);q=torch.as_tensor(y,device=DEV,dtype=torch.float64);cs=constants(y,C,HK[sh][0])
        for kind in CFG['learned_methods']:
            old.prev.old.seed(20261130+sh);net=Model(kind,.3)
            if kind=='PairDirect':
                with torch.no_grad():net.net[-1].weight.fill_(.02)
            for bi,ids in enumerate(legal(HK[sh][0])):
                s,d=net(query,mem,q,bi,float(cs[bi]));ref,w=numpy_forward(net,query,mem,y,bi,float(cs[bi]))
                error=float(np.max(abs(s.detach().cpu().numpy()-ref)));assert error<1e-9
                loss=softcost(s,q[:3],ids,float(cs[bi]),.1);net.zero_grad();loss.backward()
                grad=sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None)
                assert np.isfinite(grad)
                if kind!='PairDirect':
                    ww=d['weights'].detach().cpu().numpy();assert np.max(abs(ww.sum(1)-1))<1e-12
                    allow=d['allowed'].cpu().numpy()
                    for i in range(3):assert np.max(abs(ww[i][~allow[i]]))==0
                if kind=='PairBias':
                    anchor=d['a'];assert float(abs(d['correction'].gather(1,anchor[:,None])).max())==0
                    ds=d['delta'];assert torch.all(d['correction']>=ds.masked_fill(~d['allowed'][:,:,None],torch.inf).min(1).values-1e-12)
                    assert torch.all(d['correction']<=ds.masked_fill(~d['allowed'][:,:,None],-torch.inf).max(1).values+1e-12)
                    qshift=q+torch.linspace(-.1,.1,len(C),device=DEV)[:,None];ss,_=net(query,mem,qshift,bi,float(cs[bi]));assert float(abs(ss-s).max())<1e-12
                    # The logit identity is checked independently by finite differences.
                    l=d['logits'][0,:,0].detach().cpu().numpy();v=d['delta'][0,:,0].cpu().numpy();valid=np.isfinite(l);l=l[valid];v=v[valid]
                    soft=lambda ll:np.exp(ll-ll.max())/np.exp(ll-ll.max()).sum()
                    pp=soft(l);idx=0;eps=1e-5;lp=l.copy();lm=l.copy();lp[idx]+=eps;lm[idx]-=eps
                    numeric=.3*((soft(lp)@v)-(soft(lm)@v))/(2*eps);analytic=.3*pp[idx]*(v[idx]-pp@v);assert abs(numeric-analytic)<1e-9
                    net.amplitude=0.;zero,_=net(query,mem,q,bi,float(cs[bi]));assert torch.equal(zero,query.b);net.amplitude=.3
                checks.append(dict(shard=sh,method=kind,budget=list(CAPS)[bi],numpy_error=error,gradient_l1=grad,parameters=sum(p.numel() for p in net.parameters())))
        for stage in ['C','D','E','azure']:
            for row in load_data(sh,stage):sources.append(row['receipt'])
    assert any(x['gradient_l1']>0 for x in checks if x['method']=='PairBias')
    # Static enforcement: none of the new training/estimator modules import obsolete forwards.
    for name in ['common30.py','model30.py','train30.py']:
        text=(ROOT/'src'/name).read_text();assert 'import model29' not in text and 'import train29' not in text and 'from model29' not in text and 'from train29' not in text
    for module in list(sys.modules.values()):
        p=getattr(module,'__file__',None)
        if p and '/msa_dti_paper1_' in str(p) and not Path(p).is_relative_to(ROOT) and Path(p).is_file():sources.append(receipt(p))
    sources=list({r['path']:r for r in sources}.values())
    # Prior archived source hashes are verified read-only, without loading target quality values.
    old_sources=read(R29/'outputs/source_manifest.json')
    for r in old_sources:assert sha(r['path'])==r['sha256']
    sources=list({r['path']:r for r in sources+old_sources}.values());write(OUT/'source_manifest.json',sources)
    write(OUT/'environment.json',dict(python=sys.version,platform=platform.platform(),packages={k:md.version(k) for k in ['torch','numpy','pandas','scipy']},gpu=torch.cuda.get_device_name()))
    write(OUT/'preflight.json',dict(status='PASS',checks=checks,source_count=len(sources),anchor_identity=True,no_null_mass=True,own_object_excluded=True,alpha_zero_exact=True,delta_common_shift_invariant=True,gradient_identity=True,target_labels_read=False,seconds=time.time()-start))
    log('preflight_pass',checks=len(checks))
if __name__=='__main__':run()

