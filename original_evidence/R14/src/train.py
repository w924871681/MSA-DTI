"""Mechanism-A only. Original ListMLE / ordinal NDCG / stop rule retained."""
from common import *
import argparse

class Static(torch.nn.Module):
    def __init__(self):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(17,16),torch.nn.Tanh(),torch.nn.Linear(16,1)).double().to(DEV)
        torch.nn.init.zeros_(self.net[-1].weight);torch.nn.init.zeros_(self.net[-1].bias)
    def forward(self,feat,mask,pre):
        z=(feat*mask.unsqueeze(-1)).sum(-2)/mask.sum(-1,keepdim=True)
        z=torch.cat([z,torch.log1p(pre).unsqueeze(-1)],-1)
        return pre*torch.exp(np.log(4)*torch.tanh(self.net(z).squeeze(-1)))

def pack(rows):
    q=max(r['rq'].shape[-1] for r in rows);out={}
    for key in ['kss','kqs','rs','rq','w','feat','mask','delta','pre_q','post_q']:
        arr=[]
        for r in rows:
            v=r[key]
            if key=='kqs':v=torch.nn.functional.pad(v,(0,0,0,q-v.shape[-2]))
            elif key in ['rq','w','delta']:v=torch.nn.functional.pad(v,(0,q-v.shape[-1]))
            arr.append(v)
        out[key]=torch.stack(arr)
    return out

def model(kind):return Static() if kind=='Static-MLP' else Calibrator(kind)
def forward(net,kind,b,mu,sd):
    feat=torch.clamp((b['feat']-mu)/sd,-5,5)
    if kind=='Static-MLP':return net(feat,b['mask'],b['pre_q']),None,None
    a=net(feat,b['mask']);delta,cl=response(b['kss'],b['kqs'],b['rs'],a)
    return scores(b['rq'],delta,b['w']),delta,a

def main(sh):
    h,k=HK[sh];histories=hist();tc=[ca for ca in cases('C') if (ca['H'],ca['K'])==(h,k)];dc=[ca for ca in cases('D') if (ca['H'],ca['K'])==(h,k)]
    C=[read_cache('C',ca) for ca in tc];D=[read_cache('D',ca) for ca in dc]
    x=torch.cat([a['feat'][a['mask'].bool()] for a in C]);mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-4)
    rscale=torch.stack([(r['delta'].square()*r['w']).sum(-1).mean() for r in C]).mean().clamp_min(1e-6)
    yc=torch.tensor([[histories['C'][ca['slug']][str(i)]['assessment_mse'] for i in BANK] for ca in tc],device=DEV,dtype=torch.float64)
    yd=np.array([[histories['D'][ca['slug']][str(i)]['assessment_mse'] for i in BANK] for ca in dc])
    write(O/f'normalization_{sh}.json',dict(mean=mu.tolist(),std=sd.tolist(),response_scale=float(rscale),train_slugs=[ca['slug'] for ca in tc],information='C features only; no Q labels in response calibrator'))
    cb=[pack(C[j:j+4]) for j in range(0,len(C),4)];db=[pack(D[j:j+4]) for j in range(0,len(D),4)]
    criterion=c.ListMLELoss(top_k=5,higher_is_better=True);choices=[]
    for kind in CFG['variants']:
        for s in CFG['seeds']:
            dest=O/'checkpoints'/f'{kind}_H{h}_K{k}_s{s}.pt';info=dest.with_suffix('.json')
            if info.exists():assert sha(dest)==read(info)['sha256'];choices.append(read(info));continue
            seed(20261115+h*100+k+10000*s);net=model(kind)
            opt=torch.optim.AdamW([{'params':[p for p in net.parameters() if p.ndim>1],'weight_decay':.0001},{'params':[p for p in net.parameters() if p.ndim<=1],'weight_decay':0}],lr=.001)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=5e-6);rng=np.random.default_rng(20261115+h*100+k+10000*s)
            best=-1;bestep=0;trace=[]
            for ep in range(51):
                start=time.time();ls=[];lrank=[];lresp=[]
                if ep:
                    order=rng.permutation(len(C));net.train()
                    for st in range(0,len(order),4):
                        ids=order[st:st+4];b=pack([C[j] for j in ids]);opt.zero_grad(set_to_none=True)
                        d,de,a=forward(net,kind,b,mu,sd);ranking=criterion(-d,-yc[ids]);loss=ranking
                        resp=torch.zeros((),device=DEV,dtype=torch.float64)
                        if kind in ['Mechanism-A','Scalar-response']:
                            resp=((de-b['delta']).square()*b['w']).sum(-1).mean()/rscale;loss=loss+.1*resp
                        if a is not None:loss=loss+.001*(((a-1)*b['mask']).square().sum()/b['mask'].sum())
                        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
                        ls.append(float(loss));lrank.append(float(ranking));lresp.append(float(resp))
                    sched.step()
                net.eval()
                with torch.no_grad():
                    ds=torch.cat([forward(net,kind,b,mu,sd)[0] for b in db]).cpu().numpy()
                    cs=torch.cat([forward(net,kind,b,mu,sd)[0] for b in cb]).cpu().numpy()
                val=float(np.mean([c.ndcg(v,y) for v,y in zip(ds,yd)]));tr=float(np.mean([c.ndcg(v,y) for v,y in zip(cs,yc.cpu().numpy())]))
                rec=dict(epoch=ep,dev_ndcg5=val,train_ndcg5=tr,loss=float(np.mean(ls)) if ls else None,ranking_loss=float(np.mean(lrank)) if lrank else None,response_loss=float(np.mean(lresp)) if lresp else None,seconds=time.time()-start);trace.append(rec)
                if val>best+1e-10:
                    best=val;bestep=ep;dest.parent.mkdir(exist_ok=True);torch.save(dict(state=net.state_dict(),mean=mu,std=sd),dest)
                log('training',shard=sh,method=kind,seed=s,best_epoch=bestep,**rec)
                if ep-bestep>=15:break
            ans=dict(method=kind,seed=s,H=h,K=k,best_epoch=bestep,best_dev_ndcg5=best,trace=trace,sha256=sha(dest),parameters=sum(p.numel() for p in net.parameters()))
            write(info,ans);choices.append(ans)
    seal(O/f'training_{sh}.json',choices)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--shard',type=int,required=True);main(a.parse_args().shard)
