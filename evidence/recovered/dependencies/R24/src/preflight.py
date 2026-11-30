from diagnostics import *
def main():
    tic=time.time();cas,C,y=prepare(0,'C');mu,sd=norm(C);b=pack21(C[:2]);seed(20261124);net=Net('Response-decision-new')
    d,de,a=net(b,mu,sd);err=float((d-b['d0']).abs().max());assert err<1e-12
    newer=Net30('Response-decision-new')
    with torch.no_grad():
        newer.net[0].weight.zero_();newer.net[0].weight[:,:22]=net.net[0].weight;newer.net[0].bias.copy_(net.net[0].bias);newer.net[2].load_state_dict(net.net[2].state_dict())
    bb=dict(b,feature21=torch.cat([b['feature21'],torch.zeros((*b['feature21'].shape[:-1],8),device=DEV)],-1))
    dd,_,_=newer(bb,torch.cat([mu,torch.zeros(8,device=DEV)]),torch.cat([sd,torch.ones(8,device=DEV)]));assert float((dd-d).abs().max())<1e-12
    z=torch.zeros_like(b['mask'],requires_grad=True);d1,_,_=coefficients_score(b,z.exp()*b['mask']);val=soft_regret(d1,torch.as_tensor(y[:2],device=DEV),b['scale'],1,1.)
    val.backward();assert torch.isfinite(z.grad).all()
    ck=load(R21/'outputs/shared_witness_0_Response-geometry_0.pt');net.load_state_dict(ck['state']);bc=pack21(C)
    with torch.no_grad():dc,_,_=net(bc,mu,sd)
    desired,terms=terms_for(dc.cpu().numpy(),y,1,bc['scale'].cpu().numpy());selfloss=float(imitation(dc,bc,terms));assert selfloss<1e-16
    write(OUT/'preflight.json',dict(status='PASS',fixed_score_error=err,padded_control_equivalence=True,finite_backward=True,self_witness_loss=selfloss,parameters=sum(v.numel() for v in net.parameters()),seconds=time.time()-tic,torch=torch.__version__,numpy=np.__version__,python=sys.version))
    print('R24_PREFLIGHT_PASS',flush=True)
if __name__=='__main__':main()
