"""Exact sample-gradient norm for independent MLP/Conv1d networks.

For Linear, ||dW_n||^2=||delta_n||^2 ||input_n||^2.
For Conv1d, dW_n is delta_n times the unfolded sample input.
Bias gradients are also included. No stochastic trace approximation is used.
"""
from nas_runtime import *
def exact_diagonal(m,head,x,forward):
    active=[];handles=[];nb=len(tuple(m.parameters()))
    def install(module,is_head):
        def hook(layer,args,out):active.append((layer,args[0],out,is_head))
        for q in module.modules():
            if isinstance(q,(torch.nn.Linear,torch.nn.Conv1d)):handles.append(q.register_forward_hook(hook))
    install(m,False);install(head,True)
    try:
        z=head(forward(m,x));gg=torch.autograd.grad(z.sum(),[q[2] for q in active],allow_unused=False)
        total=torch.zeros(len(x),device=x.device,dtype=torch.float64);heads=torch.zeros_like(total)
        for (layer,inp,out,ish),g in zip(active,gg):
            if isinstance(layer,torch.nn.Linear):
                norms=g.double().square().sum(1)*(inp.double().square().sum(1)+(1 if layer.bias is not None else 0))
            else:
                assert layer.groups==1
                unfolded=torch.nn.functional.unfold(inp.unsqueeze(2),kernel_size=(1,layer.kernel_size[0]),dilation=(1,layer.dilation[0]),padding=(0,layer.padding[0]),stride=(1,layer.stride[0]))
                weight_grad=torch.einsum('bot,bkt->bok',g.double(),unfolded.double());norms=weight_grad.square().sum((1,2))
                if layer.bias is not None:norms=norms+g.double().sum(2).square().sum(1)
            total+=norms
            if ish:heads+=norms
        return total.detach().cpu().numpy(),heads.detach().cpu().numpy()
    finally:
        for h in handles:h.remove()
