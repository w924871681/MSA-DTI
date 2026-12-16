"""Exactness check of v1.3 forward-mode JVP and per-sample Jacobians on frozen H = 1 bank models.

For one MLP, one TCN and one GRU per family (all 19 bank models when --all), compare
  * v1.3 per_sample_jacobian against explicit per-sample autograd;
  * v1.3 forward_jvp (TCN receptive-field slicing / GRU tangent recursion) against the
    reverse-over-reverse JVP used in v1.2 (response_math.jvp_many);
  * v1.3 forward_eval (TCN slicing) against the plain forward pass.
Random inputs of the deployed shape (96 x 25) are used; no target data are read.
"""

import os
import sys
from pathlib import Path

os.environ["MSADTI_DEVICE"] = "cpu"
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "foundation" / "code"
sys.path[:0] = [str(ROOT), str(ROOT / "runtime")]
torch.set_num_threads(1)

from msa_dti_native import runtime as rt  # noqa: E402
from msa_dti_v13.config import ARCHITECTURE_FAMILY, CANDIDATE_BANK  # noqa: E402
from msa_dti_v13.probes import forward_jvp, per_sample_jacobian  # noqa: E402


def reverse_jvp(model, x, dirs):
    params = list(model.parameters())
    out = model(x)
    dummy = torch.zeros_like(out, requires_grad=True)
    gs = torch.autograd.grad(out, params, grad_outputs=dummy, create_graph=True)
    prod = sum((g * v).sum() for g, v in zip(gs, dirs))
    return out.detach(), torch.autograd.grad(prod, dummy)[0].detach()


archs = CANDIDATE_BANK if "--all" in sys.argv else (0, 13, 27, 45, 55, 61)
torch.manual_seed(0)
x = torch.rand(48, 96, 25)
rows = []
for i in archs:
    obj = torch.load(PUB / f"data/checkpoints/H1/A{i}.pt", map_location="cpu", weights_only=True)
    state = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
    m = rt.build(i, 1, state, 2904)
    m.eval()
    dirs = [torch.randn_like(p) * 1e-2 for p in m.parameters()]
    with rt.candidate_backend_context(rt.ARCH[i], torch.device("cpu"), "gru-native"):
        f_ref, t_ref = reverse_jvp(m, x, dirs)
        f_new, t_new = forward_jvp(m, x, dirs, deriv=True)
        e_new = forward_jvp(m, x, (), deriv=False)
        _, g_new = per_sample_jacobian(m, x[:12])
        params = list(m.parameters())
        g_ref = []
        for r in range(12):
            gr = torch.autograd.grad(m(x[r : r + 1]).sum(), params)
            g_ref.append(torch.cat([g.reshape(-1) for g in gr]))
        g_ref = torch.stack(g_ref)
        g_cat = torch.cat(g_new, 1)
    rel = lambda a, b: float(((a - b).abs() / (1 + b.abs())).max())  # noqa: E731
    rows.append(
        (
            i,
            ARCHITECTURE_FAMILY[i],
            rel(f_new, f_ref),
            rel(t_new, t_ref),
            rel(e_new, f_ref),
            rel(g_cat, g_ref),
        )
    )
    print(
        f"A{i:<3d} {ARCHITECTURE_FAMILY[i]}  fwd {rows[-1][2]:.2e}  jvp {rows[-1][3]:.2e}  eval {rows[-1][4]:.2e}  jac {rows[-1][5]:.2e}",
        flush=True,
    )

worst = max(max(r[2:]) for r in rows)
print("MAX RELATIVE ERROR", f"{worst:.3e}")
assert worst < 5e-5, worst
print("All comparisons within tolerance", len(rows))
