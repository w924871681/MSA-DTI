"""Exact architecture-specialized response probes and compressed multi-step probe.

All routines are device-aware (CPU and CUDA) and preserve exact numerical semantics:
  - One-step (H = 1):
      * Exact per-sequence Jacobians for GRU (batched gate backward),
        TCN (hooked Conv1d unfold + bmm), and MLP (batched autograd).
      * Exact refreshed 5-block x 10-step virtual update in kernel dual form.
      * Exact forward-mode Jacobian-vector products (JVP) using TCN receptive-field
        slicing, analytic GRU gate tangent recursion, and MLP double-backward.
  - Multi-step (H > 1):
      * Compressed 5-block directional response probe using finite-difference
        directional curvature and 10 scalar clipped updates per block.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as fn


def _save_rng_state(device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return cpu_state, cuda_state


def _restore_rng_state(state: tuple[torch.Tensor, torch.Tensor | None], device: torch.device) -> None:
    cpu_state, cuda_state = state
    torch.set_rng_state(cpu_state)
    if cuda_state is not None and device.type == "cuda":
        torch.cuda.set_rng_state(cuda_state, device)


def per_sample_jacobian(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Compute exact per-sequence scalar-output gradients for H = 1 models."""
    n = len(x)
    params = list(model.parameters())
    if hasattr(model, "rnn"):
        r = model.rnn
        w = {
            k: v.detach().unsqueeze(0).expand(n, *v.shape).requires_grad_()
            for k, v in model.named_parameters()
        }
        cur = x
        for layer in range(r.num_layers):
            def _w(key: str) -> torch.Tensor:
                return w[f"rnn.{key}_l{layer}"]

            xx = torch.baddbmm(_w("bias_ih")[:, None, :], cur, _w("weight_ih").transpose(1, 2))
            h = cur.new_zeros(n, 1, r.hidden_size)
            seq = []
            wh = _w("weight_hh").transpose(1, 2)
            bh = _w("bias_hh")[:, None, :]
            for step_in in xx.split(1, 1):
                z1, z2, z3 = step_in.chunk(3, 2)
                a1, a2, a3 = torch.baddbmm(bh, h, wh).chunk(3, 2)
                new = (z3 + (z1 + a1).sigmoid() * a3).tanh()
                h = new + (z2 + a2).sigmoid() * (h - new)
                seq.append(h)
            if layer + 1 < r.num_layers:
                cur = fn.dropout(
                    torch.cat(seq, 1).transpose(0, 1).contiguous(),
                    p=r.dropout,
                    training=model.training,
                ).transpose(0, 1)
        y = torch.baddbmm(
            w["head.bias"].unsqueeze(1), h, w["head.weight"].transpose(1, 2)
        ).squeeze(1)
        if y.ndim != 2 or y.shape[1] != 1:
            raise ValueError(f"per_sample_jacobian expects scalar output (H=1); got {tuple(y.shape)}")
        gs = torch.autograd.grad(y.sum(), list(w.values()))
    elif hasattr(model, "blocks"):
        acts: list[tuple[nn.Module, torch.Tensor, torch.Tensor]] = []
        hooks = []

        def _stash(mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            acts.append((mod, inp[0].detach(), out))

        for mod in model.modules():
            if isinstance(mod, (nn.Conv1d, nn.Linear)):
                hooks.append(mod.register_forward_hook(_stash))
        try:
            y = model(x)
        finally:
            for hk in hooks:
                hk.remove()
        if y.ndim != 2 or y.shape[1] != 1:
            raise ValueError(f"per_sample_jacobian expects scalar output (H=1); got {tuple(y.shape)}")
        dy = torch.autograd.grad(y.sum(), [t[2] for t in acts])
        byid: dict[int, torch.Tensor] = {}
        for (mod, inp, _), g in zip(acts, dy):
            if isinstance(mod, nn.Linear):
                dw = g[:, :, None] * inp[:, None, :]
                db = g
            else:
                k = mod.kernel_size[0]
                d = mod.dilation[0]
                u = inp.unfold(-1, (k - 1) * d + 1, 1)[..., ::d].transpose(-1, -2).reshape(n, -1, g.size(-1))
                dw = torch.bmm(g, u.transpose(1, 2)).reshape(n, *mod.weight.shape)
                db = g.sum(-1)
            byid[id(mod.weight)] = dw
            byid[id(mod.bias)] = db
        gs = [byid[id(v)] for v in params]
    else:
        y = model(x)
        if y.ndim != 2 or y.shape[1] != 1:
            raise ValueError(f"per_sample_jacobian expects scalar output (H=1); got {tuple(y.shape)}")
        eye = torch.eye(n, device=y.device, dtype=y.dtype)
        gs = torch.autograd.grad(y.flatten(), params, grad_outputs=eye, is_grads_batched=True)
    return y.detach(), [g.reshape(n, -1) for g in gs]


def support_jacobian_blocks(
    model: nn.Module,
    x: torch.Tensor,
    groups: Sequence[tuple[str, Sequence[tuple[str, torch.Tensor]]]],
    fallback_fn: Callable | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Compute grouped per-sample Jacobians for H = 1 support/representative sets."""
    model.eval()
    if not hasattr(model, "rnn") and not hasattr(model, "blocks"):
        if fallback_fn is not None:
            return fallback_fn(model, x, groups)
    f, grads = per_sample_jacobian(model, x)
    by_name = {name: g for (name, _), g in zip(model.named_parameters(), grads)}
    return f, [torch.cat([by_name[k] for k, _ in group], 1) for _, group in groups]


def virtual_block_fast(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    steps: int = 10,
    lr: float = 0.02,
) -> dict[str, float]:
    """Exact kernel-dual virtual update block for H = 1 models."""
    model.train()
    f, gs = per_sample_jacobian(model, x)
    jac = torch.cat(gs, 1).double()
    kmat = jac @ jac.T
    r = y.flatten().double() - f.flatten().double()
    n = len(r)
    v = torch.zeros_like(r)
    for _ in range(int(steps)):
        e = kmat @ v - r
        norm = (2.0 / n) * torch.sqrt((e @ (kmat @ e)).clamp_min(1e-24))
        cl = (1.0 / (norm + 1e-6)).clamp(max=1.0)
        v = v - (lr / n) * cl * e
    delta = jac.T @ v
    pos = 0
    with torch.no_grad():
        for p in model.parameters():
            end = pos + p.numel()
            p.add_(delta[pos:end].view_as(p).to(p.dtype))
            pos = end
    if pos != len(delta) or not torch.isfinite(delta).all():
        raise ArithmeticError("Non-finite or misaligned virtual block parameter update")
    return {
        "kernel_trace": float(kmat.diag().mean()),
        "delta_norm": float(delta.norm()),
        "support_source_mse": float(r.square().mean()),
    }


@torch.no_grad()
def forward_jvp(
    model: nn.Module,
    x: torch.Tensor,
    dirs: Sequence[torch.Tensor],
    deriv: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Exact forward-mode Jacobian-vector product with TCN receptive-field slicing and GRU recursion."""
    w = {id(p): v for p, v in zip(model.parameters(), dirs)} if deriv else {}

    def _linear(layer: nn.Linear, inp: torch.Tensor, dinp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return layer(inp), fn.linear(inp, w[id(layer.weight)], w[id(layer.bias)]) + fn.linear(dinp, layer.weight)

    if hasattr(model, "blocks"):
        steps = [(blk.conv1.kernel_size[0] - 1) * blk.conv1.dilation[0] for blk in model.blocks]
        receptive_len = 1 + 2 * sum(steps)
        if receptive_len <= x.size(1):
            cur = x[:, -receptive_len:].transpose(1, 2).contiguous()
            dcur: torch.Tensor | None = None

            def _conv(layer: nn.Conv1d, inp: torch.Tensor, dinp: torch.Tensor | None):
                out = layer(inp)
                if not deriv:
                    return out, None
                v = fn.conv1d(inp, w[id(layer.weight)], w[id(layer.bias)], dilation=layer.dilation)
                if dinp is not None:
                    v.add_(fn.conv1d(dinp, layer.weight, dilation=layer.dilation))
                return out, v

            for blk, k_step in zip(model.blocks, steps):
                skip = cur[:, :, 2 * k_step :]
                dskip = None if dcur is None else dcur[:, :, 2 * k_step :]
                if not isinstance(blk.res, nn.Identity):
                    skip, dskip = _conv(blk.res, skip, dskip)
                z, dz = _conv(blk.conv1, cur, dcur)
                if deriv:
                    dz.mul_(z > 0)
                z, dz = _conv(blk.conv2, z.relu_(), dz)
                cur = z.add_(skip)
                if deriv:
                    dcur = dz.add_(dskip).mul_(cur > 0)
                cur.relu_()
            if not deriv:
                return model.head(cur[:, :, -1])
            return _linear(model.head, cur[:, :, -1], dcur[:, :, -1])

    if not deriv:
        return model(x)

    if hasattr(model, "rnn"):
        r = model.rnn
        cur = x
        dcur = None
        for layer in range(r.num_layers):
            wi, wh, bi, bh = [
                getattr(r, f"{key}_l{layer}") for key in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
            ]
            z = fn.linear(cur, wi, bi)
            dz = fn.linear(cur, w[id(wi)], w[id(bi)])
            if dcur is not None:
                dz.add_(fn.linear(dcur, wi))
            h = cur.new_zeros(cur.size(0), r.hidden_size)
            dh = torch.zeros_like(h)
            ys = []
            ds = []
            for xi, di in zip(z.unbind(1), dz.unbind(1)):
                xr, xg, xn = xi.chunk(3, -1)
                dr, dg, dn = di.chunk(3, -1)
                hr, hg, hn = fn.linear(h, wh, bh).chunk(3, -1)
                ar, ag, an = (fn.linear(dh, wh) + fn.linear(h, w[id(wh)], w[id(bh)])).chunk(3, -1)
                a = (xr + hr).sigmoid_()
                g = (xg + hg).sigmoid_()
                n = torch.addcmul(xn, a, hn).tanh_()
                da = (dr + ar) * a * (1.0 - a)
                dgate = (dg + ag) * g * (1.0 - g)
                dnew = (dn + da * hn + a * an) * (1.0 - n * n)
                dh = dnew + g * (dh - dnew) + dgate * (h - n)
                h = n + g * (h - n)
                if layer + 1 < r.num_layers:
                    ys.append(h)
                    ds.append(dh)
            if ys:
                cur = torch.stack(ys, 1)
                dcur = torch.stack(ds, 1)
        return _linear(model.head, h, dh)

    with torch.enable_grad():
        y = model(x)
        q = torch.zeros_like(y, requires_grad=True)
        v = torch.autograd.grad(y, list(model.parameters()), q, create_graph=True)
        return y.detach(), torch.autograd.grad(v, q, dirs)[0].detach()


def forward_jvp_batch(
    model: nn.Module,
    x_np: np.ndarray,
    dirs: Sequence[torch.Tensor],
    device: torch.device,
    chunk_size: int = 384,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate (source_pred, jvp_increment) over validation windows in chunks."""
    chunks = torch.as_tensor(x_np, device=device).split(chunk_size)
    pairs = [forward_jvp(model, t, dirs, deriv=True) for t in chunks]
    preds = torch.cat([p[0] for p in pairs]).detach().cpu().numpy().astype(np.float64)
    tangents = torch.cat([p[1] for p in pairs]).detach().cpu().numpy().astype(np.float64)
    return preds, tangents


def forward_eval_batch(
    model: nn.Module,
    x_np: np.ndarray,
    device: torch.device,
    chunk_size: int = 384,
) -> np.ndarray:
    """Evaluate predictions over validation windows using TCN receptive-field slicing when applicable."""
    chunks = torch.as_tensor(x_np, device=device).split(chunk_size)
    outs = [forward_jvp(model, t, (), deriv=False) for t in chunks]
    return torch.cat(outs).detach().cpu().numpy().astype(np.float64)


def compressed_directional_probe(
    model: nn.Module,
    xs: torch.Tensor,
    ys: torch.Tensor,
    xv: np.ndarray,
    infer_fn: Callable[[nn.Module, np.ndarray], np.ndarray],
    blocks: int = 5,
    inner_steps: int = 10,
    step_lr: float = 0.01,
) -> np.ndarray:
    """Compressed multi-step response probe (5 blocks x 10 clipped scalar steps along -grad).

    Avoids materializing the full multi-step support Jacobian by estimating directional
    curvature along the negative support gradient via one matched-RNG forward probe per block.
    """
    device = xs.device
    params = list(model.parameters())
    for _ in range(int(blocks)):
        model.train()
        rng = _save_rng_state(device)
        f = model(xs)
        grads = torch.autograd.grad(((f - ys) ** 2).mean(), params)
        with torch.no_grad():
            ss = sum(float(v.double().square().sum()) for v in grads)
            for p, g in zip(params, grads):
                p.add_(g, alpha=-step_lr)
            _restore_rng_state(rng, device)
            dy = (model(xs).double() - f.double()) / step_lr
            lam = 2.0 * float(dy.square().mean()) / max(ss, 1e-30)
            t = 0.0
            grad_norm = ss ** 0.5
            for _ in range(int(inner_steps)):
                u = 1.0 - lam * t
                t += step_lr * u * min(1.0, 1.0 / (abs(u) * grad_norm + 1e-6))
            for p, g in zip(params, grads):
                p.add_(g, alpha=step_lr - t)
    return infer_fn(model, xv).astype(np.float64)
