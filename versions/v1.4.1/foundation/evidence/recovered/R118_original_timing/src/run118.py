"""R118: Dedicated single-GPU / single-CPU end-to-end onboarding & deployment latency benchmark."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for env_name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env_name] = "1"

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
BASE = ROOT.parent
R01 = BASE / "r01_20261115_0412"
R28 = BASE / "r28_20261117"
R49 = BASE / "r49_evidence_20261120"
R58 = BASE / "r58_adapt_20261120"
R59 = BASE / "r59_terminal_update_20261120"
R62 = BASE / "r62_readout_20261121"
R63 = BASE / "r63_causal_level_20261121"
R64 = BASE / "r64_native_channel_20261121"

for p in (R64 / "src", R63 / "src", R62 / "src", R59 / "src", R58 / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def virtual_block(model, x, y, steps, dev):
    model.train()
    params = list(model.parameters())
    f = model(x).reshape(-1)
    n = f.numel()
    eye = torch.eye(n, device=dev, dtype=f.dtype)
    jac = torch.autograd.grad(f, params, grad_outputs=eye, is_grads_batched=True)
    j = torch.cat([g.reshape(n, -1) for g in jac], 1).double()
    k = j @ j.T
    r = y.reshape(-1).double() - f.detach().double()
    v = torch.zeros_like(r)
    for _ in range(steps):
        e = k @ v - r
        norm = (2.0 / n) * torch.sqrt((e @ (k @ e)).clamp_min(1e-24))
        cl = torch.minimum(torch.ones_like(norm), 1.0 / (norm + 1e-6))
        v = v - (0.02 / n) * cl * e
    delta = j.T @ v
    pos = 0
    with torch.no_grad():
        for par in params:
            size = par.numel()
            par.add_(delta[pos:pos + size].reshape_as(par).to(par.dtype))
            pos += size


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import states58 as s58
    import states59 as s59
    import readout62 as r62
    import fit62 as f62
    import fit63 as f63
    import route64 as r64
    import heads64 as h64

    s58.science()
    u = s58.u
    dev = u.DEVICE
    norm = s58.jread(s58.CODE / "protocol/E/normalization.json")
    cfg = s58.jread(R01 / "outputs/config.json")
    bank = cfg["bank"]  # 19 architectures
    d49 = pd.read_csv(R49 / "outputs/decisions.csv.gz")
    causal_pref_df = pd.read_csv(R63 / "outputs/inputs_prefix.csv").set_index(["stage", "slug"])

    # Get exact feasible sets per (H, budget) from frozen R36 priority()
    sys.path.insert(0, str(BASE / "r36_20261118/src"))
    from select36 import priority, old as old36
    feas_sets = {}
    for H in (1, 4):
        for bi, bname in enumerate(("tight", "medium", "loose")):
            feas_sets[(H, bname)] = [int(old36.BANK[idx]) for idx in priority(H, bi)]
    print("Feasible counts:", {k: len(v) for k, v in feas_sets.items()}, flush=True)

    # Pick 6 deterministic representative centers (first 3 E, first 3 azure sorted by VM)
    e_vms = sorted(d49[d49.stage == "E"]["VM"].unique())[:3]
    a_vms = sorted(d49[d49.stage == "azure"]["VM"].unique())[:3]
    case_map = {(st, c["slug"]): c for st in ("E", "azure") for c in s58.cases(st)}

    bench_cases = []
    for st, vms in (("E", e_vms), ("azure", a_vms)):
        for vm in vms:
            for H, K in ((1, 10), (4, 20)):
                row = d49[(d49.stage == st) & (d49.VM == vm) & (d49.H == H) & (d49.K == K) & (d49.budget == "medium")].iloc[0]
                bench_cases.append((st, row["slug"], vm, H, K, int(row["R44"])))

    # Warm-up CUDA
    st0, slug0, _, H0, _, arch0 = bench_cases[0]
    t0_data = r62.prefix_data({"stage": st0, "c": case_map[(st0, slug0)]}, norm)
    orig0, _ = s58.source(H0, arch0)
    m0 = u.build(arch0, H0, orig0, case_map[(st0, slug0)]["seed"])
    _ = s58.infer(m0, t0_data["xv"][:64], arch0)
    sync()

    sel_rows = []
    inst_rows = []
    inf_rows = []

    for st, slug, vm, H, K, r44_arch in bench_cases:
        c = case_map[(st, slug)]
        task = {"stage": st, "c": c}
        data = r62.prefix_data(task, norm)
        xs_t, xv_t = data["xs"], data["xv"]
        ys_t = torch.as_tensor(data["ys"], device=dev)
        ys_np = np.asarray(data["ys"], dtype=np.float64)
        yv_np = np.asarray(data["yv"], dtype=np.float64)

        ca = causal_pref_df.loc[(st, slug)]
        with np.load((R63 / ca["path"]).resolve(), allow_pickle=False) as z:
            us = z["us"].astype(np.float64)
            uv = z["uval"].astype(np.float64)

        # Time each candidate ONCE on this (center, H, K) for each selection method, then aggregate by budget!
        per_cand = {}
        for arch in bank:
            original, _ = s58.source(H, arch)

            # 1. Zero-step-val: forward xv only
            torch.cuda.reset_peak_memory_stats(dev)
            sync()
            t0 = time.perf_counter()
            m = u.build(arch, H, original, c["seed"])
            _ = s58.infer(m, xv_t, arch)
            sync()
            t_zero = time.perf_counter() - t0
            vram_zero = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

            # 2. Full-val: real 50-step SGD (lr=0.01) + forward xv
            torch.cuda.reset_peak_memory_stats(dev)
            sync()
            t0 = time.perf_counter()
            m = u.build(arch, H, original, c["seed"])
            with u.candidate_backend_context(u.ARCH[arch], dev, "gru-native"):
                u.seed(c["seed"])
                opt = torch.optim.SGD(m.parameters(), lr=0.01)
                for _ in range(50):
                    m.train()
                    opt.zero_grad(set_to_none=True)
                    ((m(xs_t) - ys_t) ** 2).mean().backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
            _ = s58.infer(m, xv_t, arch)
            sync()
            t_full = time.perf_counter() - t0
            vram_full = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

            # 3. NTK-P: 1-shot 50 virtual steps (block=50) + forward xv
            torch.cuda.reset_peak_memory_stats(dev)
            sync()
            t0 = time.perf_counter()
            m = u.build(arch, H, original, c["seed"])
            with u.candidate_backend_context(u.ARCH[arch], dev, "gru-native"):
                virtual_block(m, xs_t, ys_t, 50, dev)
            _ = s58.infer(m, xv_t, arch)
            sync()
            t_ntk = time.perf_counter() - t0
            vram_ntk = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

            # 4. R44 Step-1 probe: 5 blocks x 10 virtual steps + forward xv
            torch.cuda.reset_peak_memory_stats(dev)
            sync()
            t0 = time.perf_counter()
            m = u.build(arch, H, original, c["seed"])
            with u.candidate_backend_context(u.ARCH[arch], dev, "gru-native"):
                for _ in range(5):
                    virtual_block(m, xs_t, ys_t, 10, dev)
            _ = s58.infer(m, xv_t, arch)
            sync()
            t_r44_probe = time.perf_counter() - t0
            vram_r44 = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

            per_cand[arch] = dict(
                zero=t_zero, full=t_full, ntk=t_ntk, r44_probe=t_r44_probe,
                vram_zero=vram_zero, vram_full=vram_full, vram_ntk=vram_ntk, vram_r44=vram_r44,
            )

        for bname in ("tight", "medium", "loose"):
            feas = feas_sets[(H, bname)]
            sel_rows.append(dict(
                stage=st, VM=vm, slug=slug, H=H, K=K, budget=bname, n_feasible=len(feas),
                zero_step_sec=sum(per_cand[a]["zero"] for a in feas),
                full_val_sec=sum(per_cand[a]["full"] for a in feas),
                ntk_p_sec=sum(per_cand[a]["ntk"] for a in feas),
                r44_probe_sec=sum(per_cand[a]["r44_probe"] for a in feas),
                zero_vram_mb=max(per_cand[a]["vram_zero"] for a in feas),
                full_vram_mb=max(per_cand[a]["vram_full"] for a in feas),
                ntk_vram_mb=max(per_cand[a]["vram_ntk"] for a in feas),
                r44_vram_mb=max(per_cand[a]["vram_r44"] for a in feas),
            ))

        # --- Instantiation timing on R44 selected architecture ---
        arch = r44_arch
        original, _ = s58.source(H, arch)
        family = u.ARCH[arch].family

        # U50 instantiation
        torch.cuda.reset_peak_memory_stats(dev)
        sync()
        t0 = time.perf_counter()
        m_u50 = u.build(arch, H, original, c["seed"])
        with u.candidate_backend_context(u.ARCH[arch], dev, "gru-native"):
            u.seed(c["seed"])
            opt = torch.optim.SGD(m_u50.parameters(), lr=0.01)
            for _ in range(50):
                m_u50.train()
                opt.zero_grad(set_to_none=True)
                ((m_u50(xs_t) - ys_t) ** 2).mean().backward()
                torch.nn.utils.clip_grad_norm_(m_u50.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        sync()
        t_u50 = time.perf_counter() - t0
        vram_u50 = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
        topo_u50 = r64.topology(m_u50)

        # R64 instantiation (full end-to-end: base02 + 5-state check + R62 + R63 + R64 low1/low5 + head selection)
        torch.cuda.reset_peak_memory_stats(dev)
        sync()
        t0 = time.perf_counter()
        m_r64, snaps = s59.actual_control(c, arch, original, xs_t, ys_t)
        cand_states = {"b50": snaps["b50"], "b25": snaps["b25"], "b10": snaps["b10"],
                       "bW": s59.equal_midpoint(original, snaps["b50"]), "a0": original}
        order = ("b50", "b25", "b10", "bW", "a0")
        mses = []
        for nm in order:
            m_r64.load_state_dict(cand_states[nm], strict=True)
            mses.append(float(np.square(s58.infer(m_r64, xv_t, arch).astype(np.float64) - yv_np).mean()))
        best_sd = cand_states[order[int(np.argmin(mses))]]
        m_r64.load_state_dict(best_sd, strict=True)
        _, hs, ps, W0, b0, _ = r62.extract(m_r64, arch, xs_t)
        _, hv, pv, _, _, _ = r62.extract(m_r64, arch, xv_t)
        hs64, hv64, ps64, pv64 = hs.astype(np.float64), hv.astype(np.float64), ps.astype(np.float64), pv.astype(np.float64)
        W64, b64 = W0.astype(np.float64), b0.astype(np.float64)
        d = hv64.shape[1]
        sync()
        t_r64_adapt = time.perf_counter() - t0

        fams62, _, W_bank, b_bank, _ = f62.bank_for(hs64, ps64, ys_np, hv64, pv64, W64, b64)
        sc62 = f62.per_horizon(hv64, yv_np, pv64, W64, b64, W_bank, b_bank)
        resp_row = f62.pick(sc62.mean(axis=1), f62.allowed(fams62, f62.MENUS["response"]))
        W_resp, b_resp = W_bank[resp_row], b_bank[resp_row]
        orig_aug, resp_aug = f63.augment_head(W0, b0), f63.augment_head(W_resp, b_resp)
        teacher_s = ps64 + f63.eval_head(hs64, us, resp_aug - orig_aug)
        teacher_v = pv64 + f63.eval_head(hv64, uv, resp_aug - orig_aug)
        f63_fam, f63_act, f63_theta, _ = f63.proposals(hs64, hv64, teacher_s, teacher_v, ys_np, us, uv, resp_aug)
        f63_sc = f62.per_horizon(np.column_stack((hv64, uv)), yv_np, pv64, orig_aug[:, :-1], orig_aug[:, -1],
                                 f63_theta[:, :, :-1], f63_theta[:, :, -1])
        earlier = {"family": f63_fam, "action": f63_act, "theta": f63_theta, "prefix_h": f63_sc}

        low_sc, _, _ = r64.scores(hv, W_resp)
        scale = 0.05 if family == "GRU" else 1.0
        routed_feats, routed_sds, routed_meta = {}, {}, {}
        for width, feat_col in ((1, 3), (5, 10)):
            valid = r64.possible(m_r64, family, d, feat_col)
            j_star = min(valid, key=lambda j: (low_sc[j], j))
            sd_r, _, _ = r64.rewrite(m_r64, best_sd, family, j_star, feat_col)
            m_r64.load_state_dict(sd_r, strict=True)
            _, r_hs, _, _, _, _ = r62.extract(m_r64, arch, xs_t)
            _, r_hv, r_pv, _, _, _ = r62.extract(m_r64, arch, xv_t)
            bname = f"low{width}"
            routed_feats[bname] = (r_hs.astype(np.float64), r_hv.astype(np.float64), r_pv.astype(np.float64))
            routed_sds[bname] = sd_r
            routed_meta[bname] = (j_star, scale, width)

        best_val, win_body, win_theta = 1e30, "orig", None
        hr = np.arange(H)
        for bn in ("orig", "low1", "low5"):
            if bn == "orig":
                bx_s, bx_v, bx_pv, bj, bsc, bw = hs64, hv64, pv64, None, 1.0, 0
            else:
                bx_s, bx_v, bx_pv = routed_feats[bn]
                bj, bsc, bw = routed_meta[bn]
            fam, lab, par, sc, _ = h64.geometric_menus(
                bn, bx_s, bx_v, us, uv, ys_np, yv_np, teacher_s, teacher_v, bx_pv, resp_aug, orig_aug, earlier, bj, bsc, bw
            )
            ix = h64.eligible(fam, "full", bn == "orig")
            ids, val = h64.best_heads(ix, sc, "rows")
            if val < best_val:
                best_val, win_body, win_theta = val, bn, par[ids, hr]

        head_name, _ = r62.head_ref(m_r64)
        final_sd = {k: v.clone() for k, v in (best_sd if win_body == "orig" else routed_sds[win_body]).items()}
        final_sd[head_name + ".weight"] = torch.as_tensor(win_theta[:, :d], dtype=final_sd[head_name + ".weight"].dtype)
        final_sd[head_name + ".bias"] = torch.as_tensor(win_theta[:, -1], dtype=final_sd[head_name + ".bias"].dtype)
        m_r64.load_state_dict(final_sd, strict=True)
        sync()
        t_r64_total = time.perf_counter() - t0
        vram_r64 = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
        topo_r64 = r64.topology(m_r64)
        assert topo_r64["numel"] == topo_u50["numel"] and topo_r64["denseMultiplyAccumulates"] == topo_u50["denseMultiplyAccumulates"]
        assert topo_r64["sha"] == topo_u50["sha"]

        inst_rows.append(dict(
            stage=st, VM=vm, slug=slug, H=H, K=K, arch=arch, family=family, win_body=win_body,
            u50_sec=t_u50, r64_adapt_sec=t_r64_adapt, r64_head_route_sec=t_r64_total - t_r64_adapt,
            r64_total_sec=t_r64_total, u50_vram_mb=vram_u50, r64_vram_mb=vram_r64,
            params=topo_r64["numel"], MACs=topo_r64["denseMultiplyAccumulates"],
            topology_exact_match=True,
        ))

        # --- Deployed inference latency (GPU single-window & batch-256, plus single-thread CPU single-window) ---
        x1_gpu = xv_t[:1]
        xb_gpu = xv_t[:256]
        x1_cpu = x1_gpu.detach().cpu()
        m_u50.eval()
        m_r64.eval()
        with u.candidate_backend_context(u.ARCH[arch], dev, "gru-native"), torch.no_grad():
            for _ in range(20):
                _ = m_u50(x1_gpu)
                _ = m_r64(x1_gpu)
            sync()
            t0 = time.perf_counter()
            for _ in range(500):
                _ = m_u50(x1_gpu)
            sync()
            u50_gpu_ms = 1000.0 * (time.perf_counter() - t0) / 500.0

            t0 = time.perf_counter()
            for _ in range(500):
                _ = m_r64(x1_gpu)
            sync()
            r64_gpu_ms = 1000.0 * (time.perf_counter() - t0) / 500.0

            t0 = time.perf_counter()
            for _ in range(100):
                _ = m_u50(xb_gpu)
            sync()
            u50_batch_ms = 1000.0 * (time.perf_counter() - t0) / (100.0 * len(xb_gpu))

            t0 = time.perf_counter()
            for _ in range(100):
                _ = m_r64(xb_gpu)
            sync()
            r64_batch_ms = 1000.0 * (time.perf_counter() - t0) / (100.0 * len(xb_gpu))

        # CPU single-window latency
        torch.set_num_threads(1)
        m_u50_cpu = m_u50.cpu().eval()
        m_r64_cpu = m_r64.cpu().eval()
        with torch.no_grad():
            for _ in range(10):
                _ = m_u50_cpu(x1_cpu)
                _ = m_r64_cpu(x1_cpu)
            t0 = time.perf_counter()
            for _ in range(200):
                _ = m_u50_cpu(x1_cpu)
            u50_cpu_ms = 1000.0 * (time.perf_counter() - t0) / 200.0
            t0 = time.perf_counter()
            for _ in range(200):
                _ = m_r64_cpu(x1_cpu)
            r64_cpu_ms = 1000.0 * (time.perf_counter() - t0) / 200.0

        inf_rows.append(dict(
            stage=st, slug=slug, H=H, K=K, arch=arch, family=family, win_body=win_body,
            params=topo_r64["numel"], MACs=topo_r64["denseMultiplyAccumulates"],
            u50_gpu_1win_ms=u50_gpu_ms, r64_gpu_1win_ms=r64_gpu_ms,
            u50_gpu_batch_ms_per_win=u50_batch_ms, r64_gpu_batch_ms_per_win=r64_batch_ms,
            u50_cpu_1win_ms=u50_cpu_ms, r64_cpu_1win_ms=r64_cpu_ms,
        ))
        print(f"Benchmarked {st}/{slug} A{arch} ({family}) win={win_body} r64={t_r64_total:.2f}s u50={t_u50:.2f}s", flush=True)

    sel_df = pd.DataFrame(sel_rows)
    inst_df = pd.DataFrame(inst_rows)
    inf_df = pd.DataFrame(inf_rows)
    sel_df.to_csv(OUT / "selection_timing.csv", index=False)
    inst_df.to_csv(OUT / "instantiation_timing.csv", index=False)
    inf_df.to_csv(OUT / "inference_latency.csv", index=False)

    summary = dict(
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        n_cases=len(bench_cases),
        selection_by_budget=sel_df.groupby("budget")[["n_feasible", "zero_step_sec", "full_val_sec", "ntk_p_sec", "r44_probe_sec", "r44_vram_mb"]].mean().reset_index().to_dict("records"),
        instantiation_mean=inst_df[["u50_sec", "r64_adapt_sec", "r64_head_route_sec", "r64_total_sec", "u50_vram_mb", "r64_vram_mb"]].mean().to_dict(),
        inference_mean=inf_df[["u50_gpu_1win_ms", "r64_gpu_1win_ms", "u50_gpu_batch_ms_per_win", "r64_gpu_batch_ms_per_win", "u50_cpu_1win_ms", "r64_cpu_1win_ms"]].mean().to_dict(),
        all_topologies_identical=bool(inst_df["topology_exact_match"].all()),
    )
    (OUT / "summary118.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("R118 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
