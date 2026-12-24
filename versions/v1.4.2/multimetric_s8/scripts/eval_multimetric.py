"""Stage 2 (single-thread CPU workers, PyTorch 2.5.1):
Multi-Metric Digital Twin Evaluation on Bitbrains E (30 VMs x 4 tasks x 3 budgets = 360 deployments)
+ Paired Single-Thread CPU Instantiation Timing on Bitbrains Timing (24 VMs x 4 tasks x 3 budgets = 288 pairs).

Target outputs: [CPU usage (col 3), Network Rx throughput (col 8), Network Tx throughput (col 9)]
Horizons: h_step in {1, 4} -> H_out in {3, 12} scalar outputs
Support sizes: K in {10, 20}
Budgets: Tight (1.5M, 30k), Medium (5M, 100k), Loose (20M, 500k)
Fixed-method protocol:
  - Selection (H_out > 1): exact frozen higher-dimensional directional response probe (5 blocks x 10 steps,
    lr=0.01, eps=0.01, grad clip 1.0) + top-3 shortlist fine-tuning (B_ver=3, T=50, lr=0.01).
  - Adaptation (SPA): exact frozen 5-state early stopping (lr=0.02), 22-config initial readout,
    optional single-channel routing (orig vs single-channel routing of col 3 / col 8 / col 9 via Eq. 9
    and response reconstruction, exact SHA-256 topology invariance verified), and exact multi-scale
    output calibration per output row using that metric's own causal averages (w in {1, 5, 20, 96}).
"""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["MSADTI_DEVICE"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import concurrent.futures
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)

PKG_ROOT = Path(__file__).resolve().parents[1]
REPRO_ROOT = Path(os.environ.get("MSADTI_REPRO_ROOT", str(PKG_ROOT.parent)))
RAW_DIR = Path(os.environ.get("MSADTI_BITBRAINS_RAW_DIR", str(REPRO_ROOT / "raw_fastStorage")))
CKPT_DIR = Path(os.environ.get("MSADTI_MM_CKPT_DIR", str(PKG_ROOT / "mm_checkpoints")))
OUT_DIR = Path(os.environ.get("MSADTI_MM_OUT_DIR", str(PKG_ROOT / "build" / "rerun")))

sys.path[:0] = [str(REPRO_ROOT), str(REPRO_ROOT / "runtime")]

import common as co
import run_targets as a
from msa_dti_native.features import causal_features, raw_role_bounds
from msa_dti_v13 import adaptation as spa_lib, config as cfg, probes as probe, selection as sel

NORM = json.loads((REPRO_ROOT / "runtime" / "protocol" / "E" / "normalization.json").read_text(encoding="utf-8"))
E_CASES = co.cases("E")
T_CASES = a.read(REPRO_ROOT / "inputs" / "timing.json")
PROFILES = json.loads((CKPT_DIR / "mm_profiles.json").read_text())
BANK = list(cfg.CANDIDATE_BANK)
TIERS = list(cfg.DEPLOYMENT_BUDGETS)  # ['tight', 'medium', 'loose']
TARGET_COLS = (3, 8, 9)
METRIC_NAMES = ("CPU", "NetRx", "NetTx")


def feasible_positions(H_out: int, budget: str) -> list[int]:
    fmax, pmax = cfg.DEPLOYMENT_BUDGETS[budget]
    return [
        j
        for j, arch in enumerate(BANK)
        if PROFILES[str(H_out)][str(arch)]["operations"] <= fmax
        and PROFILES[str(H_out)][str(arch)]["parameters"] <= pmax
    ]


def tie_key(H_out: int, arch: int) -> tuple[int, int, int]:
    pr = PROFILES[str(H_out)][str(arch)]
    return (int(pr["parameters"]), int(pr["operations"]), int(arch))


def load_source(H_out: int, arch: int, seed: int):
    obj = torch.load(CKPT_DIR / f"H{H_out}" / f"A{arch}.pt", map_location="cpu", weights_only=False)
    return co.rt.build(arch, H_out, obj["state_dict"], seed)


def scale_target(raw_metrics: np.ndarray, col: int) -> np.ndarray:
    v = raw_metrics[:, col].astype(np.float64)
    if col == 3:
        return v / 100.0
    scale = float(NORM["log1p_q99_scales_by_raw_column"][col])
    return np.log1p(v) / scale


def load_vm_series(vm_id: str, native_start: int, n_rows: int):
    key = vm_id.split(":")[-1]
    raw_lines = []
    with (RAW_DIR / f"{key}.csv").open("rb") as f:
        next(f)
        skipped = 0
        for line in f:
            if not line.strip():
                continue
            if skipped < native_start:
                skipped += 1
                continue
            raw_lines.append(line)
            if len(raw_lines) >= n_rows:
                break
    arr = np.array([[float(v) for v in ln.split(b";")] for ln in raw_lines], dtype=np.float64)
    return arr[:, 0].astype(np.int64), arr[:, 1:]


def build_mm_task(c, include_future: bool = True):
    h_step, K, T, B = int(c["H"]), int(c["K"]), int(c["T"]), int(c["B"])
    H_out = len(TARGET_COLS) * h_step
    bounds = raw_role_bounds(h_step, K)
    n_need = (T + B + h_step + 2) if include_future else (T + 1)
    ts, raw = load_vm_series(c["VM"], int(c["native_start"]), n_need)
    feat = causal_features(ts, raw, NORM)
    scaled_cols = [scale_target(raw, col) for col in TARGET_COLS]

    def get_xy(origins):
        ix = origins[:, None] + np.arange(1, h_step + 1)
        valid = np.ones(len(origins), dtype=bool)
        for col in TARGET_COLS:
            vals = raw[ix, col]
            valid &= np.all(np.isfinite(vals) & (vals >= 0), axis=1)
        vo = origins[valid]
        parts = [sc[vo[:, None] + np.arange(1, h_step + 1)].astype(np.float32) for sc in scaled_cols]
        y = np.concatenate(parts, axis=1)
        x = np.stack([feat[i - 95 : i + 1] for i in vo]).astype(np.float32)
        return x, y

    so = np.arange(95, 95 + K, dtype=np.int64)
    lo, hi = bounds["validation"]
    vo = np.arange(lo + 95, hi - h_step, dtype=np.int64)
    Xs, ys = get_xy(so)
    Xv, yv = get_xy(vo)
    out = dict(Xs=Xs, ys=ys, Xv=Xv, yv=yv, h_step=h_step, H_out=H_out)
    if include_future:
        eo = np.arange(T, T + B, dtype=np.int64)
        Xe, ye = get_xy(eo)
        out["Xe"] = Xe
        out["ye"] = ye
    return out


def causal_summaries_for_col(x_arr: np.ndarray, col: int) -> np.ndarray:
    seq = np.asarray(x_arr[:, :, col], dtype=np.float64)
    return np.column_stack((seq[:, -1], seq[:, -5:].mean(axis=1), seq[:, -20:].mean(axis=1), seq.mean(axis=1)))


def fit_standalone_multi(Xs: np.ndarray, ys: np.ndarray, Xv: np.ndarray, yv: np.ndarray, Xe: np.ndarray, h_step: int):
    """Exact per-metric analogue of Standalone-CPU (Supp S3)."""
    preds_e = []
    for m_idx, col in enumerate(TARGET_COLS):
        sl = slice(m_idx * h_step, (m_idx + 1) * h_step)
        us = causal_summaries_for_col(Xs, col)
        uv = causal_summaries_for_col(Xv, col)
        ue = causal_summaries_for_col(Xe, col)
        ys_m, yv_m = ys[:, sl].astype(np.float64), yv[:, sl].astype(np.float64)
        H = h_step
        rows = []
        sx = np.column_stack((us, np.ones(len(us))))
        vx = np.column_stack((uv, np.ones(len(uv))))
        ex = np.column_stack((ue, np.ones(len(ue))))
        for j in (0, 1, 2, 3, None):
            ref = np.zeros((H, 5))
            if j is None:
                ref[:, -1] = ys_m.mean(axis=0)
            else:
                ref[:, j] = 1.0
            rows.append(ref)
            res = ys_m - sx @ ref.T
            ss = np.maximum(uv.std(axis=0), 1e-6)
            mu = us.mean(axis=0)
            z = (us - mu) / ss
            for lam in (0.01, 0.1, 1.0, 10.0, 100.0):
                coef = np.linalg.solve(z.T @ z / len(us) + lam * np.eye(4), z.T @ (res - res.mean(axis=0)) / len(us)) / ss[:, None]
                h_row = ref.copy()
                h_row[:, :4] += coef.T
                h_row[:, -1] += res.mean(axis=0) - mu @ coef
                rows.append(h_row)
        for a_i in range(3):
            for b_i in range(a_i + 1, 4):
                for eta in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
                    q = np.zeros((H, 5))
                    q[:, a_i] = eta
                    q[:, b_i] = 1.0 - eta
                    rows.append(q)
                    q2 = q.copy()
                    q2[:, -1] += ys_m.mean(axis=0) - (sx @ q2.T).mean(axis=0)
                    rows.append(q2)
        par = np.stack(rows)
        costs = np.stack([np.square(vx @ q.T - yv_m).mean(axis=0) for q in rows])
        idx = (costs <= costs.min(axis=0) + 1e-14).argmax(axis=0)
        chosen = par[idx, np.arange(H)].astype(np.float64)
        preds_e.append((ex @ chosen.T).astype(np.float32))
    return np.concatenate(preds_e, axis=1)


def adapt_model_spa_multimetric(
    model: torch.nn.Module,
    family: str,
    base_state: dict[str, torch.Tensor],
    xs_np: np.ndarray,
    ys_np: np.ndarray,
    xv_np: np.ndarray,
    yv_np: np.ndarray,
    h_step: int,
) -> dict:
    """Exact multi-metric extension of frozen adapt_model_spa (zero extra params/ops, exact SHA-256 topology invariance).
    Each metric block (CPU col 3, NetRx col 8, NetTx col 9) is calibrated per output row using that metric's own
    causal summaries (1, 5, 20, 96 steps). Candidate backbones: unmodified `orig` plus single-channel routed
    variants (`route_CPU`, `route_NetRx`, `route_NetTx`), each routing 1 existing hidden channel via Eq. (9).
    """
    dev = torch.device("cpu")
    model.to(dev)
    model.load_state_dict(base_state, strict=True)
    topo_before = spa_lib.topology_signature(model)

    xs_t = torch.as_tensor(xs_np, dtype=torch.float32, device=dev)
    xv_t = torch.as_tensor(xv_np, dtype=torch.float32, device=dev)
    ys64 = np.asarray(ys_np, dtype=np.float64)
    yv64 = np.asarray(yv_np, dtype=np.float64)

    us_by_m = [causal_summaries_for_col(xs_np, col) for col in TARGET_COLS]
    uv_by_m = [causal_summaries_for_col(xv_np, col) for col in TARGET_COLS]

    head_name, hs32, ps32, W0, b0 = spa_lib.extract_hidden_and_pred(model, xs_t)
    _, hv32, pv32, _, _ = spa_lib.extract_hidden_and_pred(model, xv_t)
    hs64, hv64 = hs32.astype(np.float64), hv32.astype(np.float64)
    ps64, pv64 = ps32.astype(np.float64), pv32.astype(np.float64)
    W64, b64 = W0.astype(np.float64), b0.astype(np.float64)
    d = hv64.shape[1]

    # Step 1: Frozen 22-config initial readout across all H_out outputs
    W_resp, b_resp, _, _ = spa_lib.fit_initial_readout(hs64, ps64, ys64, hv64, pv64, yv64, W64, b64)
    low_sc, _ = spa_lib.channel_importance(hv32, W_resp, ridge=float(cfg.FROZEN_HYPERPARAMETERS["channel_importance_ridge"]))

    def calibrate_backbone(bname: str, b_hs64, b_hv64, b_pv64, routed_m_idx=None, j_star=None, ch_scale=1.0):
        W_parts, b_parts = [], []
        mses = []
        for m_idx in range(len(TARGET_COLS)):
            sl = slice(m_idx * h_step, (m_idx + 1) * h_step)
            us_m, uv_m = us_by_m[m_idx], uv_by_m[m_idx]
            orig_aug_m = spa_lib.augment_head(W0[sl], b0[sl])
            resp_aug_m = spa_lib.augment_head(W_resp[sl], b_resp[sl])
            teacher_s_m = ps64[:, sl] + spa_lib.eval_head(hs64, us_m, resp_aug_m - orig_aug_m)
            teacher_v_m = pv64[:, sl] + spa_lib.eval_head(hv64, uv_m, resp_aug_m - orig_aug_m)

            if bname == "orig":
                lf, ll, lp = spa_lib.native_proposals(hs64, hv64, teacher_s_m, teacher_v_m, ys64[:, sl], us_m, uv_m, resp_aug_m)
                l_scores = spa_lib.per_horizon_mse(
                    np.column_stack((hv64, uv_m)),
                    yv64[:, sl],
                    pv64[:, sl],
                    orig_aug_m[:, :-1],
                    orig_aug_m[:, -1],
                    lp[:, :, :-1],
                    lp[:, :, -1],
                )
                r_m = spa_lib.multi_scale_calibration(
                    "orig", b_hs64, b_hv64, us_m, uv_m, ys64[:, sl], yv64[:, sl],
                    teacher_s_m, teacher_v_m, b_pv64[:, sl], resp_aug_m, orig_aug_m,
                    legacy_bank=(lf, ll, lp, l_scores),
                )
            else:
                # Routed backbone: pass routed channel directly for the routed metric, and still reconstruct p' for all metrics
                if routed_m_idx == m_idx:
                    r_m = spa_lib.multi_scale_calibration(
                        bname, b_hs64, b_hv64, us_m, uv_m, ys64[:, sl], yv64[:, sl],
                        teacher_s_m, teacher_v_m, b_pv64[:, sl], resp_aug_m, orig_aug_m,
                        routed_channel=j_star, channel_scale=ch_scale, routed_width=1,
                    )
                else:
                    # Non-routed metric on this routed backbone: reconstruct p' excluding j_star, project levels from b_hv64
                    levels = spa_lib.project_known(b_hv64, uv_m)
                    base_m = spa_lib.reconstruct_response(b_hv64, uv_m, teacher_v_m, resp_aug_m, j_star)
                    sx_m = spa_lib.eval_head(b_hs64, us_m, base_m)
                    vx_m = spa_lib.eval_head(b_hv64, uv_m, base_m)
                    fam_r, lab_r, theta_r = spa_lib._proposal_set(
                        b_hs64, b_hv64, us_m, uv_m, ys64[:, sl], sx_m, vx_m, base_m, levels, tag="r_"
                    )
                    scores_r = spa_lib.per_horizon_mse(
                        np.column_stack((b_hv64, uv_m)),
                        yv64[:, sl],
                        b_pv64[:, sl],
                        orig_aug_m[:, :-1],
                        orig_aug_m[:, -1],
                        theta_r[:, :, :-1],
                        theta_r[:, :, -1],
                    )
                    ix = np.concatenate([np.flatnonzero(fam_r == nm) for nm in spa_lib.SPA_ELIGIBLE_FAMILIES if np.any(fam_r == nm)])
                    subset = scores_r[ix]
                    chosen_ids = ix[(subset <= subset.min(axis=0, keepdims=True) + 1e-14).argmax(axis=0)]
                    hr = np.arange(h_step)
                    theta = theta_r[chosen_ids, hr]
                    r_m = {
                        "W": theta[:, :d].astype(np.float32),
                        "b": theta[:, -1].astype(np.float32),
                        "val_mse": float(scores_r[chosen_ids, hr].mean()),
                    }
            W_parts.append(r_m["W"])
            b_parts.append(r_m["b"])
            mses.append(r_m["val_mse"])
        return {
            "body": bname,
            "W": np.vstack(W_parts).astype(np.float32),
            "b": np.concatenate(b_parts).astype(np.float32),
            "val_mse": float(np.mean(mses)),
        }

    routed_states = {"orig": {k: v.detach().cpu().clone() for k, v in base_state.items()}}
    body_results = [calibrate_backbone("orig", hs64, hv64, pv64)]

    for m_idx, (m_name, feat_col) in enumerate(zip(METRIC_NAMES, TARGET_COLS)):
        valid = spa_lib.routable_channels(model, family, d, feat_col)
        j_star = min(valid, key=lambda j: (float(low_sc[j]), j))
        sd_r, ch_scale = spa_lib.rewrite_single_channel(model, base_state, family, j_star, feat_col)
        model.load_state_dict(sd_r, strict=True)
        _, r_hs32, _, _, _ = spa_lib.extract_hidden_and_pred(model, xs_t)
        _, r_hv32, r_pv32, _, _ = spa_lib.extract_hidden_and_pred(model, xv_t)
        bname = f"route_{m_name}"
        routed_states[bname] = sd_r
        body_results.append(
            calibrate_backbone(
                bname,
                r_hs32.astype(np.float64),
                r_hv32.astype(np.float64),
                r_pv32.astype(np.float64),
                routed_m_idx=m_idx,
                j_star=j_star,
                ch_scale=ch_scale,
            )
        )

    best_val = min(r["val_mse"] for r in body_results)
    winner = next(r for r in body_results if r["val_mse"] <= best_val + 1e-14)
    win_body = winner["body"]

    deployed_sd = {k: v.detach().cpu().clone() for k, v in routed_states[win_body].items()}
    deployed_sd[f"{head_name}.weight"] = torch.from_numpy(winner["W"].copy()).to(deployed_sd[f"{head_name}.weight"].dtype)
    deployed_sd[f"{head_name}.bias"] = torch.from_numpy(winner["b"].copy()).to(deployed_sd[f"{head_name}.bias"].dtype)

    model.load_state_dict(deployed_sd, strict=True)
    topo_after = spa_lib.topology_signature(model)
    topo_invariant = (
        topo_before["sha"] == topo_after["sha"]
        and topo_before["numel"] == topo_after["numel"]
        and topo_before["denseMultiplyAccumulates"] == topo_after["denseMultiplyAccumulates"]
    )
    if not topo_invariant:
        raise RuntimeError("Multi-metric SPA topology invariance check failed!")

    return {
        "selected_body": win_body,
        "val_mse": winner["val_mse"],
        "deployed_state_dict": deployed_sd,
        "topology_invariant": topo_invariant,
    }


def eval_metrics(pred: np.ndarray, truth: np.ndarray, h_step: int) -> dict:
    err = pred.astype(np.float64) - truth.astype(np.float64)
    sq = np.square(err)
    win_mse = sq.mean(axis=1)
    n = len(win_mse)
    k10 = max(1, int(round(0.1 * n)))
    per_metric_mse = {}
    per_metric_mae = {}
    for m_idx, m_name in enumerate(METRIC_NAMES):
        sl = slice(m_idx * h_step, (m_idx + 1) * h_step)
        per_metric_mse[m_name] = float(sq[:, sl].mean())
        per_metric_mae[m_name] = float(np.abs(err[:, sl]).mean())
    return {
        "mse": float(sq.mean()),
        "mae": float(np.abs(err).mean()),
        "worst10": float(np.sort(win_mse)[-k10:].mean()),
        "per_metric_mse": per_metric_mse,
        "per_metric_mae": per_metric_mae,
    }


def run_spa_for_arch(c, data, arch: int):
    H_out, h_step = data["H_out"], data["h_step"]
    m = load_source(H_out, arch, int(c["seed"]))
    with co.rt.candidate_backend_context(co.rt.ARCH[arch], co.DEV, "gru-native"):
        _, body, _ = a.early_stop_base02(
            m,
            co.cpu_state(m),
            torch.from_numpy(data["Xs"]),
            torch.from_numpy(data["ys"]),
            torch.from_numpy(data["Xv"]),
            data["yv"],
            seed=int(c["seed"]),
        )
        res = adapt_model_spa_multimetric(
            m, co.rt.ARCH[arch].family, body, data["Xs"], data["ys"], data["Xv"], data["yv"], h_step
        )
        m.load_state_dict(res["deployed_state_dict"], strict=True)
    return m, res


def eval_one_e_task(c):
    torch.set_num_threads(1)
    data = build_mm_task(c, include_future=True)
    h_step, H_out = data["h_step"], data["H_out"]

    # Precompute for all 19 bank models + A39: zero-step val MSE, directional probe val MSE, Std FT val & eval metrics
    zero_val = {}
    probe_val = {}
    ft_val = {}
    ft_eval = {}

    for arch in BANK:
        m0 = load_source(H_out, arch, int(c["seed"]))
        # Zero-step validation MSE (full validation set)
        zero_val[arch] = float(np.square(co.infer(m0, data["Xv"], arch).astype(np.float64) - data["yv"].astype(np.float64)).mean())

        # Directional response probe (exact frozen compressed_directional_probe)
        m_p = load_source(H_out, arch, int(c["seed"]))
        with co.rt.candidate_backend_context(co.rt.ARCH[arch], co.DEV, "gru-native"):
            yp = probe.compressed_directional_probe(
                m_p,
                torch.as_tensor(data["Xs"]),
                torch.as_tensor(data["ys"]),
                data["Xv"],
                lambda model, x, _a=arch: co.infer(model, x, _a),
            )
        probe_val[arch] = float(np.square(yp.astype(np.float64) - data["yv"].astype(np.float64)).mean())

        # Standard fine-tuning (50 SGD steps, lr=0.01)
        m_ft = co.adapt(load_source(H_out, arch, int(c["seed"])), c, arch, dict(Xs=data["Xs"], ys=data["ys"]))
        ft_val[arch] = float(np.square(co.infer(m_ft, data["Xv"], arch).astype(np.float64) - data["yv"].astype(np.float64)).mean())
        ft_eval[arch] = eval_metrics(co.infer(m_ft, data["Xe"], arch), data["ye"], h_step)

    # PT-FT (fixed A39 + Std FT)
    m39 = co.adapt(load_source(H_out, 39, int(c["seed"])), c, 39, dict(Xs=data["Xs"], ys=data["ys"]))
    ptft_eval = eval_metrics(co.infer(m39, data["Xe"], 39), data["ye"], h_step)
    p39 = PROFILES[str(H_out)]["39"]

    # Standalone-Multi
    sm_pred = fit_standalone_multi(data["Xs"], data["ys"], data["Xv"], data["yv"], data["Xe"], h_step)
    standalone_eval = eval_metrics(sm_pred, data["ye"], h_step)

    # Cache SPA fits for selected unique architectures across the 3 budgets
    spa_cache = {}
    def get_spa_eval(arch: int):
        if arch not in spa_cache:
            m_spa, res = run_spa_for_arch(c, data, arch)
            pred_e = co.infer(m_spa, data["Xe"], arch)
            ev = eval_metrics(pred_e, data["ye"], h_step)
            ev["selected_body"] = res["selected_body"]
            ev["topology_invariant"] = bool(res["topology_invariant"])
            spa_cache[arch] = ev
        return spa_cache[arch]

    budget_rows = {}
    for b in TIERS:
        fmax, pmax = cfg.DEPLOYMENT_BUDGETS[b]
        fpos = feasible_positions(H_out, b)
        farchs = [BANK[j] for j in fpos]

        # Selectors
        zero_arch = min(farchs, key=lambda ar: (zero_val[ar], *tie_key(H_out, ar)))
        full_arch = min(farchs, key=lambda ar: (ft_val[ar], *tie_key(H_out, ar)))
        # MSA-DTI higher-dim path: rank feasible by directional probe, verify top-3 by Std FT val MSE
        shortlist = sorted(farchs, key=lambda ar: (probe_val[ar], *tie_key(H_out, ar)))[: min(3, len(farchs))]
        msa_arch = min(shortlist, key=lambda ar: (ft_val[ar], *tie_key(H_out, ar)))

        # Verify hard deployment compliance
        def compliant(ar: int) -> bool:
            pr = PROFILES[str(H_out)][str(ar)]
            return pr["operations"] <= fmax and pr["parameters"] <= pmax

        budget_rows[b] = {
            "n_feasible": len(farchs),
            "ptft_compliant": p39["operations"] <= fmax and p39["parameters"] <= pmax,
            "ptft_eval": ptft_eval,
            "standalone_eval": standalone_eval,
            "zero_arch": int(zero_arch),
            "zero_ft": ft_eval[zero_arch],
            "zero_spa": get_spa_eval(zero_arch),
            "full_arch": int(full_arch),
            "full_ft": ft_eval[full_arch],
            "full_spa": get_spa_eval(full_arch),
            "msa_arch": int(msa_arch),
            "msa_shortlist": [int(x) for x in shortlist],
            "msa_matches_fullval": bool(msa_arch == full_arch),
            "msa_compliant": bool(compliant(msa_arch)),
            "msa_ft": ft_eval[msa_arch],
            "msa_spa": get_spa_eval(msa_arch),
        }

    return {
        "slug": c["slug"],
        "VM": c["VM"],
        "H_step": h_step,
        "H_out": H_out,
        "K": int(c["K"]),
        "budgets": budget_rows,
    }


def time_one_pair(args):
    idx, c, b = args
    torch.set_num_threads(1)
    clock = time.perf_counter
    data = build_mm_task(c, include_future=False)
    H_out, h_step = data["H_out"], data["h_step"]
    fpos = feasible_positions(H_out, b)
    farchs = [BANK[j] for j in fpos]

    def run_ft(arch: int) -> float:
        m = co.adapt(load_source(H_out, arch, int(c["seed"])), c, arch, dict(Xs=data["Xs"], ys=data["ys"]))
        return float(np.square(co.infer(m, data["Xv"], arch).astype(np.float64) - data["yv"].astype(np.float64)).mean())

    def run_probe(arch: int) -> float:
        m = load_source(H_out, arch, int(c["seed"]))
        with co.rt.candidate_backend_context(co.rt.ARCH[arch], co.DEV, "gru-native"):
            yp = probe.compressed_directional_probe(
                m, torch.as_tensor(data["Xs"]), torch.as_tensor(data["ys"]),
                data["Xv"], lambda model, x, _a=arch: co.infer(model, x, _a),
            )
        return float(np.square(yp.astype(np.float64) - data["yv"].astype(np.float64)).mean())

    def sel_full():
        scores = {ar: run_ft(ar) for ar in farchs}
        return min(farchs, key=lambda ar: (scores[ar], *tie_key(H_out, ar)))

    def sel_msa():
        ps = {ar: run_probe(ar) for ar in farchs}
        short = sorted(farchs, key=lambda ar: (ps[ar], *tie_key(H_out, ar)))[: min(3, len(farchs))]
        vs = {ar: run_ft(ar) for ar in short}
        return min(short, key=lambda ar: (vs[ar], *tie_key(H_out, ar)))

    def sel_zero():
        zs = {
            ar: float(np.square(co.infer(load_source(H_out, ar, int(c["seed"])), data["Xv"], ar).astype(np.float64) - data["yv"].astype(np.float64)).mean())
            for ar in farchs
        }
        return min(farchs, key=lambda ar: (zs[ar], *tie_key(H_out, ar)))

    # Warmup once per worker? Already tiny overhead; alternate order for pairing fairness
    order = ["proposed", "full"] if idx % 2 == 0 else ["full", "proposed"]
    res = {}
    for name in order:
        t0 = clock()
        arch = sel_msa() if name == "proposed" else sel_full()
        t1 = clock()
        _, spa_r = run_spa_for_arch(c, data, arch)
        t2 = clock()
        res[name] = {
            "arch": int(arch),
            "select": t1 - t0,
            "adapt": t2 - t1,
            "total": t2 - t0,
            "topology_invariant": bool(spa_r["topology_invariant"]),
        }
    # Also time Zero-step-Val + SPA
    t0 = clock()
    z_arch = sel_zero()
    t1 = clock()
    _, _ = run_spa_for_arch(c, data, z_arch)
    t2 = clock()
    res["zero"] = {"arch": int(z_arch), "select": t1 - t0, "adapt": t2 - t1, "total": t2 - t0}
    return {
        "slug": c["slug"],
        "VM": c["VM"],
        "H_step": h_step,
        "H_out": H_out,
        "K": int(c["K"]),
        "budget": b,
        "timing": res,
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode in ("eval", "all"):
        t0 = time.perf_counter()
        rows = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(eval_one_e_task, E_CASES), 1):
                rows.append(r)
                if i % 15 == 0 or i == len(E_CASES):
                    print(f"[mm-eval] {i}/{len(E_CASES)} tasks ({time.perf_counter()-t0:.1f}s)", flush=True)
        (out_dir / "mm_bitbrains_e_rows.json").write_text(json.dumps(rows))
        print(f"[mm-eval] DONE in {time.perf_counter()-t0:.1f}s", flush=True)

    if mode in ("timing", "all"):
        t0 = time.perf_counter()
        # Use all 24 Bitbrains Timing VMs x 4 tasks x 3 budgets = 288 paired measurements (exact Table 3 cohort!)
        work = [(i, c, b) for i, (c, b) in enumerate((c, b) for c in T_CASES for b in TIERS)]
        t_rows = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(time_one_pair, work), 1):
                t_rows.append(r)
                if i % 36 == 0 or i == len(work):
                    print(f"[mm-timing] {i}/{len(work)} pairs ({time.perf_counter()-t0:.1f}s)", flush=True)
        (out_dir / "mm_timing_288_rows.json").write_text(json.dumps(t_rows))
        print(f"[mm-timing] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
