"""Stage 1 (GPU/CPU, deterministic PyTorch 2.5.1):
Train source checkpoints for Multi-Metric Digital Twin Forecasting on Bitbrains Source20:
  Target metrics: [CPU usage (col 3), Network Rx throughput (col 8), Network Tx throughput (col 9)]
  Horizons: h_step in {1, 4} -> H_out = 3 * h_step in {3, 12} scalar outputs
  Architectures: exact 19 frozen bank models (CANDIDATE_BANK) + A39 (PT-FT) = 20 models per horizon
  Training recipe: exact paper_source recipe (20 source VMs x 100 windows from first 24h,
                   50 epochs, Adam lr=1e-3, batches 64+36, deterministic seeds).
"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
REPRO_ROOT = Path(os.environ.get("MSADTI_REPRO_ROOT", str(PKG_ROOT.parent)))
RAW_DIR = Path(os.environ.get("MSADTI_BITBRAINS_RAW_DIR", str(REPRO_ROOT / "raw_fastStorage")))
CKPT_DIR = Path(os.environ.get("MSADTI_MM_CKPT_DIR", str(PKG_ROOT / "mm_checkpoints")))

sys.path[:0] = [str(REPRO_ROOT), str(REPRO_ROOT / "runtime")]

from core.config import load_and_merge
from core.methods.ours.stage2_runtime import candidate_backend_context, configure_stage2_runtime
from core.space import build_model, enumerate_A_base, profile_arch
from msa_dti_native.features import causal_features
from msa_dti_v13.config import CANDIDATE_BANK, DEPLOYMENT_BUDGETS

NORM = json.loads((REPRO_ROOT / "runtime" / "protocol" / "E" / "normalization.json").read_text(encoding="utf-8"))
TARGET_COLS = (3, 8, 9)
TRAIN_ARCHS = sorted(set(CANDIDATE_BANK) | {39})


def scale_target(raw_metrics: np.ndarray, col: int) -> np.ndarray:
    v = raw_metrics[:, col].astype(np.float64)
    if col == 3:
        return v / 100.0
    scale = float(NORM["log1p_q99_scales_by_raw_column"][col])
    return np.log1p(v) / scale


def load_source_vm_first24h(vm_id: str):
    key = vm_id.split(":")[-1]
    rows = []
    with (RAW_DIR / f"{key}.csv").open("rb") as f:
        next(f)
        for line in f:
            if line.strip():
                rows.append([float(v) for v in line.split(b";")])
    arr = np.array(rows, dtype=np.float64)
    t = arr[:, 0].astype(np.int64)
    raw = arr[:, 1:]
    keep = t < t[0] + 86400
    return t[keep], raw[keep]


def complete_multi_origins(raw: np.ndarray, h_step: int, L: int = 96) -> np.ndarray:
    valid = np.ones(len(raw), dtype=bool)
    for col in TARGET_COLS:
        v = raw[:, col]
        valid &= np.isfinite(v) & (v >= 0)
    origins = np.arange(L - 1, len(raw) - h_step, dtype=np.int64)
    keep = np.ones(len(origins), dtype=bool)
    for step in range(1, h_step + 1):
        keep &= valid[origins + step]
    return origins[keep]


def extract_multi_windows(t: np.ndarray, raw: np.ndarray, h_step: int, origins: np.ndarray, L: int = 96):
    feat = causal_features(t, raw, NORM)
    x = np.stack([feat[o - L + 1 : o + 1] for o in origins]).astype(np.float32)
    parts = []
    for col in TARGET_COLS:
        scaled = scale_target(raw, col)
        y_m = np.stack([scaled[o + 1 : o + h_step + 1] for o in origins]).astype(np.float32)
        parts.append(y_m)
    y = np.concatenate(parts, axis=1)
    assert np.all(np.isfinite(y)) and np.all(y >= 0)
    return x, y


def seed_all(s: int):
    random.seed(s)
    np.random.seed(s % (2**32 - 1))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def run_worker(worker_id: int, n_workers: int):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_stage2_runtime(dev, "gru-native")

    cfg = load_and_merge("ours", main_module="configs.main_cfg", methods_pkg="configs.methods", smoke=False)
    cfg.main.sim.seed = 2904
    arch_space = enumerate_A_base(cfg.main.arch)

    source_ids = NORM["source_machine_ids"]
    series = [load_source_vm_first24h(vm) for vm in source_ids]
    data_by_h = {}
    for h_step in (1, 4):
        H_out = len(TARGET_COLS) * h_step
        xs, ys = [], []
        for t, raw in series:
            elig = complete_multi_origins(raw, h_step)
            chosen = elig[np.linspace(0, len(elig) - 1, 100).astype(int)]
            x, y = extract_multi_windows(t, raw, h_step, chosen)
            # Pre-move source tensors to GPU once! Massive speedup (eliminates 80,000 H2D copies)
            xs.append(torch.from_numpy(x).to(dev).contiguous())
            ys.append(torch.from_numpy(y).to(dev).contiguous())
        data_by_h[h_step] = (H_out, xs, ys)

    jobs = [(h_step, idx) for h_step in (1, 4) for idx in TRAIN_ARCHS]
    my_jobs = [j for i, j in enumerate(jobs) if i % n_workers == worker_id]
    t0 = time.perf_counter()

    for h_step, idx in my_jobs:
        H_out, xs, ys = data_by_h[h_step]
        h_dir = CKPT_DIR / f"H{H_out}"
        h_dir.mkdir(parents=True, exist_ok=True)
        p = h_dir / f"A{idx}.pt"
        if p.exists():
            print(f"[w{worker_id}] skip existing H{H_out}/A{idx}.pt", flush=True)
            continue
        params, flops = profile_arch(arch_space[idx], L=96, input_dim=25, H=H_out, device="cpu")
        s = 2904 + 101 * H_out + idx
        seed_all(s)
        m = build_model(arch_space[idx], input_dim=25, H=H_out, L=96, device=str(dev))
        with candidate_backend_context(arch_space[idx], dev, "gru-native"):
            opt = torch.optim.Adam(m.parameters(), lr=0.001, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
            for epoch in range(50):
                order = list(range(20))
                random.Random(s + epoch).shuffle(order)
                for cid in order:
                    m_seed = int(hashlib.sha256(source_ids[cid].encode()).hexdigest()[:8], 16)
                    g = torch.Generator(device="cpu").manual_seed(s + epoch + m_seed)
                    shuf = torch.randperm(100, generator=g)
                    for b_idx in (shuf[:64], shuf[64:]):
                        m.train()
                        opt.zero_grad(set_to_none=True)
                        pred = m(xs[cid][b_idx])
                        yy = ys[cid][b_idx]
                        loss = ((pred - yy) ** 2).mean()
                        if not torch.isfinite(loss):
                            raise RuntimeError(f"Nonfinite loss H={H_out} A{idx}")
                        loss.backward()
                        opt.step()

        sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        tmp = p.with_suffix(".tmp")
        torch.save(
            {
                "state_dict": sd,
                "H_step": h_step,
                "H_out": H_out,
                "target_cols": list(TARGET_COLS),
                "arch": idx,
                "seed": s,
                "parameters": params,
                "operations": flops,
                "recipe": "per-center 50 epoch Adam MSE (exact paper_source)",
            },
            tmp,
        )
        os.replace(tmp, p)
        del m, opt
        print(f"[w{worker_id}] saved H{H_out}/A{idx}.pt ({time.perf_counter()-t0:.1f}s)", flush=True)


def finalize_profiles():
    cfg = load_and_merge("ours", main_module="configs.main_cfg", methods_pkg="configs.methods", smoke=False)
    arch_space = enumerate_A_base(cfg.main.arch)
    profiles = {}
    for h_step in (1, 4):
        H_out = len(TARGET_COLS) * h_step
        profiles[str(H_out)] = {}
        for idx in TRAIN_ARCHS:
            p = CKPT_DIR / f"H{H_out}" / f"A{idx}.pt"
            obj = torch.load(p, map_location="cpu", weights_only=False)
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            profiles[str(H_out)][str(idx)] = {
                "parameters": int(obj["parameters"]),
                "operations": int(obj["operations"]),
                "family": arch_space[idx].family,
                "sha256": sha,
            }
        feas_counts = {
            bname: sum(
                1
                for idx in CANDIDATE_BANK
                if profiles[str(H_out)][str(idx)]["operations"] <= fmax
                and profiles[str(H_out)][str(idx)]["parameters"] <= pmax
            )
            for bname, (fmax, pmax) in DEPLOYMENT_BUDGETS.items()
        }
        print(f"Verified H_out={H_out}: 20 checkpoints ready | feasible={feas_counts}", flush=True)
    (CKPT_DIR / "mm_profiles.json").write_text(json.dumps(profiles, indent=2))


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "worker":
        run_worker(int(sys.argv[2]), int(sys.argv[3]))
        return
    t0 = time.perf_counter()
    gpu_env = os.environ.get("MSADTI_TRAIN_GPUS", "0,1,2,3")
    gpus = [int(x.strip()) for x in gpu_env.split(",") if x.strip()]
    n_workers = int(os.environ.get("MSADTI_TRAIN_WORKERS", str(max(1, 2 * len(gpus)))))
    procs = []
    for wid in range(n_workers):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpus[wid % len(gpus)])
        procs.append(subprocess.Popen([sys.executable, "-Bu", __file__, "worker", str(wid), str(n_workers)], env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"Training workers failed: {codes}")
    finalize_profiles()
    print(f"All 40 multi-metric checkpoints trained & verified in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
