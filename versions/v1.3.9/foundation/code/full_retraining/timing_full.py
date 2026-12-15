"""Isolated Task C runner. Common full-bank outer clocks and exact frozen decisions."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import timing_full_runtime as cc

import numpy as np
import pandas as pd
import torch

OUT = cc.FRC / "outputs"
LOG_PATH = cc.FRC / "logs" / "run_task_C.log"
CHECKPOINT = OUT / "C_CHECKPOINT"
BUDGETS = ("tight", "medium", "loose")
METHODS = ("zero_step", "full_val", "msa")
MIB = 1024**2


def exclusive_device_snapshot():
    """Collect read-only accelerator evidence. Restrict the check to the CUDA device."""
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    requested = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    gpu = next((r for r in rows if r.split(",")[0].strip() == (requested or "0") or r.split(",")[1].strip() == requested), None)
    if gpu is None:
        raise RuntimeError(f"CUDA device cannot be mapped to NVIDIA inventory: {requested!r}")
    gpu_fields = [v.strip() for v in gpu.split(",")]
    proc = subprocess.check_output(
        ["nvidia-smi", "-i", gpu_fields[1], "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True,
    )
    entries = []
    for line in proc.splitlines():
        pid, _, name = line.partition(",")
        if pid.strip().isdigit():
            entries.append((int(pid), name.strip()))
    return dict(index=gpu_fields[0], uuid=gpu_fields[1], name=gpu_fields[2], driver=gpu_fields[3],
                memory=gpu_fields[4], visible_compute_processes=entries,
                exclusive_gpu=not any(pid != os.getpid() for pid, _ in entries))


def compact_state_hash(state):
    """Fingerprint the actual deployable state without duplicating frozen model assets."""
    digest = hashlib.sha256()
    for name, tensor in state.items():
        packed = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(packed.shape).encode())
        digest.update(str(packed.dtype).encode())
        digest.update(packed.tobytes())
    return digest.hexdigest()


def orders_for_case(profiles, h):
    orders = {b: cc.feasible_candidates(profiles, h, *cc.DEPLOYMENT_BUDGETS[b]) for b in BUDGETS}
    assert all(orders.values())
    return orders


def materialized_score_path(arch, h, seed, xs, ys, xv, labels, fit):
    if fit:
        model, _ = cc.run_sgd_trajectory(arch, h, seed, xs, ys, lr=.01, steps=50, grad_clip=1., save_steps=())
    else:
        model = cc.rt.build(arch, h, cc.load_source_state(h, arch), seed).to(cc.DEVICE)
    forecast = cc.infer_model(model, xv, arch).astype(np.float64)
    return float(np.square(forecast - labels).mean()), model


def rank_details(scores, ordered, ref_arch):
    bank = cc.CANDIDATE_BANK
    top = cc.choose_feasible_argmin(scores, ordered)
    ref_index = bank.index(ref_arch)
    top_index = bank.index(top)
    if ref_index not in ordered:
        raise ValueError(f"Frozen candidate A{ref_arch} is infeasible")
    minimum = float(scores[top_index])
    ref = float(scores[ref_index])
    return dict(pick=top, frozen=ref_arch, match=int(top == ref_arch), winner_validation_mse=minimum,
                frozen_validation_mse=ref, validation_excess_of_frozen=ref-minimum,
                exact_numeric_tie=int(top != ref_arch and minimum == ref),
                near_numeric_tie=int(top != ref_arch and abs(ref-minimum) <= max(1e-12, abs(minimum)*1e-6)))


def measure_standard(h, seed, xs, ys, xv, labels, profiles, fit):
    """Profile all 19 once. Each hard filter and budget decision is executed live."""
    cc.sync()
    torch.cuda.reset_peak_memory_stats(cc.DEVICE)
    start = time.perf_counter()
    orders = orders_for_case(profiles, h)
    eligibility_sec = time.perf_counter()-start
    inverse_rank = {b: {idx: rank for rank,idx in enumerate(o)} for b,o in orders.items()}
    scores = np.empty(len(cc.CANDIDATE_BANK), dtype=np.float64)
    candidate_times = {}
    states = {}
    best_keys = dict.fromkeys(BUDGETS, (float("inf"), float("inf")))
    for idx, arch in enumerate(cc.CANDIDATE_BANK):
        cc.sync()
        start_candidate = time.perf_counter()
        score, model = materialized_score_path(arch,h,seed,xs,ys,xv,labels,fit)
        scores[idx] = score
        if fit:
            pending = [b for b in BUDGETS if idx in inverse_rank[b] and (score, inverse_rank[b][idx]) < best_keys[b]]
            if pending:
                state = cc.clone_state_dict(model)
                for b in pending:
                    states[b] = state
                    best_keys[b] = (score, inverse_rank[b][idx])
        del model
        cc.sync()
        candidate_times[idx] = time.perf_counter()-start_candidate
    cc.sync()
    shared_end = time.perf_counter()
    pick_times, picks, cumulative = {},{},{}
    for b, order in orders.items():
        start_decide = time.perf_counter()
        picks[b] = cc.choose_feasible_argmin(scores, order)
        cc.sync()
        decided = time.perf_counter()
        pick_times[b] = decided-start_decide
        cumulative[b] = decided-start
    complete = decided-start
    peak = torch.cuda.max_memory_allocated(cc.DEVICE)/MIB
    if fit:
        assert len(states) == len(BUDGETS)
        for b in BUDGETS:
            index=cc.CANDIDATE_BANK.index(picks[b])
            assert best_keys[b] == (scores[index],inverse_rank[b][index])
    return dict(scores=scores, choices=picks, states=states, profile=shared_end-start, filter=eligibility_sec,
                decision=pick_times, cumulative=cumulative, full_three=complete, peak=peak,
                feasible_sum={b: sum(candidate_times[i] for i in o) for b,o in orders.items()})


def measure_msa(h, seed, Xv, ys, yv, xs_t, ys_t, xv_t, profiles, donors):
    """Run the frozen RGMS phases incl. actual full-bank scale and per-budget A/B."""
    H = h
    yv64 = yv.astype(np.float64)
    cc.sync()
    torch.cuda.reset_peak_memory_stats(cc.DEVICE)
    start = time.perf_counter()
    orders = orders_for_case(profiles,h)
    eligibility_sec = time.perf_counter()-start
    t_km0 = time.perf_counter()
    sp = cc.spec_weights_kmeans(Xv, yv, seed=seed, n_clusters=50)
    t_kmeans = time.perf_counter() - t_km0

    ix = sp["indices"]
    w = np.repeat(sp["beta"].astype(np.float64) / H, H)

    cand_prof_data = []
    cand_ntk_sec = {}
    cand_refreshed_sec = {}

    for bi_idx, aid in enumerate(cc.CANDIDATE_BANK):
        sd = cc.load_source_state(H, aid)
        cc.sync()
        t_c0 = time.perf_counter()

        # Substep 3a: Support Jacobian + NTK dual + JVP on Xv + finite single-step end
        m = cc.rt.build(aid, H, sd, seed).to(cc.DEVICE)
        m.eval()
        n_params = sum(p.numel() for p in m.parameters())
        with cc.rt.candidate_backend_context(cc.rt.ARCH[aid], cc.DEVICE, "gru-native"):
            params = list(m.parameters())
            fs = m(xs_t).reshape(-1)
            n_sup = fs.numel()
            eye = torch.eye(n_sup, device=cc.DEVICE, dtype=fs.dtype)
            jac = torch.autograd.grad(fs, params, grad_outputs=eye, is_grads_batched=True)
            j_mat = torch.cat([g.reshape(n_sup, -1) for g in jac], 1).double()
            kss_full = j_mat @ j_mat.T
            rs_t = torch.as_tensor(ys.reshape(-1), device=cc.DEVICE, dtype=torch.float64) - fs.detach().double()
            kss_diag_mean = float(kss_full.diag().mean().item())
            v50 = cc.ntk_dual(kss_full.unsqueeze(0), rs_t, torch.ones((1, 1), device=cc.DEVICE, dtype=torch.float64))[0]
            delta_flat = j_mat.T @ v50
            dirs = []
            pos = 0
            for p in params:
                sz = p.numel()
                dirs.append(delta_flat[pos : pos + sz].reshape_as(p).to(p.dtype).unsqueeze(0).detach())
                pos += sz
            f0_list, ntk_list = [], []
            for s_i in range(0, len(xv_t), 128):
                f_b, j_b = cc.jvp_single_dir(m, xv_t[s_i : s_i + 128], dirs)
                f0_list.append(f_b.cpu().numpy())
                ntk_list.append(j_b[0].cpu().numpy())
            src_pred = np.concatenate(f0_list, axis=0).astype(np.float64)
            ntk_inc = np.concatenate(ntk_list, axis=0).astype(np.float64)
            with torch.no_grad():
                for p, d_t in zip(params, dirs):
                    p.add_(d_t[0])
            end_inc = cc.infer_model(m, xv_t, aid).astype(np.float64) - src_pred
        cc.sync()
        t_c_ntk = time.perf_counter() - t_c0

        # Substep 3b: 5 blocks x 10 virtual steps + forward Xv
        t_r0 = time.perf_counter()
        m_j = cc.rt.build(aid, H, sd, seed).to(cc.DEVICE)
        with cc.rt.candidate_backend_context(cc.rt.ARCH[aid], cc.DEVICE, "gru-native"):
            for _ in range(5):
                cc.virtual_block(m_j, xs_t, ys_t, 10)
        jnt_inc = cc.infer_model(m_j, xv_t, aid).astype(np.float64) - src_pred
        cc.sync()
        t_c_ref = time.perf_counter() - t_r0

        cand_ntk_sec[bi_idx] = t_c_ntk
        cand_refreshed_sec[bi_idx] = t_c_ref
        cand_prof_data.append(dict(
            n_params=n_params, rs=rs_t.detach().cpu().numpy(), kss_diag_mean=kss_diag_mean,
            source=src_pred, ntk=ntk_inc, end=end_inc, joint=jnt_inc,
        ))

    # Substep 3c: Assemble 17-D features, NTK-Q scale, 4-block features
    t_f0 = time.perf_counter()
    ntkq_scores = []
    for pr in cand_prof_data:
        rq = (yv64[ix] - pr["source"][ix]).reshape(-1)
        dq = pr["ntk"][ix].reshape(-1)
        ntkq_scores.append(float(np.sum(w * np.square(rq - dq))))
    s_ntkq = max(float(np.median(ntkq_scores)), 1e-8)

    groups = np.array_split(np.arange(len(yv64)), 4)
    feats17, j_lins, block_feats = [], [], []
    rms = lambda a: float(np.sqrt(np.mean(a * a)))
    ys64 = ys.astype(np.float64)
    for pr in cand_prof_data:
        src, ntk, end, jnt = pr["source"], pr["ntk"], pr["end"], pr["joint"]
        res = yv64 - src - ntk
        dj = jnt - ntk
        de = end - ntk
        vals = np.array([
            np.mean(res ** 2), -2.0 * np.mean(res * dj), np.mean(dj ** 2),
            -2.0 * np.mean(res * de), np.mean(de ** 2),
        ], dtype=np.float64)
        rr = yv64 - src
        rs = pr["rs"]
        desc = [
            float(rs.mean()), float(rs.std()), rms(rs), float(ys64.mean()), float(ys64.std()),
            float(rr.mean()), float(rr.std()), rms(rr), float(src.mean()), float(src.std()),
            float(np.log1p(pr["n_params"])), float(np.log1p(pr["kss_diag_mean"])),
        ]
        feats17.append(np.r_[desc, np.arcsinh(vals / s_ntkq)])
        j_lins.append(float(vals[0] + vals[1] + vals[2]))
        err_b = np.square(src - yv64).mean(axis=1)
        err_a = np.square((src + jnt) - yv64).mean(axis=1)
        b_blk = np.array([float(err_b[g].mean()) for g in groups], dtype=np.float64)
        a_blk = np.array([float(err_a[g].mean()) for g in groups], dtype=np.float64)
        block_feats.append(np.r_[-a_blk, b_blk - a_blk])
    feat17_arr = np.asarray(feats17, dtype=np.float64)
    j_lin_arr = np.asarray(j_lins, dtype=np.float64)
    bfeat_arr = np.asarray(block_feats, dtype=np.float64)
    t_feat_blk = time.perf_counter() - t_f0


    cc.sync()
    shared_end = time.perf_counter()
    decisions, pick_times, cumulative = {},{},{}
    for b, order in orders.items():
        started = time.perf_counter()
        decisions[b] = cc.select_candidate(
            feat17_arr,j_lin_arr,bfeat_arr,donors["C_x"],donors["C_b"],donors["C_q"],
            donors["C_qold"],donors["C_feat"],order,k=donors["final_k"],alpha=donors["final_alpha"],
            hist_loo_k=donors["loo_k"],hist_loo_alpha=donors["loo_alpha"],
        )
        cc.sync()
        decided = time.perf_counter()
        pick_times[b] = decided-started
        cumulative[b] = decided-start
    return dict(choices=decisions,profile=shared_end-start,filter=eligibility_sec,decision=pick_times,cumulative=cumulative,
                full_three=decided-start,peak=torch.cuda.max_memory_allocated(cc.DEVICE)/MIB,
                kmeans=t_kmeans,ntk_sec=sum(cand_ntk_sec.values()),refreshed_sec=sum(cand_refreshed_sec.values()),
                features_sec=t_feat_blk, ntk_feasible={b:sum(cand_ntk_sec[i] for i in o) for b,o in orders.items()},
                refreshed_feasible={b:sum(cand_refreshed_sec[i] for i in o) for b,o in orders.items()})


def measure_medium_delivery(h,seed,ids,arrays,pref,fullval_state):
    xs_t,ys_t,xv_t=arrays
    base=ids["zero_step"]
    cc.sync()
    torch.cuda.reset_peak_memory_stats(cc.DEVICE)
    start=time.perf_counter()
    u50,_=cc.run_sgd_trajectory(base,h,seed,xs_t,ys_t,lr=.01,steps=50,grad_clip=1.,save_steps=())
    zero_state=cc.clone_state_dict(u50)
    del u50
    cc.sync()
    zero_sec=time.perf_counter()-start
    zero_peak=torch.cuda.max_memory_allocated(cc.DEVICE)/MIB

    target=ids["msa"]
    source=cc.load_source_state(h,target)
    fam=cc.ARCHITECTURE_FAMILY[target]
    cc.sync()
    torch.cuda.reset_peak_memory_stats(cc.DEVICE)
    start=time.perf_counter()
    model=cc.rt.build(target,h,source,seed).to(cc.DEVICE)
    with cc.rt.candidate_backend_context(cc.rt.ARCH[target],cc.DEVICE,"gru-native"):
        state_name,base_state,_=cc.early_stop_base02(model,source,xs_t,ys_t,xv_t,pref["yv"],seed=seed,lr=.02,steps=50)
        spa=cc.adapt_model_spa(model,fam,base_state,pref["Xs"],pref["ys"],pref["Xv"],pref["yv"],device=cc.DEVICE)
        assert spa["topology_invariant"]
        model.load_state_dict(spa["deployed_state_dict"],strict=True)
        spa_state=cc.clone_state_dict(model)
    del model
    cc.sync()
    spa_sec=time.perf_counter()-start
    spa_peak=torch.cuda.max_memory_allocated(cc.DEVICE)/MIB
    return dict(spa_med_adapt_sec=spa_sec,spa_med_vram_mb=spa_peak,zero_u50_med_adapt_sec=zero_sec,
                zero_u50_med_vram_mb=zero_peak,full_val_med_adapt_sec=0.,
                full_val_reuse=True, full_val_state_sha256=compact_state_hash(fullval_state),
                spa_state_sha256=compact_state_hash(spa_state),zero_u50_state_sha256=compact_state_hash(zero_state),
                spa_med_state=state_name,spa_med_body=spa["selected_body"])


def summarize(frame):
    rows=[]
    cols=["prefix_io_sec","zero_step_sel_sec","full_val_sel_sec","msa_full_sel_shared19_sec",
          "msa_single_budget_diag_sec","msa_feas_refreshed_only_sec","msa_fullbank_ntk_sec","msa_kmeans_sec",
          "msa_stage_ab_sec","zero_step_vram_mb","full_val_vram_mb","msa_fullbank_vram_mb",
          "zero_step_three_budgets_outer_sec","full_val_three_budgets_outer_sec","msa_three_budgets_outer_sec",
          "zero_step_feasible_component_sec","full_val_feasible_component_sec"]
    for b in BUDGETS:
        group=frame[frame.budget==b]
        row=dict(budget=b,n_cases=len(group),n_feasible=int(group.n_feasible.iloc[0]),
                 parity_matches=int(group.parity_match.sum()),zero_matches=int(group.zero_step_match.sum()),
                 full_matches=int(group.full_val_match.sum()))
        for col in cols:
            x=group[col].to_numpy(dtype=np.float64)
            row.update({col+"_mean":float(x.mean()),col+"_std":float(x.std(ddof=1)),
                        col+"_median":float(np.median(x)),col+"_iqr":float(np.percentile(x,75)-np.percentile(x,25))})
        if b=="medium":
            row.update(spa_adapt_mean_sec=float(group.spa_med_adapt_sec.mean()),
                       spa_adapt_std_sec=float(group.spa_med_adapt_sec.std(ddof=1)),
                       zero_u50_adapt_mean_sec=float(group.zero_u50_med_adapt_sec.mean()),
                       total_inst_zero_plus_u50_sec=float((group.zero_step_sel_sec+group.zero_u50_med_adapt_sec).mean()),
                       total_inst_fullval_reuse_u50_sec=float(group.full_val_sel_sec.mean()),
                       total_inst_msa_shared19_plus_spa_sec=float((group.msa_full_sel_shared19_sec+group.spa_med_adapt_sec).mean()))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    cc.prepare_run()
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true",help="Use completed case checkpoints on the same device and software")
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Task C requires the isolated CUDA timing device.")
    started_total=time.perf_counter()
    for p in (OUT/"C_TIMING_RAW.csv",OUT/"C_TIMING_SUMMARY.csv"):
        if p.exists():
            raise FileExistsError(p)
    if not args.resume:
        CHECKPOINT.mkdir(exist_ok=False)
    elif not CHECKPOINT.is_dir():
        raise FileNotFoundError(CHECKPOINT)

    device=exclusive_device_snapshot()
    cc.record_device_snapshot(device)
    env=dict(device={k:v for k,v in device.items() if k!="visible_compute_processes"},
             python=platform.python_version(),os=platform.platform(),cpu=platform.processor(),
             torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
             numpy=np.__version__,pandas=pd.__version__,sklearn=importlib.metadata.version("scikit-learn"),
             torch_threads=torch.get_num_threads(),visible=os.environ.get("CUDA_VISIBLE_DEVICES","0"),
             backend="gru-native",script_sha256=cc.sha256_file(Path(__file__)),
             baseline_selectors_source="Current run selection receipts (comparison only)",msa_selector_source="Current run selection receipts",
             make="one measured shared full-bank run per method per case, live selection on all budgets, no cached target scoring",
             order=list(METHODS))
    meta_path=CHECKPOINT/"environment.json"
    if args.resume:
        assert json.loads(meta_path.read_text(encoding="utf-8"))==env
    else:
        meta_path.write_text(json.dumps(env,indent=2)+"\n",encoding="utf-8")
    log_lines=[]
    def log(message):
        print(message,flush=True)
        log_lines.append(message)

    log(f"=== TASK C START {env} ===")
    timing118=pd.read_csv(cc.R118/"outputs"/"selection_timing.csv")
    keys=["stage","slug","budget"]
    refs=pd.read_csv(OUT/"C_REFERENCE_SELECTIONS.csv").set_index(keys)
    assert len(refs)==36 and refs.index.is_unique
    cols=["stage","VM","slug","H","K"]
    cases=timing118[timing118.budget=="medium"][cols].drop_duplicates().reset_index(drop=True)
    assert len(cases)==12 and cases.groupby(["stage","H","K"]).size().eq(3).all()
    case_path=OUT/"C_TIMING_CASES.csv"
    if args.resume:
        pd.testing.assert_frame_equal(pd.read_csv(case_path),cases)
    else:
        cases.to_csv(case_path,index=False,mode="x")
    case_map={(stage,c["slug"]):c for stage,load in [("E",cc.load_bitbrains_e_cases),("azure",cc.load_azure_cases)]
              for c in load()}
    start_io=time.perf_counter()
    profiles=cc.load_profiles()
    norm=cc.load_norm()
    for h in (1,4):
        for arch in cc.CANDIDATE_BANK:
            cc.load_source_state(h,arch)
    for sh in range(4):
        cc.load_c20_donors(sh)
    io_preload_sec=time.perf_counter()-start_io
    log(f"Preloaded 38 source weights and four donor shards in {io_preload_sec:.3f}s, excluded from timings.")

    warm=cases.iloc[0]
    c=case_map[(warm.stage,warm.slug)]
    pref=cc.prefix_selection(c,cc.R01/"outputs"/"prefixes"/warm.stage/f"{warm.slug}.bin",norm)
    model=cc.rt.build(55,int(warm.H),cc.load_source_state(int(warm.H),55),int(c["seed"])).to(cc.DEVICE)
    cc.infer_model(model,pref["Xv"][:64],55)
    del model
    cc.sync()
    log("Common CUDA warm-up completed, excluded from timings.")
    pieces=[]
    for number,row in cases.iterrows():
        checkpoint=CHECKPOINT/f"case_{number+1:02d}.csv"
        if args.resume and checkpoint.is_file():
            prior=pd.read_csv(checkpoint)
            assert len(prior)==len(BUDGETS) and set(prior.slug)=={row.slug} and set(prior.stage)=={row.stage}
            pieces.append(prior)
            continue
        cc.record_device_snapshot(exclusive_device_snapshot())
        stage,slug,h,k=row.stage,row.slug,int(row.H),int(row.K)
        c=case_map[(stage,slug)]
        seed=int(c["seed"])
        donors=cc.load_c20_donors(cc.HORIZON_SUPPORT_GRID.index((h,k)))
        start=time.perf_counter()
        path=cc.R01/"outputs"/"prefixes"/stage/f"{slug}.bin"
        assert cc.sha256_file(path)==c["prefix_hash"]
        pref=cc.prefix_selection(c,path,norm)
        arrays=tuple(torch.as_tensor(pref[key],dtype=torch.float32,device=cc.DEVICE) for key in ("Xs","ys","Xv"))
        labels=pref["yv"].astype(np.float64)
        cc.sync()
        prefix_io_sec=time.perf_counter()-start
        zero=measure_standard(h,seed,*arrays,labels,profiles,fit=False)
        full=measure_standard(h,seed,*arrays,labels,profiles,fit=True)
        msa=measure_msa(h,seed,pref["Xv"],pref["ys"],pref["yv"],*arrays,profiles,donors)
        fullval_state=full["states"]["medium"]
        medium={"zero_step":zero["choices"]["medium"],"msa":msa["choices"]["medium"]["selected_arch"]}
        delivery=measure_medium_delivery(h,seed,medium,arrays,pref,fullval_state)
        cc.record_device_snapshot(exclusive_device_snapshot())
        case=[]
        orders=orders_for_case(profiles,h)
        for b in BUDGETS:
            frozen=refs.loc[(stage,slug,b)]
            ref=int(frozen.msa_ref)
            old_full=int(frozen.r49_full)
            z=rank_details(zero["scores"],orders[b],int(frozen.zero_ref))
            f=rank_details(full["scores"],orders[b],int(frozen.full_ref))
            val=msa["choices"][b]
            r=dict(stage=stage,VM=row.VM,slug=slug,H=h,K=k,budget=b,n_feasible=len(orders[b]),
                   prefix_io_sec=prefix_io_sec, upfront_preload_sec=io_preload_sec,
                   msa_pick=val["selected_arch"],frozen_R44=ref,parity_match=int(val["selected_arch"]==ref),
                   frozen_full_val_R49=old_full,
                   full_baseline_versions_agree=int(old_full==int(frozen.full_ref)),
                   msa_initial_pick=val["initial_arch"],msa_consensus_pick=val["consensus_arch"],
                   msa_direct_margin=val["direct_margin"],msa_stage_ab_sec=msa["decision"][b],
                   rc_size=len(val["reachable_idx"]), msa_kmeans_sec=msa["kmeans"],
                   msa_feat_blk_sec=msa["features_sec"],msa_fullbank_ntk_sec=msa["ntk_sec"],
                   msa_fullbank_refreshed_sec=msa["refreshed_sec"],
                   msa_feas_refreshed_only_sec=msa["refreshed_feasible"][b],
                   msa_single_budget_diag_sec=msa["filter"]+msa["kmeans"]+msa["ntk_feasible"][b]+msa["refreshed_feasible"][b]+msa["features_sec"]+msa["decision"][b],
                   msa_fullbank_prof_sec=msa["profile"],msa_fullbank_vram_mb=msa["peak"],
                   zero_step_sel_sec=zero["profile"]+zero["decision"][b],
                   full_val_sel_sec=full["profile"]+full["decision"][b],
                   msa_full_sel_shared19_sec=msa["profile"]+msa["decision"][b],
                   zero_step_vram_mb=zero["peak"],full_val_vram_mb=full["peak"],
                   zero_step_feasible_component_sec=zero["filter"]+zero["feasible_sum"][b]+zero["decision"][b],
                   full_val_feasible_component_sec=full["filter"]+full["feasible_sum"][b]+full["decision"][b],
                   **{f"zero_step_{key}":value for key,value in z.items()},
                   **{f"full_val_{key}":value for key,value in f.items()})
            for method,result in (("zero_step",zero),("full_val",full),("msa",msa)):
                r[f"{method}_three_budgets_outer_sec"]=result["full_three"]
                r[f"{method}_outer_to_decision_sec"]=result["cumulative"][b]
                r[f"{method}_budget_filter_sec"]=result["filter"]
                r[f"{method}_budget_decision_sec"]=result["decision"][b]
            if b=="medium":
                r.update(delivery)
            case.append(r)
        complete=pd.DataFrame(case)
        complete.to_csv(checkpoint,index=False,mode="x")
        pieces.append(complete)
        med=case[1]
        log(f"[Task C] {number+1}/12 {stage}/{slug}: Zero {med['zero_step_sel_sec']:.2f}s, "
            f"Full-Val {med['full_val_sel_sec']:.2f}s, MSA {med['msa_full_sel_shared19_sec']:.2f}s, "
            f"SPA {med['spa_med_adapt_sec']:.2f}s; exact matches per method "
            f"{complete.zero_step_match.sum()}/{complete.full_val_match.sum()}/{complete.parity_match.sum()} of 3 each.")
    frame=pd.concat(pieces,ignore_index=True)
    assert len(frame)==36 and not frame.duplicated(keys).any()
    frame.to_csv(OUT/"C_TIMING_RAW.csv",index=False,mode="x")
    result=summarize(frame)
    result.to_csv(OUT/"C_TIMING_SUMMARY.csv",index=False,mode="x")
    totals=frame[["zero_step_match","full_val_match","parity_match"]].sum().tolist()
    assert totals==[36,36,36], totals
    log(f"=== TASK C FINISHED: exact matches Zero / Full-Val / MSA = {totals} of 36 each; "
        f"total {time.perf_counter()-started_total:.1f}s ===")
    final_log=LOG_PATH if not args.resume else LOG_PATH.with_name("run_task_C_resume.log")
    with final_log.open("x",encoding="utf-8") as stream:
        stream.write("\n".join(log_lines)+"\n")


if __name__=="__main__":
    main()
