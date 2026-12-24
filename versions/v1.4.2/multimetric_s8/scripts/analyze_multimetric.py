"""Aggregate multi-metric Bitbrains E results (360 deployments) and paired single-thread CPU timing (288 pairs)
with exact paper protocol: equal task mean within VM, equal VM mean across 30 VMs (or 24 timing VMs),
4,000 paired whole-VM bootstrap draws (seed 20261123).
"""
import json
from pathlib import Path
import numpy as np

import argparse

PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORDS = PKG_ROOT / "records"
METRIC_NAMES = ("CPU", "NetRx", "NetTx")
TIERS = ("tight", "medium", "loose")


def bootstrap_rel_reduction(vm_method: np.ndarray, vm_ref: np.ndarray, seed: int = 20261123, n_draws: int = 4000):
    rng = np.random.default_rng(seed)
    n = len(vm_method)
    idx = rng.integers(0, n, size=(n_draws, n))
    m_draws = vm_method[idx].mean(axis=1)
    r_draws = vm_ref[idx].mean(axis=1)
    red = 100.0 * (1.0 - m_draws / r_draws)
    point = float(100.0 * (1.0 - vm_method.mean() / vm_ref.mean()))
    lo, hi = np.percentile(red, [2.5, 97.5])
    return point, float(lo), float(hi)


def analyze_eval(rows_path: Path):
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    vms = sorted({r["VM"] for r in rows})
    by_vm = {vm: [r for r in rows if r["VM"] == vm] for vm in vms}
    assert len(vms) == 30 and len(rows) == 120

    # Compute normalization denominator per (H_step, K, budget): mean MSE of Zero-step-Val (Std FT)
    # (exact analogue of fixed normalization denominator; also report Full-Val Std FT normalized & raw MSE!)
    denom_zero = {}
    denom_fv = {}
    for b in TIERS:
        for h_step in (1, 4):
            for K in (10, 20):
                sub = [r for r in rows if r["H_step"] == h_step and r["K"] == K]
                denom_zero[(h_step, K, b)] = float(np.mean([r["budgets"][b]["zero_ft"]["mse"] for r in sub]))
                denom_fv[(h_step, K, b)] = float(np.mean([r["budgets"][b]["full_ft"]["mse"] for r in sub]))

    methods = [
        ("PT-FT", lambda r, b: r["budgets"][b]["ptft_eval"], lambda r, b: r["budgets"][b]["ptft_compliant"]),
        ("Zero-step-Val (FT)", lambda r, b: r["budgets"][b]["zero_ft"], lambda r, b: True),
        ("Full-Val (FT)", lambda r, b: r["budgets"][b]["full_ft"], lambda r, b: True),
        ("Standalone-Multi", lambda r, b: r["budgets"][b]["standalone_eval"], lambda r, b: True),
        ("Zero-step-Val + SPA", lambda r, b: r["budgets"][b]["zero_spa"], lambda r, b: True),
        ("Full-Val + SPA", lambda r, b: r["budgets"][b]["full_spa"], lambda r, b: True),
        ("MSA-DTI (FT)", lambda r, b: r["budgets"][b]["msa_ft"], lambda r, b: r["budgets"][b]["msa_compliant"]),
        ("MSA-DTI (Ours)", lambda r, b: r["budgets"][b]["msa_spa"], lambda r, b: r["budgets"][b]["msa_compliant"]),
    ]

    summary = {"n_vms": len(vms), "n_tasks": len(rows), "n_deployments": len(rows) * 3, "by_budget": {}, "across_budgets": {}}

    # Compliance & shortlist recovery & topology invariance checks
    msa_compliant = sum(1 for r in rows for b in TIERS if r["budgets"][b]["msa_compliant"])
    msa_topo = sum(1 for r in rows for b in TIERS if r["budgets"][b]["msa_spa"]["topology_invariant"])
    msa_match_fv = sum(1 for r in rows for b in TIERS if r["budgets"][b]["msa_matches_fullval"])
    msa_match_h3 = sum(1 for r in rows if r["H_out"] == 3 for b in TIERS if r["budgets"][b]["msa_matches_fullval"])
    msa_match_h12 = sum(1 for r in rows if r["H_out"] == 12 for b in TIERS if r["budgets"][b]["msa_matches_fullval"])
    body_counts = {}
    for r in rows:
        for b in TIERS:
            bd = r["budgets"][b]["msa_spa"]["selected_body"]
            body_counts[bd] = body_counts.get(bd, 0) + 1

    summary["checks"] = {
        "msa_compliant_of_360": msa_compliant,
        "msa_topology_invariant_of_360": msa_topo,
        "msa_matches_fullval_of_360": msa_match_fv,
        "msa_matches_fullval_H3_of_180": msa_match_h3,
        "msa_matches_fullval_H12_of_180": msa_match_h12,
        "msa_selected_body_counts": body_counts,
    }

    for b in TIERS:
        b_res = {}
        for mname, fn, comp_fn in methods:
            feas_n = sum(1 for r in rows if comp_fn(r, b))
            vm_mse = np.array([np.mean([fn(r, b)["mse"] for r in by_vm[vm]]) for vm in vms])
            vm_mae = np.array([np.mean([fn(r, b)["mae"] for r in by_vm[vm]]) for vm in vms])
            vm_w10 = np.array([np.mean([fn(r, b)["worst10"] for r in by_vm[vm]]) for vm in vms])
            all_task_mse = np.sort([fn(r, b)["mse"] for r in rows])
            cvar10 = float(all_task_mse[-12:].mean())
            per_m = {
                mn: float(np.mean([np.mean([fn(r, b)["per_metric_mse"][mn] for r in by_vm[vm]]) for vm in vms])) * 1e3
                for mn in METRIC_NAMES
            }
            per_m_mae = {
                mn: float(np.mean([np.mean([fn(r, b)["per_metric_mae"][mn] for r in by_vm[vm]]) for vm in vms])) * 1e3
                for mn in METRIC_NAMES
            }
            b_res[mname] = {
                "feasible_of_120": feas_n,
                "mse_x1e3": float(vm_mse.mean()) * 1e3,
                "mae_x1e3": float(vm_mae.mean()) * 1e3,
                "worst10_x1e3": float(vm_w10.mean()) * 1e3,
                "cvar10_x1e3": cvar10 * 1e3,
                "per_metric_mse_x1e3": per_m,
                "per_metric_mae_x1e3": per_m_mae,
            }
        # Paired comparisons at this budget
        vm_msa = np.array([np.mean([r["budgets"][b]["msa_spa"]["mse"] for r in by_vm[vm]]) for vm in vms])
        comps = {}
        for cname, key in [("PT-FT", "ptft_eval"), ("Zero-step-Val (FT)", "zero_ft"), ("Full-Val (FT)", "full_ft"), ("Standalone-Multi", "standalone_eval")]:
            vm_ref = np.array([np.mean([r["budgets"][b][key]["mse"] for r in by_vm[vm]]) for vm in vms])
            pt, lo, hi = bootstrap_rel_reduction(vm_msa, vm_ref)
            wins_task = sum(1 for r in rows if r["budgets"][b]["msa_spa"]["mse"] < r["budgets"][b][key]["mse"])
            wins_vm = int((vm_msa < vm_ref).sum())
            # Also per-metric reductions
            pm_red = {}
            for mn in METRIC_NAMES:
                a_m = np.array([np.mean([r["budgets"][b]["msa_spa"]["per_metric_mse"][mn] for r in by_vm[vm]]) for vm in vms])
                r_m = np.array([np.mean([r["budgets"][b][key]["per_metric_mse"][mn] for r in by_vm[vm]]) for vm in vms])
                pm_pt, pm_lo, pm_hi = bootstrap_rel_reduction(a_m, r_m)
                pm_red[mn] = {"pct": pm_pt, "ci95": [pm_lo, pm_hi]}
            comps[cname] = {
                "mse_reduction_pct": pt,
                "ci95": [lo, hi],
                "task_wins_of_120": wins_task,
                "vm_wins_of_30": wins_vm,
                "per_metric_reduction": pm_red,
            }
        b_res["paired_vs_msa"] = comps
        summary["by_budget"][b] = b_res

    # Across all 3 budgets: normalized risk (by Zero-step-Val FT denominator and by Full-Val FT denominator)
    for mname, fn, comp_fn in methods:
        if mname == "PT-FT":
            continue  # PT-FT violates tight budget
        vm_nr_z = np.array([
            np.mean([fn(r, b)["mse"] / denom_zero[(r["H_step"], r["K"], b)] for r in by_vm[vm] for b in TIERS])
            for vm in vms
        ])
        vm_nr_f = np.array([
            np.mean([fn(r, b)["mse"] / denom_fv[(r["H_step"], r["K"], b)] for r in by_vm[vm] for b in TIERS])
            for vm in vms
        ])
        summary["across_budgets"][mname] = {
            "norm_risk_vs_zero_ft": float(vm_nr_z.mean()),
            "norm_risk_vs_full_ft": float(vm_nr_f.mean()),
        }

    # Horizon breakdown at medium budget (H_out=3 vs H_out=12)
    h_break = {}
    for h_out in (3, 12):
        sub_vms = {vm: [r for r in by_vm[vm] if r["H_out"] == h_out] for vm in vms}
        vm_msa = np.array([np.mean([r["budgets"]["medium"]["msa_spa"]["mse"] for r in sub_vms[vm]]) for vm in vms])
        vm_fv = np.array([np.mean([r["budgets"]["medium"]["full_ft"]["mse"] for r in sub_vms[vm]]) for vm in vms])
        vm_pt = np.array([np.mean([r["budgets"]["medium"]["ptft_eval"]["mse"] for r in sub_vms[vm]]) for vm in vms])
        vm_st = np.array([np.mean([r["budgets"]["medium"]["standalone_eval"]["mse"] for r in sub_vms[vm]]) for vm in vms])
        h_break[f"H{h_out}"] = {
            "msa_mse_x1e3": float(vm_msa.mean()) * 1e3,
            "full_ft_mse_x1e3": float(vm_fv.mean()) * 1e3,
            "ptft_mse_x1e3": float(vm_pt.mean()) * 1e3,
            "standalone_mse_x1e3": float(vm_st.mean()) * 1e3,
            "vs_full_ft_pct_ci": list(bootstrap_rel_reduction(vm_msa, vm_fv)),
            "vs_ptft_pct_ci": list(bootstrap_rel_reduction(vm_msa, vm_pt)),
            "vs_standalone_pct_ci": list(bootstrap_rel_reduction(vm_msa, vm_st)),
        }
    summary["horizon_medium"] = h_break
    return summary


def analyze_timing(timing_path: Path):
    rows = json.loads(timing_path.read_text(encoding="utf-8"))
    vms = sorted({r["VM"] for r in rows})
    by_vm = {vm: [r for r in rows if r["VM"] == vm] for vm in vms}
    res = {"n_vms": len(vms), "n_pairs": len(rows), "by_budget": {}}

    for b in (*TIERS, "overall"):
        sub_by_vm = {vm: [r for r in by_vm[vm] if b == "overall" or r["budget"] == b] for vm in vms}
        vm_msa_sel = np.array([np.mean([r["timing"]["proposed"]["select"] for r in sub_by_vm[vm]]) for vm in vms])
        vm_fv_sel = np.array([np.mean([r["timing"]["full"]["select"] for r in sub_by_vm[vm]]) for vm in vms])
        vm_z_sel = np.array([np.mean([r["timing"]["zero"]["select"] for r in sub_by_vm[vm]]) for vm in vms])
        vm_msa_tot = np.array([np.mean([r["timing"]["proposed"]["total"] for r in sub_by_vm[vm]]) for vm in vms])
        vm_fv_tot = np.array([np.mean([r["timing"]["full"]["total"] for r in sub_by_vm[vm]]) for vm in vms])
        vm_z_tot = np.array([np.mean([r["timing"]["zero"]["total"] for r in sub_by_vm[vm]]) for vm in vms])
        pt, lo, hi = bootstrap_rel_reduction(vm_msa_tot, vm_fv_tot)
        pt_s, lo_s, hi_s = bootstrap_rel_reduction(vm_msa_sel, vm_fv_sel)
        faster_pairs = sum(
            1 for r in rows if (b == "overall" or r["budget"] == b) and r["timing"]["proposed"]["total"] < r["timing"]["full"]["total"]
        )
        n_sub = sum(1 for r in rows if b == "overall" or r["budget"] == b)
        res["by_budget"][b] = {
            "zero_sel_s": float(vm_z_sel.mean()),
            "full_sel_s": float(vm_fv_sel.mean()),
            "msa_sel_s": float(vm_msa_sel.mean()),
            "zero_tot_s": float(vm_z_tot.mean()),
            "full_tot_s": float(vm_fv_tot.mean()),
            "msa_tot_s": float(vm_msa_tot.mean()),
            "total_saving_pct": pt,
            "total_saving_ci95": [lo, hi],
            "select_saving_pct": pt_s,
            "select_saving_ci95": [lo_s, hi_s],
            "faster_pairs": f"{faster_pairs}/{n_sub}",
        }
    return res


def main():
    parser = argparse.ArgumentParser(description="Aggregate MSA-DTI multi-metric evaluation and timing records.")
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS, help="Directory with raw multi-metric JSON rows.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output directory to write recomputed summary JSONs.")
    args = parser.parse_args()
    out_dir = args.out
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = args.records / "mm_bitbrains_e_rows.json"
    if eval_path.exists():
        es = analyze_eval(eval_path)
        if out_dir is not None:
            (out_dir / "mm_bitbrains_e_summary.json").write_text(json.dumps(es, indent=2), encoding="utf-8")
        print("=== MULTI-METRIC EVAL SUMMARY ===")
        print(json.dumps(es, indent=2))
    timing_path = args.records / "mm_timing_288_rows.json"
    if timing_path.exists():
        ts = analyze_timing(timing_path)
        if out_dir is not None:
            (out_dir / "mm_timing_288_summary.json").write_text(json.dumps(ts, indent=2), encoding="utf-8")
        print("=== MULTI-METRIC TIMING SUMMARY ===")
        print(json.dumps(ts, indent=2))


if __name__ == "__main__":
    main()
