"""Generate Supplementary Tables for Multi-Metric Evaluation directly from verified JSON outputs."""
from __future__ import annotations

import json
from pathlib import Path

import argparse

PKG_ROOT = Path(__file__).resolve().parents[1]
OUT = PKG_ROOT / "records"
TAB_DIR = PKG_ROOT / "build" / "tables"


def write_3budget_table():
    data = json.loads((OUT / "mm_bitbrains_e_summary.json").read_text(encoding="utf-8"))

    budgets = [
        ("tight",  r"Tight Budget ($\le 1.5\times 10^6$ Ops, $\le 3\times 10^4$ Params, 10 feasible)"),
        ("medium", r"Medium Budget ($\le 5.0\times 10^6$ Ops, $\le 10^5$ Params, 17 feasible)"),
        ("loose",  r"Loose Budget ($\le 20\times 10^6$ Ops, $\le 5\times 10^5$ Params, 19 feasible)"),
    ]
    methods = [
        ("PT-FT", "PT-FT"),
        ("Zero-step-Val (FT)", "Zero-step-Val"),
        ("Full-Val (FT)", "Full-Val"),
        ("Standalone-Multi", "Standalone-Multi"),
        ("Zero-step-Val + SPA", "Zero-step-Val + SPA"),
        ("Full-Val + SPA", "Full-Val + SPA"),
        ("MSA-DTI (Ours)", "MSA-DTI (Ours)"),
    ]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\supptablefont",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\caption{Multi-metric performance across budgets on Bitbrains E ($H\in\{3,12\}$, errors $\times 10^{-3}$).}",
        r"\label{tab:supp_multimetric_3budgets}",
        r"\begin{tabular}{l c rrrr rrr}",
        r"\toprule",
        r"& & \multicolumn{4}{c}{Aggregate multi-metric errors} & \multicolumn{3}{c}{Per-metric MSE} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}",
        r"Method & Feas. & MSE & MAE & Worst-10\% & CVaR-10\% & CPU & NetRx & NetTx \\",
    ]

    for b_key, b_title in budgets:
        bd = data["by_budget"][b_key]
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textbf{{{b_title}}}}} \\")
        lines.append(r"\midrule")

        # Determine best (minimum) rounded values among compliant methods for bolding
        valid_rows = []
        for m_key, _ in methods:
            row = bd[m_key]
            if row["feasible_of_120"] == 120:
                valid_rows.append(row)
        min_mse = min(round(r["mse_x1e3"], 3) for r in valid_rows)
        min_mae = min(round(r["mae_x1e3"], 3) for r in valid_rows)
        min_w10 = min(round(r["worst10_x1e3"], 3) for r in valid_rows)
        min_cvar = min(round(r["cvar10_x1e3"], 3) for r in valid_rows)
        min_cpu = min(round(r["per_metric_mse_x1e3"]["CPU"], 3) for r in valid_rows)
        min_rx = min(round(r["per_metric_mse_x1e3"]["NetRx"], 3) for r in valid_rows)
        min_tx = min(round(r["per_metric_mse_x1e3"]["NetTx"], 3) for r in valid_rows)

        def fmt(val, best):
            s = f"{val:.3f}"
            return rf"\textbf{{{s}}}" if round(val, 3) == best else s

        for m_key, m_label in methods:
            row = bd[m_key]
            feas = row["feasible_of_120"]
            ours = (m_key == "MSA-DTI (Ours)")
            name_cell = rf"\textbf{{{m_label}}}" if ours else m_label
            feas_cell = rf"\textbf{{{feas}/120}}" if ours else f"{feas}/120"
            if feas < 120:
                lines.append(f"{name_cell} & {feas_cell} & N/F & N/F & N/F & N/F & N/F & N/F & N/F \\\\")
            else:
                pm = row["per_metric_mse_x1e3"]
                cells = [
                    fmt(row["mse_x1e3"], min_mse),
                    fmt(row["mae_x1e3"], min_mae),
                    fmt(row["worst10_x1e3"], min_w10),
                    fmt(row["cvar10_x1e3"], min_cvar),
                    fmt(pm["CPU"], min_cpu),
                    fmt(pm["NetRx"], min_rx),
                    fmt(pm["NetTx"], min_tx),
                ]
                lines.append(f"{name_cell} & {feas_cell} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (TAB_DIR / "art_table_supp_multimetric_3budgets.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_timing_table():
    data = json.loads((OUT / "mm_timing_288_summary.json").read_text(encoding="utf-8"))
    rows_spec = [
        ("tight", "Tight"),
        ("medium", "Medium"),
        ("loose", "Loose"),
        ("overall", "Overall"),
    ]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\supptablefont",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\caption{Single-thread CPU instantiation time for multi-metric forecasting on 24 Bitbrains VMs.}",
        r"\label{tab:supp_multimetric_timing}",
        r"\begin{tabular}{l rrr rrr r}",
        r"\toprule",
        r"& \multicolumn{3}{c}{Selection (s)} & \multicolumn{3}{c}{Selection and adaptation (s)} & \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Budget & Zero-step & Full-Val & MSA-DTI & Zero-step & Full-Val & MSA-DTI & Saving (95\% CI) \\",
        r"\midrule",
    ]
    for key, label in rows_spec:
        if key == "overall":
            lines.append(r"\midrule")
        r = data["by_budget"][key]
        ci_lo, ci_hi = r["total_saving_ci95"]
        lines.append(
            f"{label} & {r['zero_sel_s']:.3f} & {r['full_sel_s']:.3f} & {r['msa_sel_s']:.3f} & "
            f"{r['zero_tot_s']:.3f} & {r['full_tot_s']:.3f} & {r['msa_tot_s']:.3f} & "
            f"{r['total_saving_pct']:.2f}\\% [{ci_lo:.2f}, {ci_hi:.2f}] \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (TAB_DIR / "art_table_supp_multimetric_timing.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate LaTeX sources for Tables S11 and S12.")
    parser.add_argument("--records", type=Path, default=OUT, help="Directory with summary JSON files.")
    parser.add_argument("--out", type=Path, default=TAB_DIR, help="Output directory for generated .tex tables.")
    args = parser.parse_args()
    OUT = args.records
    TAB_DIR = args.out
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    write_3budget_table()
    write_timing_table()
    print(f"Generated Tables S11 and S12 under {TAB_DIR}")
