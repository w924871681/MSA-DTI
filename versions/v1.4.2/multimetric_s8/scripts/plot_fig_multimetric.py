"""Render Fig. 10 (Multi-metric routing selection and paired instantiation time)
from archived multi-metric records with typography and styling aligned to plot_figures.py.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Patch
import numpy as np

import argparse

PKG_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PKG_ROOT / "records"
FIG_DIR = PKG_ROOT / "build" / "figures"

WIDTH_PT = 164 / 25.4 * 72  # 464.88 pt, identical to plot_figures.py
HEIGHT_PT = 192.0
PT = 1 / 72

INK = "#222626"
RULE = "#a8b0b1"
GREEN = "#326b55"
GREEN_DARK = "#214c36"
SLATE = "#5a6371"


def style_axes(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(RULE)
    ax.tick_params(axis="both", color=RULE, direction="out", length=2.5, width=0.6, pad=2.8)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#d8dede", ls=(0, (1.2, 2.1)), lw=0.55)
    ax.set_axisbelow(True)


def add_ribbon(ax, x0, y0_bot, y0_top, x1, y1_bot, y1_top, color, alpha=0.20):
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_bot),
        (xm, y0_bot), (xm, y1_bot), (x1, y1_bot),
        (x1, y1_top),
        (xm, y1_top), (xm, y0_top), (x0, y0_top),
        (x0, y0_bot),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=1)
    ax.add_patch(patch)


def load_data():
    e_rows = json.loads((OUT_DIR / "mm_bitbrains_e_rows.json").read_text(encoding="utf-8"))
    t_summary = json.loads((OUT_DIR / "mm_timing_288_summary.json").read_text(encoding="utf-8"))
    t_rows = json.loads((OUT_DIR / "mm_timing_288_rows.json").read_text(encoding="utf-8"))

    budgets = ["tight", "medium", "loose"]
    routing_pct = {}
    for b in budgets:
        cnt = Counter()
        for r in e_rows:
            body = r["budgets"][b]["msa_spa"]["selected_body"]
            cnt[body] += 1
        total = sum(cnt.values())
        assert total == 120, f"Unexpected count {total}"
        routing_pct[b] = {k: 100.0 * cnt[k] / total for k in ("route_NetRx", "route_NetTx", "route_CPU", "orig")}

    timing = {}
    for b in budgets:
        sub = [r["timing"] for r in t_rows if r["budget"] == b]
        assert len(sub) == 96
        timing[b] = {
            "full_tot": t_summary["by_budget"][b]["full_tot_s"],
            "msa_tot": t_summary["by_budget"][b]["msa_tot_s"],
            "spa_adapt": sum(x["proposed"]["adapt"] for x in sub) / len(sub),
            "saving_pct": t_summary["by_budget"][b]["total_saving_pct"],
        }
    return budgets, routing_pct, timing


def render():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 0.6,
        "hatch.linewidth": 0.42,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "legend.fontsize": 7.6,
    })

    budgets, routing_pct, timing = load_data()

    fig = plt.figure(figsize=(WIDTH_PT * PT, HEIGHT_PT * PT), dpi=200)
    fw, fh = WIDTH_PT, HEIGHT_PT

    def make_ax(x, y, w, h):
        return fig.add_axes([x / fw, y / fh, w / fw, h / fh])

    ax_l = make_ax(36, 46, 186, 114)
    ax_r = make_ax(268, 46, 188, 114)

    # ------------------------------------------------------------------
    # Panel (a): 100% Proportional Stacked Columns + Alluvial Ribbons
    # ------------------------------------------------------------------
    xs = np.array([0.0, 1.0, 2.0])
    bar_w = 0.46

    series_spec = [
        ("route_NetRx", "NetRx routed", "#2f6478", "white", None,  "#2f6478", 0.21),
        ("route_NetTx", "NetTx routed", "#c47b35", "white", "//",  "#c47b35", 0.20),
        ("route_CPU",   "CPU routed",   "#8da3ba", INK,     None,  "#8da3ba", 0.20),
        ("orig",        "Unmodified",   "#e4e9e7", INK,     None,  "#c5cfcd", 0.16),
    ]

    bottoms = np.zeros(3)
    seg_bounds = {}
    legend_handles_l = []
    for key, label, color, txt_color, hatch, rib_color, rib_alpha in series_spec:
        vals = np.array([routing_pct[b][key] for b in budgets])
        tops = bottoms + vals
        seg_bounds[key] = (bottoms.copy(), tops.copy(), rib_color, rib_alpha)

        # Draw hatched fill first (if hatched) then crisp dark outline so all bars share identical borders
        if hatch:
            ax_l.bar(
                xs, vals, bottom=bottoms, width=bar_w,
                color=color, edgecolor="#925820", linewidth=0.0,
                hatch=hatch, zorder=3,
            )
            ax_l.bar(
                xs, vals, bottom=bottoms, width=bar_w,
                facecolor="none", edgecolor="#464d50", linewidth=0.5, zorder=3.5,
            )
            legend_handles_l.append(
                Patch(facecolor=color, edgecolor="#464d50", linewidth=0.5, hatch=hatch, label=label)
            )
        else:
            ax_l.bar(
                xs, vals, bottom=bottoms, width=bar_w,
                color=color, edgecolor="#464d50", linewidth=0.5, zorder=3,
            )
            legend_handles_l.append(
                Patch(facecolor=color, edgecolor="#464d50", linewidth=0.5, label=label)
            )

        for i in range(3):
            yc = bottoms[i] + 0.5 * vals[i]
            txt = ax_l.text(
                xs[i], yc, f"{vals[i]:.1f}%",
                ha="center", va="center", fontsize=7.5,
                fontweight="bold" if key in ("route_NetRx", "route_NetTx") else "normal",
                color=txt_color, zorder=4,
            )
            if hatch:
                txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground=color)])
        bottoms = tops

    for key, _, _, _, _, _, _ in series_spec:
        b_arr, t_arr, rib_color, rib_alpha = seg_bounds[key]
        for i in range(2):
            add_ribbon(
                ax_l,
                xs[i] + bar_w / 2, b_arr[i], t_arr[i],
                xs[i + 1] - bar_w / 2, b_arr[i + 1], t_arr[i + 1],
                color=rib_color, alpha=rib_alpha,
            )

    ax_l.set_xlim(-0.45, 2.45)
    ax_l.set_ylim(0, 102)
    ax_l.set_xticks(xs, ["Tight\n(10 cand.)", "Medium\n(17 cand.)", "Loose\n(19 cand.)"])
    ax_l.set_yticks([0, 25, 50, 75, 100])
    ax_l.set_ylabel("Share of deployments (%)", labelpad=2.5)
    style_axes(ax_l, grid_axis="y")
    ax_l.legend(
        handles=legend_handles_l,
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, frameon=False, handlelength=1.25, handletextpad=0.45,
        columnspacing=1.15, labelspacing=0.35, borderaxespad=0,
    )
    ax_l.annotate(
        "(a) Selected adaptation body", xy=(0.5, 0), xycoords="axes fraction",
        xytext=(0, -37), textcoords="offset points", ha="center", va="center", fontsize=9.0,
    )

    # ------------------------------------------------------------------
    # Panel (b): Multi-Series Scaling Line Chart with Shaded Saving Band
    # ------------------------------------------------------------------
    full_y = np.array([timing[b]["full_tot"] for b in budgets])
    msa_y = np.array([timing[b]["msa_tot"] for b in budgets])
    adapt_y = np.array([timing[b]["spa_adapt"] for b in budgets])
    savings = [timing[b]["saving_pct"] for b in budgets]

    ax_r.fill_between(xs, msa_y, full_y, color=GREEN, alpha=0.13, zorder=1)

    l_full, = ax_r.plot(
        xs, full_y, color=SLATE, lw=1.7, marker="s", ms=5.0,
        mfc=SLATE, mec="#343a42", mew=0.6, label="Full-Val + SPA", zorder=4,
    )
    l_msa, = ax_r.plot(
        xs, msa_y, color=GREEN, lw=2.0, marker="D", ms=5.2,
        mfc=GREEN, mec=GREEN_DARK, mew=0.65, label="MSA-DTI (Ours)", zorder=5,
    )
    l_adapt, = ax_r.plot(
        xs, adapt_y, color="#7b858b", lw=1.15, ls="--", marker="o", ms=4.2,
        mfc="white", mec="#656f75", mew=0.8, label="SPA adaptation", zorder=3,
    )

    for i in range(3):
        ax_r.annotate(
            f"{full_y[i]:.2f} s", (xs[i], full_y[i]),
            xytext=(0, 5.5), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.6, color=SLATE,
        )
        ax_r.annotate(
            f"{msa_y[i]:.2f} s", (xs[i], msa_y[i]),
            xytext=(0, -7.5), textcoords="offset points",
            ha="center", va="top", fontsize=7.7, fontweight="bold", color=GREEN_DARK,
        )
        ymid = 0.5 * (full_y[i] + msa_y[i])
        ax_r.annotate(
            "", xy=(xs[i], msa_y[i] + 0.55), xytext=(xs[i], full_y[i] - 0.55),
            arrowprops=dict(arrowstyle="<->", color=GREEN, lw=0.75, shrinkA=0, shrinkB=0,
                            mutation_scale=7.5),
            zorder=2,
        )
        ax_r.text(
            xs[i] + (0.07 if i < 2 else -0.07), ymid + (0.45 if i == 0 else 0.0),
            f"\u2212{savings[i]:.1f}%",
            ha="left" if i < 2 else "right", va="center",
            fontsize=7.5, fontweight="bold", color=GREEN_DARK,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
            zorder=6,
        )

    ax_r.text(
        1.0, adapt_y[1] + 0.85,
        f"{adapt_y[0]:.2f}\u2013{adapt_y[2]:.2f} s",
        ha="center", va="bottom", fontsize=7.2, color="#656f75",
    )

    ax_r.set_xlim(-0.38, 2.38)
    ax_r.set_ylim(0, 20.6)
    ax_r.set_xticks(xs, ["Tight\n(10 cand.)", "Medium\n(17 cand.)", "Loose\n(19 cand.)"])
    ax_r.set_yticks([0, 5, 10, 15, 20])
    ax_r.set_ylabel("Mean instantiation time (s)", labelpad=2.5)
    style_axes(ax_r, grid_axis="y")
    ax_r.legend(
        handles=[l_full, l_msa, l_adapt],
        loc="lower center", bbox_to_anchor=(0.45, 1.07),
        ncol=3, frameon=False, handlelength=1.35, handletextpad=0.35,
        columnspacing=0.72, borderaxespad=0,
    )
    ax_r.annotate(
        "(b) Paired instantiation time", xy=(0.5, 0), xycoords="axes fraction",
        xytext=(0, -37), textcoords="offset points", ha="center", va="center", fontsize=9.0,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    pdf_name = "fig10_multimetric_analysis.pdf"
    svg_name = "fig10_multimetric_analysis.svg"
    png_name = "fig10_multimetric_analysis.png"
    gray_name = "fig10_multimetric_analysis_gray.png"

    meta = {"Title": "fig10_multimetric_analysis", "CreationDate": None, "ModDate": None}
    fig.savefig(FIG_DIR / pdf_name, metadata=meta)
    fig.savefig(FIG_DIR / svg_name)
    fig.savefig(FIG_DIR / png_name, dpi=240)
    plt.close(fig)

    try:
        import fitz
        doc = fitz.open(FIG_DIR / pdf_name)
        page = doc[0]
        pix = page.get_pixmap(dpi=216, colorspace=fitz.csGRAY)
        pix.save(str(FIG_DIR / gray_name))
        fonts = [f[3] for f in page.get_fonts()]
        imgs = len(page.get_images())
        words_in_bounds = all(page.rect.contains(fitz.Rect(w[:4])) for w in page.get_text("words"))
        print("Rendered:", pdf_name, "size_pt:", (round(page.rect.width, 2), round(page.rect.height, 2)),
              "images:", imgs, "words_in_bounds:", words_in_bounds, "fonts:", fonts)
    except ImportError:
        print(f"Rendered {FIG_DIR / pdf_name} (install PyMuPDF for PDF font/bounds inspection).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render Figure 10 (multi-metric routing and timing).")
    parser.add_argument("--records", type=Path, default=OUT_DIR, help="Directory with multi-metric JSON records.")
    parser.add_argument("--out", type=Path, default=FIG_DIR, help="Output directory for PDF/SVG/PNG figures.")
    args = parser.parse_args()
    OUT_DIR = args.records
    FIG_DIR = args.out
    render()
