"""Rebuild manuscript Figures 6, 7, and 8 from the frozen Bitbrains inputs.

The figure builders, display settings and bootstrap calculation are taken from
w924871681/MSA-DTI, v1.1 (1438a1d4), code/plotting/generate_paper_assets.py.
Figure 8 uses exact dual-limit counts and the recorded deployment decisions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import runpy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FONT_DIR = HERE / "fonts"
DATA_DIR = HERE / "data"
SRC_EVENTS_720 = DATA_DIR / "deployment_events_720.csv.gz"
SRC_TASK_SCORES = DATA_DIR / "primary_task_scores.csv"
SRC_BUDGET_PROF = DATA_DIR / "budget_resource_profiles.json"
SRC_SEL_DEC = DATA_DIR / "selection_decisions.csv.gz"

WIDTH_PT = 164.0 / 25.4 * 72.0
FONT_SIZE = 8.5
BLUE = "#0072B2"
GREEN = "#009E73"
FOREST = "#3E7B58"


def apply_style():
    for f in FONT_DIR.glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": "Tinos",
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE - 0.5,
        "ytick.labelsize": FONT_SIZE - 0.5,
        "legend.fontsize": FONT_SIZE - 0.5,
        "figure.titlesize": FONT_SIZE + 0.5,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Tinos",
        "mathtext.it": "Tinos:italic",
        "mathtext.bf": "Tinos:bold",
        "mathtext.fallback": "stix",
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.15,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def new_canvas(height_pt: float) -> plt.Figure:
    apply_style()
    return plt.figure(figsize=(WIDTH_PT / 72.0, height_pt / 72.0))


def add_ax(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    fw, fh = fig.get_size_inches() * 72.0
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def clean_ax(ax: plt.Axes, grid: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color="#DCDCDC", lw=0.55, ls=":")
    ax.tick_params(length=2.8, width=0.7, pad=2.5)


def place_panel_labels(fig: plt.Figure, panels: list[tuple[plt.Axes, str]], gap_pt: float = 5.0):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    rows = [(ax, title, ax.get_tightbbox(renderer)) for ax, title in panels]
    bottoms = [box.y0 for _, _, box in rows]
    for ax, _, _ in rows:
        for dim in (ax.xaxis, ax.yaxis, getattr(ax, "zaxis", None)):
            if dim is not None and dim.label.get_text():
                bottoms.append(dim.label.get_window_extent(renderer).y0)
    lowest = min(bottoms)
    font = font_manager.FontProperties(family="Tinos", size=FONT_SIZE)
    ascent = []
    for _, title, _ in rows:
        _, h, d = renderer.get_text_width_height_descent(title, font, False)
        ascent.append(h - d)
    baseline = (lowest - gap_pt * fig.dpi / 72.0 - max(ascent)) / fig.bbox.height
    for ax, title, _ in rows:
        cx = (ax.get_position().x0 + ax.get_position().x1) / 2.0
        fig.text(cx, baseline, title, ha="center", va="baseline", fontproperties=font)


def _luminance(rgb):
    rgb = np.asarray(rgb[:3], dtype=float)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(np.dot(lin, [0.2126, 0.7152, 0.0722]))


def contrast_text_color(rgba):
    bg = _luminance(rgba)
    c_dark = (max(bg, 0.015) + 0.05) / (min(bg, 0.015) + 0.05)
    c_white = (1.0 + 0.05) / (bg + 0.05)
    return "#1F2328" if c_dark >= c_white else "white"


def save_pdf(fig: plt.Figure, output_dir: Path, stem: str, *, pdf_dpi: int = 300) -> None:
    fig.canvas.draw()
    fig.savefig(output_dir / f"{stem}.pdf", dpi=pdf_dpi, metadata={
        "Title": stem, "Creator": "Paper1 Final Assets", "CreationDate": None, "ModDate": None,
    })
    plt.close(fig)


def boot_rel_gain(df: pd.DataFrame, col_new: str, col_ref: str, n_boot: int = 4000, seed: int = 20261123):
    g = df.groupby("VM")[[col_new, col_ref]].mean()
    a = g[col_new].to_numpy()
    b = g[col_ref].to_numpy()
    pt = 100.0 * (1.0 - a.mean() / b.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    draws = 100.0 * (1.0 - a[idx].mean(axis=1) / b[idx].mean(axis=1))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def build_fig6(output_dir: Path):
    ev = pd.read_csv(SRC_EVENTS_720)
    task_scores = pd.read_csv(SRC_TASK_SCORES)
    ptft = task_scores[task_scores["method"] == "PT-FT"][["stage", "VM", "slug", "H", "K", "budget", "MSE"]].rename(
        columns={"MSE": "MSE_PTFT"}
    )
    merged = ev.merge(ptft, on=["stage", "VM", "slug", "H", "K", "budget"], how="left")
    med = merged[(merged["stage"] == "E") & (merged["budget"] == "medium")].copy()

    fig = new_canvas(222)
    ax_a = add_ax(fig, 52, 46, 151, 151)
    ax_b = add_ax(fig, 288, 46, 151, 151)

    for ax, xcol, xlabel in [
        (ax_a, "MSE_PTFT", "PT-FT task MSE (log scale)"),
        (ax_b, "MSE_FullVal__StandardFT", "Full-Val task MSE (log scale)"),
    ]:
        ycol = "MSE_RGMS__SPA"
        vals = med[[xcol, ycol]].dropna().to_numpy()
        pos = vals[vals > 0]
        lo = max(1e-8, 10.0 ** np.floor(np.log10(pos.min())))
        hi = 10.0 ** np.ceil(np.log10(pos.max()))
        ax.plot([lo, hi], [lo, hi], color="#222222", lw=0.75, ls="--", zorder=1)
        tot_wins = int((med[ycol] < med[xcol]).sum())
        for h_val, label, col, mk in [(1, "H = 1", BLUE, "o"), (4, "H = 4", GREEN, "s")]:
            sub = med[med["H"] == h_val]
            wins = int((sub[ycol] < sub[xcol]).sum())
            xv = np.maximum(sub[xcol].to_numpy(), lo * 1.05)
            yv = np.maximum(sub[ycol].to_numpy(), lo * 1.05)
            ax.scatter(xv, yv, s=20, marker=mk, facecolors="white",
                       edgecolors=col, linewidths=0.9, alpha=0.9,
                       label=f"{label} ({wins}/{len(sub)} wins)", zorder=2)
        ax.text(0.96, 0.06, f"Total: {tot_wins}/{len(med)} wins", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.5, fontweight="bold", color="#1D3E2B",
                bbox=dict(boxstyle="round,pad=0.2", fc="#EEF6F0", ec=FOREST, lw=0.5))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        ax.set_xlabel(xlabel, labelpad=2.5)
        ax.set_ylabel("MSA-DTI task MSE (log scale)", labelpad=2.5)
        clean_ax(ax, "both")
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD",
                  fontsize=7.3, handletextpad=0.3, borderpad=0.3)

    place_panel_labels(fig, [(ax_a, "(a) Paired MSE: MSA-DTI vs. PT-FT"),
                             (ax_b, "(b) Paired MSE: MSA-DTI vs. Full-Val")], gap_pt=4.5)
    save_pdf(fig, output_dir, "fig6_paired_reliability")


def build_fig7_forest(output_dir: Path):
    ev = pd.read_csv(SRC_EVENTS_720)
    task_scores = pd.read_csv(SRC_TASK_SCORES)
    ptft = task_scores[task_scores["method"] == "PT-FT"][["stage", "VM", "slug", "H", "K", "budget", "MSE"]].rename(
        columns={"MSE": "MSE_PTFT"}
    )
    merged = ev.merge(ptft, on=["stage", "VM", "slug", "H", "K", "budget"], how="left")
    e_all = merged[merged["stage"] == "E"].copy()
    e_med = e_all[e_all["budget"] == "medium"].copy()

    fig = new_canvas(184)
    ax_a = add_ax(fig, 78, 46, 146, 118)
    ax_b = add_ax(fig, 306, 46, 146, 118)

    hk_specs = [(1, 10, "H=1, K=10"), (1, 20, "H=1, K=20"), (4, 10, "H=4, K=10"), (4, 20, "H=4, K=20")]
    y_hk = np.arange(len(hk_specs))[::-1]
    pts, los, his = [], [], []
    for H, K, _ in hk_specs:
        sub = e_med[(e_med["H"] == H) & (e_med["K"] == K)]
        p, l, h = boot_rel_gain(sub, "MSE_RGMS__SPA", "MSE_PTFT")
        pts.append(p); los.append(l); his.append(h)
    pts, los, his = np.array(pts), np.array(los), np.array(his)
    ax_a.errorbar(pts, y_hk, xerr=np.vstack([pts - los, his - pts]),
                  fmt="o", color=BLUE, capsize=3.0, markersize=4.6, lw=1.15)
    for yy, v, lo_v, hi_v in zip(y_hk, pts, los, his):
        ax_a.annotate(f"{v:.1f}% [{lo_v:.1f}, {hi_v:.1f}]", (v, yy), xytext=(0, 6.0),
                      textcoords="offset points", ha="center", fontsize=6.9, color=BLUE)
    ax_a.axvline(0, color="#333333", lw=0.65, ls=":")
    ax_a.set_yticks(y_hk, [s[2] + " (n=30)" for s in hk_specs])
    ax_a.set_ylim(-0.55, 3.65)
    ax_a.set_xlim(-2, 56)
    ax_a.xaxis.set_major_locator(MultipleLocator(10))
    ax_a.set_xlabel("MSE reduction vs. PT-FT (%)", labelpad=3.0)
    clean_ax(ax_a, "x")

    b_specs = [("tight", "Tight (10 cand.)"), ("medium", "Medium (17 cand.)"), ("loose", "Loose (19 cand.)")]
    y_b = np.arange(len(b_specs))[::-1]
    pts, los, his = [], [], []
    for b, _ in b_specs:
        sub = e_all[e_all["budget"] == b]
        p, l, h = boot_rel_gain(sub, "MSE_RGMS__SPA", "MSE_FullVal__StandardFT")
        pts.append(p); los.append(l); his.append(h)
    pts, los, his = np.array(pts), np.array(los), np.array(his)
    ax_b.errorbar(pts, y_b, xerr=np.vstack([pts - los, his - pts]),
                  fmt="s", color=FOREST, capsize=3.0, markersize=4.6, lw=1.15)
    for yy, v, lo_v, hi_v in zip(y_b, pts, los, his):
        ax_b.annotate(f"{v:.1f}% [{lo_v:.1f}, {hi_v:.1f}]", (v, yy), xytext=(0, 6.0),
                      textcoords="offset points", ha="center", fontsize=6.9, color="#1D3E2B")
    ax_b.axvline(0, color="#333333", lw=0.65, ls=":")
    ax_b.set_yticks(y_b, [s[1] for s in b_specs])
    ax_b.set_ylim(-0.55, 2.65)
    ax_b.set_xlim(0, 32)
    ax_b.xaxis.set_major_locator(MultipleLocator(5))
    ax_b.set_xlabel("MSE reduction vs. Full-Val (%)", labelpad=3.0)
    clean_ax(ax_b, "x")

    place_panel_labels(fig, [(ax_a, "(a) Horizon and support size (medium)"),
                             (ax_b, "(b) Deployment budget (Tight / Medium / Loose)")], gap_pt=4.5)
    save_pdf(fig, output_dir, "fig7_robustness_forest")


def build_fig8_budget_feasibility(output_dir: Path):
    prof = json.loads(SRC_BUDGET_PROF.read_text(encoding="utf-8"))
    costs = np.array([(x["parameters"], x["operations"]) for x in prof["1"].values()], dtype=float)
    assert len(costs) == 19

    sel_dec = pd.read_csv(SRC_SEL_DEC)
    sub_e = sel_dec[(sel_dec["scope"] == "full") & (sel_dec["arm"] == "Match") & (sel_dec["stage"] == "E")].copy()
    assert len(sub_e) == 360

    fig = new_canvas(214)

    # Each resource coordinate is a breakpoint. A tile includes its lower limits.
    cfg = runpy.run_path(str(HERE.parents[2] / "msa_dti_v13/config.py"))
    families = cfg["ARCHITECTURE_FAMILY"]
    assert set(map(int, prof["1"])) == set(cfg["CANDIDATE_BANK"])
    budgets = cfg["DEPLOYMENT_BUDGETS"]
    params, ops = costs.T
    px = np.unique(np.r_[1200, params, 600000])
    oy = np.unique(np.r_[80000, ops, 25000000])
    counts = np.sum((params <= px[:-1, None])[None, :, :] &
                    (ops <= oy[:-1, None])[:, None, :], axis=2)
    totals = {b: int(np.sum((params <= p) & (ops <= o)))
              for b, (o, p) in budgets.items()}
    assert totals == {"tight": 10, "medium": 17, "loose": 19}
    assert len(np.unique(costs, axis=0)) == 17
    for b, (o, p) in budgets.items():
        col = np.searchsorted(px, p, side="right") - 1
        row = np.searchsorted(oy, o, side="right") - 1
        assert counts[row, col] == totals[b]
    assert not sub_e.duplicated(["slug", "bi"]).any()
    assert sub_e.groupby("bi").size().to_dict() == {0: 120, 1: 120, 2: 120}
    assert sub_e["slug"].nunique() == 120

    ax_s = add_ax(fig, 44.11, 52.56, 164.52, 155.52)
    scale = add_ax(fig, 214, 52.56, 7.78, 155.52)
    with matplotlib.rc_context({"font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif"}):
        tiles = ax_s.pcolormesh(px / 1e3, oy / 1e6, counts, shading="flat",
                                cmap="GnBu", vmin=0, vmax=len(costs), rasterized=True)
        ax_s.set(xscale="log", yscale="log", xlim=(1.2, 600), ylim=(.08, 25))
        ax_s.set_xticks([2, 10, 30, 100, 500], ["2", "10", "30", "100", "500"])
        ax_s.set_yticks([.2, .5, 1.5, 5, 20], ["0.2", "0.5", "1.5", "5", "20"])
        ax_s.minorticks_off()
        ax_s.tick_params(labelsize=8.5)
        for tick in ax_s.get_xticklabels() + ax_s.get_yticklabels():
            tick.set_fontfamily("DejaVu Serif")
        ax_s.set_xlabel("Parameter limit (thousands)", fontfamily="DejaVu Serif", labelpad=3)
        ax_s.set_ylabel("Operation limit (million ops)", fontfamily="DejaVu Serif", labelpad=3)
        # Mark the exact frontiers where the fifth, tenth and fifteenth
        # models become feasible. Count coincident models independently.
        for level in (5, 10, 15):
            first = np.flatnonzero(counts[-1] >= level)[0]
            x = px[first:] / 1e3
            y = oy[np.argmax(counts[:, first:] >= level, axis=0)] / 1e6
            ax_s.step(np.r_[x[0], x], np.r_[oy[-1] / 1e6, y, y[-1]],
                      where="post", lw=.55, color="#335c67", alpha=.65, zorder=1.1)
        kinds = np.array([families[int(i)] for i in prof["1"]])
        for family, marker, color in [("MLP", "o", "#d95f02"), ("TCN", "s", "#1b4332"),
                                      ("GRU", "^", "#7570b3")]:
            use = kinds == family
            ax_s.scatter(params[use] / 1e3, ops[use] / 1e6, marker=marker, s=25,
                         c=color, edgecolors="white", linewidths=.45, label=family, zorder=2)
        ax_s.legend(loc="upper left", fontsize=7.2, borderpad=.25, labelspacing=.15,
                    handletextpad=.25, markerscale=.85, framealpha=.9)
        offsets = {"tight": (6, -10), "medium": (0, -14), "loose": (-8, -12)}
        for b, (o, p) in budgets.items():
            point = p / 1e3, o / 1e6
            ax_s.plot(*point, marker="*", ms=9, color="#e63946", mec="white", mew=.6)
            ax_s.annotate(f"{b.title()} ({totals[b]})", point, xytext=offsets[b],
                          textcoords="offset points", va="center", fontsize=7.5, weight="bold",
                          ha={"tight": "left", "medium": "center", "loose": "right"}[b],
                          bbox=dict(boxstyle="round,pad=.15", fc="white", ec="#e63946",
                                    lw=.4, alpha=.9))
        bar = fig.colorbar(tiles, cax=scale, ticks=[0, 5, 10, 15, 19])
        bar.set_label("Feasible candidates", fontsize=8, fontfamily="DejaVu Serif", labelpad=1)
        bar.ax.tick_params(labelsize=7.5, pad=3)
        fig.text(126.37 / WIDTH_PT, 9.0 / 214, r"(a) Exact feasible count ($H=1$)",
                 fontsize=9, ha="center")

    # Panel (b) uses the final choices under each deployment budget.
    ax_h = fig.add_axes([0.640, 0.177, 0.253, 0.699])
    ax_cb = fig.add_axes([0.913, 0.177, 0.013, 0.699])
    top6 = [int(q) for q, _ in Counter(sub_e["pick"]).most_common(6)]
    rates = np.array([
        [100.0 * ((sub_e["bi"] == bi) & (sub_e["pick"] == q)).sum() / 120.0 for bi in (0, 1, 2)]
        for q in top6
    ])
    rates = np.vstack([rates, 100.0 - rates.sum(axis=0)])
    assert rates.shape == (7, 3) and np.allclose(rates.sum(axis=0), 100.0)

    cmap_gnbu = plt.get_cmap("GnBu")
    norm_sel = Normalize(0, 60)
    # Vector cells preserve imshow cell boundaries, order, colors and limits.
    im = ax_h.pcolormesh(np.arange(4) - 0.5, np.arange(8) - 0.5, rates,
                         cmap=cmap_gnbu, norm=norm_sel, shading="flat",
                         edgecolors="face", linewidth=0, rasterized=False, antialiased=False)
    ax_h.set(xlim=(-0.5, 2.5), ylim=(6.5, -0.5), aspect="auto")
    ax_h.set_xticks([0, 1, 2], ["Tight", "Medium", "Loose"])
    ax_h.set_yticks(range(7), [f"A{x}" for x in top6] + ["Other"])
    ax_h.tick_params(length=3, width=0.7, pad=3)
    for i in range(7):
        for j in range(3):
            rgba = cmap_gnbu(norm_sel(rates[i, j]))
            ax_h.text(j, i, f"{rates[i, j]:.1f}%", ha="center", va="center",
                      fontsize=8.0, color=contrast_text_color(rgba))
    cb = fig.colorbar(im, cax=ax_cb, ticks=range(0, 61, 15))
    # Vector colorbar; same-color 0.4 pt cell edges match the target and avoid seams.
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0.4)
    cb.set_label("Selection rate (%)", labelpad=4)

    fig.text(.7665, .0418042021965195, "(b) Final model selection", ha="center", fontsize=FONT_SIZE)
    receipt = {"feasible": totals, "tasks_per_budget": 120,
               "selection_percent": {key: row.tolist() for key, row in zip(
                   [f"A{x}" for x in top6] + ["Other"], rates)}}
    (output_dir / "fig8_counts.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    save_pdf(fig, output_dir, "fig8_budget_feasibility", pdf_dpi=600)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory for the three figure PDFs")
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    build_fig6(output_dir)
    build_fig7_forest(output_dir)
    build_fig8_budget_feasibility(output_dir)


if __name__ == "__main__":
    main()
