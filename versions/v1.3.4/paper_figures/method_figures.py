"""Rebuild the vector illustrations in Sections 4.1 and 4.4."""
from __future__ import annotations

import html
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

# Unified Elsevier publication palette
INK       = "#1F2328"
INK2      = "#1A1D20"
SUB_INK   = "#4B5563"
GREY_LINE = "#64748B"
CREAM_BG  = "#FDF8F0"
CREAM_BD  = "#D89A54"
CREAM_BOX = "#F8F4EC"
SLATE_BG  = "#F2F4F7"
SLATE_BD  = "#374151"
BLUE_ZONE = "#F2F8FC"
BLUE_DASH = "#74A9CF"
BLUE_MAIN = "#2E6DA4"
BLUE_DARK = "#1D4F7A"
BLUE_TINT = "#E6F0F8"
BLUE_BAND = "#E5EFF7"
TEAL_MAIN = "#2A8C96"
ORG_ZONE  = "#FDF6EE"
ORG_TINT  = "#FDF2E9"
ORG_DASH  = "#DE9F62"
ORG_MAIN  = "#C85A17"
SAGE_BG   = "#EDF6EF"
SAGE_DARK = "#2B7A3D"
SAGE_TXT  = "#1E562B"
SLATE_SRV = "#36414C"
BAR_TRACK = "#EAEEF2"
BAR_BLUE  = "#8BA6C1"
WAVE_1    = "#1F4E79"
WAVE_2    = "#3A7CA5"
WAVE_3    = "#7C9BB8"
MAT_POS   = "#D6E8D8"
MAT_NEG   = "#E2E8EE"
BAR_GREY  = "#D5DCE3"
CARD_BG   = "#F6F8FA"
BAR_COLS  = ["#3D5467", "#678096", "#8FA0AE", "#C4B4A3"]


def rbox(ax, x, y, w, h, fc="white", ec=INK, lw=0.95, r=0.015, z=2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(p)
    return p


def rect(ax, x, y, w, h, fc="white", ec=INK, lw=0.90, z=2, ls="-"):
    p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color=INK, lw=1.0, z=6, hl=3.8, hw=2.2, ls="-", rad=0.0):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                        color=color, linewidth=lw, linestyle=ls, zorder=z,
                        connectionstyle=f"arc3,rad={rad}",
                        mutation_scale=1.0, shrinkA=0.0, shrinkB=0.0)
    ax.add_patch(a)


def poly_arr(ax, pts, color=INK, lw=1.0, z=6, hl=3.8, hw=2.2, ls="-"):
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, lw=lw, ls=ls, solid_joinstyle="miter",
                solid_capstyle="projecting", zorder=z)
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1],
          color=color, lw=lw, z=z, hl=hl, hw=hw, ls=ls)


def draw_gauge(ax, cx, cy, rx, aspect, color=ORG_MAIN, z=4):
    ry = rx * aspect
    ax.add_patch(Arc((cx, cy - 0.12*ry), 2*rx, 2*ry, angle=0, theta1=-20, theta2=200,
                     color=color, lw=1.40, zorder=z))
    for ang in np.linspace(0, 180, 7):
        rad = np.deg2rad(ang)
        ax.plot([cx + 0.74*rx*np.cos(rad), cx + 0.96*rx*np.cos(rad)],
                [cy - 0.12*ry + 0.74*ry*np.sin(rad), cy - 0.12*ry + 0.96*ry*np.sin(rad)],
                color=color, lw=0.72, zorder=z)
    nrad = np.deg2rad(46)
    ax.plot([cx, cx + 0.70*rx*np.cos(nrad)],
            [cy - 0.12*ry, cy - 0.12*ry + 0.70*ry*np.sin(nrad)],
            color=color, lw=1.30, zorder=z+1)
    ax.add_patch(Ellipse((cx, cy - 0.12*ry), 0.28*rx, 0.28*ry,
                         facecolor="white", edgecolor=color, lw=1.08, zorder=z+2))


def draw_chip(ax, cx, cy, rx, aspect, color=ORG_MAIN, z=4):
    ry = rx * aspect
    sx, sy = 1.28*rx, 1.28*ry
    rbox(ax, cx - sx/2, cy - sy/2, sx, sy, fc="white", ec=color, lw=1.25, r=0.14*rx, z=z)
    ix, iy = 0.68*rx, 0.68*ry
    rbox(ax, cx - ix/2, cy - iy/2, ix, iy, fc=ORG_TINT, ec=color, lw=0.88, r=0.06*rx, z=z+1)
    for off in [-0.34, 0.0, 0.34]:
        ax.plot([cx + off*rx, cx + off*rx], [cy + sy/2, cy + sy/2 + 0.30*ry], color=color, lw=0.92, zorder=z)
        ax.plot([cx + off*rx, cx + off*rx], [cy - sy/2, cy - sy/2 - 0.30*ry], color=color, lw=0.92, zorder=z)
        ax.plot([cx - sx/2, cx - sx/2 - 0.30*rx], [cy + off*ry, cy + off*ry], color=color, lw=0.92, zorder=z)
        ax.plot([cx + sx/2, cx + sx/2 + 0.30*rx], [cy + off*ry, cy + off*ry], color=color, lw=0.92, zorder=z)


def draw_net_fig1(ax, cx, cy, w, h, layers, aspect, node_ec=BLUE_MAIN, edge_c="#8A99A8",
                  node_fc="white", node_rx=0.0044, lw_edge=0.56, z=4):
    xs = np.linspace(cx - w/2, cx + w/2, len(layers))
    coords = []
    for lx, n in zip(xs, layers):
        ys = [cy] if n == 1 else np.linspace(cy - h/2, cy + h/2, n)
        coords.append([(lx, ly) for ly in ys])
    for li in range(len(coords) - 1):
        for p1 in coords[li]:
            for p2 in coords[li + 1]:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=edge_c, lw=lw_edge, zorder=z)
    ry = node_rx * aspect
    for col in coords:
        for (px, py) in col:
            ax.add_patch(Ellipse((px, py), 2*node_rx, 2*ry, facecolor=node_fc,
                                 edgecolor=node_ec, linewidth=0.76, zorder=z+1))


def draw_server_rack(ax, x, y, w, h, n_slots, led_color, aspect, z=4):
    rbox(ax, x, y, w, h, fc=SLATE_SRV, ec=INK, lw=0.75, r=0.005, z=z)
    ys = np.linspace(y + h - h/(n_slots+1.1), y + h/(n_slots+1.1), n_slots)
    for sy in ys:
        ax.plot([x + 0.18*w, x + 0.64*w], [sy, sy], color="#C5D0DB", lw=0.88, solid_capstyle="round", zorder=z+1)
        ax.add_patch(Ellipse((x + 0.80*w, sy), 0.13*w, 0.13*w*aspect, facecolor=led_color, edgecolor="none", zorder=z+1))


def draw_waveform(ax, x, y, w, h, seed=1, color=WAVE_1, lw=0.88, axes_box=True, z=4):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 55)
    sig = np.cumsum(rng.normal(0, 0.14, len(t))) + 0.35 * np.sin(2.8 * np.pi * t + seed)
    sig = (sig - sig.min()) / (sig.max() - sig.min() + 1e-8)
    px = x + 0.06 * w + 0.88 * w * t
    py = y + 0.16 * h + 0.72 * h * sig
    if axes_box:
        ax.plot([x + 0.04 * w, x + 0.04 * w, x + 0.96 * w],
                [y + 0.92 * h, y + 0.10 * h, y + 0.10 * h],
                color="#7E90A0", lw=0.65, zorder=z)
    ax.plot(px, py, color=color, lw=lw, zorder=z + 1)


def draw_table_icon(ax, cx, cy, w, h, color=SLATE_BD, fc="white", z=4):
    x0, y0 = cx - w/2, cy - h/2
    rbox(ax, x0, y0, w, h, fc=fc, ec=color, lw=0.85, r=0.14*min(w, h), z=z)
    ax.plot([x0, x0 + w], [y0 + 0.68*h, y0 + 0.68*h], color=color, lw=0.72, zorder=z+1)
    ax.plot([x0, x0 + w], [y0 + 0.34*h, y0 + 0.34*h], color=color, lw=0.52, alpha=0.8, zorder=z+1)
    ax.plot([x0 + 0.38*w, x0 + 0.38*w], [y0, y0 + 0.68*h], color=color, lw=0.52, alpha=0.8, zorder=z+1)


def draw_check_badge(ax, cx, cy, s, aspect, z=5):
    w, h = s, s * aspect * 1.05
    rect(ax, cx - w/2, cy - h/2, w, h, fc="white", ec=INK2, lw=0.78, z=z)
    ax.plot([cx - 0.30*w, cx - 0.04*w, cx + 0.42*w],
            [cy - 0.04*h, cy - 0.30*h, cy + 0.34*h],
            color=SAGE_DARK, lw=1.85, solid_capstyle="round", solid_joinstyle="round", zorder=z+1)


def draw_mini_net(ax, x, y, w, h, kind="mlp", fc="white", ec=INK2, lw=0.78, z=4):
    rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=0.008, z=z)
    pad_x, pad_y = 0.22*w, 0.22*h
    layers = [2, 3, 1] if kind == "mlp" else ([1, 2, 2, 1] if kind == "tcn" else [2, 2, 2])
    xs = np.linspace(x + pad_x, x + w - pad_x, len(layers))
    coords = [[(lx, y + h/2)] if cnt == 1 else [(lx, ly) for ly in np.linspace(y + pad_y, y + h - pad_y, cnt)]
              for lx, cnt in zip(xs, layers)]
    for li in range(len(coords) - 1):
        for p1 in coords[li]:
            for p2 in coords[li + 1]:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=ec, lw=0.45, alpha=0.85, zorder=z+1)
    if kind == "gru":
        for lx, ly in coords[1]:
            ax.plot([lx, lx], [ly - 0.14*h, ly + 0.14*h], color=ec, lw=0.45, zorder=z+1)
    for col in coords:
        for px, py in col:
            ax.scatter([px], [py], s=5.8, facecolors="white" if kind != "gru" else "#DDE7F0",
                       edgecolors=ec, linewidths=0.52, zorder=z+2)


def draw_open_net(ax, cx, cy, w, h, aspect, layers=(3, 4, 3), node_fc="#DCE6EF", ec="#3A4754", rx=0.0042, z=4):
    xs = np.linspace(cx - w/2, cx + w/2, len(layers))
    coords = []
    for lx, n in zip(xs, layers):
        ys = [cy] if n == 1 else np.linspace(cy - h/2, cy + h/2, n)
        coords.append([(lx, ly) for ly in ys])
    for li in range(len(coords) - 1):
        for p1 in coords[li]:
            for p2 in coords[li + 1]:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#738290", lw=0.50, zorder=z)
    ry = rx * aspect
    for col in coords:
        for px, py in col:
            ax.add_patch(Ellipse((px, py), 2*rx, 2*ry, facecolor=node_fc, edgecolor=ec, lw=0.66, zorder=z+1))


# ============================================================
# FIGURE 1 (164 x 98 mm)
# ============================================================
def build_fig2(out_pdf: Path, out_svg: Path):
    W_mm, H_mm = 164.0, 100.0
    aspect = W_mm / H_mm
    fig = plt.figure(figsize=(W_mm / 25.4, H_mm / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    LW_MAIN = 0.90
    HL, HW = 3.2, 1.80
    HL_S, HW_S = 2.6, 1.50

    def draw_stage_title(cx, cy, num_str, title_str, fs=7.6):
        t_tmp = ax.text(0.5, 0.5, title_str, ha="left", va="center", fontsize=fs, fontweight="bold", color=INK2)
        fig.canvas.draw()
        bb = t_tmp.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(ax.transData.inverted())
        tw = bb.width
        t_tmp.remove()
        dia_y = 0.0285 * (fs / 7.6)
        dia_x = dia_y / aspect
        gap = 0.0085
        total_w = dia_x + gap + tw
        x0 = cx - total_w / 2.0
        bx = x0 + dia_x / 2.0
        ax.add_patch(Ellipse((bx, cy), dia_x, dia_y, facecolor=INK2, edgecolor=INK2, lw=0.80, zorder=4))
        ax.text(bx, cy - 0.0005, num_str, ha="center", va="center", fontsize=fs*0.76, fontweight="bold", color="white", zorder=5)
        ax.text(x0 + dia_x + gap, cy, title_str, ha="left", va="center", fontsize=fs, fontweight="bold", color=INK2, zorder=4)
        return x0, x0 + total_w

    ax.text(0.125, 0.962, "Deployment Limits", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK2)
    rbox(ax, 0.030, 0.772, 0.190, 0.166, fc="white", ec=INK2, lw=0.90, r=0.018, z=2)
    draw_gauge(ax, 0.079, 0.882, 0.021, aspect, color=ORG_MAIN, z=4)
    ax.text(0.079, 0.808, "Estimated\noperations", ha="center", va="center", fontsize=6.4, fontweight="bold", color=INK2, zorder=4)
    draw_chip(ax, 0.171, 0.882, 0.0185, aspect, color=ORG_MAIN, z=4)
    ax.text(0.171, 0.808, "Trainable\nparameters", ha="center", va="center", fontsize=6.4, fontweight="bold", color=INK2, zorder=4)

    ax.text(0.352, 0.962, "Source & Historical Data", ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK2)
    rbox(ax, 0.244, 0.800, 0.184, 0.138, fc="white", ec=INK2, lw=0.78, r=0.016, z=1)
    rbox(ax, 0.256, 0.786, 0.184, 0.138, fc="white", ec=INK2, lw=0.78, r=0.016, z=2)
    rbox(ax, 0.268, 0.772, 0.184, 0.138, fc="white", ec=INK2, lw=0.90, r=0.016, z=3)
    draw_waveform(ax, 0.280, 0.869, 0.160, 0.030, seed=11, color=WAVE_1, lw=0.88, z=4)
    draw_waveform(ax, 0.280, 0.833, 0.160, 0.030, seed=22, color=WAVE_2, lw=0.88, z=4)
    draw_waveform(ax, 0.280, 0.797, 0.160, 0.030, seed=33, color=WAVE_3, lw=0.88, z=4)
    ax.text(0.360, 0.784, "...", ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK2, zorder=5)

    ax.text(0.610, 0.962, "Target Data", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK2)
    rbox(ax, 0.488, 0.772, 0.244, 0.166, fc="white", ec=INK2, lw=0.90, r=0.018, z=2)
    ax.plot([0.610, 0.610], [0.788, 0.922], color="#9AA5B1", lw=0.75, zorder=3)
    ax.text(0.549, 0.904, "Few-Shot\nSupport", ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK2, zorder=4)
    draw_waveform(ax, 0.502, 0.785, 0.094, 0.088, seed=41, color=WAVE_2, lw=0.86, z=4)
    ax.text(0.671, 0.904, "Validation\nSet", ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK2, zorder=4)
    draw_waveform(ax, 0.624, 0.785, 0.094, 0.088, seed=52, color=WAVE_1, lw=0.86, z=4)

    rbox(ax, 0.760, 0.772, 0.210, 0.194, fc="white", ec=INK2, lw=0.90, r=0.018, z=2)
    draw_mini_net(ax, 0.780, 0.910, 0.034, 0.041, kind="mlp", lw=0.72, z=4)
    ax.text(0.826, 0.930, "Candidate model", ha="left", va="center", fontsize=6.4, fontweight="bold", color=INK2, zorder=4)
    draw_table_icon(ax, 0.797, 0.868, 0.034, 0.035, color=SLATE_BD, fc=SLATE_BG, z=4)
    ax.text(0.826, 0.868, "Historical records", ha="left", va="center", fontsize=6.4, fontweight="bold", color=INK2, zorder=4)
    rect(ax, .780, .793, .034, .026, fc="#D8EDDF", ec=SAGE_DARK, lw=.8, z=4)
    ax.text(0.826, 0.806, "Instantiated DT", ha="left", va="center", fontsize=6.4, fontweight="bold", color=INK2, zorder=4)

    m1x, m1y, m1w, m1h = 0.030, 0.386, 0.448, 0.326
    rect(ax, m1x, m1y, m1w, m1h, fc="white", ec=INK2, lw=0.92, z=1)
    draw_stage_title(m1x + m1w/2, 0.688, "1", "Candidate Bank & Historical Profiling", fs=7.4)

    a1x, a1y, a1w, a1h = 0.040, 0.408, 0.114, 0.200
    rbox(ax, a1x, a1y, a1w, a1h, fc="white", ec=INK2, lw=0.80, r=0.014, z=2)
    ax.text(a1x + a1w/2, a1y + a1h - 0.032, "Architecture\nSpace", ha="center", va="center", fontsize=6.2, fontweight="bold", color=INK2, zorder=4)
    draw_mini_net(ax, a1x + 0.008, a1y + 0.020, 0.026, 0.108, kind="mlp", z=4)
    draw_mini_net(ax, a1x + 0.039, a1y + 0.020, 0.026, 0.108, kind="tcn", z=4)
    ax.text(a1x + 0.073, a1y + 0.074, "...", ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK2, zorder=4)
    draw_mini_net(ax, a1x + 0.081, a1y + 0.020, 0.026, 0.108, kind="gru", z=4)

    arrow(ax, a1x + a1w + 0.002, a1y + a1h/2, 0.198, a1y + a1h/2, color=INK2, lw=0.85, hl=HL_S, hw=HW_S)
    ax.text(0.176, a1y + a1h/2 + 0.035, "Train &\nscreen", ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK2)

    cb_x, cb_y, cb_w, cb_h = 0.200, 0.408, 0.124, 0.200
    rbox(ax, cb_x, cb_y, cb_w, cb_h, fc=CREAM_BOX, ec=INK2, lw=0.82, r=0.014, z=2)
    ax.text(cb_x + cb_w/2, cb_y + cb_h - 0.024, "Candidate Bank", ha="center", va="center", fontsize=6.3, fontweight="bold", color=INK2, zorder=4)
    ax.text(cb_x + cb_w/2, cb_y + cb_h - 0.053, "Source weights", ha="center", va="center", fontsize=5.8, color=SUB_INK, zorder=4)
    draw_mini_net(ax, cb_x + 0.009, cb_y + 0.019, 0.029, 0.102, kind="mlp", fc="white", z=4)
    draw_mini_net(ax, cb_x + 0.044, cb_y + 0.019, 0.029, 0.102, kind="tcn", fc="white", z=4)
    ax.text(cb_x + 0.080, cb_y + 0.070, "...", ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK2, zorder=4)
    draw_mini_net(ax, cb_x + 0.087, cb_y + 0.019, 0.029, 0.102, kind="gru", fc="white", z=4)

    arrow(ax, cb_x + cb_w + 0.002, cb_y + cb_h/2, 0.366, cb_y + cb_h/2, color=INK2, lw=0.85, hl=HL_S, hw=HW_S)
    ax.text(0.345, cb_y + cb_h/2 + 0.025, "Profile", ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK2)

    hr_x, hr_y, hr_w, hr_h = 0.368, 0.408, 0.100, 0.200
    rbox(ax, hr_x, hr_y, hr_w, hr_h, fc=SLATE_BG, ec=SLATE_BD, lw=0.85, r=0.014, z=2)
    draw_table_icon(ax, hr_x + hr_w/2, hr_y + 0.155, 0.040, 0.043, color=SLATE_BD, fc="white", z=4)
    ax.text(hr_x + hr_w/2, hr_y + 0.094, "Historical\nRecords", ha="center", va="center", fontsize=6.4, fontweight="bold", color=INK2, zorder=4)
    ax.text(hr_x + hr_w/2, hr_y + 0.036, "Losses and\nresponses", ha="center", va="center", fontsize=5.8, color=SUB_INK, zorder=4)

    m2x, m2y, m2w, m2h = 0.030, 0.024, 0.448, 0.296
    rect(ax, m2x, m2y, m2w, m2h, fc="white", ec=INK2, lw=0.92, z=1)
    t2_x0, _ = draw_stage_title(m2x + m2w/2, m2y + m2h - 0.029, "2", "Dual-Limit Candidate Filtering", fs=7.5)

    funnel = Polygon([[0.068, 0.238], [0.184, 0.204], [0.184, 0.104], [0.068, 0.070]],
                     closed=True, facecolor=CREAM_BOX, edgecolor=INK2, lw=0.90, zorder=3)
    ax.add_patch(funnel)
    ax.text(0.122, 0.154, "Dual-Limit\nFilter", ha="center", va="center", fontsize=6.8, fontweight="bold", color=INK2, zorder=4)

    arrow(ax, 0.185, 0.154, 0.240, 0.154, color=INK2, lw=LW_MAIN, hl=HL, hw=HW)

    fcs_x, fcs_y, fcs_w, fcs_h = 0.242, 0.060, 0.218, 0.188
    rbox(ax, fcs_x, fcs_y, fcs_w, fcs_h, fc="white", ec=INK2, lw=0.82, r=0.015, z=2)
    ax.text(fcs_x + fcs_w/2, fcs_y + fcs_h - 0.026, "Feasible Candidate Set", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color=INK2, zorder=4)
    draw_mini_net(ax, fcs_x + 0.028, fcs_y + 0.022, 0.042, 0.106, kind="tcn", z=4)
    ax.text(fcs_x + fcs_w/2, fcs_y + 0.074, "...", ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK2, zorder=4)
    draw_mini_net(ax, fcs_x + 0.148, fcs_y + 0.022, 0.042, 0.106, kind="gru", z=4)

    m3x, m3y, m3w, m3h = 0.514, 0.386, 0.456, 0.340
    rect(ax, m3x, m3y, m3w, m3h, fc="white", ec=INK2, lw=0.92, z=1)
    draw_stage_title(m3x + m3w/2, 0.703, "3", "Response-Guided Model Selection", fs=7.5)

    # Only the feasible set enters the horizon decision. The historical input
    # joins the short-horizon calibration step after the screen.
    cx, cy, dx, dy = .742, .618, .095, .039
    L, R, half = .630, .854, .099
    top_y, low_y, half_h = .537, .453, .032
    ax.add_patch(Polygon([(cx,cy+dy), (cx+dx,cy), (cx,cy-dy), (cx-dx,cy)],
                         closed=True, facecolor=SLATE_BG, edgecolor=INK2, lw=.86, zorder=3))
    ax.text(cx,cy,"Forecast Horizon",ha="center",va="center",fontsize=6.32,
            fontweight="bold",color=INK2,zorder=5)
    for x, direction, horizon, first, second in [
            (L, -1, "Short", "Response Probe\n& Lower-Bound Screen",
             "Historical Calibration\n& Pairwise Guard"),
            (R, 1, "Longer", "Directional\nResponse Probe",
             "Shortlist Fine-Tuning\n& Validation")]:
        poly_arr(ax, [(cx+direction*dx,cy),(x,cy),(x,top_y+half_h+.001)],
                 color=INK2,lw=.86,hl=2.7,hw=1.48)
        ax.text(x+direction*.013, .595, horizon, ha="right" if direction<0 else "left",
                va="center", fontsize=6.25, color=INK2, zorder=5)
        for y, label in [(top_y,first),(low_y,second)]:
            rect(ax,x-half,y-half_h,2*half,2*half_h,fc="white",ec=SLATE_BD,lw=.84,z=3)
            ax.text(x,y,label,ha="center",va="center",fontsize=6.4,
                    color=INK2,linespacing=1.08,zorder=5)
        arrow(ax,x,top_y-half_h,x,low_y+half_h+.001,color=INK2,lw=.82,hl=2.25,hw=1.3)
    ax.plot([L,L,R,R],[low_y-half_h,.404,.404,low_y-half_h],lw=.85,
            color=INK2,solid_joinstyle="miter",zorder=5)
    arrow(ax,cx,.404,cx,.354,color=INK2,lw=.88,hl=HL_S,hw=HW_S)

    m4x, m4y, m4w, m4h = 0.514, 0.024, 0.456, 0.328
    rect(ax, m4x, m4y, m4w, m4h, fc="white", ec=INK2, lw=0.92, z=1)
    draw_stage_title(m4x + m4w/2, m4y + m4h - 0.026, "4", "Structure-Preserving Adaptation", fs=7.5)

    sa_x, sa_y, sa_w, sa_h = 0.526, 0.120, 0.432, 0.186
    rbox(ax, sa_x, sa_y, sa_w, sa_h, fc="#F6F7F9", ec=SLATE_BD, lw=0.80, r=.004, z=2)
    ax.text(sa_x + sa_w/2, sa_y + sa_h - 0.016, "Same Architecture", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=SLATE_BD, zorder=4)

    b4x, b4y, b4w, b4h = 0.534, 0.144, 0.092, 0.118
    rbox(ax, b4x, b4y, b4w, b4h, fc="white", ec=INK2, lw=0.78, r=.004, z=3)
    ax.text(b4x + b4w/2, b4y + b4h/2, "Backbone\nState\nSelection", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color=INK2, zorder=4)

    u4x, u4y, u4w, u4h = 0.644, 0.228, 0.194, 0.046
    rbox(ax, u4x, u4y, u4w, u4h, fc="white", ec=INK2, lw=0.78, r=.004, z=3)
    ax.text(u4x + u4w/2, u4y + u4h/2, "Unmodified Backbone", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=INK2, zorder=4)

    r4x, r4y, r4w, r4h = 0.644, 0.132, 0.194, 0.084
    rbox(ax, r4x, r4y, r4w, r4h, fc=CREAM_BOX, ec=INK2, lw=0.78, r=.004, ls="--", z=3)
    ax.text(r4x + r4w/2, r4y + 0.064, "Optional Hidden-Channel", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=INK2, zorder=4)
    ax.text(r4x + r4w/2, r4y + 0.041, "Routing", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=INK2, zorder=4)
    ax.text(r4x + r4w/2, r4y + 0.017, "+ Response Reconstruction", ha="center", va="center",
            fontsize=5.8, color=SUB_INK, zorder=4)

    c4x, c4y, c4w, c4h = 0.856, 0.144, 0.094, 0.118
    rbox(ax, c4x, c4y, c4w, c4h, fc="white", ec=INK2, lw=0.80, r=.004, z=3)
    ax.text(c4x + c4w/2, c4y + c4h/2, "Multi-Scale\nOutput\nCalibration", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color=INK2, zorder=4)

    fx = 0.635
    ax.plot([b4x + b4w, fx], [b4y + b4h/2, b4y + b4h/2], color=INK2, lw=0.78, zorder=5)
    poly_arr(ax, [(fx, b4y + b4h/2), (fx, u4y + u4h/2), (u4x - 0.002, u4y + u4h/2)], color=INK2, lw=0.78, hl=2.2, hw=1.3)
    poly_arr(ax, [(fx, b4y + b4h/2), (fx, r4y + r4h/2), (r4x - 0.002, r4y + r4h/2)], color=INK2, lw=0.78, hl=2.2, hw=1.3)

    mx = 0.847
    ax.plot([u4x + u4w, mx], [u4y + u4h/2, u4y + u4h/2], color=INK2, lw=0.78, zorder=5)
    ax.plot([r4x + r4w, mx], [r4y + r4h/2, r4y + r4h/2], color=INK2, lw=0.78, zorder=5)
    ax.plot([mx, mx], [r4y + r4h/2, u4y + u4h/2], color=INK2, lw=0.78, zorder=5)
    arrow(ax, mx, c4y + c4h/2, c4x - 0.002, c4y + c4h/2, color=INK2, lw=0.80, hl=2.3, hw=1.35)

    arrow(ax, m4x + m4w/2, sa_y, m4x + m4w/2, 0.095, color=INK2, lw=0.86, hl=HL_S, hw=HW_S)
    rect(ax, .607, .036, .270, .057, fc="#D8EDDF", ec=SAGE_DARK, lw=.9, z=3)
    ax.text(.742, .0645, "Target-Specific DT Model", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=INK2, zorder=4)

    poly_arr(ax, [(0.030, 0.855), (0.013, 0.855), (0.013, 0.154), (0.066, 0.154)], color=INK2, lw=LW_MAIN, hl=HL, hw=HW)
    arrow(ax, 0.360, 0.772, 0.360, m1y + m1h + 0.002, color=INK2, lw=LW_MAIN, hl=HL, hw=HW)

    drop_x = 0.104
    assert drop_x < t2_x0 - 0.012
    poly_arr(ax, [(cb_x + cb_w/2, cb_y), (cb_x + cb_w/2, 0.352), (drop_x, 0.352), (drop_x, 0.228)],
             color=INK2, lw=LW_MAIN, hl=HL, hw=HW)

    # The two input paths cross without a junction.
    poly_arr(ax, [(fcs_x+fcs_w,.154),(.496,.154),(.496,.676),(cx,.676),(cx,cy+dy+.001)],
             color=INK2,lw=.86,hl=2.05,hw=1.18,z=6)
    ax.plot([.489,.503],[low_y,low_y],color="white",lw=3.6,zorder=7)
    arrow(ax,hr_x+hr_w,low_y,L-half-.001,low_y,color=SLATE_BD,lw=.87,hl=HL_S,hw=HW_S,z=8)
    arrow(ax, 0.671, 0.772, 0.671, m3y + m3h + 0.002, color=INK2, lw=LW_MAIN, hl=HL, hw=HW)
    poly_arr(ax, [(0.549, 0.772), (0.549, 0.748), (0.986, 0.748), (0.986, 0.213), (sa_x + sa_w + 0.002, 0.213)],
             color=INK2, lw=LW_MAIN, hl=HL, hw=HW)
    ax.plot([0.671, 0.671], [0.772, 0.748], color=INK2, lw=LW_MAIN, zorder=6)

    fig.savefig(out_pdf, format="pdf", metadata={"Creator": "MSA-DTI pure vector script", "Title": "fig2"})
    fig.savefig(out_svg, format="svg", metadata={"Creator": "MSA-DTI pure vector script"})
    plt.close(fig)


# ============================================================
# FIGURE 3 (164 x 76 mm)
# ============================================================
def build_fig4(out_pdf: Path, out_svg: Path):
    W_MM, H_MM = 164.0, 68.0
    ASPECT = W_MM / H_MM
    SHADE_BG = "#F8FAFC"
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle vertical dashed divider between Panel (a) and Panel (b)
    ax.plot([0.352, 0.352], [0.140, 0.945], color="#E2E8F0", lw=0.85, ls="--", zorder=1)

    # ============================================================
    # PANEL (a): Backbone state selection (x = 0.012 .. 0.344)
    # ============================================================
    ax0, ax1 = 0.054, 0.338
    ay0, ay1 = 0.258, 0.880

    # Vertical loss axis (with arrowhead) and clean horizontal categorical baseline
    arrow(ax, ax0, ay0, ax0, ay1 + 0.024, color=INK2, lw=1.0, hl=3.8, hw=2.1, z=6)
    ax.plot([ax0, ax1], [ay0, ay0], color=INK2, lw=1.0, zorder=6)
    ax.text(0.022, 0.568, "Validation loss (conceptual)", ha="center", va="center",
            rotation=90, fontsize=6.7, color=INK2)

    # Dotted separator and subtle backdrop highlighting the interpolated midpoint state
    div_x = 0.264
    ax.plot([div_x, div_x], [ay0 + 0.008, ay1 - 0.052], color="#CBD5E1", lw=0.85, ls=":", zorder=2)
    rect(ax, div_x + 0.004, ay0 + 0.005, ax1 - div_x - 0.006, ay1 - ay0 - 0.062,
         fc=SHADE_BG, ec="none", lw=0, z=1)

    # Four SGD trajectory checkpoints: Step 0, Step 10, Step 25, Step 50
    xs_t = np.array([0.079, 0.132, 0.185, 0.238])
    ys_t = np.array([0.742, 0.516, 0.474, 0.636])
    poly_c = np.polyfit(xs_t, ys_t, 3)
    xs_sm = np.linspace(xs_t[0], xs_t[-1], 80)
    ax.plot(xs_sm, np.polyval(poly_c, xs_sm), color=BLUE_MAIN, lw=1.55, zorder=3)

    # Fifth candidate: Parameter midpoint (interpolated between Step 0 and Step 50)
    x_mid, y_mid = 0.304, 0.374
    arrow(ax, xs_t[0] + 0.008, ys_t[0] + 0.008, x_mid - 0.006, y_mid + 0.032,
          color=ORG_MAIN, lw=0.90, ls="--", hl=3.1, hw=1.75, rad=-0.18, z=2.5)
    arrow(ax, xs_t[3] + 0.006, ys_t[3] - 0.010, x_mid - 0.005, y_mid + 0.030,
          color=ORG_MAIN, lw=0.90, ls="--", hl=3.1, hw=1.75, rad=0.14, z=2.5)

    # Source init & explicit interpolation annotation
    ax.text(xs_t[0] - 0.012, ys_t[0] + 0.044, "Source init", ha="left", va="bottom",
            fontsize=6.0, color=SUB_INK)
    ax.text(0.208, 0.884, "Parameter midpoint\n(initial and final)", ha="center", va="center",
            fontsize=6.0, style="italic", color=ORG_MAIN, linespacing=1.12, zorder=4)

    drx = 0.0076
    dry = drx * ASPECT
    step_labs = ["Initial", "Early", "Middle", "Final"]
    tick_objs = []
    for idx, (px, py, tlab) in enumerate(zip(xs_t, ys_t, step_labs)):
        ax.plot([px, px], [ay0 - 0.012, ay0 + 0.012], color=INK2, lw=0.82, zorder=5)
        to = ax.text(px, ay0 - 0.038, tlab, ha="center", va="center", fontsize=6.0, color=INK2)
        tick_objs.append((tlab, to))
        fc_d = "white" if idx == 0 else "#DCE6EF"
        ax.add_patch(Ellipse((px, py), 2*drx, 2*dry, facecolor=fc_d, edgecolor=BLUE_DARK, lw=1.0, zorder=5))

    # Fifth categorical tick: Parameter midpoint
    ax.plot([x_mid, x_mid], [ay0 - 0.012, ay0 + 0.012], color=INK2, lw=0.82, zorder=5)
    to_mid = ax.text(x_mid, ay0 - 0.052, "Parameter\nmidpoint", ha="center", va="center",
                     fontsize=6.0, fontweight="bold", color=BLUE_DARK, linespacing=1.05)
    tick_objs.append(("Parameter midpoint", to_mid))

    # Categorical horizontal axis label
    ax.text(0.194, ay0 - 0.120, "Candidate backbone state", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=INK2)

    # Selected backbone state highlight & dashed reference line
    ax.add_patch(Ellipse((x_mid, y_mid), 2*drx*1.16, 2*dry*1.16, facecolor=BLUE_DARK, edgecolor=INK2, lw=1.20, zorder=6))
    ax.plot([ax0 + 0.004, x_mid - 0.012], [y_mid, y_mid], color=BLUE_MAIN, lw=0.80, ls="--", zorder=2.5)
    ax.text(0.158, y_mid - 0.042, "Selected backbone state", ha="center", va="top",
            fontsize=6.2, fontweight="bold", color=BLUE_DARK, zorder=5)

    ax.text(0.180, 0.044, "(a) Backbone state selection", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=INK2)

    # ============================================================
    # PANEL (b): Optional hidden-channel routing and multi-scale output calibration
    # ============================================================
    arrow(ax, 0.340, 0.525, 0.371, 0.525, color=INK2, lw=1.0, hl=3.8, hw=2.1, z=5)

    # 1. Input window
    ix, iy, iw, ih = 0.373, 0.232, 0.068, 0.548
    rbox(ax, ix, iy, iw, ih, fc="white", ec=INK2, lw=0.95, r=0.014, z=2)
    ax.text(ix + iw/2, iy + ih + 0.048, "Input window", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=INK2)

    slot_ys = np.linspace(iy + ih - 0.070, iy + 0.070, 5)
    for si, sy in enumerate(slot_ys):
        is_load = (si == 2)
        rbox(ax, ix + 0.007, sy - 0.029, iw - 0.014, 0.058,
             fc=ORG_TINT if is_load else CARD_BG,
             ec=ORG_MAIN if is_load else "#9AA5B1",
             lw=1.20 if is_load else 0.70, r=0.007, z=3)
        if is_load:
            ax.text(ix + iw/2, sy, "Load", ha="center", va="center",
                    fontsize=6.6, fontweight="bold", color=ORG_MAIN, zorder=4)
        else:
            ax.plot([ix + 0.016, ix + iw - 0.016], [sy, sy], color="#9AA5B1", lw=0.80, zorder=4)

    # 2A. Upper parallel path: Unmodified backbone (arrow exits top-right edge cleanly away from title!)
    ux, uy, uw, uh = 0.482, 0.764, 0.166, 0.122
    rbox(ax, ux, uy, uw, uh, fc="white", ec=BLUE_MAIN, lw=0.90, r=0.014, z=2)
    ax.text(ux + uw/2, uy + uh + 0.042, "Unmodified backbone", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color=BLUE_DARK)
    unode_xs = np.linspace(ux + 0.021, ux + 0.087, 4)
    nrx_u = 0.0072
    nry_u = nrx_u * ASPECT
    for unx in unode_xs:
        ax.add_patch(Ellipse((unx, uy + uh/2), 2*nrx_u, 2*nry_u, facecolor=BLUE_TINT, edgecolor=BLUE_MAIN, lw=0.88, zorder=4))
    ax.text(ux + 0.132, uy + uh/2, "$p' = p$", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=BLUE_DARK, zorder=4)

    poly_arr(ax, [(ix + iw, iy + ih - 0.022), (0.460, iy + ih - 0.022), (0.460, uy + uh/2), (ux - 0.002, uy + uh/2)],
             color=BLUE_MAIN, lw=0.92, hl=3.4, hw=1.9, z=4)
    # Route the backbone response directly to calibration below.

    # 2B. Lower parallel path: Existing hidden layer with clear Channel importance I(j) & argmin selection
    hx, hy, hw_b, hh_b = 0.482, 0.232, 0.126, 0.444
    rbox(ax, hx, hy, hw_b, hh_b, fc="white", ec=INK2, lw=0.95, r=0.014, z=2)
    ax.text(hx + hw_b/2, hy + hh_b + 0.036, "Existing hidden layer", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=INK2)

    # Two-line "Channel\nimportance I(j)" centered cleanly over the importance bars column (>= 6.0 pt, generous margins!)
    t_imp = ax.text(hx + 0.074, hy + hh_b - 0.048, "Channel\nimportance $I(j)$",
                    ha="center", va="center", fontsize=6.0, color=SUB_INK, linespacing=1.10, zorder=4)

    h_ys = np.linspace(hy + hh_b - 0.138, hy + 0.062, 4)
    imp_ws = [0.034, 0.022, 0.009, 0.026]
    nrx = 0.0118
    nry = nrx * ASPECT
    h_cx = hx + 0.028

    for hi, (hy_i, iw_i) in enumerate(zip(h_ys, imp_ws)):
        is_j = (hi == 2)
        ax.add_patch(Ellipse((h_cx, hy_i), 2*nrx, 2*nry,
                             facecolor=ORG_TINT if is_j else BLUE_TINT,
                             edgecolor=ORG_MAIN if is_j else BLUE_MAIN,
                             lw=1.30 if is_j else 0.92, zorder=4))
        rect(ax, hx + 0.050, hy_i - 0.014, iw_i, 0.028,
             fc=ORG_MAIN if is_j else "#C3CCD5", ec="none", lw=0, z=4)
        if is_j:
            ax.text(hx + 0.064, hy_i, "$j^*$", ha="left", va="center",
                    fontsize=6.4, fontweight="bold", color=ORG_MAIN, zorder=5)

    # Full selection rule immediately below the hidden-layer box at 6.2 pt (zero font shrinking!)
    ax.text(hx + hw_b/2, hy - 0.044, r"$j^* = \arg\min_j I(j)$", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=ORG_MAIN)
    ax.text(hx + hw_b/2 + 0.006, hy - 0.104, "Optional hidden-channel routing", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=ORG_MAIN)

    # Connections Input window -> Existing hidden layer
    for (s_idx, h_idx) in [(0, 0), (1, 0), (1, 1), (3, 3), (4, 3)]:
        ax.plot([ix + iw, h_cx - nrx - 0.002], [slot_ys[s_idx], h_ys[h_idx]], color="#9AA5B1", lw=0.70, zorder=3)
    poly_arr(ax, [(ix + iw - 0.007, slot_ys[2]), (0.460, slot_ys[2]), (0.460, h_ys[2]), (h_cx - nrx - 0.002, h_ys[2])],
             color=ORG_MAIN, lw=1.50, hl=3.9, hw=2.25, z=5)

    # Calibration receives both alternative backbone responses and the window estimates.
    ox, ow = .717, .151
    cx = ox + ow/2
    rect(ax, .708, .201, .169, .699, fc="#FCFDFD", ec="#A3AFBC", lw=.75,
         ls=(0,(3,2)), z=1)
    # Keep the border behind the incoming and outgoing arrowheads open.
    for edge, low, high in [(.708,.427,.577),(.877,.283,.313)]:
        ax.plot([edge,edge],[low,high],color="white",lw=1.0,zorder=2)
    ax.text(cx, .928, "Output layer", ha="center", va="center", fontsize=7,
            fontweight="bold", color=INK2)
    t_rec = ax.text(.653, .624, "Reconstruct\n$p'$ from $p$", ha="center", va="center",
                    fontsize=6.1, fontweight="bold", color=ORG_MAIN, zorder=6)

    # Historical windows have one common right endpoint on the load trace.
    rect(ax, ox, .636, ow, .247, fc="white", ec="#95A3B1", lw=.75)
    ax.text(cx, .856, "Load summary scales", ha="center", va="center",
            fontsize=6.18, fontweight="bold", color=SLATE_BD, zorder=4)
    end = ox+ow-.011
    series = np.array([.2,.4,.3,.6,.55,.4,.6,.3,.18,.30,.8,.55,.42,.48,.37,
                       .72,.64,.85,.34,.29,.48,.1,.41,.36,.5,.7,.53,.66,.35,.58])
    ax.plot(np.linspace(ox+.010,end,len(series)), .783+.043*series,
            color=BLUE_MAIN, lw=.79, zorder=4)
    ax.plot([end,end],[.652,.822], lw=.75, color="#A7B5C4", ls=(0,(1,1.45)), zorder=3)
    for i,(label,length) in enumerate([("Current",.008),("Short",.028),
                                        ("Medium",.051),("Long",.077)]):
        y = .760-.034*i
        ax.text(ox+.009,y,label,ha="left",va="center",fontsize=5.68,color=INK2,zorder=4)
        ax.plot([end-length,end-length,end,end],[y+.009,y-.003,y-.003,y+.009],
                color=BLUE_DARK if i==0 else "#536E8B",lw=.8,zorder=5,
                solid_joinstyle="miter",solid_capstyle="butt")
    arrow(ax, cx, .636, cx, .586, color=SLATE_BD, lw=.85, hl=2.75, hw=1.52)
    ax.text(cx+.012,.612,r"$\hat{u}_w(x)$",ha="left",va="center",fontsize=6.25,
            color=BLUE_DARK,zorder=5)

    rect(ax,ox,.42,ow,.164,fc=SAGE_BG,ec=SAGE_DARK,lw=.94)
    ax.text(cx,.529,"Multi-scale\noutput calibration",ha="center",va="center",
            fontsize=6.54,linespacing=1.03,fontweight="bold",color=SAGE_TXT,zorder=5)
    ax.text(cx,.452,"Best path & readout rows",ha="center",va="center",
            fontsize=5.64,color=INK2,zorder=5)
    poly_arr(ax, [(ux+uw,uy+uh/2),(.700,uy+uh/2),(.700,.565),(ox-.001,.565)],
             color=BLUE_MAIN,lw=.94,hl=2.65,hw=1.55,z=6)
    arrow(ax, hx+hw_b, h_ys[0], ox-.001, h_ys[0], color="#8797A9", lw=.76,
          hl=2.4, hw=1.37, z=5)
    for i,(elbow,port) in enumerate([(.647,.504),(.665,.472),(.683,.440)], start=1):
        poly_arr(ax,[(hx+hw_b,h_ys[i]),(elbow,h_ys[i]),(elbow,port),(ox-.001,port)],
                 color=ORG_MAIN if i==2 else "#8797A9",lw=1.0 if i==2 else .76,
                 hl=2.85 if i==2 else 2.4,hw=1.6 if i==2 else 1.37,z=5)

    # Rewrite an existing readout row and its corresponding bias in place.
    arrow(ax,cx,.420,cx,.380,color=INK2,lw=.85,hl=2.65,hw=1.45)
    fy, fh = .218, .160
    rect(ax,ox,fy,ow,fh,fc="white",ec=SLATE_BD,lw=.84)
    ax.text(cx,.350,"In-place folding into",ha="center",va="center",
            fontsize=6.0,fontweight="bold",color=INK2,zorder=5)
    ax.text(cx,.312,r"$(W_{\mathrm{out}},\,b_{\mathrm{out}})$",ha="center",va="center",
            fontsize=6.6,color=INK2,zorder=5)
    row_h, by = .018, .230
    for start, width in [(cx-.032,.057),(cx+.032,.014)]:
        for i in range(3):
            rect(ax,start,by+i*row_h,width,row_h,
                 fc="#AED5BA" if i==1 else "#F0F3F6",ec="none",lw=0,z=4)
        rect(ax,start,by,width,3*row_h,fc="none",ec=SLATE_BD,lw=.75,z=5)
        for n in (1,2):
            ax.plot([start,start+width],[by+n*row_h]*2,lw=.75,color=SAGE_DARK,zorder=5)
    arrow(ax,cx-.057,by+1.5*row_h,cx-.033,by+1.5*row_h,
          color=SAGE_DARK,lw=.92,hl=2.6,hw=1.42,z=6)

    # The folded readout is the only exit from the output layer.
    outlet = fy+fh/2
    arrow(ax,ox+ow,outlet,.891,outlet,color=INK2,lw=.96,hl=3.1,hw=1.78,z=6)
    ax.text(.897,outlet+.094,"Target DT\nModel",ha="left",va="center",
            fontsize=6.95,fontweight="bold",color=INK2)
    ax.text(.897,outlet-.005,"+0 trainable\nparameters",ha="left",va="center",
            fontsize=6.0,fontweight="bold",color=SAGE_TXT,linespacing=1.10)
    ax.text(.897,outlet-.100,"+0 estimated\noperations",ha="left",va="center",
            fontsize=6.0,fontweight="bold",color=SAGE_TXT,linespacing=1.10)

    ax.text(0.674, 0.044, "(b) Optional hidden-channel routing and multi-scale output calibration", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=INK2)

    # Programmatic bounding-box clearance checks
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bb_imp = t_imp.get_window_extent(renderer=rend).transformed(ax.transData.inverted())
    bb_rec = t_rec.get_window_extent(renderer=rend).transformed(ax.transData.inverted())
    print(f"Check 'Channel importance I(j)': x=[{bb_imp.x0:.4f}, {bb_imp.x1:.4f}] inside [{hx:.4f}, {hx+hw_b:.4f}] | right pad={(hx+hw_b-bb_imp.x1)*W_MM:.2f} mm")
    print(f"Check 'Reconstruct p\\' from p': x=[{bb_rec.x0:.4f}, {bb_rec.x1:.4f}] inside [{hx+hw_b:.4f}, {ox:.4f}] | left={(bb_rec.x0-(hx+hw_b))*W_MM:.2f} mm, right={(ox-bb_rec.x1)*W_MM:.2f} mm")
    assert bb_imp.x0 > hx + 0.006 and bb_imp.x1 < hx + hw_b - 0.006, "Channel importance label too close to box border!"
    assert bb_rec.x0 > hx + hw_b + 0.004 and bb_rec.x1 < ox - 0.004, "Reconstruct label too close to box borders!"
    for i in range(len(tick_objs) - 1):
        l1, o1 = tick_objs[i]
        l2, o2 = tick_objs[i + 1]
        b1 = o1.get_window_extent(renderer=rend).transformed(ax.transData.inverted())
        b2 = o2.get_window_extent(renderer=rend).transformed(ax.transData.inverted())
        gap_mm = (b2.x0 - b1.x1) * W_MM
        print(f"  Tick gap '{l1}' -> '{l2}': {gap_mm:.2f} mm")
        assert gap_mm > 0.7, f"Tick labels too close: {l1} -> {l2}"

    fig.savefig(out_pdf, format="pdf", metadata={"Creator": "MSA-DTI pure vector script", "Title": "fig4"})
    fig.savefig(out_svg, format="svg", metadata={"Creator": "MSA-DTI pure vector script"})
    plt.close(fig)



def main():
    out_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("method_figures")
    pdf_dir = out_root / "figures_pdf"
    svg_dir = out_root / "editable_svg"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)


    build_fig2(pdf_dir / "fig2.pdf", svg_dir / "fig2.svg")

    build_fig4(pdf_dir / "fig4.pdf", svg_dir / "fig4.svg")
    print(f"OK generated fig2 and fig4 PDF and SVG in {out_root}")


if __name__ == "__main__":
    main()
