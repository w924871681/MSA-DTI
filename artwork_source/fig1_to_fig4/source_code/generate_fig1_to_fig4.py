"""Generate the finalized V5 publication-ready method figures (Fig. 1 - Fig. 4) for MSA-DTI.

Outputs (written to the specified output directory, default: ./msa_dti_fig1_to_fig4_out):
  - figures_pdf/fig1.pdf ... fig4.pdf       (164 mm wide, pure vector, 0 embedded rasters)
  - editable_svg/fig1.svg ... fig4.svg      (pure vector SVG with editable text)
  - editable_drawio/fig1.drawio ... fig4.drawio (native mxGraph editable diagrams)

Usage:
  python generate_fig1_to_fig4.py [output_dir]
"""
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
def build_fig1(out_pdf: Path, out_svg: Path):
    W_mm, H_mm = 164.0, 98.0
    aspect = W_mm / H_mm
    fig = plt.figure(figsize=(W_mm / 25.4, H_mm / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.500, 0.970, "Shared DT Platform", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color=INK)
    rbox(ax, 0.018, 0.586, 0.964, 0.354, fc=CREAM_BG, ec=CREAM_BD, lw=1.08, r=0.020, z=1)

    bx, by, bw, bh = 0.034, 0.612, 0.398, 0.302
    rbox(ax, bx, by, bw, bh, fc=BLUE_ZONE, ec=BLUE_DASH, lw=0.95, r=0.016, ls="--", z=2)
    ax.text(bx + bw/2, by + bh - 0.026, "Reusable DT Model Bank", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=BLUE_DARK, zorder=4)

    card_specs = [
        (0.048, BLUE_MAIN, "DT Model 1", [2, 3, 1],    0.30, 0.34, BAR_BLUE),
        (0.164, TEAL_MAIN, "DT Model 2", [3, 4, 3],    0.58, 0.50, BAR_BLUE),
        (0.320, BLUE_DARK, "DT Model N", [4, 4, 4, 3], 0.88, 0.85, ORG_MAIN),
    ]
    cw, ch, cy = 0.098, 0.194, 0.660
    for cx, ec_c, title, lay, ops_f, par_f, bar_c in card_specs:
        rbox(ax, cx, cy, cw, ch, fc="white", ec=ec_c, lw=0.92, r=0.014, z=3)
        draw_net_fig1(ax, cx + cw/2, cy + ch*0.67, cw*0.72, ch*0.42, lay, aspect,
                      node_ec=ec_c, edge_c="#8898A8", node_fc="#F4F8FC", node_rx=0.0040, lw_edge=0.54, z=4)
        bar_x = cx + cw * 0.38
        bar_w = cw * 0.53
        for bi, (blab, frac) in enumerate([("Ops", ops_f), ("Par", par_f)]):
            by_i = cy + ch * (0.29 - bi * 0.16)
            ax.text(cx + cw*0.06, by_i, blab, ha="left", va="center", fontsize=6.0, color=SUB_INK, zorder=4)
            rect(ax, bar_x, by_i - 0.0075, bar_w, 0.015, fc=BAR_TRACK, ec="none", lw=0, z=4)
            rect(ax, bar_x, by_i - 0.0075, bar_w * frac, 0.015, fc=bar_c, ec="none", lw=0, z=5)
        ax.text(cx + cw/2, cy - 0.025, title, ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK, zorder=4)

    ax.text(0.291, cy + ch*0.52, "...", ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK, zorder=4)

    y_mid = 0.764
    ix, iy, iw, ih = 0.534, y_mid - 0.064, 0.132, 0.128
    rbox(ax, ix, iy, iw, ih, fc="white", ec=BLUE_MAIN, lw=1.15, r=0.015, z=3)
    ax.text(ix + iw/2, y_mid, "Target DT\nInstantiation", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=INK, zorder=4)

    arrow(ax, bx + bw, y_mid, ix - 0.003, y_mid, color=BLUE_MAIN, lw=1.45, hl=4.8, hw=2.8, z=5)
    mid_gap_x = 0.5 * (bx + bw + ix)
    ax.text(mid_gap_x, y_mid + 0.044, "Architecture\nsuitability", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=BLUE_DARK, zorder=5)
    ax.text(mid_gap_x, y_mid - 0.046, "Parameter\nadaptation", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=ORG_MAIN, zorder=5)

    tx, ty, tw, th = 0.700, y_mid - 0.068, 0.086, 0.136
    rbox(ax, tx, ty, tw, th, fc=ORG_TINT, ec=ORG_MAIN, lw=1.12, r=0.016, ls="--", z=3)
    draw_net_fig1(ax, tx + tw/2, y_mid, tw*0.66, th*0.56, [3, 4, 2], aspect,
                  node_ec=ORG_MAIN, edge_c="#D48854", node_fc="white", node_rx=0.0044, lw_edge=0.68, z=4)
    ax.text(tx + tw/2, ty - 0.036, "Target-Specific\nDT Model", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=INK, zorder=4)

    arrow(ax, ix + iw, y_mid, tx - 0.003, y_mid, color=ORG_MAIN, lw=1.45, hl=4.8, hw=2.8, z=5)

    dx, dy, dw, dh = 0.808, 0.646, 0.156, 0.244
    rbox(ax, dx, dy, dw, dh, fc="white", ec=INK, lw=0.98, r=0.016, z=3)
    ax.text(dx + dw/2, dy + dh - 0.028, "Deployment Limits", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=INK, zorder=4)
    draw_gauge(ax, dx + 0.029, dy + dh*0.58, 0.0165, aspect, color=ORG_MAIN, z=4)
    ax.text(dx + 0.055, dy + dh*0.58, "Estimated\noperations", ha="left", va="center",
            fontsize=6.6, fontweight="bold", color=INK, zorder=4)
    draw_chip(ax, dx + 0.029, dy + dh*0.23, 0.0145, aspect, color=ORG_MAIN, z=4)
    ax.text(dx + 0.055, dy + dh*0.23, "Trainable\nparameters", ha="left", va="center",
            fontsize=6.6, fontweight="bold", color=INK, zorder=4)

    poly_arr(ax, [(dx, dy + dh - 0.022), (ix + iw/2, dy + dh - 0.022), (ix + iw/2, iy + ih + 0.003)],
             color="#5B6773", lw=1.08, hl=4.2, hw=2.4, z=5)

    rbox(ax, 0.018, 0.068, 0.512, 0.448, fc=BLUE_ZONE, ec=BLUE_DASH, lw=0.95, r=0.018, ls="--", z=1)

    def draw_source_waveforms(sx, sy, sw, sh, seed):
        t = np.linspace(0, 1, 50)
        base_ys = [sy + sh*0.62, sy + sh*0.39, sy + sh*0.16]
        cols = [WAVE_1, WAVE_2, WAVE_3]
        for ci, (by0, col) in enumerate(zip(base_ys, cols)):
            ax.plot([sx + sw*0.08, sx + sw*0.92], [by0, by0], color="#E2E8F0", lw=0.55, zorder=3)
            yv = by0 + sh*0.072 * np.sin(2*np.pi*(1.6 + 0.35*ci)*t + seed + ci*1.1) + sh*0.028*np.cos(2*np.pi*3.3*t + seed)
            ax.plot(sx + sw*0.08 + t*(sw*0.84), yv, color=col, lw=1.0, zorder=4)

    sd1x, sd1y, sd1w, sd1h = 0.044, 0.292, 0.194, 0.174
    rbox(ax, sd1x, sd1y, sd1w, sd1h, fc="white", ec=BLUE_MAIN, lw=0.95, r=0.014, z=2)
    ax.text(sd1x + sd1w/2, sd1y + sd1h - 0.024, "Source Data", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=INK, zorder=4)
    draw_source_waveforms(sd1x, sd1y, sd1w, sd1h, seed=0.4)

    sc1x, sc1y, sc1w, sc1h = 0.056, 0.126, 0.170, 0.106
    rbox(ax, sc1x, sc1y, sc1w, sc1h, fc="white", ec=BLUE_MAIN, lw=0.82, r=0.014, z=2)
    draw_server_rack(ax, sc1x + sc1w*0.12, sc1y + sc1h*0.13, sc1w*0.20, sc1h*0.75, 4, "#6BAED6", aspect)
    draw_server_rack(ax, sc1x + sc1w*0.38, sc1y + sc1h*0.13, sc1w*0.27, sc1h*0.48, 2, "#6BAED6", aspect)
    draw_server_rack(ax, sc1x + sc1w*0.71, sc1y + sc1h*0.13, sc1w*0.19, sc1h*0.36, 1, "#6BAED6", aspect)
    ax.text(sc1x + sc1w/2, sc1y - 0.029, "Source Center 1", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=INK, zorder=4)
    arrow(ax, sc1x + sc1w/2, sc1y + sc1h, sd1x + sd1w/2, sd1y - 0.003, color=BLUE_MAIN, lw=1.12, hl=4.2, hw=2.4)

    sd2x, sd2y, sd2w, sd2h = 0.308, 0.292, 0.194, 0.174
    rbox(ax, sd2x, sd2y, sd2w, sd2h, fc="white", ec=TEAL_MAIN, lw=0.95, r=0.014, z=2)
    ax.text(sd2x + sd2w/2, sd2y + sd2h - 0.024, "Source Data", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=INK, zorder=4)
    draw_source_waveforms(sd2x, sd2y, sd2w, sd2h, seed=2.2)

    sc2x, sc2y, sc2w, sc2h = 0.320, 0.126, 0.170, 0.106
    rbox(ax, sc2x, sc2y, sc2w, sc2h, fc="white", ec=TEAL_MAIN, lw=0.82, r=0.014, z=2)
    draw_server_rack(ax, sc2x + sc2w*0.11, sc2y + sc2h*0.13, sc2w*0.23, sc2h*0.66, 3, "#5BC0BE", aspect)
    draw_server_rack(ax, sc2x + sc2w*0.39, sc2y + sc2h*0.13, sc2w*0.23, sc2h*0.66, 3, "#5BC0BE", aspect)
    draw_server_rack(ax, sc2x + sc2w*0.67, sc2y + sc2h*0.13, sc2w*0.22, sc2h*0.44, 2, "#5BC0BE", aspect)
    ax.text(sc2x + sc2w/2, sc2y - 0.029, "Source Center M", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=INK, zorder=4)
    arrow(ax, sc2x + sc2w/2, sc2y + sc2h, sd2x + sd2w/2, sd2y - 0.003, color=TEAL_MAIN, lw=1.12, hl=4.2, hw=2.4)

    ax.text(0.273, sc1y + sc1h*0.44, "...", ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK, zorder=4)

    mx1, mx2 = sd1x + sd1w/2, sd2x + sd2w/2
    mx_mid = bx + bw/2
    my_join = 0.544
    ax.plot([mx1, mx1, mx2, mx2], [sd1y + sd1h, my_join, my_join, sd2y + sd2h],
            color=BLUE_MAIN, lw=1.12, solid_joinstyle="miter", zorder=5)
    arrow(ax, mx_mid, my_join, mx_mid, by - 0.003, color=BLUE_MAIN, lw=1.18, hl=4.4, hw=2.5, z=5)
    ax.text(mx_mid + 0.015, my_join + 0.021, "Source training", ha="left", va="center",
            fontsize=7.0, fontweight="bold", color=BLUE_DARK, zorder=5)

    rbox(ax, 0.558, 0.068, 0.424, 0.448, fc=ORG_ZONE, ec=ORG_DASH, lw=0.95, r=0.018, ls="--", z=1)

    tdx, tdy, tdw, tdh = 0.582, 0.284, 0.376, 0.204
    rbox(ax, tdx, tdy, tdw, tdh, fc="white", ec=ORG_MAIN, lw=1.05, r=0.014, z=2)
    ax.text(tdx + tdw/2, tdy + tdh - 0.022, "Target Data", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=INK, zorder=4)

    fsx, fsy, fsw, fsh = 0.595, 0.326, 0.140, 0.120
    rbox(ax, fsx, fsy, fsw, fsh, fc=ORG_TINT, ec=ORG_DASH, lw=0.84, r=0.011, ls="--", z=3)
    ax.text(fsx + fsw/2, fsy + fsh - 0.022, "Few-Shot Support", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=ORG_MAIN, zorder=4)
    ts = np.linspace(0, 1, 20)
    ys_sup = fsy + fsh*0.54 + fsh*0.12*np.sin(2*np.pi*1.5*ts + 0.3) + fsh*0.05*np.cos(2*np.pi*3.0*ts)
    ax.plot(fsx + fsw*0.09 + ts*fsw*0.82, ys_sup, color=ORG_MAIN, lw=1.10, zorder=4)
    ax.plot([fsx + fsw*0.09, fsx + fsw*0.91], [fsy + fsh*0.30, fsy + fsh*0.30], color="#9AA5B1", lw=0.82, ls="--", zorder=4)
    ax.plot([fsx + fsw*0.09, fsx + fsw*0.91], [fsy + fsh*0.14, fsy + fsh*0.14], color="#9AA5B1", lw=0.82, ls="--", zorder=4)

    vsx, vsy, vsw, vsh = 0.749, 0.326, 0.196, 0.120
    rbox(ax, vsx, vsy, vsw, vsh, fc="white", ec=ORG_DASH, lw=0.84, r=0.011, ls="--", z=3)
    ax.text(vsx + vsw/2, vsy + vsh - 0.022, "Validation Set", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=INK, zorder=4)
    tv = np.linspace(0, 1, 36)
    ys_val = vsy + vsh*0.54 + vsh*0.11*np.sin(2*np.pi*2.4*tv + 0.6) + vsh*0.05*np.cos(2*np.pi*4.5*tv)
    ax.plot(vsx + vsw*0.07 + tv*vsw*0.86, ys_val, color=ORG_MAIN, lw=1.10, zorder=4)
    ax.plot([vsx + vsw*0.07, vsx + vsw*0.93], [vsy + vsh*0.30, vsy + vsh*0.30], color="#9AA5B1", lw=0.82, ls="--", zorder=4)
    ax.plot([vsx + vsw*0.07, vsx + vsw*0.93], [vsy + vsh*0.14, vsy + vsh*0.14], color="#9AA5B1", lw=0.82, ls="--", zorder=4)

    leg_y_td = tdy + 0.022
    ax.plot([tdx + 0.074, tdx + 0.104], [leg_y_td, leg_y_td], color="#9AA5B1", lw=1.05, ls="--", zorder=4)
    ax.text(tdx + 0.112, leg_y_td, "Masked unavailable metrics", ha="left", va="center",
            fontsize=6.2, color=SUB_INK, zorder=4)

    tcx, tcy, tcw, tch = 0.685, 0.126, 0.170, 0.106
    rbox(ax, tcx, tcy, tcw, tch, fc="white", ec=ORG_MAIN, lw=0.82, r=0.014, z=2)
    draw_server_rack(ax, tcx + tcw*0.12, tcy + tch*0.13, tcw*0.17, tch*0.54, 2, "#EA8C42", aspect)
    draw_server_rack(ax, tcx + tcw*0.34, tcy + tch*0.13, tcw*0.33, tch*0.76, 4, "#EA8C42", aspect)
    draw_server_rack(ax, tcx + tcw*0.72, tcy + tch*0.13, tcw*0.17, tch*0.42, 2, "#EA8C42", aspect)
    ax.text(tcx + tcw/2, tcy - 0.029, "New Target Center", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=INK, zorder=4)
    arrow(ax, tcx + tcw/2, tcy + tch, tdx + tdw/2, tdy - 0.003, color=ORG_MAIN, lw=1.12, hl=4.2, hw=2.4)

    poly_arr(ax, [(tdx + tdw/2, tdy + tdh), (tdx + tdw/2, 0.620),
                  (ix + iw/2, 0.620), (ix + iw/2, iy - 0.003)],
             color=ORG_MAIN, lw=1.28, hl=4.5, hw=2.6, z=5)

    ax.text(0.500, 0.028, "Heterogeneous Computing Centers", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color=INK)

    fig.savefig(out_pdf, format="pdf", metadata={"Creator": "MSA-DTI pure vector script", "Title": "fig1"})
    fig.savefig(out_svg, format="svg", metadata={"Creator": "MSA-DTI pure vector script"})
    plt.close(fig)


# ============================================================
# FIGURE 2 (164 x 100 mm)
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
    draw_check_badge(ax, 0.797, 0.806, 0.022, aspect, z=4)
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
    ax.text(hr_x + hr_w/2, hr_y + 0.036, "FT losses &\nval. responses", ha="center", va="center", fontsize=5.8, color=SUB_INK, zorder=4)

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

    r3a_x, r3a_y, r3a_w, r3a_h = 0.542, 0.638, 0.412, 0.043
    rbox(ax, r3a_x, r3a_y, r3a_w, r3a_h, fc=SLATE_BG, ec=SLATE_BD, lw=0.80, r=0.008, z=3)
    ax.text(r3a_x + r3a_w/2, r3a_y + r3a_h/2, "All-Bank Response Profiling",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=INK2, zorder=4)

    r3b_x, r3b_y, r3b_w, r3b_h = 0.542, 0.568, 0.412, 0.052
    rbox(ax, r3b_x, r3b_y, r3b_w, r3b_h, fc=CREAM_BOX, ec=INK2, lw=0.80, r=0.008, z=3)
    ax.text(r3b_x + r3b_w/2, r3b_y + 0.035, "Dynamic Anchor & Bias Correction",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK2, zorder=4)
    ax.text(r3b_x + r3b_w/2, r3b_y + 0.013, "Feasible initial choice & reachable set",
            ha="center", va="center", fontsize=5.9, color=SUB_INK, zorder=4)

    arrow(ax, r3a_x + r3a_w/2, r3a_y, r3a_x + r3a_w/2, r3b_y + r3b_h + 0.002, color=INK2, lw=0.82, hl=HL_S, hw=HW_S)

    dx, dy, dw, dh = 0.696, 0.504, 0.132, 0.043
    arrow(ax, dx, r3b_y, dx, dy + dh + 0.002, color=INK2, lw=0.82, hl=HL_S, hw=HW_S)

    diamond = Polygon([[dx, dy + dh], [dx + dw, dy], [dx, dy - dh], [dx - dw, dy]],
                      closed=True, facecolor=CREAM_BOX, edgecolor=INK2, lw=0.86, zorder=3)
    ax.add_patch(diamond)
    ax.text(dx, dy, "Consensus ≠ Initial\n& Margin > 0?", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=INK2, zorder=4)

    arrow(ax, dx + dw, dy, 0.866, dy, color=INK2, lw=0.84, hl=HL_S, hw=HW_S)
    ax.text(0.848, dy + 0.017, "NO", ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK2)
    rbox(ax, 0.868, dy - 0.027, 0.086, 0.054, fc=CREAM_BOX, ec=INK2, lw=0.80, r=0.008, z=3)
    ax.text(0.911, dy, "Retain\nInitial", ha="center", va="center", fontsize=6.4, fontweight="bold", color=INK2, zorder=4)

    sw_y, sw_h = 0.414, 0.028
    arrow(ax, dx, dy - dh, dx, sw_y + sw_h + 0.002, color=INK2, lw=0.84, hl=HL_S, hw=HW_S)
    ax.text(dx + 0.026, 0.451, "YES", ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK2)
    rbox(ax, 0.606, sw_y, 0.180, sw_h, fc=CREAM_BOX, ec=INK2, lw=0.80, r=0.007, z=3)
    ax.text(dx, sw_y + sw_h/2, "Switch to Consensus Top", ha="center", va="center", fontsize=6.1, fontweight="bold", color=INK2, zorder=4)

    merge_y = 0.398
    exit_x = 0.742
    ax.plot([dx, dx, exit_x], [sw_y, merge_y, merge_y], color=INK2, lw=LW_MAIN, solid_joinstyle="miter", zorder=6)
    ax.plot([0.911, 0.911, exit_x], [dy - 0.027, merge_y, merge_y], color=INK2, lw=LW_MAIN, solid_joinstyle="miter", zorder=6)
    arrow(ax, exit_x, merge_y, exit_x, 0.354, color=INK2, lw=LW_MAIN, hl=HL, hw=HW)

    m4x, m4y, m4w, m4h = 0.514, 0.024, 0.456, 0.328
    rect(ax, m4x, m4y, m4w, m4h, fc="white", ec=INK2, lw=0.92, z=1)
    draw_stage_title(m4x + m4w/2, m4y + m4h - 0.026, "4", "Structure-Preserving Adaptation", fs=7.5)

    sa_x, sa_y, sa_w, sa_h = 0.526, 0.120, 0.432, 0.186
    rbox(ax, sa_x, sa_y, sa_w, sa_h, fc="#F6F7F9", ec=SLATE_BD, lw=0.80, r=0.012, z=2)
    ax.text(sa_x + sa_w/2, sa_y + sa_h - 0.016, "Same Architecture", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=SLATE_BD, zorder=4)

    b4x, b4y, b4w, b4h = 0.534, 0.132, 0.092, 0.142
    rbox(ax, b4x, b4y, b4w, b4h, fc="white", ec=INK2, lw=0.78, r=0.009, z=3)
    ax.text(b4x + b4w/2, b4y + b4h/2, "Backbone\nState\nSelection", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color=INK2, zorder=4)

    u4x, u4y, u4w, u4h = 0.644, 0.228, 0.194, 0.046
    rbox(ax, u4x, u4y, u4w, u4h, fc="white", ec=INK2, lw=0.78, r=0.008, z=3)
    ax.text(u4x + u4w/2, u4y + u4h/2, "Unmodified Backbone", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=INK2, zorder=4)

    r4x, r4y, r4w, r4h = 0.644, 0.132, 0.194, 0.084
    rbox(ax, r4x, r4y, r4w, r4h, fc=CREAM_BOX, ec=INK2, lw=0.78, r=0.008, ls="--", z=3)
    ax.text(r4x + r4w/2, r4y + 0.064, "Optional Hidden-Channel", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=INK2, zorder=4)
    ax.text(r4x + r4w/2, r4y + 0.041, "Routing", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=INK2, zorder=4)
    ax.text(r4x + r4w/2, r4y + 0.017, "+ Response Reconstruction", ha="center", va="center",
            fontsize=5.8, color=SUB_INK, zorder=4)

    c4x, c4y, c4w, c4h = 0.856, 0.132, 0.094, 0.142
    rbox(ax, c4x, c4y, c4w, c4h, fc="white", ec=INK2, lw=0.80, r=0.009, z=3)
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

    arrow(ax, m4x + m4w/2, sa_y, m4x + m4w/2, 0.097, color=INK2, lw=0.86, hl=HL_S, hw=HW_S)
    para = Polygon([[0.548, 0.095], [0.958, 0.095], [0.940, 0.034], [0.530, 0.034]],
                   closed=True, facecolor=SAGE_BG, edgecolor=INK2, lw=0.90, zorder=3)
    ax.add_patch(para)
    draw_check_badge(ax, 0.586, 0.0645, 0.023, aspect, z=4)
    ax.text(0.764, 0.0645, "Target-Specific DT Model", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=INK2, zorder=4)

    poly_arr(ax, [(0.030, 0.855), (0.013, 0.855), (0.013, 0.154), (0.066, 0.154)], color=INK2, lw=LW_MAIN, hl=HL, hw=HW)
    arrow(ax, 0.360, 0.772, 0.360, m1y + m1h + 0.002, color=INK2, lw=LW_MAIN, hl=HL, hw=HW)

    drop_x = 0.104
    assert drop_x < t2_x0 - 0.012
    poly_arr(ax, [(cb_x + cb_w/2, cb_y), (cb_x + cb_w/2, 0.352), (drop_x, 0.352), (drop_x, 0.228)],
             color=INK2, lw=LW_MAIN, hl=HL, hw=HW)

    poly_arr(ax, [(cb_x + cb_w*0.68, cb_y + cb_h), (cb_x + cb_w*0.68, 0.630),
                  (0.496, 0.630), (0.496, r3a_y + r3a_h/2), (r3a_x - 0.002, r3a_y + r3a_h/2)],
             color=INK2, lw=0.88, hl=HL_S, hw=HW_S)
    ax.text(0.418, 0.648, "Full bank", ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK2, zorder=7)

    poly_arr(ax, [(hr_x + hr_w, 0.568), (0.496, 0.568), (0.496, r3b_y + r3b_h*0.68), (r3b_x - 0.002, r3b_y + r3b_h*0.68)],
             color=SLATE_BD, lw=0.88, hl=HL_S, hw=HW_S)

    ax.plot([fcs_x + fcs_w, 0.498, 0.498, 0.528], [0.154, 0.154, dy, dy],
            color=INK2, lw=0.88, solid_joinstyle="miter", zorder=6)
    poly_arr(ax, [(0.528, dy), (0.528, r3b_y + 0.015), (r3b_x - 0.002, r3b_y + 0.015)],
             color=INK2, lw=0.82, hl=2.4, hw=1.4)
    arrow(ax, 0.528, dy, dx - dw - 0.002, dy, color=INK2, lw=0.82, hl=2.4, hw=1.4)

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
def build_fig3(out_pdf: Path, out_svg: Path):
    W_mm, H_mm = 164.0, 76.0
    aspect = W_mm / H_mm
    fig = plt.figure(figsize=(W_mm / 25.4, H_mm / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    rbox(ax, 0.036, 0.842, 0.228, 0.132, fc=CARD_BG, ec=INK, lw=0.92, r=0.014, z=2)
    ax.text(0.150, 0.942, "Target Support & Validation", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=INK, zorder=4)
    t = np.linspace(0, 1, 70)
    wav = 0.880 + 0.022*np.sin(2*np.pi*3.2*t)*np.exp(-((t-0.46)/0.42)**2) + 0.009*np.cos(2*np.pi*6.8*t)
    ax.plot(0.052 + t*0.196, wav, color=BLUE_DARK, lw=1.08, zorder=4)

    ax.text(0.086, 0.804, "Refreshed probe", ha="center", va="center", fontsize=5.8, fontweight="bold", color=BLUE_DARK)
    ax.text(0.086, 0.768, "response & blocks", ha="center", va="center", fontsize=5.5, color=SUB_INK)
    ax.plot([0.146, 0.146], [0.754, 0.820], color="#CBD5E1", lw=0.80, zorder=3)
    ax.text(0.209, 0.804, "Fixed-Jacobian probe", ha="center", va="center", fontsize=5.8, fontweight="bold", color=INK)
    ax.text(0.209, 0.768, "cross-center scale", ha="center", va="center", fontsize=5.5, color=SUB_INK)

    ax.plot([0.044, 0.034, 0.034, 0.044], [0.716, 0.716, 0.186, 0.186], color=INK, lw=0.92, zorder=3)
    ax.text(0.018, 0.451, "Candidate Models", ha="center", va="center",
            rotation=90, fontsize=7.0, fontweight="bold", color=INK)

    row_ys = [0.672, 0.525, 0.378, 0.231]
    q_tex = ["$q_1$", "$q_2$", "$q_3$", "$q_4$"]
    bar_hs = [
        [0.64, 0.84, 0.54, 0.72],
        [0.72, 0.76, 0.44, 0.64],
        [0.44, 0.72, 0.48, 0.34],
        [0.54, 0.66, 0.56, 0.38],
    ]
    conv_x, conv_y = 0.296, 0.451
    arrow(ax, 0.264, 0.902, conv_x, conv_y, color=GREY_LINE, lw=0.90, hl=0.01, hw=0.01, rad=-0.24, z=3)

    for idx, (ry, ql, hs) in enumerate(zip(row_ys, q_tex, bar_hs)):
        ax.text(0.058, ry, ql, ha="center", va="center", fontsize=7.6, color=INK)
        draw_open_net(ax, 0.102, ry, 0.046, 0.084, aspect, layers=(3, 4, 3), node_fc="#DCE6EF", ec="#3A4754", rx=0.0040, z=4)
        bx0 = 0.144
        bw_bar, bgap = 0.018, 0.006
        ax.plot([bx0 - 0.004, bx0 + 4*bw_bar + 3*bgap + 0.004], [ry - 0.040, ry - 0.040], color=INK, lw=0.78, zorder=4)
        for bi, (hv, bc) in enumerate(zip(hs, BAR_COLS)):
            rect(ax, bx0 + bi*(bw_bar + bgap), ry - 0.040, bw_bar, hv*0.090, fc=bc, ec=INK, lw=0.48, z=3)
        rad_i = -0.15 + 0.10 * idx
        arrow(ax, 0.244, ry, conv_x, conv_y, color=GREY_LINE, lw=0.88, hl=0.01, hw=0.01, rad=rad_i, z=3)

    arrow(ax, conv_x, conv_y, 0.320, conv_y, color=GREY_LINE, lw=1.05, hl=3.9, hw=2.25, z=5)

    ax.text(0.188, 0.132, "Chronological validation blocks", ha="center", va="center", fontsize=6.3, color=SUB_INK)
    ax.text(0.160, 0.046, "(a) Candidate response profiling", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=INK)

    ax.text(0.394, 0.896, "Nearest\nHistorical\nCenters", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=INK)
    for k, (ox, oy) in enumerate([(0.440, 0.844), (0.448, 0.828), (0.456, 0.812)]):
        tw, th = 0.112, 0.126
        rect(ax, ox, oy, tw, th, fc="white", ec=INK, lw=0.82, z=2+k)
        if k == 2:
            rect(ax, ox, oy + 0.74*th, tw, 0.26*th, fc="#DDE6F0", ec=INK, lw=0.78, z=5)
            for f in [0.50, 0.25]:
                ax.plot([ox, ox + tw], [oy + f*th, oy + f*th], color="#CBD5E1", lw=0.58, zorder=5)
            for f in [0.33, 0.67]:
                ax.plot([ox + f*tw, ox + f*tw], [oy, oy + 0.74*th], color="#CBD5E1", lw=0.58, zorder=5)

    for (x1, x2) in [(0.468, 0.412), (0.494, 0.470), (0.518, 0.528), (0.542, 0.586)]:
        arrow(ax, x1, 0.810, x2, 0.734, color=BLUE_MAIN, lw=0.88, ls="--", hl=3.2, hw=1.85, z=5)

    poly_arr(ax, [(0.568, 0.900), (0.834, 0.900), (0.834, 0.862)], color=BLUE_MAIN, lw=0.90, ls="--", hl=3.5, hw=2.0, z=5)

    ax0, ax1 = 0.365, 0.634
    ay0, ay1 = 0.172, 0.700
    arrow(ax, ax0, ay0, ax0, ay1 + 0.022, color=INK, lw=1.02, hl=3.9, hw=2.2, z=6)
    arrow(ax, ax0, ay0, ax1 + 0.015, ay0, color=INK, lw=1.02, hl=3.9, hw=2.2, z=6)
    ax.text(0.340, 0.440, "Loss estimate (lower is better)", ha="center", va="center",
            rotation=90, fontsize=6.7, color=INK)

    leg_y = 0.692
    lrx = 0.0062
    lry = lrx * aspect
    ax.add_patch(Ellipse((0.464, leg_y), 2*lrx, 2*lry, facecolor="white", edgecolor=GREY_LINE, lw=1.02, zorder=5))
    ax.text(0.476, leg_y, "Refreshed", ha="left", va="center", fontsize=6.3, color=SUB_INK)
    ax.add_patch(Ellipse((0.558, leg_y), 2*lrx, 2*lry, facecolor=BLUE_MAIN, edgecolor=BLUE_DARK, lw=0.96, zorder=5))
    ax.text(0.570, leg_y, "Corrected", ha="left", va="center", fontsize=6.3, color=INK)

    band_y0, band_y1 = 0.194, 0.486
    rect(ax, ax0 + 0.003, band_y0, ax1 - ax0 - 0.008, band_y1 - band_y0, fc=BLUE_BAND, ec="none", lw=0, z=1)
    ax.text(0.376, 0.460, "Reachable Subset", ha="left", va="center", fontsize=6.3, fontweight="bold", color=BLUE_DARK, zorder=4)

    xs_q = [0.402, 0.466, 0.534, 0.600]
    ys_raw = [0.516, 0.418, 0.362, 0.428]
    ys_cor = [0.642, 0.272, 0.362, 0.312]
    drx = 0.0082
    dry = drx * aspect

    for idx, (qx, yr, yc, ql) in enumerate(zip(xs_q, ys_raw, ys_cor, q_tex)):
        ax.plot([qx, qx], [ay0 - 0.011, ay0 + 0.011], color=INK, lw=0.88, zorder=6)
        ax.text(qx, ay0 - 0.036, ql, ha="center", va="center", fontsize=7.3, color=INK)

        if idx == 2:
            ax.add_patch(Ellipse((qx, yr), 2*drx*1.24, 2*dry*1.24, facecolor="white", edgecolor=ORG_MAIN, lw=1.35, zorder=5))
            ax.add_patch(Ellipse((qx, yc), 2*drx*0.70, 2*dry*0.70, facecolor=ORG_MAIN, edgecolor="none", zorder=6))
            ax.text(qx, yc - 0.044, "Anchor\n(unchanged)", ha="center", va="top",
                    fontsize=6.0, fontweight="bold", color=ORG_MAIN, zorder=6)
        else:
            ax.add_patch(Ellipse((qx, yr), 2*drx, 2*dry, facecolor="white", edgecolor=GREY_LINE, lw=1.02, zorder=5))
            if idx == 1:
                ax.add_patch(Ellipse((qx, yc), 2*drx*1.10, 2*dry*1.10, facecolor=BLUE_DARK, edgecolor=INK, lw=1.22, zorder=6))
                ax.text(qx, yc - 0.034, "Initial Choice", ha="center", va="top",
                        fontsize=6.1, fontweight="bold", color=BLUE_DARK, zorder=6)
            else:
                ax.add_patch(Ellipse((qx, yc), 2*drx, 2*dry, facecolor=BLUE_MAIN, edgecolor=BLUE_DARK, lw=0.92, zorder=6))
            sgn = 1.0 if yc > yr else -1.0
            arrow(ax, qx, yr + sgn*(dry + 0.005), qx, yc - sgn*(dry + 0.006),
                  color=GREY_LINE, lw=0.92, hl=3.3, hw=1.9, z=4)

    bx0, bx1 = 0.635, 0.644
    ax.plot([bx0, bx1, bx1, bx0], [band_y1, band_y1, band_y0, band_y0], color=INK, lw=0.92, zorder=4)
    poly_arr(ax, [(bx1, 0.5*(band_y0 + band_y1)), (0.668, 0.5*(band_y0 + band_y1)),
                  (0.668, 0.660), (0.692, 0.660)], color=INK, lw=0.96, hl=3.6, hw=2.05, z=5)

    ax.text(0.498, 0.046, "(b) Historical bias correction", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=INK)

    m_x0, m_y0 = 0.732, 0.526
    m_cw, m_ch = 0.068, 0.094
    m_labs = ["$q_2$", "$q_3$", "$q_4$"]
    m_vals = [["0", "+", "−"], ["−", "0", "−"], ["+", "+", "0"]]
    for ci, cl in enumerate(m_labs):
        ax.text(m_x0 + (ci + 0.5)*m_cw, m_y0 + 3*m_ch + 0.028, cl, ha="center", va="center", fontsize=7.2, color=INK)
    for ri, rl in enumerate(m_labs):
        ry = m_y0 + (2 - ri)*m_ch
        ax.text(m_x0 - 0.020, ry + 0.5*m_ch, rl, ha="center", va="center", fontsize=7.2, color=INK)
        for ci in range(3):
            cx = m_x0 + ci*m_cw
            v = m_vals[ri][ci]
            fc_c = "white" if v == "0" else (MAT_POS if v == "+" else MAT_NEG)
            tc_c = SUB_INK if v == "0" else (SAGE_DARK if v == "+" else SUB_INK)
            rect(ax, cx, ry, m_cw, m_ch, fc=fc_c, ec=INK, lw=0.78, z=2)
            ax.text(cx + 0.5*m_cw, ry + 0.5*m_ch, v, ha="center", va="center",
                    fontsize=8.0 if v != "0" else 7.2, fontweight="bold" if v != "0" else "normal", color=tc_c, zorder=4)

    rect(ax, m_x0, m_y0, 3*m_cw, m_ch, fc="none", ec=INK, lw=1.65, z=5)

    mcx = m_x0 + 1.5*m_cw
    ax.text(mcx, 0.490, "Consensus Top ($q_4$)", ha="center", va="center", fontsize=6.7, fontweight="bold", color=INK)
    arrow(ax, mcx, 0.466, mcx, 0.420, color=INK, lw=1.0, hl=3.6, hw=2.05)
    ax.text(mcx, 0.396, "Direct margin vs. Initial ($q_2$)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)

    x_zero = 0.834
    gy0, gy1 = 0.264, 0.308
    gym = 0.5*(gy0 + gy1)
    rect(ax, 0.698, gy0, x_zero - 0.698, gy1 - gy0, fc=BAR_GREY, ec="none", lw=0, z=2)
    green_poly = Polygon([
        [x_zero, gy0], [0.950, gy0], [0.950, gy0 - 0.015],
        [0.974, gym], [0.950, gy1 + 0.015], [0.950, gy1], [x_zero, gy1]
    ], closed=True, facecolor=SAGE_DARK, edgecolor="none", zorder=2)
    ax.add_patch(green_poly)

    ax.plot([x_zero, x_zero], [0.246, 0.336], color=INK, lw=0.88, ls="--", zorder=4)
    ax.text(x_zero, 0.226, "0", ha="center", va="center", fontsize=6.4, fontweight="bold", color=INK)
    ax.text(0.764, 0.339, "≤ 0: Retain $q_2$", ha="center", va="center", fontsize=6.1, color=SUB_INK)
    ax.text(0.904, 0.339, "> 0: Switch to $q_4$", ha="center", va="center", fontsize=6.1, fontweight="bold", color=SAGE_DARK)

    arrow(ax, 0.898, gy0, 0.898, 0.194, color=SAGE_DARK, lw=1.08, hl=3.7, hw=2.15, z=5)

    rbox(ax, 0.716, 0.098, 0.242, 0.094, fc=SAGE_BG, ec=SAGE_DARK, lw=1.05, r=0.016, z=3)
    draw_open_net(ax, 0.752, 0.145, 0.044, 0.068, aspect, layers=(3, 4, 3), node_fc="#C4E2C9", ec=SAGE_DARK, rx=0.0038, z=4)
    ax.text(0.866, 0.145, "Selected Model ($q_4$)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK, zorder=5)

    ax.text(0.834, 0.046, "(c) Pairwise consensus & direct guard", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=INK)

    fig.savefig(out_pdf, format="pdf", metadata={"Creator": "MSA-DTI pure vector script", "Title": "fig3"})
    fig.savefig(out_svg, format="svg", metadata={"Creator": "MSA-DTI pure vector script"})
    plt.close(fig)


# ============================================================
# FIGURE 4 (164 x 68 mm — Final Refined V5)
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
    ax.text(0.208, 0.884, "Parameter midpoint\n(steps 0 and 50)", ha="center", va="center",
            fontsize=6.0, style="italic", color=ORG_MAIN, linespacing=1.12, zorder=4)

    drx = 0.0076
    dry = drx * ASPECT
    step_labs = ["Step 0", "Step 10", "Step 25", "Step 50"]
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
    arrow(ax, ux + uw, uy + uh/2, 0.696, uy + uh/2, color=BLUE_MAIN, lw=0.96, hl=3.6, hw=2.0, z=5)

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

    # 3. Direct connections Existing hidden layer -> Output layer (no extra intermediate network!)
    ox, oy, ow, oh = 0.698, 0.212, 0.164, 0.674
    for hi, target_y in [(0, 0.556), (1, 0.490), (3, 0.312)]:
        ax.plot([hx + hw_b, ox], [h_ys[hi], target_y], color="#9AA5B1", lw=0.74, zorder=3)
    arrow(ax, hx + hw_b, h_ys[2], ox - 0.002, 0.418, color=ORG_MAIN, lw=1.50, hl=3.9, hw=2.25, z=5)

    t_rec = ax.text(0.653, 0.624, "Reconstruct\n$p'$ from $p$", ha="center", va="center",
                    fontsize=6.1, fontweight="bold", color=ORG_MAIN,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90), zorder=6)

    # Output layer (all 4 experimental load-summary windows preserved: 1, 5, 20, 96 steps)
    rbox(ax, ox, oy, ow, oh, fc=SAGE_BG, ec=SAGE_DARK, lw=1.15, r=0.016, z=2)
    ax.text(ox + ow/2, oy + oh + 0.042, "Output layer", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=INK2)

    ax.text(ox + ow/2, 0.848, "Load summary scales", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=SAGE_TXT, zorder=4)

    for slab, sbw, sbc, sby in [
        ("1-step",  0.022, "#1F6331", 0.794),
        ("5-step",  0.040, "#3A844D", 0.740),
        ("20-step", 0.060, "#6AA979", 0.686),
        ("96-step", 0.084, "#9CC8A7", 0.632),
    ]:
        rect(ax, ox + 0.014, sby - 0.016, sbw, 0.032, fc=sbc, ec="none", lw=0, z=3)
        ax.text(ox + 0.020 + sbw, sby, slab, ha="left", va="center",
                fontsize=6.0, fontweight="bold", color=INK2, zorder=4)

    ax.plot([ox + 0.015, ox + ow - 0.015], [0.582, 0.582], color=SAGE_DARK, lw=0.60, alpha=0.45, zorder=3)
    ax.text(ox + ow/2, 0.500, "Multi-scale\noutput calibration", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=SAGE_TXT, zorder=4)
    ax.plot([ox + 0.015, ox + ow - 0.015], [0.416, 0.416], color=SAGE_DARK, lw=0.60, alpha=0.45, zorder=3)
    ax.text(ox + ow/2, 0.352, "Select best path\n& output rows", ha="center", va="center",
            fontsize=6.1, color=INK2, zorder=4)
    ax.text(ox + ow/2, 0.258, "Folded into weights", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color=SUB_INK, zorder=4)

    # 4. Target DT Model + zero-overhead guarantee
    arrow(ax, ox + ow, 0.546, 0.886, 0.546, color=INK2, lw=1.18, hl=4.0, hw=2.25, z=5)
    ax.text(0.893, 0.650, "Target DT\nModel", ha="left", va="center",
            fontsize=7.2, fontweight="bold", color=INK2)
    ax.text(0.893, 0.510, "+0 trainable\nparameters", ha="left", va="center",
            fontsize=6.1, fontweight="bold", color=SAGE_TXT, linespacing=1.18)
    ax.text(0.893, 0.382, "+0 estimated\noperations", ha="left", va="center",
            fontsize=6.1, fontweight="bold", color=SAGE_TXT, linespacing=1.18)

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
    out_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("msa_dti_fig1_to_fig4_out")
    pdf_dir = out_root / "figures_pdf"
    svg_dir = out_root / "editable_svg"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)

    build_fig1(pdf_dir / "fig1.pdf", svg_dir / "fig1.svg")
    build_fig2(pdf_dir / "fig2.pdf", svg_dir / "fig2.svg")
    build_fig3(pdf_dir / "fig3.pdf", svg_dir / "fig3.svg")
    build_fig4(pdf_dir / "fig4.pdf", svg_dir / "fig4.svg")
    print(f"OK generated fig1-fig4 PDF and SVG in {out_root}")


if __name__ == "__main__":
    main()
