"""Generate the refined V5 Figure 4 (Structure-Preserving Adaptation) for MSA-DTI.

Produces synchronized pure-vector outputs from a single coordinate specification:
  - fig4.pdf    (164.0 x 68.0 mm, TrueType embedded fonts, 0 embedded rasters)
  - fig4.svg    (pure vector SVG with editable text, svg.fonttype='none')
  - fig4.drawio (native editable mxGraph diagram, 0 embedded rasters)

Usage:
  python generate_fig4.py [output_dir]
"""
from __future__ import annotations

import html
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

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

# Dimensions (strictly preserving 164.0 mm journal double-column width)
W_MM = 164.0
H_MM = 68.0
ASPECT = W_MM / H_MM

# Preserved MSA-DTI V5 visual palette
INK2      = "#1A1D20"
SUB_INK   = "#4B5563"
BLUE_MAIN = "#2E6DA4"
BLUE_DARK = "#1D4F7A"
BLUE_TINT = "#E6F0F8"
ORG_MAIN  = "#C85A17"
ORG_TINT  = "#FDF2E9"
SAGE_BG   = "#EDF6EF"
SAGE_DARK = "#2B7A3D"
SAGE_TXT  = "#1E562B"
CARD_BG   = "#F6F8FA"
SHADE_BG  = "#F8FAFC"


def rbox(ax, x, y, w, h, fc="white", ec=INK2, lw=0.95, r=0.014, z=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def rect(ax, x, y, w, h, fc="white", ec=INK2, lw=0.90, z=2, ls="-"):
    p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color=INK2, lw=1.0, z=6, hl=3.8, hw=2.2, ls="-", rad=0.0):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        connectionstyle=f"arc3,rad={rad}",
        mutation_scale=1.0, shrinkA=0.0, shrinkB=0.0,
    )
    ax.add_patch(a)


def poly_arr(ax, pts, color=INK2, lw=1.0, z=6, hl=3.8, hw=2.2, ls="-"):
    if len(pts) > 2:
        ax.plot(
            [p[0] for p in pts[:-1]],
            [p[1] for p in pts[:-1]],
            color=color, lw=lw, ls=ls,
            solid_joinstyle="miter", solid_capstyle="projecting", zorder=z,
        )
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1],
          color=color, lw=lw, z=z, hl=hl, hw=hw, ls=ls)


def build_fig4_pdf_svg(out_pdf: Path, out_svg: Path):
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


# ============================================================
# NATIVE 1:1 EDITABLE DRAW.IO BUILDER (exact coordinate parity)
# ============================================================
class DrawioBuilder:
    def __init__(self, w_mm: float, h_mm: float, name: str, diag_id: str):
        self.w_px = round(w_mm * 6.0)
        self.h_px = round(h_mm * 6.0)
        self.scale = self.w_px / (w_mm / 25.4 * 72.0)
        self.name = name
        self.diag_id = diag_id
        self.cells = ['        <mxCell id="0"/>', '        <mxCell id="1" parent="0"/>']
        self.nid = 2

    def _id(self):
        s = str(self.nid)
        self.nid += 1
        return s

    def nx(self, x): return x * self.w_px
    def ny(self, y): return (1.0 - y) * self.h_px
    def nbox(self, x, y, w, h): return x*self.w_px, (1.0 - (y + h))*self.h_px, w*self.w_px, h*self.h_px
    def fs(self, pt): return round(pt * self.scale, 1)
    def sw(self, pt): return round(pt * self.scale, 2)

    def vtx(self, val, x, y, w, h, sty):
        cid = self._id()
        self.cells.append(
            f'        <mxCell id="{cid}" value="{html.escape(val, quote=True)}" '
            f'style="{html.escape(sty, quote=True)}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/>\n'
            f'        </mxCell>'
        )
        return cid

    def box(self, x, y, w, h, val="", fc="#FFFFFF", ec=INK2, lw=0.85, rounded=False, arc=12,
            fs=6.4, bold=True, color=INK2, dashed=False):
        px, py, pw, ph = self.nbox(x, y, w, h)
        rp = f"rounded=1;absoluteArcSize=1;arcSize={arc};" if rounded else "rounded=0;"
        ep = "strokeColor=none;" if ec == "none" else f"strokeColor={ec};strokeWidth={self.sw(lw):.2f};"
        dp = "dashed=1;dashPattern=4 3;" if dashed else ""
        sty = (f"{rp}whiteSpace=wrap;html=1;fillColor={fc};{ep}{dp}fontFamily=Arial;"
               f"fontSize={self.fs(fs):.1f};fontStyle={1 if bold else 0};fontColor={color};"
               f"align=center;verticalAlign=middle;spacing=0;")
        return self.vtx(val, px, py, pw, ph, sty)

    def txt(self, cx, cy, w, h, val, fs=6.4, bold=True, color=INK2, align="center", rot=0, italic=False):
        px = self.nx(cx) - w*self.w_px/2.0
        py = self.ny(cy) - h*self.h_px/2.0
        fstyle = (1 if bold else 0) + (2 if italic else 0)
        rp = f"rotation={rot};" if rot else ""
        sty = (f"text;html=1;strokeColor=none;fillColor=none;align={align};verticalAlign=middle;"
               f"whiteSpace=wrap;rounded=0;spacing=0;{rp}fontFamily=Arial;"
               f"fontSize={self.fs(fs):.1f};fontStyle={fstyle};fontColor={color};")
        return self.vtx(val, px, py, w*self.w_px, h*self.h_px, sty)

    def circle(self, cx, cy, rx_norm, fc="#FFFFFF", ec=INK2, lw=0.95):
        d = 2.0 * rx_norm * self.w_px
        sty = (f"ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor={fc};strokeColor={ec};"
               f"strokeWidth={self.sw(lw):.2f};")
        return self.vtx("", self.nx(cx) - d/2.0, self.ny(cy) - d/2.0, d, d, sty)

    def edge(self, pts, color=INK2, lw=0.88, arr=True, hl=3.2, dashed=False, curved=False):
        cid = self._id()
        ppx = [(self.nx(x), self.ny(y)) for x, y in pts]
        es = f"endArrow=block;endFill=1;endSize={round(hl*self.scale,1):.1f};" if arr else "endArrow=none;endFill=0;"
        dp = "dashed=1;dashPattern=4 3;" if dashed else ""
        cp = "curved=1;" if curved else "rounded=0;"
        sty = f"edgeStyle=none;{cp}orthogonalLoop=1;jettySize=auto;html=1;{es}{dp}strokeColor={color};strokeWidth={self.sw(lw):.2f};"
        mids = ""
        if len(ppx) > 2:
            pts_xml = "\n".join(f'              <mxPoint x="{mx:.1f}" y="{my:.1f}"/>' for mx, my in ppx[1:-1])
            mids = f'\n            <Array as="points">\n{pts_xml}\n            </Array>'
        self.cells.append(
            f'        <mxCell id="{cid}" value="" style="{html.escape(sty, quote=True)}" edge="1" parent="1">\n'
            f'          <mxGeometry relative="1" as="geometry">\n'
            f'            <mxPoint x="{ppx[0][0]:.1f}" y="{ppx[0][1]:.1f}" as="sourcePoint"/>\n'
            f'            <mxPoint x="{ppx[-1][0]:.1f}" y="{ppx[-1][1]:.1f}" as="targetPoint"/>{mids}\n'
            f'          </mxGeometry>\n'
            f'        </mxCell>'
        )
        return cid

    def save(self, path: Path):
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<mxfile host="app.diagrams.net" modified="2026-12-01T00:00:00.000Z" agent="MSA-DTI" version="24.7.17" type="device">\n'
            f'  <diagram id="{self.diag_id}" name="{self.name}">\n'
            f'    <mxGraphModel dx="1200" dy="800" grid="1" gridSize="10" guides="1" tooltips="1" '
            f'connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.w_px}" pageHeight="{self.h_px}" math="0" shadow="0">\n'
            '      <root>\n' + "\n".join(self.cells) + '\n      </root>\n    </mxGraphModel>\n  </diagram>\n</mxfile>\n'
        )
        ET.fromstring(xml)
        path.write_text(xml, encoding="utf-8")


def build_fig4_drawio(out_drawio: Path):
    b = DrawioBuilder(W_MM, H_MM, "Fig4-Structure-Preserving-Adaptation", "msa-dti-fig4-v5-final")
    b.edge([(0.352, 0.945), (0.352, 0.140)], color="#E2E8F0", lw=0.85, arr=False, dashed=True)

    # Panel (a)
    ax0, ax1, ay0, ay1 = 0.054, 0.338, 0.258, 0.880
    div_x = 0.264
    b.box(div_x + 0.004, ay0 + 0.005, ax1 - div_x - 0.006, ay1 - ay0 - 0.062, fc=SHADE_BG, ec="none")
    b.edge([(div_x, ay1 - 0.052), (div_x, ay0 + 0.008)], color="#CBD5E1", lw=0.85, arr=False, dashed=True)
    b.edge([(ax0, ay0), (ax0, ay1 + 0.024)], lw=1.0, hl=3.8)
    b.edge([(ax0, ay0), (ax1, ay0)], lw=1.0, arr=False)
    b.txt(0.022, 0.568, 0.30, 0.05, "Validation loss (conceptual)", fs=6.7, bold=False, rot=-90)

    pts_t = [(0.079, 0.742), (0.132, 0.516), (0.185, 0.474), (0.238, 0.636)]
    b.edge(pts_t, color=BLUE_MAIN, lw=1.55, arr=False, curved=True)
    b.edge([(0.087, 0.750), (0.205, 0.660), (0.298, 0.406)], color=ORG_MAIN, lw=0.90, hl=3.1, dashed=True, curved=True)
    b.edge([(0.244, 0.626), (0.270, 0.510), (0.299, 0.404)], color=ORG_MAIN, lw=0.90, hl=3.1, dashed=True, curved=True)

    b.txt(0.112, 0.808, 0.10, 0.04, "Source init", fs=6.0, bold=False, color=SUB_INK)
    b.txt(0.208, 0.884, 0.17, 0.07, "Parameter midpoint<br>(steps 0 and 50)", fs=6.0, bold=False, italic=True, color=ORG_MAIN)

    for idx, ((px, py), lab) in enumerate(zip(pts_t, ["Step 0", "Step 10", "Step 25", "Step 50"])):
        b.circle(px, py, 0.0076, fc="#FFFFFF" if idx == 0 else "#DCE6EF", ec=BLUE_DARK, lw=1.0)
        b.txt(px, ay0 - 0.038, 0.050, 0.036, lab, fs=6.0, bold=False)

    b.circle(0.304, 0.374, 0.0088, fc=BLUE_DARK, ec=INK2, lw=1.20)
    b.edge([(ax0 + 0.004, 0.374), (0.292, 0.374)], color=BLUE_MAIN, lw=0.80, arr=False, dashed=True)
    b.txt(0.304, ay0 - 0.052, 0.072, 0.065, "Parameter<br>midpoint", fs=6.0, color=BLUE_DARK)
    b.txt(0.194, ay0 - 0.120, 0.22, 0.04, "Candidate backbone state", fs=6.5)
    b.txt(0.158, 0.312, 0.18, 0.04, "Selected backbone state", fs=6.2, color=BLUE_DARK)
    b.txt(0.180, 0.044, 0.30, 0.05, "(a) Backbone state selection", fs=7.5)

    # Panel (b)
    b.edge([(0.340, 0.525), (0.371, 0.525)], lw=1.0, hl=3.8)
    ix, iy, iw, ih = 0.373, 0.232, 0.068, 0.548
    b.box(ix, iy, iw, ih, rounded=True, arc=12, lw=0.95)
    b.txt(ix + iw/2, iy + ih + 0.048, 0.10, 0.04, "Input window", fs=6.8)
    slot_ys = np.linspace(iy + ih - 0.070, iy + 0.070, 5)
    for si, sy in enumerate(slot_ys):
        if si == 2:
            b.box(ix + 0.007, sy - 0.029, iw - 0.014, 0.058, val="Load", fc=ORG_TINT, ec=ORG_MAIN, rounded=True, arc=6, lw=1.20, fs=6.6, color=ORG_MAIN)
        else:
            b.box(ix + 0.007, sy - 0.029, iw - 0.014, 0.058, fc=CARD_BG, ec="#9AA5B1", rounded=True, arc=6, lw=0.70)

    # Upper path: Unmodified backbone
    ux, uy, uw, uh = 0.482, 0.764, 0.166, 0.122
    b.box(ux, uy, uw, uh, ec=BLUE_MAIN, rounded=True, arc=12, lw=0.90)
    b.txt(ux + uw/2, uy + uh + 0.042, 0.18, 0.04, "Unmodified backbone", fs=6.7, color=BLUE_DARK)
    for unx in np.linspace(ux + 0.021, ux + 0.087, 4):
        b.circle(unx, uy + uh/2, 0.0072, fc=BLUE_TINT, ec=BLUE_MAIN, lw=0.88)
    b.txt(ux + 0.132, uy + uh/2, 0.06, 0.05, "<i>p'</i> = <i>p</i>", fs=6.8, color=BLUE_DARK)
    b.edge([(ix + iw, iy + ih - 0.022), (0.460, iy + ih - 0.022), (0.460, uy + uh/2), (ux - 0.002, uy + uh/2)], color=BLUE_MAIN, lw=0.92, hl=3.4)
    b.edge([(ux + uw, uy + uh/2), (0.696, uy + uh/2)], color=BLUE_MAIN, lw=0.96, hl=3.6)

    # Lower path: Existing hidden layer
    hx, hy, hw_b, hh_b = 0.482, 0.232, 0.126, 0.444
    b.box(hx, hy, hw_b, hh_b, rounded=True, arc=12, lw=0.95)
    b.txt(hx + hw_b/2, hy + hh_b + 0.036, 0.16, 0.04, "Existing hidden layer", fs=6.8)
    b.txt(hx + 0.074, hy + hh_b - 0.048, 0.105, 0.068, "Channel<br>importance <i>I</i>(<i>j</i>)", fs=6.0, bold=False, color=SUB_INK)

    h_ys = np.linspace(hy + hh_b - 0.138, hy + 0.062, 4)
    imp_ws = [0.034, 0.022, 0.009, 0.026]
    h_cx = hx + 0.028
    for hi, (hy_i, iw_i) in enumerate(zip(h_ys, imp_ws)):
        is_j = (hi == 2)
        b.circle(h_cx, hy_i, 0.0118, fc=ORG_TINT if is_j else BLUE_TINT, ec=ORG_MAIN if is_j else BLUE_MAIN, lw=1.30 if is_j else 0.92)
        b.box(hx + 0.050, hy_i - 0.014, iw_i, 0.028, fc=ORG_MAIN if is_j else "#C3CCD5", ec="none")
        if is_j:
            b.txt(hx + 0.076, hy_i, 0.032, 0.036, "<i>j</i>*", fs=6.4, color=ORG_MAIN, align="left")

    b.txt(hx + hw_b/2, hy - 0.044, 0.15, 0.048, "<i>j</i>* = argmin<sub><i>j</i></sub> <i>I</i>(<i>j</i>)", fs=6.2, color=ORG_MAIN)
    b.txt(hx + hw_b/2 + 0.006, hy - 0.104, 0.24, 0.04, "Optional hidden-channel routing", fs=6.2, color=ORG_MAIN)

    for (s_idx, h_idx) in [(0, 0), (1, 0), (1, 1), (3, 3), (4, 3)]:
        b.edge([(ix + iw, slot_ys[s_idx]), (h_cx - 0.013, h_ys[h_idx])], color="#9AA5B1", lw=0.70, arr=False)
    b.edge([(ix + iw - 0.007, slot_ys[2]), (0.460, slot_ys[2]), (0.460, h_ys[2]), (h_cx - 0.013, h_ys[2])], color=ORG_MAIN, lw=1.50, hl=3.9)

    ox, oy, ow, oh = 0.698, 0.212, 0.164, 0.674
    for hi, ty in [(0, 0.556), (1, 0.490), (3, 0.312)]:
        b.edge([(hx + hw_b, h_ys[hi]), (ox, ty)], color="#9AA5B1", lw=0.74, arr=False)
    b.edge([(hx + hw_b, h_ys[2]), (ox - 0.002, 0.418)], color=ORG_MAIN, lw=1.50, hl=3.9)
    b.txt(0.653, 0.624, 0.088, 0.078, "Reconstruct<br><i>p'</i> from <i>p</i>", fs=6.1, color=ORG_MAIN)

    # Output layer
    b.box(ox, oy, ow, oh, fc=SAGE_BG, ec=SAGE_DARK, rounded=True, arc=14, lw=1.15)
    b.txt(ox + ow/2, oy + oh + 0.042, 0.14, 0.04, "Output layer", fs=7.0)
    b.txt(ox + ow/2, 0.848, 0.15, 0.04, "Load summary scales", fs=6.0, color=SAGE_TXT)
    for slab, sbw, sbc, sby in [
        ("1-step",  0.022, "#1F6331", 0.794),
        ("5-step",  0.040, "#3A844D", 0.740),
        ("20-step", 0.060, "#6AA979", 0.686),
        ("96-step", 0.084, "#9CC8A7", 0.632),
    ]:
        b.box(ox + 0.014, sby - 0.016, sbw, 0.032, fc=sbc, ec="none")
        b.txt(ox + 0.020 + sbw + 0.032, sby, 0.064, 0.036, slab, fs=6.0, align="left")

    b.edge([(ox + 0.015, 0.582), (ox + ow - 0.015, 0.582)], color=SAGE_DARK, lw=0.60, arr=False)
    b.txt(ox + ow/2, 0.500, 0.15, 0.10, "Multi-scale<br>output calibration", fs=6.8, color=SAGE_TXT)
    b.edge([(ox + 0.015, 0.416), (ox + ow - 0.015, 0.416)], color=SAGE_DARK, lw=0.60, arr=False)
    b.txt(ox + ow/2, 0.352, 0.15, 0.09, "Select best path<br>&amp; output rows", fs=6.1, bold=False)
    b.txt(ox + ow/2, 0.258, 0.15, 0.05, "Folded into weights", fs=6.1, color=SUB_INK)

    b.edge([(ox + ow, 0.546), (0.886, 0.546)], lw=1.18, hl=4.0)
    b.txt(0.943, 0.650, 0.10, 0.09, "Target DT<br>Model", fs=7.2, align="left")
    b.txt(0.943, 0.510, 0.10, 0.09, "+0 trainable<br>parameters", fs=6.1, color=SAGE_TXT, align="left")
    b.txt(0.943, 0.382, 0.10, 0.09, "+0 estimated<br>operations", fs=6.1, color=SAGE_TXT, align="left")

    b.txt(0.674, 0.044, 0.64, 0.05, "(b) Optional hidden-channel routing and multi-scale output calibration", fs=7.4)
    b.save(out_drawio)


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("fig4_refined_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    build_fig4_pdf_svg(out_dir / "fig4.pdf", out_dir / "fig4.svg")
    build_fig4_drawio(out_dir / "fig4.drawio")
    print(f"OK generated fig4.pdf, fig4.svg, and fig4.drawio in {out_dir}")


if __name__ == "__main__":
    main()
