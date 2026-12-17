"""Standalone selection diagram, using the shared manuscript style."""
from method_figures import *

def build_fig3(out_pdf: Path, out_svg: Path):
    W_mm, H_mm = 164.0, 76.0
    aspect = W_mm / H_mm
    fig = plt.figure(figsize=(W_mm / 25.4, H_mm / 25.4))
    ax = fig.add_axes([.009, .012, .991, .972])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    rbox(ax, 0.036, 0.842, 0.228, 0.132, fc=CARD_BG, ec=INK, lw=0.92, r=.004, z=2)
    ax.text(0.150, 0.942, "Target Support & Validation", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=INK, zorder=4)
    t = np.linspace(0, 1, 70)
    wav = 0.880 + 0.022*np.sin(2*np.pi*3.2*t)*np.exp(-((t-0.46)/0.42)**2) + 0.009*np.cos(2*np.pi*6.8*t)
    ax.plot(0.052 + t*0.196, wav, color=BLUE_DARK, lw=.95, zorder=4)

    for center, title, color in [(.072, "Refreshed response", BLUE_DARK),
                                 (.214, "Source-state reference", INK)]:
        ax.text(center, .784, title, ha="center", va="center", fontsize=5.86,
                fontweight="bold", color=color)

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
    ax.plot([.264,conv_x,conv_x], [.902,.902,row_ys[-1]], color=GREY_LINE,
            lw=.85, solid_joinstyle="miter", zorder=3)

    for idx, (ry, ql, hs) in enumerate(zip(row_ys, q_tex, bar_hs)):
        ax.text(0.058, ry, ql, ha="center", va="center", fontsize=7.6, color=INK)
        draw_open_net(ax, 0.102, ry, 0.046, 0.084, aspect, layers=(3, 4, 3), node_fc="#DCE6EF", ec="#3A4754", rx=0.0040, z=4)
        bx0 = 0.144
        bw_bar, bgap = 0.018, 0.006
        ax.plot([bx0 - 0.004, bx0 + 4*bw_bar + 3*bgap + 0.004], [ry - 0.040, ry - 0.040], color=INK, lw=0.78, zorder=4)
        for bi, (hv, bc) in enumerate(zip(hs, BAR_COLS)):
            rect(ax, bx0 + bi*(bw_bar + bgap), ry - 0.040, bw_bar, hv*0.090, fc=bc, ec=INK, lw=.75, z=3)
        ax.plot([.244,conv_x], [ry,ry], lw=.83, color=GREY_LINE, zorder=3)

    arrow(ax, conv_x, conv_y, .320, conv_y, color=GREY_LINE, lw=.94, hl=3.35, hw=1.85, z=5)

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

    ax.plot([.512,.512],[.812,.776],color=BLUE_MAIN,lw=.83,ls="--",zorder=5)
    ax.plot([.412,.586],[.776,.776],color=BLUE_MAIN,lw=.83,ls="--",zorder=5)
    for x in (.412,.470,.528,.586):
        arrow(ax, x, .776, x, .732, color=BLUE_MAIN, lw=.83, hl=2.75, hw=1.55, z=5)

    poly_arr(ax, [(0.568, 0.900), (0.834, 0.900), (0.834, 0.862)], color=BLUE_MAIN, lw=0.90, ls="--", hl=3.5, hw=2.0, z=5)

    ax0, ax1 = 0.365, 0.634
    ay0, ay1 = 0.172, 0.700
    arrow(ax, ax0, ay0, ax0, ay1 + 0.022, color=INK, lw=.96, hl=3.9, hw=2.2, z=6)
    arrow(ax, ax0, ay0, ax1 + 0.015, ay0, color=INK, lw=.96, hl=3.9, hw=2.2, z=6)
    ax.text(0.340, 0.440, "Loss estimate (lower is better)", ha="center", va="center",
            rotation=90, fontsize=6.7, color=INK)

    leg_y = 0.692
    lrx = 0.0062
    lry = lrx * aspect
    ax.add_patch(Ellipse((0.464, leg_y), 2*lrx, 2*lry, facecolor="white", edgecolor=GREY_LINE, lw=.96, zorder=5))
    ax.text(0.476, leg_y, "Refreshed", ha="left", va="center", fontsize=6.3, color=SUB_INK)
    ax.add_patch(Ellipse((0.558, leg_y), 2*lrx, 2*lry, facecolor=BLUE_MAIN, edgecolor=BLUE_DARK, lw=0.96, zorder=5))
    ax.text(0.570, leg_y, "Corrected", ha="left", va="center", fontsize=6.3, color=INK)

    band_y0, band_y1 = 0.194, 0.486
    rect(ax, ax0 + 0.003, band_y0, ax1 - ax0 - 0.008, band_y1 - band_y0, fc=BLUE_BAND, ec="none", lw=0, z=1)
    ax.text(0.376, 0.460, "Reachable Subset", ha="left", va="center", fontsize=6.3, fontweight="bold", color=BLUE_DARK, zorder=4)

    xs_q = [0.402, 0.466, 0.534, 0.600]
    ys_raw = [0.516, 0.418, 0.362, 0.461]
    ys_cor = [0.642, 0.272, 0.362, 0.390]
    assert ys_cor[1] < ys_cor[2] == ys_raw[2] < ys_cor[3] < ys_raw[3] < band_y1 < ys_cor[0]
    drx = 0.0082
    dry = drx * aspect

    for idx, (qx, yr, yc, ql) in enumerate(zip(xs_q, ys_raw, ys_cor, q_tex)):
        ax.plot([qx, qx], [ay0 - 0.011, ay0 + 0.011], color=INK, lw=0.88, zorder=6)
        ax.text(qx, ay0 - 0.036, ql, ha="center", va="center", fontsize=7.3, color=INK)

        if idx == 2:
            ax.add_patch(Ellipse((qx, yr), 2*drx*1.24, 2*dry*1.24, facecolor="white", edgecolor=ORG_MAIN, lw=1.0, zorder=5))
            ax.add_patch(Ellipse((qx, yc), 2*drx*0.70, 2*dry*0.70, facecolor=ORG_MAIN, edgecolor="none", zorder=6))
            ax.text(qx, yc - 0.044, "Anchor\n(unchanged)", ha="center", va="top",
                    fontsize=6.0, fontweight="bold", color=ORG_MAIN, zorder=6)
        else:
            ax.add_patch(Ellipse((qx, yr), 2*drx, 2*dry, facecolor="white", edgecolor=GREY_LINE, lw=.96, zorder=5))
            if idx == 1:
                ax.add_patch(Ellipse((qx, yc), 2*drx*1.10, 2*dry*1.10, facecolor=BLUE_DARK, edgecolor=INK, lw=1.0, zorder=6))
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

    rect(ax, m_x0, m_y0, 3*m_cw, m_ch, fc="none", ec=BLUE_DARK, lw=1.0, z=5)

    mcx = m_x0 + 1.5*m_cw
    ax.text(mcx, 0.490, "Consensus Top ($q_4$)", ha="center", va="center", fontsize=6.7, fontweight="bold", color=INK)
    arrow(ax, mcx, 0.466, mcx, 0.420, color=INK, lw=1.0, hl=3.6, hw=2.05)
    ax.text(mcx, 0.396, "Direct margin vs. Initial ($q_2$)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)

    # The positive half-axis leads to the illustrated switch.
    x_zero, y_axis = .834, .289
    arrow(ax, .698, y_axis, .970, y_axis, color=INK, lw=.88, hl=3.1, hw=1.7)
    ax.plot([x_zero, x_zero], [.264, .317], color=INK, lw=.84, ls=(0, (2, 1.55)), zorder=4)
    ax.text(x_zero, .241, "0", ha="center", va="center", fontsize=6.4, color=INK)
    ax.text(.766, .338, r"$\leq 0$: Retain $q_2$", ha="center", va="center",
            fontsize=6.25, color=SUB_INK)
    ax.text(.902, .338, r"$> 0$: Switch to $q_4$", ha="center", va="center",
            fontsize=6.25, color=SAGE_DARK)
    poly_arr(ax, [(.924, y_axis), (.924, .219), (.874, .219), (.874, .190)],
             color=SAGE_DARK, lw=.9, hl=2.65, hw=1.55)
    rect(ax, .737, .102, .194, .086, fc=SAGE_BG, ec=SAGE_DARK, lw=.90, z=3)
    ax.text(x_zero, .145, r"Selected model ($q_4$)", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=INK, zorder=5)

    ax.text(0.824, 0.046, "(c) Pairwise consensus & direct guard", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=INK)

    fig.savefig(out_pdf, format="pdf", metadata={"Creator": "MSA-DTI pure vector script", "Title": "fig3"})
    fig.savefig(out_svg, format="svg", metadata={"Creator": "MSA-DTI pure vector script"})
    plt.close(fig)

if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("method_figures")
    for directory in ("figures_pdf", "editable_svg"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    build_fig3(root / "figures_pdf/fig3.pdf", root / "editable_svg/fig3.svg")
