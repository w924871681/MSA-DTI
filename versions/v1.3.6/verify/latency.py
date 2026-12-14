"""Supplementary Figure S2 from the archived measurements (asset name figS3)."""

import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "foundation/code"
OUT = ROOT / "foundation/results/current"
sys.path.insert(0, str(CODE / "full_retraining"))
import pandas as pd
import latency_style as s

s.HERE = CODE / "plotting"
s.ROOT = OUT
s.DATA = OUT
D = OUT / "latency"
T = ROOT / "build/audit"
F = ROOT / "build/figures"
T.mkdir(exist_ok=True, parents=True)
F.mkdir(exist_ok=True, parents=True)


def read(name):
    return pd.read_csv(D / name, float_precision="round_trip")


def tex(name, text):
    (T / (name + ".tex")).write_text(text + "\n", encoding="utf-8")


def hardware():
    a = read("latency.csv")
    system = json.loads((D / "hardware.json").read_bytes())
    assert len(a) == 76
    device_name = lambda x: str(x).replace("_", r"\_").replace("&", r"\&").replace("@", "at")
    tex(
        "sup_hardware_text",
        f"Latency in Figure~\\ref{{fig:figS3}} was measured on an {device_name(system['cpu'])} CPU with one thread and a {device_name(system['gpu'])} GPU using PyTorch {device_name(system['torch'])}. A single zero-valued input has shape $1\\times96\\times25$. Each checkpoint receives 100 warmup calls followed by five blocks of 1,000 forward passes. We synchronize the GPU before and after each timed call. The input and model are already on the measurement device. GRUs use the native backend used during adaptation.",
    )
    fig = s.canvas(302)
    axes = [s.axis(fig, x, 49, 161, 224) for x in (50, 278)]
    ids = sorted(a.arch.unique())
    for ax, kind in zip(axes, ["cpu", "cuda"]):
        for h, offset, m, color in [(1, 0.14, "o", s.BLUE), (4, -0.14, "s", s.ORANGE)]:
            data = a[(a.device == kind) & (a.H == h)].set_index("arch").loc[ids]
            y = np.arange(len(ids)) + offset
            ax.hlines(y, data.median_ms, data.p95_ms, colors=color, lw=1)
            ax.scatter(data.median_ms, y, s=11, marker=m, color=color, label=f"H = {h}")
        ax.set_xscale("log")
        ax.set_yticks(np.arange(len(ids)), ["A" + str(i) for i in ids])
        ax.invert_yaxis()
        ax.set_xlabel("Latency (ms)")
        s.clean(ax, "x")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    s.panel_row(fig, zip(axes, ["(a) CPU, one thread", "(b) GPU, synchronized"]))
    s.save(
        fig,
        F,
        "figS3",
        ["latency/latency.csv", "latency/hardware.json"],
        {"statistic": "median to p95", "calls": 5000},
    )


if __name__ == "__main__":
    hardware()
