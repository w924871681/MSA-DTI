"""Reconstruct the two quantitative panels of Fig. 8 from the published records."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import FixedLocator, FixedFormatter
import numpy as np


INPUT = Path(__file__).resolve().parent / "inputs"
BUDGETS = [("Tight", 30_000, 1_500_000), ("Medium", 100_000, 5_000_000),
           ("Loose", 500_000, 20_000_000)]


def read_records():
    profiles = json.loads((INPUT / "budget_resource_profiles.json").read_bytes())["1"]
    names = json.loads((INPUT / "architecture_keys.json").read_bytes())
    models = [(int(i), names[i].split("_")[0], row["parameters"], row["operations"])
              for i, row in profiles.items()]
    if len(models) != 19:
        raise ValueError("Expected 19 H=1 model profiles")
    with gzip.open(INPUT / "selection_decisions.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        decisions = [r for r in csv.DictReader(stream)
                     if r["stage"] == "E" and r["scope"] == "full" and r["arm"] == "Match"]
    tasks = [set() for _ in BUDGETS]
    counts = [Counter() for _ in BUDGETS]
    valid_ids = {m[0] for m in models}
    for r in decisions:
        b, pick = int(r["bi"]), int(r["pick"])
        if b not in range(len(BUDGETS)) or r["slug"] in tasks[b] or pick not in valid_ids:
            raise ValueError("Invalid or duplicate selection record")
        tasks[b].add(r["slug"])
        counts[b][pick] += 1
    if not (tasks[0] == tasks[1] == tasks[2] and len(tasks[0]) == 120):
        raise ValueError("Expected the same 120 Bitbrains E tasks at each budget")
    top = [i for i, _ in sum(counts, Counter()).most_common(6)]
    rows = [[c[i] for c in counts] for i in top]
    rows.append([sum(c.values()) - sum(c[i] for i in top) for c in counts])
    return models, ["A" + str(i) for i in top] + ["Other"], np.asarray(rows)


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def render(out):
    models, labels, selections = read_records()
    params, ops = np.array([m[2:] for m in models]).T
    feasible = [int(np.sum((params <= p) & (ops <= o))) for _, p, o in BUDGETS]
    if feasible != [10, 17, 19] or not np.all(selections.sum(axis=0) == 120):
        raise ValueError("Published budgets or denominators disagree")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "architecture_profiles.csv", ["architecture", "family", "parameters", "operations"], models)
    write_csv(out / "budget_counts.csv", ["budget", "parameter_limit", "operation_limit", "feasible"],
              [(*budget, n) for budget, n in zip(BUDGETS, feasible)])
    write_csv(out / "selection_counts.csv", ["architecture", *[b[0] for b in BUDGETS]],
              [(name, *row) for name, row in zip(labels, selections)])

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.3), layout="constrained")
    px = np.unique(np.r_[1_500, params, 650_000])
    oy = np.unique(np.r_[120_000, ops, 30_000_000])
    values = np.sum((params <= px[:-1, None])[None, :, :] &
                    (ops <= oy[:-1, None])[:, None, :], axis=2)
    cmap = plt.get_cmap("YlGnBu", 20)
    tiles = left.pcolormesh(px / 1e3, oy / 1e6, values, cmap=cmap,
                           norm=BoundaryNorm(np.arange(-0.5, 20.5), cmap.N), shading="flat")
    for family, marker, color in [("MLP", "o", "#c76825"), ("TCN", "^", "#57367b"), ("GRU", "s", "#115a54")]:
        group = [m for m in models if m[1] == family]
        left.scatter([m[2] / 1e3 for m in group], [m[3] / 1e6 for m in group],
                     marker=marker, s=26, c=color, edgecolors="white", linewidths=.45, label=family)
    for (name, p, o), n in zip(BUDGETS, feasible):
        left.plot(p / 1e3, o / 1e6, marker="D", ms=5, color="white", mec="black")
        left.annotate(f"{name} ({n})", (p / 1e3, o / 1e6), xytext=(-5, 6),
                      textcoords="offset points", ha="right", fontsize=8,
                      bbox=dict(boxstyle="round,pad=.15", facecolor="white", edgecolor="none", alpha=.85))
    left.set(xscale="log", yscale="log", xlabel="Parameter limit (thousands)",
             ylabel="Operation limit (million ops)", title="(a) Exact feasible count (H = 1)")
    for axis, ticks in [(left.xaxis, [2, 10, 30, 100, 500]), (left.yaxis, [.2, .5, 1.5, 5, 20])]:
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    left.legend(loc="upper left", fontsize=8)
    fig.colorbar(tiles, ax=left, ticks=[0, 5, 10, 15, 19], label="Feasible candidates")
    rates = selections * 100 / 120
    heat = right.imshow(rates, cmap="GnBu", vmin=0, vmax=60, aspect="auto")
    right.set(xticks=range(3), xticklabels=[b[0] for b in BUDGETS],
              yticks=range(len(labels)), yticklabels=labels, title="(b) Final model selection")
    for (i, j), value in np.ndenumerate(rates):
        right.text(j, i, f"{value:.1f}%", ha="center", va="center", color="white" if value > 36 else "black")
    fig.colorbar(heat, ax=right, ticks=[0, 15, 30, 45, 60], label="Selection rate (%)")
    fig.savefig(out / "fig8_budget_feasibility.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory")
    render(parser.parse_args().output)
