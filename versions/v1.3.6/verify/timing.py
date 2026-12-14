"""Summarize either the archived CPU pairs or separately measured rerun files."""

from pathlib import Path
import json, argparse
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--new", action="store_true")
opt = p.parse_args()
if not __debug__:
    raise RuntimeError("Use Python without -O")
load = lambda f: json.loads(f.read_bytes())
root = ROOT / ("rerun" if opt.new else "records")
expected = {c["slug"]: c["prefix_hash"] for c in load(ROOT / "inputs/timing.json")}
assert len(expected) == 96
rows = []
for slug, h in expected.items():
    for budget in ["tight", "medium", "loose"]:
        key = slug + "_" + budget + ".json"
        pair = load(root / "timing" / key)
        zero = load(root / "zero" / key)
        assert (
            pair["prefix"] == h
            and pair["slug"] == zero["slug"] == slug
            and pair["budget"] == zero["budget"] == budget
        )
        row = dict(slug=slug, vm=slug.split("_")[0], budget=budget, H=pair["H"])
        for method, q in {**pair["result"], "zero": zero}.items():
            assert (
                q["select"] >= 0
                and q["adapt"] >= 0
                and abs(q["select"] + q["adapt"] - q["total"]) < 1e-8
            )
            for k in ["select", "adapt", "total", "arch"]:
                row[method + "_" + k] = q[k]
        rows.append(row)
x = pd.DataFrame(rows)
assert len(x) == 288 and x.vm.nunique() == 24
out = ROOT / "build/audit" / ("measured" if opt.new else "recorded")
out.mkdir(exist_ok=True, parents=True)
x.to_csv(out / "paired_times.csv", index=False)
stats = []
for label, g in [*x.groupby("budget"), *x.groupby("H"), ("all", x)]:
    v = g.groupby("vm")[["proposed_total", "full_total"]].mean().to_numpy()
    assert len(v) == 24
    samples = v[np.random.default_rng(20261123).integers(24, size=(4000, 24))].mean(1)
    low, high = np.percentile(100 * (1 - samples[:, 0] / samples[:, 1]), [2.5, 97.5])
    means = g.filter(regex="_(select|total)$").mean().to_dict()
    stats.append(
        dict(
            group=label,
            **means,
            saving=100 * (1 - v[:, 0].mean() / v[:, 1].mean()),
            lower=low,
            upper=high,
        )
    )
pd.DataFrame(stats).to_csv(out / "timing_summary.csv", index=False)
print(root.name, stats[-1])
