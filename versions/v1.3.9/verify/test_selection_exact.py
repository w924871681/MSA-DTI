"""Historical calibration operator only, including a counterfactual H4 regression.
This is not the published directional path for H4.
Offline exactness check of v1.3 selection against the frozen v1.2 RGMS implementation.

For every frozen development row in rgms_dev_cache.npz (all four (H,K) shards, all three
budgets), verify that:
  1. v1.3 select_candidate reproduces v1.2 select_candidate exactly;
  2. optimistic lower-bound screening keeps the v1.2 decision unchanged when the 17-D
     response features of screened-out candidates are replaced by zeros (they are never
     computed in v1.3).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "foundation" / "code"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PUB))

from msa_dti import selection as ref  # noqa: E402  frozen v1.2
from msa_dti.config import DEPLOYMENT_BUDGETS, feasible_candidates, load_resource_profiles  # noqa: E402
from msa_dti_v13 import selection as new  # noqa: E402

meta = json.loads((PUB / "data/rgms_dev_meta.json").read_text(encoding="utf-8"))
profiles = load_resource_profiles(PUB / "data/budget_resource_profiles.json")
grid = [(1, 10), (1, 20), (4, 10), (4, 20)]
rows = []
with np.load(PUB / "data/rgms_dev_cache.npz") as z:
    for sh, (h, _) in enumerate(grid):
        info = meta["shards"][str(sh)]
        hist = [z[f"sh{sh}_C_{k}"] for k in ("x", "b", "q", "qold", "feat")]
        lk = [r["loo_k"] for r in info["C"]]
        la = [r["loo_alpha"] for r in info["C"]]
        k, alpha = info["final_k"], info["final_alpha"]
        dx, db, df = z[f"sh{sh}_dev_x"], z[f"sh{sh}_dev_b"], z[f"sh{sh}_dev_feat"]
        for i in range(len(dx)):
            for budget, (omax, pmax) in DEPLOYMENT_BUDGETS.items():
                feas = feasible_candidates(profiles, h, omax, pmax)
                a = ref.select_candidate(
                    dx[i], db[i], df[i], *hist, feas, k, alpha, hist_loo_k=lk, hist_loo_alpha=la
                )
                b = new.select_candidate(
                    dx[i], db[i], df[i], *hist, feas, k, alpha, hist_loo_k=lk, hist_loo_alpha=la
                )
                kept, anchor = new.optimistic_lower_bound_screen(
                    db[i], hist[1], hist[2], feas, k, alpha
                )
                skim = dx[i].copy()
                skim[[j for j in range(len(skim)) if j not in kept]] = 0.0
                c = new.select_candidate(
                    skim, db[i], df[i], *hist, feas, k, alpha, hist_loo_k=lk, hist_loo_alpha=la
                )
                rows.append(
                    dict(
                        shard=sh,
                        H=h,
                        row=i,
                        budget=budget,
                        n_feasible=len(feas),
                        n_kept=len(kept),
                        ref=a["selected_arch"],
                        v13=b["selected_arch"],
                        v13_screened=c["selected_arch"],
                        init_match=a["initial_arch"] == c["initial_arch"],
                    )
                )

import pandas as pd  # noqa: E402

df = pd.DataFrame(rows)
out = ROOT / "build" / "audit"
out.mkdir(exist_ok=True, parents=True)
df.to_csv(out / "selection_exactness.csv", index=False)
summary = df.groupby(["H", "budget"]).agg(
    n=("ref", "size"),
    exact=("v13", lambda s: int((s == df.loc[s.index, "ref"]).sum())),
    screened_exact=("v13_screened", lambda s: int((s == df.loc[s.index, "ref"]).sum())),
    mean_feasible=("n_feasible", "mean"),
    mean_kept=("n_kept", "mean"),
)
print(summary.to_string())
assert (df.ref == df.v13).all(), "v1.3 select_candidate differs from v1.2"
assert (df.ref == df.v13_screened).all(), "screening changed a decision"
print("ALL EXACT", len(df))
