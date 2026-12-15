"""Compare a completed isolated training run with the article without changing either."""

import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) / "work/full_retraining"
fresh = out / "publication_data"
receipt = json.loads((out / "publication_data_receipt.json").read_bytes())
assert (
    receipt["status"] == "GENERATED_FROM_NEW_RESULTS"
    and receipt["frozen_results_used_as_inputs"] is False
)
import hashlib

for k, h in receipt["files"].items():
    assert hashlib.sha256((fresh / k).read_bytes()).hexdigest() == h
report = {}
diff = False
for fname, n in [("deployment_events_720.csv.gz", 720), ("external_deployments.csv.gz", 144)]:
    new = pd.read_csv(fresh / fname)
    ref = pd.read_csv(root / "records" / fname)
    assert len(new) == len(ref) == n
    x = new.merge(
        ref, on=["stage", "slug", "budget", "H", "K"], suffixes=("", "_base"), validate="one_to_one"
    )
    assert len(x) == n
    lines = []
    for name in [
        "arch_RGMS",
        "MSE_RGMS__SPA",
        "MAE_RGMS__SPA",
        "Worst10_RGMS__SPA",
        "RGMS__SPA",
        "RGMS__StandardFT",
    ]:
        expected = np.where(
            x.H == 1, x[name + "_base"], x[name.replace("RGMS", "FullVal") + "_base"]
        )
        actual = x[name].to_numpy()
        assert np.isfinite(expected).all() and np.isfinite(actual).all()
        different = int((actual != expected).sum())
        diff = diff or different > 0
        lines.append(
            dict(
                metric=name,
                exact_matches=n - different,
                n=n,
                max_abs_delta=float(abs(actual - expected).max()),
            )
        )
        x[name + "_expected"] = expected
    report[fname] = lines
    x.to_csv(out / ("comparison_" + fname), index=False)
report["status"] = "DIFFERENCES_REQUIRE_REVIEW" if diff else "EXACT_FOR_LISTED_COLUMNS"
(out / "current_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf8")
print(json.dumps(report, indent=2))
sys.exit(2 if diff else 0)
