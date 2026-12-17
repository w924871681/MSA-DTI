"""Recalculate all development one-step decisions without loading recorded scores."""

import csv, gzip, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from msa_dti_v13 import config as cfg, selection as sel


def frozen_choices():
    base = ROOT / "foundation/code/data"
    data = ROOT / "runtime/data"
    meta = json.loads((base / "rgms_dev_meta.json").read_bytes())["shards"]
    params = json.loads((data / "rgms_dev_meta.json").read_bytes())["shards"]
    profiles = cfg.load_resource_profiles(data / "budget_resource_profiles.json")
    chosen, rows = {}, []
    with (
        np.load(base / "rgms_dev_cache.npz") as cache,
        np.load(data / "rgms_dev_cache.npz") as hist,
    ):
        for sh in ("0", "1"):
            info = params[sh]
            assert meta[sh]["H"] == 1
            k, alpha = info["final_k"], info["final_alpha"]
            donors = [hist[f"sh{sh}_C_{key}"] for key in ("x", "b", "q", "qold", "feat")]
            dx, db, df = [cache[f"sh{sh}_dev_{key}"] for key in ("x", "b", "feat")]
            kwargs = dict(
                hist_loo_k=[o["loo_k"] for o in info["C"]],
                hist_loo_alpha=[o["loo_alpha"] for o in info["C"]],
            )
            for j, c in enumerate(meta[sh]["dev"]):
                for budget, lim in cfg.DEPLOYMENT_BUDGETS.items():
                    f = cfg.feasible_candidates(profiles, 1, *lim)
                    kept, _ = sel.optimistic_lower_bound_screen(
                        db[j], donors[1], donors[2], f, k, alpha
                    )
                    x = dx[j].copy()
                    x[[i for i in range(len(x)) if i not in kept]] = 0.0

                    def choose(features):
                        return int(
                            sel.select_candidate(
                                features, db[j], df[j], *donors, f, k, alpha, **kwargs
                            )["selected_arch"]
                        )

                    result = choose(x)
                    assert result == choose(dx[j])
                    key = c["slug"], budget
                    assert key not in chosen
                    chosen[key] = result
                    rows.append(
                        dict(
                            stage=c["stage"],
                            slug=key[0],
                            budget=budget,
                            feasible=len(f),
                            kept=len(kept),
                            selected=result,
                        )
                    )
    assert len(chosen) == 360
    return chosen, rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    choices, rows = frozen_choices()
    with gzip.open(ROOT / "records/deployment_events_720.csv.gz", "rt") as f:
        ref = {
            (c["slug"], c["budget"]): int(float(c["arch_RGMS"]))
            for c in csv.DictReader(f)
            if c["H"] == "1"
        }
    with (ROOT / "records/decision_check.csv").open() as f:
        cpu = {
            (c["slug"], c["budget"]): int(c["optimized"])
            for c in csv.DictReader(f)
            if c["panel"] == "development" and c["H"] == "1"
        }
    assert choices == ref and cpu.keys() == choices.keys()
    for row in rows:
        key = row["slug"], row["budget"]
        row.update(published=ref[key], independent_cpu=cpu[key])
    dest = ROOT / "build/audit/one_step.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        "Published choices matched 360/360. Separate CPU stream differs on",
        sum(cpu[k] != v for k, v in choices.items()),
        "decisions.",
    )
