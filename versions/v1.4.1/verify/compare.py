"""Audit independent CPU predictions against the publication stream.
No independent result is substituted into the paper. Differences are reported explicitly.
"""

from pathlib import Path
import argparse, hashlib, json, sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def score(p, truth):
    assert p.shape == truth.shape and np.isfinite(p).all()
    delta = p.astype(float) - truth.astype(float)
    loss = (delta**2).mean(1)
    return dict(
        MSE=loss.mean(),
        MAE=np.abs(delta).mean(),
        Worst10=np.sort(loss)[-max(1, round(len(loss) / 10)) :].mean(),
    )


def compare(folder, stages, hs):
    ref = pd.concat(
        [
            pd.read_csv(ROOT / "build/publication_data" / name)
            for name in ["deployment_events_720.csv.gz", "external_deployments.csv.gz"]
        ],
        ignore_index=True,
    )
    ref = ref[ref.stage.isin(stages) & ref.H.isin(hs)]
    assert not ref.duplicated(["stage", "slug", "budget"]).any()
    assert len(ref) == sum(72 if s == "ufcg" else 180 for s in stages) * len(hs)
    records = []
    for (stage, slug), group in ref.groupby(["stage", "slug"]):
        sub = folder / stage / slug
        data = load(sub / "scores.json")
        seal = load(sub / "sealed.json")
        assert seal["stage"] == stage and seal["slug"] == slug
        assert data["seal"] == digest(sub / "sealed.json")
        assert data["predictions"] == digest(sub / "predictions.npz")
        assert seal["prefix"] == digest(sub / "prefix.bin")
        assert set(seal["picks"]) == set(group.budget) == set(data["scores"])
        with np.load(sub / "predictions.npz") as saved:
            y = saved["truth"]
            assert len(y) == data["n"]
            for row in group.itertuples():
                key = row.budget
                i = seal["picks"][key]
                assert digest(sub / f"A{i}.pt") == seal["weights"][str(i)]["file"]
                fresh = score(saved[f"A{i}"], y)
                trace = seal["decision"]
                if row.H == 4:
                    a = trace["actions"][key]
                    assert int(a["selected_arch"]) == i and len(set(a["shortlist_archs"])) == 3
                    assert i == min(
                        a["shortlist_archs"], key=lambda j: a["verified_val_mse"][str(j)]
                    )
                rec = dict(
                    stage=stage,
                    slug=slug,
                    H=row.H,
                    K=row.K,
                    budget=key,
                    stream=seal["mode"],
                    arch=i,
                    published_arch=int(row.arch_RGMS),
                    same_arch=i == int(row.arch_RGMS),
                    n=len(y),
                    denominator=row.normscale,
                )
                for metric, val in fresh.items():
                    assert np.isclose(val, data["scores"][key][metric], rtol=1e-12, atol=1e-15)
                    rec[metric] = val
                    rec["published_" + metric] = getattr(row, metric + "_RGMS__SPA")
                records.append(rec)
    result = pd.DataFrame(records)
    report = {
        "tasks": result.slug.nunique(),
        "deployments": len(result),
        "stages": {},
        "settings": {},
    }
    for (stage, h), g in result.groupby(["stage", "H"]):
        report["settings"][f"{stage}/H{h}"] = dict(
            n=len(g),
            same=int(g.same_arch.sum()),
            max_abs_mse_difference=float(abs(g.MSE - g.published_MSE).max()),
            mean_mse=float(g.MSE.mean()),
            recorded_mean_mse=float(g.published_MSE.mean()),
        )
    for stage, g in result.groupby("stage"):
        summary = {}
        for prefix in ("", "published_"):
            risk = (g[prefix + "MSE"] / g.denominator).mean()
            mid = g[g.budget == "medium"]
            err = mid[prefix + "MSE"]
            summary[prefix + "risk"] = float(risk)
            summary[prefix + "medium_mse"] = float(err.mean())
            summary[prefix + "medium_mae"] = float(mid[prefix + "MAE"].mean())
            summary[prefix + "medium_worst10"] = float(mid[prefix + "Worst10"].mean())
            summary[prefix + "medium_cvar10"] = float(
                err.nlargest(max(1, int(np.ceil(0.10 * len(mid))))).mean()
            )
        report["stages"][stage] = summary
    report.update(
        same_arch=int(result.same_arch.sum()),
        normalization="Fixed publication NTK-Q denominators",
        meaning="Descriptive comparison, not a claim of bitwise or statistical equivalence",
    )
    result.to_csv(folder / "comparison.csv", index=False)
    (folder / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))
    if not result.same_arch.all():
        return 2
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--stage", choices=["E", "azure", "ufcg"], nargs="+", default=["E", "azure", "ufcg"]
    )
    p.add_argument("--horizon", type=int, choices=[1, 4], nargs="+", default=[1, 4])
    opt = p.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    sys.exit(compare(opt.out, opt.stage, opt.horizon))
