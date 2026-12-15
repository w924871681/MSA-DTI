"""Recompute Full-Val on the same CPU stream for selected four-step tasks.
Uses sealed prefixes only. No future observations or prediction errors are accessed.
"""

from pathlib import Path
import argparse, sys

ROOT = Path(__file__).resolve().parents[1]
from fit_models import tasks, model, a, co


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=["E", "azure", "ufcg"], required=True)
    p.add_argument(
        "--slug",
        nargs="+",
        help="Optional task IDs, default all four-step tasks of the named cohort",
    )
    args = p.parse_args()
    rows = [
        c
        for c in tasks(args.stage)
        if c["H"] == 4 and (args.slug is None or c["slug"] in args.slug)
    ]
    if not rows or (args.slug and len(rows) != len(set(args.slug))):
        p.error("Unknown or non-four-step slug")
    records = []
    for c in rows:
        path = args.out / args.stage / c["slug"]
        receipt = a.read(path / "sealed.json")
        prefix = path / "prefix.bin"
        assert model.digest(prefix) == receipt["prefix"] == c["prefix_hash"]
        assert receipt["slug"] == c["slug"] and receipt["stage"] == args.stage
        pre = a.prefix_selection(c, prefix, model.norm)
        losses = {i: model.ft(c, i, pre) for i in model.bank}
        for tier in model.tiers:
            ids = [model.bank[j] for j in model.feasible(c, tier)]
            winner = min(ids, key=losses.get)
            actions = receipt["decision"]["actions"][tier]
            shortlist = actions["shortlist_archs"]
            record = dict(
                slug=c["slug"],
                budget=tier,
                full=winner,
                shortlisted=actions["selected_arch"],
                nominated=shortlist,
                agreement=winner == actions["selected_arch"],
                max_validation_delta=max(
                    abs(losses[i] - actions["verified_val_mse"][str(i)]) for i in shortlist
                ),
                validation_mse={i: losses[i] for i in ids},
            )
            records.append(record)
            print(
                c["slug"],
                tier,
                record["shortlisted"],
                winner,
                record["max_validation_delta"],
                flush=True,
            )
        co.write(path / "fullval_check.json", records[-3:])
    sys.exit(0 if all(x["agreement"] for x in records) else 2)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
