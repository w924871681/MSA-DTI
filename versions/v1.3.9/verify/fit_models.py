"""CPU evaluation from verified source checkpoints. Keep separate from publication replay."""

import argparse, csv, gzip, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "foundation"
sys.path.insert(0, str(ROOT / "src"))
import run as model
from run import co, a, ci, torch, np
from msa_dti_native.features import causal_features

sys.path.append(str(BASE / "code"))
import inputs as carriers
from fixed_selection import frozen_choices


def tasks(stage):
    if stage != "ufcg":
        return carriers.cases(stage)
    with (BASE / "code/protocol/ufcg_cases.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [c for c in csv.DictReader(f) if c["eligible"].lower() == "true"]
    for c in rows:
        for k in ("H", "K", "T", "B", "seed"):
            c[k] = int(c[k])
    return rows


def payload(stage, c, raw, prefix):
    part = "prefix" if prefix else "future"
    if stage == "ufcg":
        base = BASE / "evidence/recovered/R119"
        f = (base / c[part + "_path"]).resolve()
        assert f.is_relative_to(base.resolve())
        data = f.read_bytes()
    else:
        data = carriers.carrier(stage, c, raw, prefix=prefix, allow_future=not prefix)
    assert a.digest(data) == c[part + "_hash"]
    return data


def fit(c, i, pre, stage):
    net = model.source(c, i)
    us, uv = ci.prefix_levels(stage, pre)
    with model.ctx(i):
        _, body, _ = a.early_stop_base02(
            net,
            co.cpu_state(net),
            torch.from_numpy(pre["Xs"]),
            torch.from_numpy(pre["ys"]),
            torch.from_numpy(pre["Xv"]),
            pre["yv"],
            seed=c["seed"],
        )
        result = a.adapt_model_spa(
            net,
            co.rt.ARCH[i].family,
            body,
            pre["Xs"],
            pre["ys"],
            pre["Xv"],
            pre["yv"],
            device=co.DEV,
            us_np=us,
            uv_np=uv,
        )
    assert result["topology_invariant"]
    return result["deployed_state_dict"]


def execute(stage, c, raw, choices, folder, live):
    folder.mkdir(parents=True, exist_ok=True)
    prefix = folder / "prefix.bin"
    prefix.write_bytes(payload(stage, c, raw, True))
    pre = a.prefix_selection(c, prefix, model.norm)
    if c["H"] == 4:
        decision = model.ufcg(c, pre)
        picks = {b: int(x["selected_arch"]) for b, x in decision["actions"].items()}
        mode = "directional probe and validation"
    elif live:
        samp = a.read(BASE / "code/protocol/representative_inputs.json")["records"][
            stage + "/" + c["slug"]
        ]
        assert samp["n_full"] == len(pre["yv"])
        assert samp["input_prefix_sha256"] in (None, c["prefix_hash"])
        sample = dict(c, indices=samp["indices"], beta=samp["beta"])
        decision = {b: model.single(sample, pre, b) for b in model.tiers}
        picks = {b: decision[b][0] for b in model.tiers}
        mode = "recomputed response CPU stream"
    else:
        picks = {b: choices[c["slug"], b] for b in model.tiers}
        decision = {}
        mode = (
            "recorded UFCG one-step choice"
            if stage == "ufcg"
            else "frozen responses and live selection"
        )
    for b, i in picks.items():
        assert i in [model.bank[j] for j in model.feasible(c, b)]
    weights = {}
    for i in sorted(set(picks.values())):
        state = fit(c, i, pre, stage)
        file = folder / f"A{i}.pt"
        torch.save(state, file)
        weights[str(i)] = {"file": model.digest(file), "tensors": a.tensor_state_sha(state)}
    seal = folder / "sealed.json"
    co.write(
        seal,
        dict(
            stage=stage,
            slug=c["slug"],
            prefix=c["prefix_hash"],
            mode=mode,
            picks=picks,
            weights=weights,
            decision=decision,
        ),
    )
    stamp = model.digest(seal)
    # Only now read this task's held-out windows. No reference errors enter the fit.
    data = payload(stage, c, raw, False)
    y, valid = carriers.truth(c, data, allow_future=True)
    rows = np.frombuffer(data, dtype=carriers.DTYPE)
    features = causal_features(rows["timestamp"], rows["raw"], model.norm)
    origins = np.arange(c["T"], c["T"] + c["B"])[valid]
    x = np.stack([features[o - 95 : o + 1] for o in origins]).astype(np.float32)
    predictions = {"truth": y}
    results = {}
    for i in sorted(set(picks.values())):
        file = folder / f"A{i}.pt"
        assert model.digest(file) == weights[str(i)]["file"]
        state = torch.load(file, map_location="cpu", weights_only=True)
        assert a.tensor_state_sha(state) == weights[str(i)]["tensors"]
        pred = co.infer(co.rt.build(i, c["H"], state, c["seed"]), x, i)
        predictions[f"A{i}"] = pred
        results[i] = carriers.metrics(pred, y)
    assert stamp == model.digest(seal)
    np.savez_compressed(folder / "predictions.npz", **predictions)
    co.write(
        folder / "scores.json",
        dict(
            seal=stamp,
            future=c["future_hash"],
            n=len(y),
            predictions=model.digest(folder / "predictions.npz"),
            scores={b: results[i] for b, i in picks.items()},
        ),
    )


def run_worker(args):
    stage = args.stage
    out = args.out
    chosen = {}
    if args.horizon != 4 and not args.live:
        if stage == "ufcg":
            with gzip.open(ROOT / "records/external_deployments.csv.gz", "rt") as f:
                chosen = {
                    (x["slug"], x["budget"]): int(float(x["arch_RGMS"]))
                    for x in csv.DictReader(f)
                    if x["H"] == "1"
                }
        else:
            chosen = frozen_choices()[0]
    cases = sorted(
        (c for c in tasks(stage) if c["H"] in ([args.horizon] if args.horizon else [1, 4])),
        key=lambda c: (-c["H"], c["slug"]),
    )
    for c in cases[args.worker :: args.workers]:
        target = out / stage / c["slug"]
        if args.resume and (target / "scores.json").is_file():
            continue
        execute(stage, c, args.bitbrains, chosen, target, args.live)
        print(stage, c["slug"], flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["E", "azure", "ufcg"], required=True)
    p.add_argument("--horizon", type=int, choices=(1, 4))
    p.add_argument("--bitbrains", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--live",
        action="store_true",
        help="Recompute one-step response features instead of using the publication stream",
    )
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.stage == "E" and not args.bitbrains:
        p.error("Supply the provider's --bitbrains fastStorage.zip")
    assert 0 <= args.worker < args.workers
    if args.live:
        args.out = args.out / "live"
    run_worker(args)


if __name__ == "__main__":
    main()
