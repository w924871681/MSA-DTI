"""Recompute A-group validation losses from the bundled real VM prefixes and source weights."""
import argparse
import csv
import json
import os
import platform
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.pop("MSADTI_OUTPUT", None)

from msa_dti.io import read, sha, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="All 80 tasks and 66 architectures")
    group.add_argument("--case", nargs="+", help="One or more case slugs from inputs/tasks.json")
    parser.add_argument("--arch", nargs="+", type=int, help="Architecture indices for a case subset")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file, not an existing path")
    args = parser.parse_args()
    tasks = read(INPUTS / "tasks.json")
    by_slug = {c["slug"]: c for c in tasks}
    if args.all:
        if args.arch:
            parser.error("--all includes every architecture")
        wanted, indices = tasks, list(range(66))
    else:
        if not args.arch or len(set(args.case)) != len(args.case) or not set(args.case) <= by_slug.keys():
            parser.error("Use unique known task slugs with --arch")
        if len(set(args.arch)) != len(args.arch) or any(not 0 <= i < 66 for i in args.arch):
            parser.error("Use unique architecture indices in 0..65")
        wanted, indices = [by_slug[s] for s in args.case], args.arch
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a fresh output file")
    import numpy as np
    import torch
    from configs.main_cfg import CFG
    from core.methods.ours.stage2_runtime import candidate_backend_context, configure_stage2_runtime
    from core.space import build_model, enumerate_A_base
    from msa_dti.features import array_sha256
    from msa_dti.prefix import prefix_selection
    from msa_dti.randomness import seed_all

    if not torch.cuda.is_available():
        raise RuntimeError("The recorded GPU protocol requires CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    configure_stage2_runtime(device, "gru-native")
    archs = enumerate_A_base(CFG.arch)
    if len(archs) != 66:
        raise RuntimeError("The source architecture space changed")
    hashes = read(INPUTS / "sha256.json")

    def checked(name):
        path = INPUTS / name
        if sha(path) != hashes[name]:
            raise ValueError(f"Input digest mismatch: {name}")
        return path

    checked("tasks.json")
    norm = read(checked("normalization.json"))
    states = {}
    for h in sorted({c["H"] for c in wanted}):
        for i in indices:
            name = f"checkpoints/H{h}/A{i}.pt"
            states[i, h] = torch.load(checked(name), map_location="cpu", weights_only=True)["state_dict"]

    rows = []
    for n, case in enumerate(wanted, 1):
        slug, h, seed = case["slug"], case["H"], case["seed"]
        data = prefix_selection(case, checked(f"prefixes/{slug}.bin"), norm)
        xs, ys = (torch.from_numpy(data[key]).to(device).contiguous() for key in ("Xs", "ys"))
        xv = torch.from_numpy(data["Xv"]).to(device).contiguous()
        for i in indices:
            # runtime.build seeds model construction; diagnostic adaptation resets
            # the same case seed before training, including for dropout layers.
            seed_all(seed, device)
            model = build_model(archs[i], input_dim=25, H=h, L=96, device=str(device))
            model.load_state_dict(states[i, h], strict=True)
            seed_all(seed, device)
            with candidate_backend_context(archs[i], device, "gru-native"):
                opt = torch.optim.SGD(model.parameters(), lr=0.01)
                for _ in range(50):
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    loss = ((model(xs) - ys) ** 2).mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite training loss for {slug} A{i}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                model.eval()
                with torch.no_grad():
                    prediction = model(xv).detach().cpu().numpy()
            losses = np.square(prediction.astype(np.float64) - data["yv"].astype(np.float64)).mean(1)
            if not np.isfinite(losses).all() or not losses.mean() > 0:
                raise FloatingPointError(f"Invalid validation MSE for {slug} A{i}")
            state_hash = digest({k: array_sha256(v.detach().cpu().numpy()) for k, v in model.state_dict().items()})
            rows.append({"slug": slug, "VM": case["VM"], "architecture": i, "H": h, "K": case["K"],
                         "updates": 50, "validation_windows": len(losses), "validation_mse": float(losses.mean()),
                         "adapted_tensor_sha256": state_hash})
        print(f"{n}/{len(wanted)} {slug}: {len(indices)} configurations", flush=True)

    # Archived results are loaded only after the recomputed scores and state
    # fingerprints already exist, strictly for replay verification.
    with (ROOT / "expected/replay.csv").open(encoding="utf-8", newline="") as f:
        expected = {(r["slug"], int(r["architecture"])): r for r in csv.DictReader(f)}
    for row in rows:
        ref = expected[row["slug"], row["architecture"]]
        row["matches_archived_mse"] = row["validation_mse"] == float(ref["validation_mse"])
        row["matches_archived_adapted_tensors"] = row["adapted_tensor_sha256"] == ref["adapted_tensor_sha256"]
    passed = all(r["matches_archived_mse"] and r["matches_archived_adapted_tensors"] for r in rows)
    receipt = {"status": "PASS" if passed else "MISMATCH", "cases": len(wanted),
               "architectures_per_case": len(indices), "total_comparisons": len(rows),
               "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                               "cuda": torch.version.cuda, "numpy": np.__version__,
                               "device": torch.cuda.get_device_name(0)}, "results": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(receipt["status"], output, flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
