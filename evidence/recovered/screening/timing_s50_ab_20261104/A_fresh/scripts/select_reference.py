"""Select the Stage A comparator from the bundled validation MSE table (stdlib only)."""
import argparse
import csv
import hashlib
import io
import json
import math
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def calculate(protocol_path, scores_path):
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    vms = protocol["vm_ids"]
    arch_ids = protocol["architecture_ids"]
    horizons = protocol["horizons"]
    settings = list(product(horizons, protocol["support_windows"]))
    scores = {}
    profiles = {}
    windows = {}
    with scores_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            arch, h, k = (int(row[key]) for key in ("arch_id", "horizon", "support"))
            vm = row["vm"]
            key = vm, h, k, arch
            loss = float(row["validation_mse"])
            if key in scores or not math.isfinite(loss) or loss < 0:
                raise ValueError(f"Duplicate or invalid validation score: {key}")
            scores[key] = loss
            profile = int(row["params"]), int(row["operations"]), row["source_sha256"]
            if min(profile[:2]) <= 0 or profiles.setdefault((arch, h), profile) != profile:
                raise ValueError(f"Inconsistent resource profile or source initialization: A{arch}/H{h}")
            count = int(row["n_validation"])
            if count <= 0 or windows.setdefault((vm, h, k), count) != count:
                raise ValueError(f"Inconsistent count of scored windows: {key}")
    expected = set(product(vms, horizons, protocol["support_windows"], arch_ids))
    if scores.keys() != expected:
        raise ValueError(f"Incomplete or unexpected matrix: missing {len(expected-scores.keys())}, extra {len(scores.keys()-expected)}")

    budgets = protocol["budgets"]
    by_vm, ranking = [], []
    for arch in arch_ids:
        vm_means = []
        for vm in vms:
            mean = math.fsum(scores[vm, h, k, arch] for h, k in settings) / len(settings)
            by_vm.append({"arch_id": arch, "vm": vm, "mean_validation_mse": mean})
            vm_means.append(mean)
        row = {"arch_id": arch, "token": f"S50_A{arch}",
               "mean_validation_mse": math.fsum(vm_means) / len(vms),
               "max_parameters": max(profiles[arch, h][0] for h in horizons),
               "max_operations": max(profiles[arch, h][1] for h in horizons)}
        for name, cap in budgets.items():
            row[name] = int(row["max_parameters"] <= cap["parameter_cap"] and
                            row["max_operations"] <= cap["operation_cap"])
        row["joint"] = int(all(row[name] for name in budgets))
        ranking.append(row)
    ranking.sort(key=lambda r: (r["mean_validation_mse"], r["max_parameters"],
                                r["max_operations"], r["arch_id"]))
    for rank, row in enumerate(ranking, 1):
        row["rank_all"] = rank

    subsets = {"all": ranking}
    for name in [*budgets, "joint"]:
        subsets[name] = [r for r in ranking if r[name]]
        if not subsets[name]:
            raise ValueError(f"No jointly feasible comparator for {name}")
    winner = subsets["joint"][0]
    arch = winner["arch_id"]
    specs_path = ROOT / "inputs/architecture_space.json"
    specs = {s["arch_id"]: s for s in json.loads(specs_path.read_text(encoding="utf-8"))}
    if set(specs) != set(arch_ids):
        raise ValueError("Architecture definitions differ from the protocol")
    checkpoints = {}
    for h in horizons:
        path = ROOT / "native_replay" / "inputs" / "checkpoints" / f"H{h}" / f"A{arch}.pt"
        if sha256(path) != profiles[arch, h][2]:
            raise ValueError(f"Stage B source checkpoint mismatch at H={h}")
        checkpoints[f"H{h}"] = {"parameters": profiles[arch, h][0], "operations": profiles[arch, h][1],
                                 "path": path.relative_to(ROOT).as_posix(), "sha256": profiles[arch, h][2]}
    summary = {
        "stage": "A", "selection_role": "screening comparator for Stage B",
        "source_initialization_token": winner["token"], "architecture_index": arch,
        "architecture_spec": specs[arch],
        "balanced_validation_mse": winner["mean_validation_mse"],
        "vm_count": len(vms), "task_count": len(windows), "scores": len(scores),
        "ranking_by_scope": {
            name: {"eligible_architectures": len(rows), "best": rows[0]["token"],
                   "mse": rows[0]["mean_validation_mse"]}
            for name, rows in subsets.items()
        },
        "source_checkpoints": checkpoints,
        "input_sha256": {"protocol": sha256(protocol_path), "scores": sha256(scores_path),
                         "architecture_definitions": sha256(specs_path)},
        "scope": "Validation on reused historical A VMs. No Stage B/C/D/E outcome is inferred.",
    }
    files = {"ranking.csv": csv_bytes(ranking), "per_vm_mse.csv": csv_bytes(by_vm),
             "stage_a_reference.json": (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8")}
    return summary, files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "protocol.json")
    parser.add_argument("--scores", type=Path, default=ROOT / "inputs/validation_mse.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    result, files = calculate(args.protocol, args.scores)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (args.output / name).write_bytes(content)
    print(f"{result['source_initialization_token']}  MSE={result['balanced_validation_mse']:.15g}")
