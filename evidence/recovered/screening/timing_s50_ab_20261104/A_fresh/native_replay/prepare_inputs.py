"""Rebuild this portable bundle from the local full MSA-DTI reproduction tree."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def copy(src, dest, expected=None):
    if expected is not None and sha(src) != expected:
        raise ValueError(f"Input digest differs: {src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--historical-project", required=True, type=Path)
    cli.add_argument("--dest", required=True, type=Path)
    args = cli.parse_args()
    project, dest = args.historical_project.resolve(), args.dest.resolve()
    dst = dest / "inputs"
    if dst.exists() or (dest / "src").exists():
        raise ValueError("The destination must not already contain inputs or src")
    dst.mkdir(parents=True)
    src = project / "src"
    native_sources = ["configs/__init__.py", "configs/main_cfg.py", "core/__init__.py",
                      "core/methods/__init__.py", "core/methods/ours/__init__.py",
                      "core/methods/ours/stage2_runtime.py", "msa_dti/__init__.py",
                      "msa_dti/io.py", "msa_dti/features.py", "msa_dti/prefix.py",
                      "msa_dti/randomness.py"]
    native_sources.extend(f"core/space/{p.name}" for p in sorted((src / "core/space").glob("*.py")))
    for name in native_sources:
        copy(src / name, dest / "src" / name)
    copy(project / "data/bitbrains/data/source_normalization.json", dst / "normalization.json")
    roles = read(project / "paper/data/data_roles.json")
    cases = read(project / "protocol/development_prefix_tasks.json")["cases"]
    if (len(cases) != 80 or len(roles["development"]) != 20
            or {c["VM"] for c in cases} != set(roles["development"])
            or set(roles["source"]) & set(roles["development"])):
        raise ValueError("Unexpected source and Group A roles")
    results = project / "results"
    hashes = {}
    for horizon in (1, 4):
        states = read(results / f"source_assets/c1_H{horizon}.json")["states"]
        if set(states) != {str(i) for i in range(66)}:
            raise ValueError("Incomplete bank")
        for idx in range(66):
            name = f"checkpoints/H{horizon}/A{idx}.pt"
            digest = states[str(idx)]["sha256"]
            copy(results / f"source_assets/c1/H{horizon}/A{idx}.pt", dst / name, digest)
            hashes[name] = digest
    expected_dir = dest / "expected"
    expected_dir.mkdir(exist_ok=True)
    with (expected_dir / "replay.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["slug", "architecture", "validation_mse", "adapted_tensor_sha256"]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for c in cases:
            slug = c["slug"]
            folder = results / "diagnostics/screen" / slug
            upstream = read(folder / "adaptation.json")
            rows = read(folder / "candidates.json")
            if (upstream["status"] != "PASS" or sha(folder / "candidates.json") != upstream["files"]["candidates.json"]
                    or rows["case"] != c or rows["future_access"] or c["role"] != "development"):
                raise ValueError(f"Inconsistent record for {slug}")
            name = f"prefixes/{slug}.bin"
            prefix = project / "data/prefix" / slug / "prefix.bin"
            copy(prefix, dst / name)
            hashes[name] = sha(prefix)
            subset = [r for r in rows["rows"] if r["token"] != "PT_A57_ref"]
            if {r["token"] for r in subset} != {f"C1_A{i}" for i in range(66)} or len(subset) != 66:
                raise ValueError(f"Unexpected candidate identities for {slug}")
            for r in subset:
                idx = r["arch_index"]
                if r["steps"] != 50 or r["source_sha256"] != hashes[f"checkpoints/H{c['H']}/A{idx}.pt"]:
                    raise ValueError(f"Unmatched source initialization for {slug} A{idx}")
                writer.writerow(dict(slug=slug, architecture=idx, validation_mse=r["validation_mean"],
                                     adapted_tensor_sha256=r["tensor_sha256"]))
    write(dst / "tasks.json", cases)
    for name in ("tasks.json", "normalization.json"):
        hashes[name] = sha(dst / name)
    write(dst / "sha256.json", hashes)


if __name__ == "__main__":
    main()
