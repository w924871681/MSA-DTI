"""Standalone verifier for the MSA-DTI Section 5.6 / Section S8 multi-metric archive.

Runs with Python standard library + NumPy only (no GPU or external trace download needed):
  1. Verifies SHA-256 checksums of all 40 multi-metric checkpoints (H_out in {3, 12})
     against mm_checkpoints/mm_profiles.json and records/mm_profiles.json.
  2. Verifies SHA256SUMS.txt over every file in this archive.
  3. Recomputes all 360 Bitbrains E multi-metric deployments (Table 6, Table S11, Fig. 10a)
     and all 288 paired single-thread CPU timing runs (Table S12, Fig. 10b) directly from
     the raw per-task JSON records using 4,000 paired whole-VM bootstrap draws (seed 20261123).
  4. Asserts exact numeric agreement with the archived summary JSONs and published tables.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_multimetric as am


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest() -> int:
    manifest = ROOT / "SHA256SUMS.txt"
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        target = ROOT / rel
        assert target.exists(), f"Missing file in manifest: {rel}"
        actual = sha256_file(target)
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
        checked += 1
    return checked


def check_checkpoints() -> int:
    p_rec = json.loads((ROOT / "records" / "mm_profiles.json").read_text(encoding="utf-8"))
    p_ck = json.loads((ROOT / "mm_checkpoints" / "mm_profiles.json").read_text(encoding="utf-8"))
    assert p_rec == p_ck, "records/mm_profiles.json differs from mm_checkpoints/mm_profiles.json"
    count = 0
    for h_out, arch_map in p_rec.items():
        assert len(arch_map) == 20, f"Expected 20 checkpoints for H_out={h_out}, got {len(arch_map)}"
        for arch_id, info in arch_map.items():
            ckpt = ROOT / "mm_checkpoints" / f"H{h_out}" / f"A{arch_id}.pt"
            assert ckpt.exists(), f"Missing checkpoint {ckpt}"
            actual = sha256_file(ckpt)
            assert actual == info["sha256"], f"Checkpoint SHA mismatch {ckpt}"
            count += 1
    assert count == 40
    return count


def assert_close_nested(a, b, tol: float = 1e-12, path: str = "root"):
    assert type(a) is type(b), f"Type mismatch at {path}: {type(a)} vs {type(b)}"
    if isinstance(a, dict):
        assert set(a.keys()) == set(b.keys()), f"Key mismatch at {path}"
        for k in a:
            assert_close_nested(a[k], b[k], tol, f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), f"Len mismatch at {path}"
        for i, (x, y) in enumerate(zip(a, b)):
            assert_close_nested(x, y, tol, f"{path}[{i}]")
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=tol, abs_tol=tol), f"Float mismatch at {path}: {a} vs {b}"
    else:
        assert a == b, f"Value mismatch at {path}: {a} vs {b}"


def main() -> None:
    n_manifest = check_manifest()
    n_ckpts = check_checkpoints()

    eval_recomputed = am.analyze_eval(ROOT / "records" / "mm_bitbrains_e_rows.json")
    eval_archived = json.loads((ROOT / "records" / "mm_bitbrains_e_summary.json").read_text(encoding="utf-8"))
    assert_close_nested(eval_recomputed, eval_archived)

    timing_recomputed = am.analyze_timing(ROOT / "records" / "mm_timing_288_rows.json")
    timing_archived = json.loads((ROOT / "records" / "mm_timing_288_summary.json").read_text(encoding="utf-8"))
    assert_close_nested(timing_recomputed, timing_archived)

    # Spot-check key manuscript values (Table 6, Section 5.6, Table S11, Table S12)
    chk = eval_recomputed["checks"]
    assert chk["msa_compliant_of_360"] == 360
    assert chk["msa_topology_invariant_of_360"] == 360
    assert chk["msa_matches_fullval_of_360"] == 357
    assert chk["msa_matches_fullval_H3_of_180"] == 177
    assert chk["msa_matches_fullval_H12_of_180"] == 180
    assert chk["msa_selected_body_counts"] == {"route_NetRx": 114, "route_NetTx": 59, "route_CPU": 56, "orig": 131}

    med = eval_recomputed["by_budget"]["medium"]
    assert round(med["MSA-DTI (Ours)"]["mse_x1e3"], 3) == 8.467
    assert round(med["Full-Val + SPA"]["mse_x1e3"], 3) == 8.467
    assert round(med["Zero-step-Val + SPA"]["mse_x1e3"], 3) == 21.662
    assert round(med["paired_vs_msa"]["PT-FT"]["mse_reduction_pct"], 2) == 31.06
    assert round(med["paired_vs_msa"]["Full-Val (FT)"]["mse_reduction_pct"], 2) == 19.40
    assert round(med["paired_vs_msa"]["Standalone-Multi"]["mse_reduction_pct"], 2) == 5.51

    ov = timing_recomputed["by_budget"]["overall"]
    assert ov["faster_pairs"] == "288/288"
    assert round(ov["full_tot_s"], 3) == 14.817
    assert round(ov["msa_tot_s"], 3) == 9.381
    assert round(ov["total_saving_pct"], 2) == 36.69
    assert round(ov["select_saving_pct"], 2) == 44.19

    print(
        f"PASS: verified {n_manifest} manifest entries, {n_ckpts}/40 checkpoints, "
        f"360 multi-metric deployments (Table 6 / Table S11 / Fig. 10a), "
        f"and 288 paired CPU timing runs (Table S12 / Fig. 10b)."
    )


if __name__ == "__main__":
    main()
