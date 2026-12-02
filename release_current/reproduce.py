"""Public current-result replay; --historical selects frozen scientific checks.

No command here runs source training.  Current replay starts only after the
complete adopted baseline manifest has been verified, and never falls back.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from compare_current import compare_replay, read_json, require, validate_baseline, write_report


def historical_checks(root, output, strict, device):
    """Run only historical checks independent of the package's revised paper."""
    for folder in ("code", "diagnostics", "evidence", "original_evidence",
                   "manuscript", "paper_figures", "results"):
        require(not output.is_relative_to((root / folder).resolve()),
                "Historical check outputs must not modify source/evidence/publication directories")
    require(not output.exists(), "Use a new, nonexistent historical-check output directory")
    output.mkdir(parents=True)
    tiers = ["code/verification/verify_results.py", "--device", device,
             "--json", str(output / "verification_tiers.json")]
    if strict:
        tiers.append("--strict")
    commands = [
        ("frozen_integrity", ["code/verification/verify_release.py", "--frozen-only"]),
        ("algorithm_regressions", tiers),
        ("supplementary_diagnostics", ["diagnostics/reproduce.py", "--output", str(output / "diagnostics.json")]),
        ("screening_panels", ["code/screening.py", "--output", str(output / "screening")]),
    ]
    report = {"status": "HISTORICAL_REGRESSION_RUNNING", "checks": [],
              "scope": "Unchanged frozen inputs, algorithm fixtures, diagnostics and screening only",
              "manuscript_mapping_checked": False, "historical_figures_rendered": False,
              "current_baseline_checked": False, "source_retraining_performed": False}
    print("EXPLICIT_HISTORICAL_REGRESSION: no current manuscript mapping or historical full-package replay", flush=True)
    for name, arguments in commands:
        command = [sys.executable, "-B", str(root / arguments[0]), *arguments[1:]]
        code = subprocess.run(command, cwd=root, check=False).returncode
        report["checks"].append({"name": name, "returncode": code, "command": command})
        if code:
            report["status"] = "HISTORICAL_REGRESSION_FAILED"
            write_report(report, output / "historical_checks.json", root / "results/current")
            return code
    tier_status = read_json(output / "verification_tiers.json")["overall"]
    require(tier_status in ("PASS", "PARTIAL"), "Unexpected historical verification status")
    report["status"] = "HISTORICAL_REGRESSION_PASS" if tier_status == "PASS" else "HISTORICAL_REGRESSION_PARTIAL"
    report["algorithm_tier_status"] = tier_status
    write_report(report, output / "historical_checks.json", root / "results/current")
    return 0 if tier_status == "PASS" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "figures", "verify-figures", "all"), default="all", nargs="?")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--figure-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--historical", action="store_true", help="verify only: frozen scientific regressions, without manuscript/figure mapping")
    parser.add_argument("--strict-verification", action="store_true", help="Historical mode only")
    parser.add_argument("--verification-device", choices=("auto", "cpu", "cuda"), default="cpu", help="Historical mode only")
    args = parser.parse_args()
    root = args.root.resolve()
    baseline = (args.baseline or root / "results/current").resolve()
    output = (args.output_dir or root / "work/current_replay").resolve()
    try:
        if args.historical:
            require(args.baseline is None, "Historical replay cannot accept a current baseline")
            require(args.command == "verify",
                    "--historical supports verify only. Full historical figures/all require the separately archived original package.")
            historical_output = (args.output_dir or root / "work/historical_checks").resolve()
            return historical_checks(root, historical_output, args.strict_verification, args.verification_device)
        require(not args.strict_verification, "--strict-verification is a historical live-fixture option")
        _, integrity = validate_baseline(baseline)
        if args.command == "verify":
            print(json.dumps(integrity, ensure_ascii=False))
            print("Scope: current baseline integrity and original receipt consistency; no independent rerun claimed.")
            return 0
        require(not output.is_relative_to(baseline) and not baseline.is_relative_to(output),
                "Current replay output and adopted baseline must be disjoint")
        if args.command != "verify-figures":
            require(not output.exists(), "Use a new, nonexistent replay output directory")
            renderer = Path(__file__).resolve().with_name("render_current.py")
            require(renderer.is_file(), "Current renderer is unavailable; historical fallback is forbidden")
            result = subprocess.run([str(args.figure_python), "-B", str(renderer), "--root", str(root),
                                     "--data-dir", str(baseline / "data"), "--output-dir", str(output)],
                                    cwd=root, check=False)
            require(result.returncode == 0, "Current rendering failed; preserving outputs for inspection")
        report, code = compare_replay(baseline, output)
        report["render_execution"] = "existing_output_verification" if args.command == "verify-figures" else "current_renderer_completed"
        report_path = None if args.command == "verify-figures" else output / "audit/current_replay_comparison.json"
        write_report(report, report_path, baseline)
        return code
    except Exception as exc:
        print(json.dumps({"status": "CURRENT_REPLAY_FAILED_CLOSED", "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
