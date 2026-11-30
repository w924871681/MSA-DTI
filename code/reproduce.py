"""Verify the frozen results and reproduce the final publication assets."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIGURES = ROOT / "work" / "paper" / "figures"


def run(path, *args, python=sys.executable):
    subprocess.run(
        [str(python), "-B", str(ROOT / path), *map(str, args)],
        cwd=ROOT, check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "figures", "verify-figures", "all"))
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--figure-python", type=Path, default=Path(sys.executable),
                        help="Python executable containing the pinned paper_figures dependencies")
    parser.add_argument("--strict-final-three", action="store_true",
                        help="Require byte equality for Figures 5, 9, and 10")
    parser.add_argument("--strict-verification", action="store_true",
                        help="Require all three verification tiers, including live PyTorch SPA")
    parser.add_argument("--verification-json", type=Path,
                        help="Write tier statuses to this JSON file")
    parser.add_argument("--verification-device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Device for the live SPA verification tier")
    args = parser.parse_args()
    figures = args.figures_dir.resolve()

    if args.command in ("verify", "all"):
        flags = ["--strict"] if args.strict_verification else []
        if args.verification_device != "auto":
            flags += ["--device", args.verification_device]
        if args.verification_json:
            flags += ["--json", str(args.verification_json.resolve())]
        run("code/verification/verify_results.py", *flags)
        run("diagnostics/reproduce.py")
        run("code/screening.py")
        if args.command == "verify":
            run("code/verification/verify_publication.py")
    if args.command in ("figures", "all"):
        figures.mkdir(parents=True, exist_ok=True)
        run("paper_figures/render_figures.py", figures, python=args.figure_python)
        run("code/plotting/generate_paper_assets.py", "--tables-only")
        run("code/verification/verify_publication.py", "--export")
    if args.command in ("verify-figures", "all"):
        run("paper_figures/verify_inputs.py", ROOT, python=args.figure_python)
        flags = ["--strict-final-three"] if args.strict_final_three else []
        run("paper_figures/verify_figures.py", figures, *flags, python=args.figure_python)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

