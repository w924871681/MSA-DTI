"""Run model selection, adaptation, sealed prediction and comparison in an isolated directory."""

import argparse, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parent


def run(*args, log=None):
    subprocess.run(
        [sys.executable, "-B", *args], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["E", "azure", "ufcg", "all"], default="all")
    p.add_argument("--horizon", type=int, choices=[1, 4])
    p.add_argument("--bitbrains", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "rerun/models")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--live", action="store_true", help="Rebuild one-step features from the prefix")
    p.add_argument(
        "--resume", action="store_true", help="Continue the same experiment after interruption"
    )
    args = p.parse_args()
    if not __debug__ or args.workers < 1:
        p.error("Run without -O and supply a positive worker count")
    stages = ["ufcg", "azure", "E"] if args.stage == "all" else [args.stage]
    if "E" in stages and not args.bitbrains:
        p.error("Bitbrains E requires --bitbrains fastStorage.zip")
    root = args.out.resolve()
    folder = root / "live" if args.live else root
    if any(
        folder.is_relative_to(ROOT / s)
        for s in [
            "foundation",
            "records",
            "inputs",
            "manuscript",
            "runtime",
            "verify",
            "src",
            "msa_dti_v13",
        ]
    ):
        p.error("Choose a separate output folder")
    folder.mkdir(parents=True, exist_ok=True)
    run("audit.py", "check")
    if not (ROOT / "build/publication_data/external_deployments.csv.gz").exists():
        p.error("First run python -B audit.py replay in the replay environment")
    import torch, numpy

    config = dict(
        sha256=hashlib.sha256((ROOT / "SHA256SUMS").read_bytes()).hexdigest(),
        stages=stages,
        horizon=args.horizon,
        live=args.live,
        python=sys.version,
        torch=torch.__version__,
        numpy=numpy.__version__,
    )
    marker = folder / "configuration.json"
    if marker.exists() or any(folder.iterdir()):
        if not (args.resume and marker.exists() and json.loads(marker.read_text()) == config):
            p.error("Use an empty folder or --resume for the same configuration")
    else:
        marker.write_text(json.dumps(config, indent=2), encoding="utf8")
    extra = []
    if args.horizon:
        extra += ["--horizon", str(args.horizon)]
    if args.bitbrains:
        extra += ["--bitbrains", str(args.bitbrains.resolve())]
    if args.live:
        extra += ["--live"]
    if args.resume:
        extra += ["--resume"]

    def worker(i):
        for stage in stages:
            path = folder / f"{stage}_{i}.log"
            with path.open("ab") as fp:
                run(
                    "verify/fit_models.py",
                    "--stage",
                    stage,
                    "--worker",
                    str(i),
                    "--workers",
                    str(args.workers),
                    "--out",
                    str(root),
                    *extra,
                    log=fp,
                )
            print(stage, "completed worker", i, flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(worker, range(args.workers)))
    compare = ["verify/compare.py", "--out", str(folder), "--stage", *stages]
    if args.horizon:
        compare += ["--horizon", str(args.horizon)]
    return subprocess.call([sys.executable, "-B", *compare], cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
