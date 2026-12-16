"""Integrity, publication replay and model checks for MSA-DTI."""

import argparse, hashlib, os, re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"


def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    hashed = {}
    for folder in [ROOT, ROOT / "foundation"]:
        rows = (folder / "SHA256SUMS").read_text(encoding="utf8").splitlines()
        seen = set()
        for row in rows:
            digest, k = row.split("  ", 1)
            p = folder / k
            if Path(k).is_absolute() or ".." in Path(k).parts:
                raise ValueError(k)
            if p not in hashed:
                hashed[p] = hashlib.sha256(p.read_bytes()).hexdigest()
            if k in seen or not p.is_relative_to(folder) or hashed[p] != digest:
                raise ValueError("Integrity error: " + k)
            seen.add(k)
        print("Verified", len(rows), "checksums in", folder.name, flush=True)


def run(*args):
    print("Running", *args, flush=True)
    subprocess.run(
        [sys.executable, "-B", *args],
        cwd=ROOT,
        check=True,
        env=dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1"),
    )


def replay():
    run("reproduce.py")
    run("verify/rows.py")
    run("verify/timing.py")
    run("verify/latency.py")
    (ROOT / "method_figures").mkdir(exist_ok=True)
    run("paper_figures/method_figures.py")
    run("paper_figures/build_fig3.py")
    tables = sorted((BUILD / "tables").glob("*.tex"))
    assert len(tables) == 11
    for p in tables:
        if p.read_text(encoding="utf8") != (ROOT / "manuscript/tables" / p.name).read_text(
            encoding="utf8"
        ):
            raise ValueError("Table display changed: " + p.name)
    print("All 11 generated table files agree with their published text.")


def compile_papers():
    directory = BUILD / "papers"
    shutil.copytree(ROOT / "manuscript", directory, dirs_exist_ok=True)
    for src, dest, count in [
        (BUILD / "figures", "figures", 7),
        (ROOT / "method_figures/figures_pdf", "figures", 3),
        (BUILD / "tables", "tables", 11),
    ]:
        files = list(src.glob("*.tex" if dest == "tables" else "*.pdf"))
        assert len(files) == count, (src, len(files))
        for p in files:
            assert (directory / dest / p.name).exists(), p
            shutil.copy2(p, directory / dest / p.name)
    for name in ["main", "supplementary"]:
        for i in range(3):
            with (directory / f"{name}-{i + 1}.txt").open("wb") as fp:
                subprocess.run(
                    ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", name + ".tex"],
                    cwd=directory,
                    stdout=fp,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        lines = (directory / (name + ".log")).read_text(errors="replace")
        if re.search(r"^!|undefined|Overfull \\[hv]box", lines, re.I | re.M):
            raise ValueError("Review " + name + ".log")
        print("Compiled", directory / (name + ".pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "replay", "methods", "papers", "all"])
    args = parser.parse_args()
    check()
    if args.mode in ["replay", "all"]:
        replay()
    if args.mode in ["methods", "all"]:
        run("verify/fixed_selection.py")
        run("verify/test_selection_exact.py")
        run("verify/test_probe_exact.py", "--all")
    if args.mode in ["papers", "all"]:
        compile_papers()
