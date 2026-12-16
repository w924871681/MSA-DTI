"""Prepare an isolated training tree from the exact archived foundation.
Run the inherited baselines and fresh candidate fits with the current two-path selector.
This route never changes the frozen foundation or publication replay inputs.
"""

import argparse, hashlib, shutil, sys, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def patch(path, changes):
    source = path.read_text(encoding="utf8")
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"Unexpected source in {path.name}: {old}")
        source = source.replace(old, new)
    compile(source, str(path), "exec")
    path.write_text(source, encoding="utf8")


def prepare(dst):
    if dst.exists():
        raise FileExistsError("Choose a new training directory")
    if dst.is_relative_to(ROOT):
        raise ValueError("Use an output directory outside the distribution")
    shutil.copytree(ROOT / "foundation", dst)
    code = dst / "code"
    mod = code / "full_retraining"
    shutil.copytree(ROOT / "msa_dti_v13", code / "msa_dti_v13")
    shutil.copy2(ROOT / "verify/current_selector.py", mod / "current_selector.py")
    # Apply the same implementation only to the current method in the training copy.
    patch(mod / "head64.py", [
        ("channel_scale=1.,width=0):", "channel_scale=1.,width=0,compact=False):"),
        ('    f,l,theta=proposal_set(', '    generate=proposal_set\n    if compact:\n        from msa_dti_v13.adaptation import _proposal_set as generate\n    f,l,theta=generate('),
    ])
    patch(mod / "instantiate.py", [
        ("with the original R117 menus", "with compact FullAdaptation and reference controls"),
        ("banks={};diagnostics={}", "banks={};compact_banks={};diagnostics={}"),
        ("            diagnostics[body]=banks[body][-1]", """            diagnostics[body]=banks[body][-1]
            if body in ('orig','low1','low5'):
                compact_banks[body]=h64.geometric_menus(body,hs1,hv1,us,uv,ys64,yv64,ts,tv,pv1,resp,orig,earlier,r.get('j'),r.get('scale',1.),r.get('width',0),compact=True)"""),
        ("            options=[]", "            active=compact_banks if method=='FullAdaptation' else banks\n            options=[]"),
        ("fam,lab,par,sc,_=banks[body]", "fam,lab,par,sc,_=active[body]"),
        ("par=banks[body][2]", "par=active[body][2]"),
    ])
    # Keep the original comparator outcomes as distinct methods. Only replace RGMS.
    patch(
        mod / "select_core.py",
        [
            (
                "from common import *",
                "from common import *\nimport common as env\nfrom current_selector import directional, decide_current",
            ),
            (
                "    rows=[]\n    for budget in BUDGETS:",
                """    probe=directional(c,prefix(stage,c)[0],BANK,env) if c['H']==4 else None
    rows=[]
    for budget in BUDGETS:""",
            ),
            (
                "        rows.append(dict(budget=budget,choices=selected,rgms=detail))",
                """        current=decide_current(c,order,history,cr.HK.index((c['H'],c['K'])),p/'prefix_features.npz',BANK,probe,vals)
        selected['RGMS']=int(current['selected_arch'])
        rows.append(dict(budget=budget,choices=selected,rgms=detail,current=current))""",
            ),
        ],
    )
    # Old display comparisons and legacy timing are not tests of this version.
    # CPU Table 3 has its own entry point. Leave the independent latency stage enabled.
    patch(
        code / "retrain_paper.py",
        [
            (
                "    if a.list_stages:",
                """    plan=[row for row in plan if row[0] not in ('timing','compare_published','figures','review_publication','audit_complete')]
    if a.list_stages:""",
            )
        ],
    )
    patch(
        mod / "aggregate.py",
        [
            (
                "    timing=read(OUT/'timing/summary118.json');write(DATA/'timing_summary.json',timing)",
                "    # Table 3 uses the dedicated CPU protocol.",
            ),
            (
                "orig=r['rgms']['initial_arch'],top=r['rgms']['consensus_arch'],margin=r['rgms']['direct_margin']",
                "selection_mode=r['current']['mode']",
            ),
        ],
    )
    # An execution receipt concerns stage completion only. Never infer equality from exit 0.
    patch(
        mod / "workflow.py",
        [
            (
                "complete = full_workflow and all(name in by_name for name in REPORTS) and 'figures' in by_name",
                "complete = full_workflow and 'aggregate' in by_name and all(r['status']=='PASS' for r in results)",
            ),
            (
                "('COMPLETED_WITH_DIFFERENCES' if differences else 'COMPLETED_PASS')",
                "'EXECUTED_PENDING_COMPARISON'",
            ),
        ],
    )
    files = [p for p in dst.rglob("*") if p.is_file() and p != dst / "SHA256SUMS"]
    (dst / "SHA256SUMS").write_text(
        "".join(
            hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.relative_to(dst).as_posix() + "\n"
            for p in sorted(files)
        ),
        encoding="utf8",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bitbrains", type=Path)
    p.add_argument("--cublas-dir", type=Path)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--response-workers-per-gpu", type=int, choices=[1, 2], default=1)
    opt = p.parse_args()
    if not opt.plan and not (opt.bitbrains and opt.cublas_dir):
        p.error("Supply --bitbrains and --cublas-dir")
    subprocess.run([sys.executable, "-B", ROOT / "audit.py", "check"], cwd=ROOT, check=True)
    dst = opt.out.resolve()
    if not opt.resume:
        prepare(dst)
    else:
        if (
            dst.is_relative_to(ROOT)
            or not (dst / "code/full_retraining/current_selector.py").exists()
        ):
            p.error("No prepared workspace")
        for row in (dst / "SHA256SUMS").read_text(encoding="utf8").splitlines():
            h, k = row.split("  ", 1)
            if hashlib.sha256((dst / k).read_bytes()).hexdigest() != h:
                raise ValueError("Training input changed: " + k)
    cmd = [
        sys.executable,
        "-B",
        "code/retrain_paper.py",
        "--gpus",
        opt.gpus,
        "--bitbrains",
        str((opt.bitbrains or Path("fastStorage.zip")).resolve()),
        "--cublas-dir",
        str((opt.cublas_dir or Path("cublas")).resolve()),
        "--response-workers-per-gpu",
        str(opt.response_workers_per_gpu),
    ]
    if opt.plan:
        cmd += ["--list-stages"]
    if opt.resume:
        cmd += ["--resume"]
    subprocess.run(cmd, cwd=dst, check=True)
    if not opt.plan:
        subprocess.run(
            [sys.executable, "-B", ROOT / "verify/compare_trained.py", dst], cwd=ROOT, check=True
        )


if __name__ == "__main__":
    main()
