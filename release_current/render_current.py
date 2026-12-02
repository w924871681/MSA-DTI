"""Regenerate current-baseline figures/tables without training or frozen-result edits.

This adapter uses the existing publication functions in the public package. All
working copies, derived plotting CSVs, figures and tables stay in a new output
directory. It never imports full_retraining/common.py or model runtimes.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import csv
import hashlib
import importlib.util
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

sys.dont_write_bytecode = True

DATA_FILES = (
    "primary_baselines.csv", "same_bank_control.csv", "primary_task_scores.csv",
    "unified_benchmark_summary.csv", "coupling_matrix_risk.csv",
    "pairwise_comparisons.csv", "deployment_events_720.csv.gz",
    "timing_summary.json", "external_prospective_summary.csv",
    "external_deployments.csv.gz", "selection_decisions.csv.gz",
    "budget_resource_profiles.json", "sensitivity_summary.json",
)
EXTRA_FILES = (
    "screening/B_bank.json", "screening/comparison.json",
    "latency/latency.csv", "latency/hardware.json", "metadata/architecture_keys.json",
)
FIGURES = (
    "fig5_overall_comparison.pdf", "fig6_paired_reliability.pdf",
    "fig7_robustness_forest.pdf", "fig8_budget_feasibility.pdf",
    "fig9_ablation_coupling.pdf", "fig10_external_adaptation.pdf", "figS3.pdf",
)
TABLES = (
    "table1_setup.tex", "table2_baselines.tex", "table4_feasibility_cost.tex",
    "table5_ablation.tex", "table6_external.tex",
    "art_table_supp_3budgets_bitbrains.tex", "art_table_supp_3budgets_azure.tex",
    "art_table_supp_ablation_azure.tex", "art_table_supp_hist_sensitivity.tex",
    "art_table_supp_single_cap.tex", "art_table_supp_routing_fidelity.tex",
    "sup_bank.tex", "sup_b_subsets_text.tex", "art_table_supp_7x6_coupling.tex",
    "art_table_supp_ufcg_selectors.tex", "sup_hardware_text.tex",
)
SOURCE_FILES = (
    "paper_figures/src/manuscript/extract_values.py",
    "paper_figures/src/manuscript/collect_adaptation_pairs.py",
    "paper_figures/src/manuscript/plot_figures.py",
    "paper_figures/src/manuscript/plot_adaptation_pairs.py",
    "paper_figures/src/bitbrains/plot_bitbrains.py", "src/plot_fig6_readability.py",
    "code/plotting/generate_paper_assets.py", "code/full_retraining/supp_tables.py",
    "code/full_retraining/screen_tables.py", "code/full_retraining/coupling_tables.py",
    "code/full_retraining/latency_style.py", "code/full_retraining/latency_figure.py",
    "code/protocol/B/cases.json",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    def convert(obj):
        if hasattr(obj, "tolist"):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(type(obj).__name__)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=convert), encoding="utf-8")


def validate_inputs(root, data, *, validation_only=False):
    baseline = data.parent
    if data.name != "data":
        raise ValueError("Use CURRENT/data; the current baseline has a fixed portable layout")
    manifest_path = baseline / "BASELINE_MANIFEST.json"
    manifest = read(manifest_path)
    if manifest.get("schema_version") != 1 or manifest.get("release") != "v1.1":
        raise ValueError("Unsupported baseline manifest schema/release")
    if not validation_only and (manifest.get("status") != "ADOPTED"
                                or manifest.get("execution_complete") is not True):
        raise ValueError("Formal current replay requires an ADOPTED completed baseline")
    if not manifest.get("baseline_id") or not manifest.get("source_run_id"):
        raise ValueError("Missing baseline/run provenance")
    listed = manifest["files"]
    indexed = {row["path"]: row for row in listed}
    if len(indexed) != len(listed):
        raise ValueError("Duplicate baseline manifest paths")
    selected = []
    for relative in [*("data/" + name for name in DATA_FILES), *EXTRA_FILES]:
        row = indexed[relative]
        path = (baseline / relative).resolve()
        if not path.is_relative_to(baseline) or not path.is_file():
            raise ValueError("Missing or escaped baseline file: " + relative)
        actual = dict(path=relative, size=path.stat().st_size, sha256=sha(path))
        if actual["size"] != row["size"] or actual["sha256"] != row["sha256"]:
            raise ValueError("Baseline bytes differ: " + relative)
        selected.append(actual)
    sources = []
    paths = [root / name for name in SOURCE_FILES]
    for folder in ("paper_figures/fonts/liberation", "paper_figures/src/bitbrains/fonts",
                   "code/plotting/fonts"):
        fonts = sorted((root / folder).glob("*.ttf"))
        if not fonts:
            raise ValueError("Required publication fonts absent: " + folder)
        paths.extend(fonts)
    for path in paths:
        if not path.is_file():
            raise ValueError("Missing public plotting source: " + str(path))
        sources.append(dict(path=path.relative_to(root).as_posix(), size=path.stat().st_size,
                            sha256=sha(path)))
    return dict(baseline_id=manifest["baseline_id"], source_run_id=manifest["source_run_id"],
                baseline_status=manifest["status"], manifest_sha256=sha(manifest_path),
                source_status=manifest.get("source_status"), inputs=selected, sources=sources,
                adapter_sha256=sha(Path(__file__)), validation_only=validation_only)


def protect_writes(output):
    """Fail any Python-observed filesystem write outside this new output tree."""
    def check(path):
        if isinstance(path, int):
            return
        if not Path(os.fsdecode(path)).resolve().is_relative_to(output):
            raise PermissionError("Replay writes are confined to --output-dir: " + os.fsdecode(path))

    def audit(event, args):
        if event == "open":
            name, mode, flags = args
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+"))
            writing |= isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writing:
                check(name)
        elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.utime"):
            check(args[0])
        elif event in ("os.rename", "os.link", "os.symlink"):
            check(args[0]); check(args[1])
    sys.addaudithook(audit)


@contextmanager
def temporary_modules(values):
    prior = {name: sys.modules.get(name) for name in values}
    sys.modules.update(values)
    try:
        yield
    finally:
        for name, value in prior.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def load(name, path, aliases=None):
    prior_path = sys.path[:]
    sys.path.insert(0, str(path.parent))
    try:
        with temporary_modules(aliases or {}):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            return module
    finally:
        sys.path[:] = prior_path


def current_common(root, output):
    """Data-only namespace for existing table/style functions; no training imports."""
    import numpy as np
    profiles = read(output / "publication_data/budget_resource_profiles.json")
    names = read(output / "metadata/architecture_keys.json")
    if not isinstance(names, dict) or not all(isinstance(v, str) for v in names.values()):
        raise ValueError("architecture_keys.json must map string architecture IDs to arch_key strings")
    profile = {}
    for h, rows in profiles.items():
        for i, row in rows.items():
            parameters, operations = row["parameters"], row["operations"]
            if parameters != int(parameters) or operations != int(operations):
                raise ValueError("Architecture resource counts must be integers; do not round them")
            profile[int(h), int(i)] = (int(parameters), int(operations))
    bank = read(output / "screening/B_bank.json")["retained"]
    if any(str(i) not in names or (1, i) not in profile or (4, i) not in profile for i in bank):
        raise ValueError("Bank architecture metadata incomplete")
    cases = read(root / "code/protocol/B/cases.json")["cases"]
    module = ModuleType("common")
    values = dict(OUT=output, CODE=root / "code", PACKAGE=root, Path=Path,
                  read=read, write=write, json=json, np=np, PROFILE=profile,
                  rt=SimpleNamespace(ARCH={int(i): SimpleNamespace(arch_key=key) for i, key in names.items()}))
    def stage_cases(stage):
        if stage != "B":
            raise ValueError("Plot-only namespace exposes B-case metadata only")
        return cases
    values["cases"] = stage_cases
    module.__dict__.update(values)
    module.__all__ = list(values)
    return module


def bitbrains(root, output):
    module = load("current_bitbrains", root / "paper_figures/src/bitbrains/plot_bitbrains.py")
    for key, value in list(vars(module).items()):
        if key.startswith("SRC_") and isinstance(value, Path):
            setattr(module, key, output / "publication_data" / value.name)
    return module


def manuscript(root, output):
    from matplotlib import font_manager
    for font in sorted((root / "paper_figures/fonts/liberation").glob("*.ttf")):
        font_manager.fontManager.addfont(str(font))
    path = root / "paper_figures/src/manuscript/plot_figures.py"
    module = load("current_manuscript", path)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    styles = [node for node in ast.walk(tree) if isinstance(node, ast.Expr)
              and isinstance(node.value, ast.Call)
              and ast.unparse(node.value.func) == "mpl.rcParams.update"]
    if len(styles) != 1:
        raise ValueError("Expected the original single manuscript style definition")
    exec(compile(ast.Module(body=styles, type_ignores=[]), str(path), "exec"), module.__dict__)
    def records(name):
        with (output / "publication_data" / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    module.read_records = records
    return module


def prepare_plot_data(root, output):
    import pandas as pd
    data = output / "publication_data"
    class CurrentData:
        def open(self, name):
            path = (data / Path(name).name).resolve()
            if path.parent != data:
                raise ValueError(name)
            return path.open("rb")
    reader = CurrentData()
    extraction = load("current_extract", root / "paper_figures/src/manuscript/extract_values.py")
    extraction.medium_errors(reader).to_csv(data / "medium_errors_x1000.csv", index=False)
    extraction.risk_estimates(reader).to_csv(data / "normalized_risk.csv", index=False)
    pairs = load("current_pairs", root / "paper_figures/src/manuscript/collect_adaptation_pairs.py")
    azure = pairs.collect(reader, "deployment_events_720.csv.gz", "stage", "azure", "VM", "Azure", 30)
    ufcg = pairs.collect(reader, "external_deployments.csv.gz", "cohort", "ufcg", "project", "UFCG", 12)
    pd.concat([azure, ufcg], ignore_index=True).to_csv(data / "adaptation_pairs.csv", index=False)


def vector_fig8(module, output):
    """Only toggle rasterization on the original 3D surface; retain all artists."""
    import numpy as np
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    original = module.save_pdf
    def surface_state(artist):
        state = dict(cmap=artist.cmap.name, clim=list(artist.get_clim()), alpha=artist.get_alpha(),
                     linewidths=artist.get_linewidths().tolist(), zorder=artist.get_zorder())
        for name in ("_vec", "_facecolor3d", "_edgecolor3d", "_A"):
            value = getattr(artist, name, None)
            if value is not None:
                array = np.asarray(value)
                state[name] = dict(shape=list(array.shape), dtype=str(array.dtype),
                                   sha256=hashlib.sha256(array.tobytes()).hexdigest())
        return state
    def save(fig, destination, stem, **kwargs):
        if stem != "fig8_budget_feasibility":
            raise ValueError(stem)
        surfaces = [artist for ax in fig.axes for artist in ax.collections
                    if isinstance(artist, Poly3DCollection)]
        if len(surfaces) != 1:
            raise ValueError("Unexpected Fig. 8 surface artist count")
        before = surface_state(surfaces[0])
        old_flag = surfaces[0].get_rasterized()
        surfaces[0].set_rasterized(False)
        after = surface_state(surfaces[0])
        if before != after:
            raise ValueError("Numerical surface state changed during vector adaptation")
        write(output / "audit/fig8_vector_adapter.json", dict(
            status="RASTERIZATION_ONLY", before_rasterized=old_flag, after_rasterized=False,
            surface_state_before=before, surface_state_after=after,
            numerical_surface_unchanged=True, panel_b_modified=False,
            note="Original mesh, color mapping, axes, labels, font sizes and layout retained; visual review remains required."))
        original(fig, destination, stem, **kwargs)
    module.save_pdf = save
    module.build_fig8_budget_feasibility(output / "figures")


def render_worker(root, output, kind):
    figure = output / "figures"
    if kind == "prepare":
        prepare_plot_data(root, output)
    elif kind == "5":
        manuscript(root, output).main_comparison(figure)
    elif kind == "6":
        adapter = load("current_fig6", root / "src/plot_fig6_readability.py")
        adapter.load_source = lambda: bitbrains(root, output)
        canvas, receipt = adapter.make_figure()
        canvas.savefig(figure / "fig6_paired_reliability.pdf", metadata={"CreationDate": None, "ModDate": None})
        write(output / "audit/fig6_artist_audit.json", receipt)
    elif kind == "7":
        bitbrains(root, output).build_fig7_forest(figure)
    elif kind == "8":
        vector_fig8(bitbrains(root, output), output)
    elif kind == "9":
        module = manuscript(root, output)
        module.bitbrains_ablation(figure, module.get_risk())
    elif kind == "10":
        from matplotlib import font_manager
        for font in sorted((root / "paper_figures/fonts/liberation").glob("*.ttf")):
            font_manager.fontManager.addfont(str(font))
        module = load("current_external", root / "paper_figures/src/manuscript/plot_adaptation_pairs.py")
        module.HERE = output / "publication_data"
        module.render_adaptation_figure(figure / "fig10_external_adaptation.pdf")
    elif kind == "S3":
        common = current_common(root, output)
        style = load("current_latency_style", root / "code/full_retraining/latency_style.py")
        module = load("current_latency", root / "code/full_retraining/latency_figure.py",
                      {"common": common, "latency_style": style})
        module.hardware()
    elif kind == "tables":
        module = load("current_tables", root / "code/plotting/generate_paper_assets.py")
        for key, value in list(vars(module).items()):
            if key.startswith("SRC_") and isinstance(value, Path):
                setattr(module, key, output / "publication_data" / value.name)
        module.OUT_ROOT = output / "paper"
        module.OUT_DATA = output / "audit/table_audit"
        module.TAB_DIRS = [output / "tables"]
        module.FIG_DIRS = [figure]
        original = module.write_table_all
        def write_current_table(name, content):
            if name == "table4_feasibility_cost.tex":
                previous = "Isolated single-center onboarding cost and deployed inference latency measured on a dedicated Tesla V100S-32GB GPU and single-thread CPU"
                if content.count(previous) != 1:
                    raise ValueError("Original timing caption changed; review the display adapter")
                content = content.replace(previous, "Remeasured single-center onboarding segments and deployed inference latency on the current Tesla V100S-32GB GPU and single-thread CPU. Exclusive GPU ownership is not claimed")
            original(name, content)
        module.write_table_all = write_current_table
        module.build_tables()
        common = current_common(root, output)
        for name, function in (("supp_tables", "sensitivity_tables"),
                               ("screen_tables", "render"), ("coupling_tables", "render")):
            item = load("current_" + name, root / "code/full_retraining" / (name + ".py"), {"common": common})
            getattr(item, function)()
    else:
        raise ValueError(kind)


def verify_outputs(output):
    import fitz
    if {path.name for path in (output / "figures").glob("*.pdf")} != set(FIGURES):
        raise ValueError("Expected exactly seven experimental PDFs")
    if {path.name for path in (output / "tables").glob("*.tex")} != set(TABLES):
        raise ValueError("Expected exactly sixteen table/text inputs")
    properties = []
    for name in FIGURES:
        path = output / "figures" / name
        with fitz.open(path) as doc:
            if len(doc) != 1:
                raise ValueError("Expected single-page figure: " + name)
            page = doc[0]
            width, height = page.rect.width * 25.4 / 72, page.rect.height * 25.4 / 72
            if abs(width - 164) > .02 or page.get_images(full=True):
                raise ValueError("Figure width/vector requirement failed: " + name)
            page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(output / "figures" / (path.stem + "_preview.png"))
            properties.append(dict(file=name, sha256=sha(path), width_mm=width, height_mm=height,
                                   image_objects=0, text=page.get_text()))
    write(output / "audit/pdf_properties.json", dict(status="GENERATED_REQUIRES_VISUAL_REVIEW", figures=properties))
    return properties


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", "--package-root", dest="root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Adopted current baseline's data directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; existing output is never overwritten")
    parser.add_argument("--validation-only", action="store_true", help="Allow an unadopted hashed fixture for adapter validation; never claim formal current replay")
    parser.add_argument("--check-inputs-only", action="store_true", help="Verify required baseline/source bytes without rendering or creating output")
    parser.add_argument("--worker", choices=("prepare", "5", "6", "7", "8", "9", "10", "S3", "tables"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, data, output = args.root.resolve(), args.data_dir.resolve(), args.output_dir.resolve()
    protected = (data.parent, root / "work/full_retraining", root / "work/training")
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected):
        raise ValueError("Output must be separate from baseline and training trees")
    receipt = validate_inputs(root, data, validation_only=args.validation_only)
    if args.check_inputs_only:
        print(json.dumps(receipt, indent=2)); return
    session_path = output / "audit/render_session.json"
    if args.worker:
        if (output / "CURRENT_RENDER_RECEIPT.json").exists():
            raise ValueError("A completed replay output cannot be reused or overwritten")
        session = read(session_path)
        if session["input_verification"] != receipt or session["root"] != str(root):
            raise ValueError("Worker inputs/context changed")
    else:
        output.mkdir(parents=True, exist_ok=False)
    os.environ["MPLCONFIGDIR"] = str(output / "mplconfig")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    protect_writes(output)
    if args.worker:
        render_worker(root, output, args.worker)
        return
    for name in ("audit", "figures", "tables", "publication_data", "mplconfig"):
        (output / name).mkdir()
    write(session_path, dict(root=str(root), started=time.time(), input_verification=receipt,
                             training=False, historical_results_relabelled=False))
    copied = []
    for row in receipt["inputs"]:
        relative = row["path"]
        target = output / ("publication_data/" + Path(relative).name if relative.startswith("data/") else relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(data.parent / relative, target)
        if sha(target) != row["sha256"]:
            raise ValueError("Working copy checksum mismatch")
        copied.append(dict(path=target.relative_to(output).as_posix(), sha256=row["sha256"]))
    commands = []
    for kind in ("prepare", "5", "6", "7", "8", "9", "10", "S3", "tables"):
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--root", str(root),
                   "--data-dir", str(data), "--output-dir", str(output), "--worker", kind]
        if args.validation_only:
            command.append("--validation-only")
        started = time.time()
        with (output / "audit" / ("render_" + kind + ".log")).open("x", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        commands.append(dict(kind=kind, command=command, returncode=result.returncode,
                             started=started, ended=time.time()))
        write(output / "audit/commands.json", commands)
        if result.returncode:
            raise RuntimeError("Rendering failed; preserved log: render_" + kind + ".log")
    properties = verify_outputs(output)
    after = validate_inputs(root, data, validation_only=args.validation_only)
    if after != receipt:
        raise ValueError("Original baseline/source bytes changed during rendering")
    for row in copied:
        if sha(output / row["path"]) != row["sha256"]:
            raise ValueError("Input working copy mutated: " + row["path"])
    # Existing supplementary functions require OUT/publication_data. Expose one
    # final data directory after all workers finish; do not retain duplicate trees.
    (output / "publication_data").rename(output / "data")
    for row in copied:
        if row["path"].startswith("publication_data/"):
            row["path"] = "data/" + row["path"].removeprefix("publication_data/")
    files = [dict(path=path.relative_to(output).as_posix(), size=path.stat().st_size, sha256=sha(path))
             for folder in ("figures", "tables", "data")
             for path in sorted((output / folder).rglob("*")) if path.is_file()]
    write(output / "CURRENT_RENDER_RECEIPT.json", dict(
        status="VALIDATION_RENDER_COMPLETE" if args.validation_only else "CURRENT_BASELINE_RENDER_COMPLETE",
        created_at=time.time(), baseline_id=receipt["baseline_id"], source_run_id=receipt["source_run_id"],
        manifest_sha256=receipt["manifest_sha256"], source_status=receipt["source_status"],
        adapter_sha256=receipt["adapter_sha256"],
        environment=dict(python=sys.version, platform=platform.platform(),
                         packages={name: importlib.metadata.version(name)
                                   for name in ("numpy", "pandas", "matplotlib", "PyMuPDF")}),
        validation_only=args.validation_only, newly_trained=False, reference_pdfs_copied=False,
        figures=len(properties), tables=len(TABLES), original_inputs_unchanged=True,
        figure8_surface_vector_export=True, independent_retraining_claimed=False,
        manual_visual_review="PENDING", copied_numeric_inputs=copied, generated_files=files,
        scope="Replay of adopted numeric results through original publication calculations and plotting functions. No training or new scientific validation."))
    print("CURRENT_RENDER_COMPLETE", output)


if __name__ == "__main__":
    main()
