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
        bitbrains(root,output).build_fig8_budget_feasibility(figure)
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
