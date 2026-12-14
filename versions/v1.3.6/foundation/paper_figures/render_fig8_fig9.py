"""Render only Figures 8 and 9 from the adjacent frozen inputs.

Usage: python -B paper_figures/render_fig8_fig9.py [build/fig8_fig9]
Each formal function runs in a fresh process, preserving its original rcParams.
"""
from pathlib import Path
import argparse
import ast
import importlib.util
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def load(name, source):
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?', default=ROOT.parent / 'build/fig8_fig9')
    parser.add_argument('--only', choices=['8', '9'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    protected = [ROOT / 'reference', ROOT / 'src', ROOT / 'fonts', ROOT.parent / 'baseline', ROOT.parent / 'review_inputs']
    if any(output.is_relative_to(p.resolve()) for p in protected):
        parser.error('Output must be outside frozen input/reference directories.')
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT.parent / 'build/mplconfig'))
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    if args.only is None:
        for fig in ['8', '9']:
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), str(output), '--only', fig], check=True)
    elif args.only == '8':
        module = load('fig8_source', ROOT / 'src/bitbrains/plot_bitbrains.py')
        module.build_fig8_budget_feasibility(output)
    else:
        from matplotlib import font_manager
        for font in sorted((ROOT / 'fonts/liberation').glob('*.ttf')):
            font_manager.fontManager.addfont(str(font))
        source = ROOT / 'src/manuscript/plot_figures.py'
        module = load('fig9_source', source)
        # Execute ONLY the unchanged original style expression from __main__.
        tree = ast.parse(source.read_text(encoding='utf8'))
        styles = [n for n in ast.walk(tree) if isinstance(n, ast.Expr)
                  and isinstance(n.value, ast.Call)
                  and ast.unparse(n.value.func) == 'mpl.rcParams.update']
        assert len(styles) == 1
        exec(compile(ast.Module(body=styles, type_ignores=[]), str(source), 'exec'), module.__dict__)
        module.bitbrains_ablation(output, module.get_risk())
    print('Rendered', args.only or '8 and 9', 'to', output)


if __name__ == '__main__':
    main()
