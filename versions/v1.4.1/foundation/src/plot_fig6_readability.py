"""Improve Figure 6 typography only, using the unchanged frozen source builder.

Run: python -B src/plot_fig6_readability.py [figures]
The frozen builder owns all filtering, joins, point coordinates, display floors,
axis limits and win counts. This adapter only changes existing artist styling.
No training, prediction, normalization or confidence intervals are computed.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import os

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'build/mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load_source():
    path = ROOT / 'paper_figures/src/bitbrains/plot_bitbrains.py'
    spec = importlib.util.spec_from_file_location('frozen_bitbrains', path)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    return source


def snapshot(fig):
    """Capture every numerical artist property before/after styling."""
    return [dict(xscale=ax.get_xscale(), yscale=ax.get_yscale(),
                 xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim()), aspect=ax.get_aspect(),
                 points=[dict(offsets=np.asarray(c.get_offsets()).tolist(), label=c.get_label(),
                              edgecolors=c.get_edgecolors().tolist(), facecolors=c.get_facecolors().tolist(),
                              marker_vertices=c.get_paths()[0].vertices.tolist()) for c in ax.collections],
                 lines=[dict(x=np.asarray(line.get_xdata()).tolist(), y=np.asarray(line.get_ydata()).tolist()) for line in ax.lines],
                 statistics=[text.get_text() for text in ax.texts]) for ax in fig.axes]


def make_figure():
    source = load_source()
    captured = []
    original_save = source.save_pdf
    source.save_pdf = lambda fig, *args, **kwargs: captured.append(fig)
    try:
        source.build_fig6(ROOT / 'figures')
    finally:
        source.save_pdf = original_save
    assert len(captured) == 1
    fig = captured[0]
    before = snapshot(fig)
    width, height = fig.get_size_inches() * 72
    assert np.allclose([width, height], [164 / 25.4 * 72, 222])
    for ax, x in zip(fig.axes, [50, 286]):
        ax.set_position([x / width, 47 / height, 166 / width, 166 / height])
        ax.xaxis.label.set_size(9.5)
        ax.yaxis.label.set_size(9.5)
        ax.xaxis.labelpad = 3
        ax.yaxis.labelpad = 3
        ax.tick_params(axis='both', which='major', labelsize=9.2, pad=2.5)
        ax.tick_params(axis='both', which='minor', length=0)
        for points in ax.collections:
            # Restore full marker outlines near the unchanged log display floor.
            points.set_clip_on(False)
            points.set_sizes([24])
            points.set_linewidths([1.0])
        handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove()
        ax.legend(handles, labels, loc='upper left', frameon=False, fontsize=9.2,
                  handletextpad=.35, borderpad=.15, borderaxespad=.45, labelspacing=.3)
        for label in ax.texts:
            label.set_fontsize(9.2)
            label.set_position((.96, .055))
            label.set_bbox(dict(boxstyle='round,pad=0.22', fc='#EEF6F0', ec=source.FOREST, lw=.5))
    titles = ['(a) MSA-DTI vs. PT-FT', '(b) MSA-DTI vs. Full-Val']
    assert len(fig.texts) == 2
    for title, text, ax in zip(titles, fig.texts, fig.axes):
        text.set_text(title)
        text.set_fontsize(10)
        text.set_position((ax.get_position().x0 + ax.get_position().width / 2, 8.5 / height))
    fig.canvas.draw()
    after = snapshot(fig)
    assert before == after, 'A data/scale/statistic artist changed'
    return fig, dict(status='PASS', before=before, after=after, numerical_artists_exactly_equal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?', default=ROOT / 'figures')
    args = parser.parse_args()
    output = args.output.resolve()
    for protected in [ROOT / 'baseline', ROOT / 'paper_figures']:
        if output.is_relative_to(protected): parser.error('Do not write into frozen input trees.')
    output.mkdir(parents=True, exist_ok=True)
    fig, check = make_figure()
    fig.savefig(output / 'fig6_paired_reliability.pdf', metadata={
        'Title': 'fig6_paired_reliability', 'Creator': 'MSA-DTI Figure 6 readability update',
        'CreationDate': None, 'ModDate': None})
    fig.savefig(output / 'fig6_preview_200dpi.png', dpi=200)
    plt.close(fig)
    (output / 'numerical_artist_comparison.json').write_text(json.dumps(check, indent=2), encoding='utf8')
    print('Saved Figure 6; numerical artists unchanged.')


if __name__ == '__main__': main()
