"""Render the two remaining coupling tables from newly computed risks only."""
from common import OUT
import pandas as pd


def write_table(name, caption, label, columns, header, rows, spacing):
    text = '\n'.join([
        r'\begin{table}[!htbp]', r'\centering', r'\supptablefont',
        r'\setlength{\tabcolsep}{' + spacing + 'pt}',
        r'\caption{' + caption + '}', r'\label{' + label + '}',
        r'\begin{tabular}{' + columns + '}', r'\toprule',
        header + r' \\', r'\midrule', *rows,
        r'\bottomrule', r'\end{tabular}', r'\end{table}', '',
    ])
    destination = OUT / 'tables' / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding='utf-8')


def row(label, values, bold=False, bold_full=False):
    cells = [label] + [f'{v:.4f}' for v in values]
    cells.append(f'{100 * (values[-1] / values[0] - 1):.1f}' + r'\%')
    for i in range(len(cells)):
        if bold or (bold_full and i == len(cells) - 2):
            cells[i] = r'\textbf{' + cells[i] + '}'
    return ' & '.join(cells) + r' \\'


def render():
    matrix = pd.read_csv(OUT / 'publication_data/coupling_matrix_risk.csv').set_index(['selector', 'instantiation'])
    selectors = [('RA', 'Reuse-Aware'), ('ZeroStep', 'Zero-step-Val'),
                 ('MSA', 'Ref-Margin'), ('FullVal', 'Full-Val'), ('NTK', 'NTK-P'),
                 ('Pair', 'Pairwise-KNN'), ('RGMS', 'MSA-DTI Selection')]
    stages = ('StandardFT', 'EarlyAdapt', 'OutputCalib', 'ExternalBypass', 'SPA')
    rows = [row(label, [float(matrix.loc[(s, a), 'dev_risk']) for a in stages],
                bold=s == 'RGMS', bold_full=True) for s, label in selectors]
    write_table('art_table_supp_7x6_coupling.tex',
                'Selection and adaptation coupling across the development cohorts.',
                'tab:supp_coupling', 'l rrrrr r',
                r'Selector & Std.\ FT & EarlyAdapt & Output Calib. & External-Bypass & \textbf{MSA-DTI Full} & Change vs.\ FT',
                rows, '4.2')
    frame = pd.read_csv(OUT / 'publication_data/external_deployments.csv.gz')
    assert len(frame) == 144 and frame.project.nunique() == 12
    assert frame.groupby('project').size().eq(12).all()
    selectors = [('NTKQ', 'NTK-Q'), ('ZeroStep', 'Zero-step-Val'), ('MSA', 'Ref-Margin'),
                 ('FullVal', 'Full-Val'), ('NTKP', 'NTK-P'), ('PairKNN', 'Pairwise-KNN'),
                 ('RGMS', 'MSA-DTI Selection')]
    rows = [row(label, [float(frame[f'{s}__{a}'].mean()) for a in ('StandardFT', 'OutputCalib', 'SPA')],
                bold=s == 'RGMS') for s, label in selectors]
    write_table('art_table_supp_ufcg_selectors.tex',
                'Selection and adaptation coupling on UFCG.', 'tab:supp_ufcg_selectors',
                'l rrr r', r'Selector & Standard FT & Output Calib. & Structure-Preserving Adapt. & Change vs.\ FT',
                rows, '4.5')


if __name__ == '__main__':
    render()
