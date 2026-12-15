"""Post-hoc publication-display review; never changes strict numeric acceptance."""
from common import *
import re
import pandas as pd

NUMBER = re.compile(r'(?<![A-Za-z])[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?')


def numbers(text):
    # Keep the exact printed precision, including signs and trailing zeroes.
    return NUMBER.findall(text.replace('\u2212', '-'))


def table_cells(path):
    text = path.read_text(encoding='utf-8')
    # Include captions and prose-only table inputs as well as tabular rows.
    # Formatting-command numbers can cause conservative review flags, but
    # no visible numerical claim is skipped just because it lacks '&'.
    return numbers('\n'.join(line for line in text.splitlines()
                             if not line.lstrip().startswith('%')))


def main():
    data = OUT / 'publication_data'
    paper = PACKAGE / 'manuscript/latex'
    tables = []
    for path in sorted((OUT / 'tables').glob('*.tex')):
        reference = paper / 'tables' / path.name
        if not reference.is_file():
            tables.append(dict(file=path.name, status='NO_REFERENCE_TABLE'))
            continue
        before, after = table_cells(reference), table_cells(path)
        measured = path.name in ('table4_feasibility_cost.tex','sup_hardware_text.tex')
        tables.append(dict(file=path.name,
            status=('REMEASURED_HARDWARE_TIMING' if measured else
                    'PRINTED_NUMBERS_IDENTICAL' if before == after else 'PRINTED_DIFFERENCES'),
            reference_sha256=file_hash(reference), new_sha256=file_hash(path),
            reference_numbers=before, new_numbers=after,
            note='Current hardware metadata and shared-machine timings are recorded anew; historical hardware equality is not expected.' if measured else ''))

    pairs_old = pd.read_csv(CODE / 'data/pairwise_comparisons.csv').set_index(['group','new','ref']).sort_index()
    pairs_new = pd.read_csv(data / 'pairwise_comparisons.csv').set_index(['group','new','ref']).sort_index()
    assert pairs_old.index.equals(pairs_new.index) and len(pairs_old) == 62
    paired = []
    for key in pairs_old.index:
        a, b = pairs_old.loc[key], pairs_new.loc[key]
        fields = ('gain_pct','ci_lo','ci_hi','dejump_pct','dejump_ci_lo','dejump_ci_hi',
                  'E_gain_pct','azure_gain_pct')
        cell = {name:dict(reference=float(a[name]),new=float(b[name]),
                same_2dp=f'{a[name]:.2f}'==f'{b[name]:.2f}',
                same_3dp=f'{a[name]:.3f}'==f'{b[name]:.3f}') for name in fields}
        intervals = {}
        for prefix in ('','dejump_'):
            low, high = prefix+'ci_lo', prefix+'ci_hi'
            classify = lambda row: 'positive' if row[low]>0 else 'negative' if row[high]<0 else 'includes_zero'
            intervals[prefix or 'ordinary'] = dict(reference=classify(a),new=classify(b),same=classify(a)==classify(b))
        paired.append(dict(key=list(key),fields=cell,intervals=intervals,
                           same_gain_direction=bool(np.sign(a.gain_pct)==np.sign(b.gain_pct)),
                           same_center_counts=bool(a.center_wins==b.center_wins and a.center_losses==b.center_losses)))

    old = pd.read_csv(CODE / 'data/unified_benchmark_summary.csv')
    new = pd.read_csv(data / 'unified_benchmark_summary.csv')
    rankings = [];ranking_coverage=[];matched_rows=0
    for (stage,budget), group in new.groupby(['stage','budget'],sort=True):
        previous=old[(old.stage==stage)&(old.budget==budget)]
        shared=set(previous.method)&set(group.method)
        ref=previous[previous.method.isin(shared)];current=group[group.method.isin(shared)]
        assert len(ref)==len(current)==len(shared)
        matched_rows+=len(shared)
        ranking_coverage.append(dict(stage=stage,budget=budget,matched_methods=sorted(shared),
            historical_only_methods=sorted(set(previous.method)-shared),
            new_separately_reported_methods=sorted(set(group.method)-shared)))
        for metric in ('MSE','MAE','Worst10','CVaR10'):
            ordered = lambda df: df.dropna(subset=[metric]).sort_values([metric,'method']).method.tolist()
            a,b=ordered(ref),ordered(current)
            rankings.append(dict(stage=stage,budget=budget,metric=metric,reference=a,new=b,same=a==b))
    assert matched_rows==126,('Current-paper matched ranking coverage',matched_rows)

    import fitz
    figures=[]
    for path in sorted((OUT/'figures').glob('*.pdf')):
        reference=paper/'figures'/path.name
        assert reference.is_file(),path.name
        with fitz.open(reference) as a,fitz.open(path) as b:
            before=numbers(' '.join(p.get_text(sort=True) for p in a))
            after=numbers(' '.join(p.get_text(sort=True) for p in b))
        measured=path.name=='figS3.pdf'
        figures.append(dict(file=path.name,reference_sha256=file_hash(reference),new_sha256=file_hash(path),
            status='REMEASURED_HARDWARE_TIMING' if measured else 'PRINTED_NUMBERS_IDENTICAL' if before==after else 'PRINTED_DIFFERENCES',
            reference_numbers=before,new_numbers=after))

    unchanged=(all(r['status'] in ('PRINTED_NUMBERS_IDENTICAL','REMEASURED_HARDWARE_TIMING') for r in tables+figures)
        and all(r['same'] for r in rankings)
        and all(r['same_gain_direction'] and r['same_center_counts'] and all(v['same'] for v in r['intervals'].values())
                and all(v['same_2dp'] and v['same_3dp'] for v in r['fields'].values()) for r in paired))
    report=dict(status='DISPLAY_AND_RECORDED_COMPARISONS_UNCHANGED' if unchanged else 'PUBLICATION_REVIEW_REQUIRED',
        time=time.time(),tables=tables,figures=figures,paired=paired,rankings=rankings,ranking_coverage=ranking_coverage,
        strict_numeric_comparison_status=read(OUT/'comparison/published_comparison.json')['status'],
        strict_numeric_tolerances_changed=False,production_results_modified=False,
        note='Printed-value, ranking and interval-sign checks are separate from strict full-precision equality. They are not new independent scientific validation.')
    write(OUT/'comparison/publication_display_review.json',report)
    print(report['status'],dict(tables=len(tables),figures=len(figures),paired=len(paired),rankings=len(rankings)),flush=True)
    if not unchanged:raise SystemExit(2)


if __name__=='__main__':main()
