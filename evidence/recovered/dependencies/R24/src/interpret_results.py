"""Read-only interpretation of the four frozen probes, executed on the VM."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

r = Path(__file__).resolve().parents[1]
o = r / 'outputs'
t = o / 'tables'
assert json.loads((o / 'complete.json').read_text())['status'] == 'COMPLETE'
read = lambda p: json.loads(p.read_text())
result = {'role': 'descriptive diagnostics, no algorithm or parameter selection'}

reach = pd.read_csv(t / 'reachability_cases.csv')
result['reach'] = []
for stage, g in reach.groupby('stage'):
    wrong = g.fixed_MSE > g.library_MSE + 1e-12
    remaining = g.witness_MSE > g.library_MSE + 1e-12
    result['reach'].append(dict(stage=stage, configurations=len(g),
        initially_nonoptimal=int(wrong.sum()), remaining_nonoptimal=int(remaining.sum()),
        improved=int((g.gain > 1e-12).sum()), worsened=int((g.gain < -1e-12).sum()),
        mean_gain_fraction=float(g.gain.mean() / g.fixed_MSE.mean()),
        attainable_gap_fraction=float(g.gain.sum() / (g.fixed_MSE - g.library_MSE).sum()),
        objects_better=int((g.groupby('VM').gain.mean() > 1e-12).sum())))

repair = pd.read_csv(t / 'R23_harmful_repair.csv')
result['previous_wrong_choices'] = []
for method, g in repair.groupby('previous_method'):
    unique = g.drop_duplicates(['stage', 'slug', 'budget', 'wrong_arch'])
    result['previous_wrong_choices'].append(dict(method=method,
        repeated_configurations=len(g), different_wrong_choices=len(unique),
        better_than_wrong=int(g.better_than_wrong.sum()),
        no_worse_than_fixed=int(g.no_worse_than_original.sum()),
        fixed_itself_corrects=int((g.old_MSE < g.wrong_MSE - 1e-12).sum()),
        interpretation='All errors defined versus fixed NTK have a trivial fixed-coefficient restoration. Joint three-budget witnesses can trade individual budgets; nonrepair in that joint solution is not unreachability.',
        objects=int(g[['stage', 'VM']].drop_duplicates().shape[0])))

shared = pd.read_csv(t / 'shared_fits.csv')
result['shared'] = pd.read_csv(t / 'shared_summary.csv').to_dict('records')
traces = []
for p in sorted((o / 'shared').glob('*.json')):
    x = read(p)
    traces.append(dict(id=x['id'], pool=x['pool'], shard=x['shard'],
        start=x['start'], optimizer=x['optimizer'],
        initial_matches=x['trace'][0]['matches'], selected_matches=x['matches'],
        initial_quality=x['trace'][0]['quality'], selected_quality=x['attained']['mean'],
        lowest_recorded_quality=min(v['quality'] for v in x['trace']),
        role='trace minima are recorded states, not additional saved checkpoints'))
pd.DataFrame(traces).to_csv(t / 'shared_trace_diagnostics.csv', index=False)
result['shared_fit_count'] = len(shared)

cv = pd.read_csv(t / 'input_coverage_cases.csv')
effects = []
for (family, seed), g in cv.groupby(['family', 'seed']):
    pv = g.pivot(index=['VM', 'H', 'K', 'budget'],
        columns=['coverage', 'feature'], values='gain')
    terms = {
        'input_main': .5 * ((pv['hash','finite'] - pv['hash','old']) +
                           (pv['matched','finite'] - pv['matched','old'])),
        'coverage_main': .5 * ((pv['matched','old'] - pv['hash','old']) +
                              (pv['matched','finite'] - pv['hash','finite'])),
        'interaction': ((pv['matched','finite'] - pv['matched','old']) -
                        (pv['hash','finite'] - pv['hash','old']))}
    for name, values in terms.items():
        obj = values.groupby('VM').mean()
        effects.append(dict(family=family, seed=int(seed), effect=name,
            mean=float(obj.mean()), positive=int((obj > 1e-12).sum()),
            negative=int((obj < -1e-12).sum())))
result['effects_by_seed'] = effects
pd.DataFrame(effects).to_csv(t / 'input_coverage_effects_by_seed.csv', index=False)
acceptance = []
overlaps = []
window_counts = []
for sh in range(4):
    x = read(o / f'coverage_{sh}.json')
    for d in x['design']:
        overlaps.append(dict(shard=sh, fold=d['fold'], common_sources=len(
            set(d['source_sets']['hash']) & set(d['source_sets']['matched']))))
    for item in x['fits']:
        f = item['fit']
        acceptance.append(dict(shard=sh, fold=item['fold'], coverage=item['coverage'],
            feature=item['feature'], seed=item['seed'],
            accepted_blocks=sum(v.get('accepted_improvement', False) for v in f['accepted']),
            epoch=f['last_epoch'],
            source_risk_gain=f['initial']['risk']-f['last']['C']['risk']))
    window_counts.extend(v['counts'] for v in read(o / f'historical_windows_{sh}.json'))
pd.DataFrame(acceptance).to_csv(t / 'coverage_acceptance.csv', index=False)
result['source_overlap'] = overlaps
result['window_count_range'] = [int(np.min(window_counts)), int(np.max(window_counts))]

pairs = pd.read_csv(t / 'historical_pairs.csv')
winners = pd.read_csv(t / 'historical_winners.csv')
result['historical'] = dict(pairs=len(pairs),
    types={str(k): int(v) for k,v in pairs.type.value_counts().items()},
    objects_with_reversal=int(pairs[pairs.type=='reversing'].VM.nunique()),
    stable_prefix_later_reversal=int(pairs.stable_prefix_then_assessment_reversal.sum()),
    stable_pairs=int((pairs.type=='stable').sum()),
    winner_cases=len(winners), identical_three_window_winners=int(winners.same_winner.sum()),
    objects_with_changed_winner=int(winners[~winners.same_winner].VM.nunique()))
(o / 'interpretation.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
print(json.dumps(result, ensure_ascii=False), flush=True)
