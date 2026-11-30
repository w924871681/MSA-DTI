"""Independently check delivered aggregates against audited saved decisions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
r = Path(__file__).resolve().parents[1]
o = r / 'outputs'
t = o / 'tables'
read = lambda p: json.loads(p.read_text())
assert read(o / 'audit.json')['status'] == 'PASS'
bank = [0,6,8,13,27,31,32,35,40,45,46,47,50,54,55,57,58,61,63]
hk = [(1,10),(1,20),(4,10),(4,20)]
budgets = ['tight','medium','loose']
reach = pd.read_csv(t / 'reachability_cases.csv')
checked = 0
for sh, (h,k) in enumerate(hk):
    for stage in ['E','azure']:
        x = read(o / 'reach' / f'{stage}_{sh}.json')
        a = np.load(o / 'reach' / f'{stage}_{sh}.npz')
        for i,slug in enumerate(x['slugs']):
            for b,budget in enumerate(budgets):
                row = reach[(reach.stage==stage)&(reach.slug==slug)&(reach.budget==budget)]
                assert len(row)==1
                row = row.iloc[0]
                for key,col in [('fixed','fixed'),('witness','witness'),('library_oracle','oracle')]:
                    j = x[key]['choices'][i][b]
                    assert int(row[col+'_arch'])==bank[j]
                    metric = 'library_MSE' if col=='oracle' else col+'_MSE'
                    assert abs(float(row[metric])-a['quality'][i,j])<1e-12
                checked += 1
shared = pd.read_csv(t / 'shared_summary.csv')
for row in shared.itertuples():
    xs = [read(o/'shared'/f'{row.pool}_{sh}_{row.start}_{row.optimizer}.json') for sh in range(4)]
    assert sum(x['matches'] for x in xs)==row.matches
    assert abs(np.mean([x['attained']['mean'] for x in xs])-row.shared_MSE)<1e-12
cv = pd.read_csv(t/'input_coverage_cases.csv')
effects = pd.read_csv(t/'input_coverage_contrasts.csv')
for row in effects.itertuples():
    g = cv[cv.family==row.family]
    cells = g.groupby(['VM','coverage','feature']).gain.mean().unstack(['coverage','feature'])
    if row.effect=='input_main':
        value = ((cells['hash','finite']+cells['matched','finite'])-(cells['hash','old']+cells['matched','old'])).mean()/2
    elif row.effect=='coverage_main':
        value = ((cells['matched','old']+cells['matched','finite'])-(cells['hash','old']+cells['hash','finite'])).mean()/2
    else:
        value = (cells['matched','finite']+cells['hash','old']-cells['matched','old']-cells['hash','finite']).mean()
    assert abs(value-row.gain)<1e-12
history = pd.read_csv(t/'historical_pairs.csv')
counts = pd.read_csv(t/'historical_stability_summary.csv')
assert len(history)==counts.configurations.sum()==13680
for row in counts.itertuples():
    sub=history[(history.R23_harmful_pair==row.R23_harmful_pair)&(history.type==row.type)]
    assert len(sub)==row.configurations and sub.VM.nunique()==row.objects
    assert sub.stable_prefix_then_assessment_reversal.sum()==row.assessment_reversals
res = dict(status='PASS',reach_rows=checked,shared_groups=len(shared),
    factorial_effects=len(effects),historical_pairs=len(history),
    scope='saved-decision aggregates, not new experimental validation')
(o/'summary_audit.json').write_text(json.dumps(res,indent=2))
print(json.dumps(res))
