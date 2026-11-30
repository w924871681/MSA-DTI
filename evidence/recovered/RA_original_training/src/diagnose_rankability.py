"""Check whether fixed nonnegative conditional distances can represent reuse ranks.
Uses only C/D offline experience. This is an algebraic audit, not a new selector.
"""
import json
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parents[1]/'outputs'
read=lambda n:json.loads((r/n).read_bytes())
bank=read('config.json')['bank'];diag=read('ranking_diagnostics.json')
rows=[];summary=[]
for stage in ['C','D']:
    cases=[v for v in diag if v['stage']==stage];tasks=set();pairs=0
    for c in cases:
        y=np.asarray(c['assessment']);zero=np.all(np.asarray(c['overlapping_label_bins_by_model_horizon'])==0,axis=1)
        for b in np.flatnonzero(zero):
            for a in range(len(bank)):
                if y[a] < .8*y[b] and y[b]-y[a]>1e-8:
                    tasks.add(c['slug']);pairs+=1
                    rows.append(dict(stage=stage,slug=c['slug'],H=c['H'],K=c['K'],
                        better_candidate=bank[a],zero_overlap_candidate=bank[b],
                        better_assessment_mse=float(y[a]),zero_overlap_assessment_mse=float(y[b]),
                        better_also_zero=bool(zero[a]),
                        learned_distance_gap=float(c['learned'][a]-c['learned'][b])))
    summary.append(dict(stage=stage,cases=len(cases),cases_with_structural_rank_conflict=len(tasks),
                        directed_pairs_with_20pct_quality_gap=pairs))
result=dict(scope='C/D offline historical adaptation outcomes only; no E/Azure future outcomes',
    assumptions=['all candidate input representatives and weights are shared',
        'one common deterministic encoder at inference',
        'nonnegative weighted RBF MMD and horizon mean',
        'zero-overlap conditional bins are omitted by the original distance'],
    deduction='A zero-overlap candidate has distance equal to the shared marginal term. Every other candidate has distance at least this value. A candidate with better reuse quality cannot be assigned strictly smaller distance, regardless of encoder training; collapse can at most yield ties. Floating-point error can perturb exact ties.',
    margin='At least 20% lower assessment MSE and absolute gap > 1e-8',
    limitations=['This identifies a representational restriction of the migrated scoring family, not every source of final selection error.',
        'Resolving this with a conventional distance change is baseline calibration, not by itself a novel contribution.',
        'Do not generalize the shared-input assumption to every learnware library or the author paper experiments.'],
    summary=summary,pairs=rows)
(r/'rankability_diagnostic.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
