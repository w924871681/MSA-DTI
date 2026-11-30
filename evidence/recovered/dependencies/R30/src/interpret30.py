from common30 import *
import pandas as pd
r=pd.read_csv(OUT/'tables/interventions.csv');w=pd.read_csv(OUT/'tables/pair_history_weights.csv')
parts=[]
for (state,stage),g in r.groupby(['state','stage']):
    native=g[g.control=='native'].risk.mean();uniform=g[g.control=='uniform_same_amplitude'].risk.mean()
    perm=g[g.control.str.startswith('perm_')].groupby('control').risk.mean()
    parts.append(dict(state=state,stage=stage,native=float(native),uniform=float(uniform),native_gain_over_uniform=float(1-native/uniform),permutation_mean=float(perm.mean()),permutation_worse=int((perm>native).sum()),permutation_better=int((perm<native).sum()),permutation_total=len(perm),permutation_min_change=float(perm.min()-native),permutation_max_change=float(perm.max()-native)))
active=w[(w.state=='selected')&(~w.zero)]
active_summary=active.groupby('stage')[['effective_histories','max_weight']].mean().reset_index().to_dict('records')
write(OUT/'interpretation.json',dict(interventions=parts,active_weight_summary=active_summary,scope='Descriptive aggregation of prespecified completed interventions; no new fitting, target-based settings, or change to acceptance.'))
write(OUT/'delivery_completion.json',dict(remote_pipeline=read(OUT/'pipeline_status.json'),primary_archive=read(ROOT/'delivery_manifest.json'),time=time.time()))
print(json.dumps(dict(interventions=[x for x in parts if x['state']=='selected'],active=active_summary)))

