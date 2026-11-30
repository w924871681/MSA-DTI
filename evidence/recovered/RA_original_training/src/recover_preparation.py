"""Recover the intact matrix written to the last per-case path by a name clash.
No adaptation is repeated; the overwritten single record is inside that matrix.
"""
import sys
sys.dont_write_bytecode=True
import numpy as np
import run as r
c=r.cases('C')[-1];path=r.OUT/'new_C_experience'/c['slug']/'A63.json'
matrix=r.read(path)
assert set(matrix)=={'C','D','E','azure'}
backup=r.OUT/'logs/preparation_matrix_misplaced.json'
assert not backup.exists()
backup.write_bytes(path.read_bytes())
single=matrix['C'][c['slug']]['63']
d=r.prefix('C',c)
with np.load(path.with_suffix('.npz')) as p:
    val=float(np.square(p['validation'].astype(np.float64)-d['yv'].astype(np.float64)).mean())
    assess=float(np.square(p['assessment'].astype(np.float64)-p['assessment_truth'].astype(np.float64)).mean())
assert abs(val-single['validation_mse'])<1e-12
assert abs(assess-single['assessment_mse'])<1e-12
r.write(r.OUT/'historical_experience.json',matrix)
r.write(path,single)
r.write(r.OUT/'logs/preparation_recovery.json',dict(cause='local destination name reused inside C completion loop',
    original_misplaced_sha256=r.file_hash(backup),recovered_matrix_sha256=r.file_hash(r.OUT/'historical_experience.json'),
    single_record=c['slug']+'/A63',validation_error=abs(val-single['validation_mse']),
    assessment_error=abs(assess-single['assessment_mse']),rerun_adaptations=0))
print('Restored matrix and last record; both losses independently verified.',flush=True)
