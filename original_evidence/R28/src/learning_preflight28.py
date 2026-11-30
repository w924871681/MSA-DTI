from learn28 import *

rows=[]
for ca in cases(0,'C'):
    p=OUT/'cases/C'/(ca['slug']+'.json')
    if not p.exists():continue
    rr=read(p)
    rows.append(dict(slug=ca['slug'],VM=ca['VM'],case=ca,stage='C',x=np.array([v['feature'] for v in rr['candidates']]),poly=np.array([v['polynomial'] for v in rr['candidates']]),qpoly=np.array([v['q_polynomial'] for v in rr['candidates']]),scale=rr['scale'],qold=np.array(rr['original_Q_scores'])))
    if len(rows)==4:break
assert len(rows)==4
history=c.hist();y=np.array([[history['C'][r['slug']][str(i)]['assessment_mse'] for i in BANK] for r in rows]);del history
CFG['training']['epochs']=1
records=[]
for kind in CFG['learned_methods']:
    f=fit(0,kind,0,{'lambda':.1,'tau':.01},rows[:2],rows[2:],y[:2],y[2:],'learning_preflight')
    assert len(f['trace'])==2 and np.isfinite(f['trace'][1]['losses']).all()
    records.append(dict(method=kind,parameters=f['parameters'],initial_risk=f['trace'][0]['D']['risk'],one_step_risk=f['trace'][1]['D']['risk'],fit=receipt(Path(f['checkpoint']).with_name(Path(f['checkpoint']).name.replace('.best.pt','.json')))))
write(OUT/'learning_preflight.json',dict(status='PASS',role='four historical fitting objects only; single-epoch wiring check, never used for main selection',records=records));print('R28_LEARNING_PREFLIGHT_PASS',flush=True)
