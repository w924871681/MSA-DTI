from common34 import *

audits=[read(OUT/f'audit_{sh}.json') for sh in range(4)];assert all(a['status']=='PASS' for a in audits)
sources=read(OUT/'source_manifest.json');production=read(OUT/'production_source_manifest.json')
for r in sources+production:assert sha(r['path'])==r['sha256'],r['path']
counts={k:sum(a['counts'][k] for a in audits) for k in audits[0]['counts']};worst={k:max(a['worst'][k] for a in audits) for k in audits[0]['worst']}
write(OUT/'audit.json',dict(status='PASS',counts=counts,worst=worst,old_sources_unchanged=len(sources),production_sources_unchanged=len(production),audits=audits));log('audit_all_pass',counts=counts)
