from context import *
def main():
    checked=[]
    for name in ['frozen_sources.json','frozen_execution.json']:
        for x in read(R26/'outputs'/name):
            p=Path(x['path'])
            if name=='frozen_execution.json' and p.name=='diagnose.py':p=R26/'outputs/attempt02/diagnose.py'
            assert sha(p)==x['sha256'],str(p);checked.append(dict(path=str(p),sha256=x['sha256']))
    for x in read(R26/'outputs/diagnosis_execution02.json'):
        assert sha(x['path'])==x['sha256'];checked.append(x)
    x=read(R26/'outputs/analysis_execution02.json');assert sha(x['path'])==x['sha256'];checked.append(x)
    prefixes=[]
    for stage in ['E','azure']:
        for ca in old.cases(stage):
            p=BO/'prefixes'/stage/(ca['slug']+'.bin');expected=ca.get('prefix_hash',ca.get('prefix_sha256'));assert sha(p)==expected
            prefixes.append(dict(stage=stage,slug=ca['slug'],path=str(p),sha256=expected))
    write(OUT/'source_integrity.json',dict(status='PASS',previous_frozen_records=len(checked),prefixes=len(prefixes),records=checked,prefix_records=prefixes,scope='Original source code, manifests and target prefixes unchanged; no original baseline edits'))
    print(json.dumps(dict(status='PASS',old_records=len(checked),prefixes=len(prefixes))))
if __name__=='__main__':main()
