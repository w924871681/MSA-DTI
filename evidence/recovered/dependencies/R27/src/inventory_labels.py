from context import *
def main():
    out=[];differences=[];hashes={}
    for sh in range(4):
        for stage in ['E','azure']:
            for v in read(R24/'outputs'/f'quality_receipts_{stage}_{sh}.json'):
                p=Path(v['state']).with_suffix('.json');meta=read(p) if p.exists() else {};oldvalue=old.hist()[stage][v['slug']][str(v['arch'])]['validation_mse'];new=meta.get('validation_mse')
                x=dict(stage=stage,slug=v['slug'],arch=v['arch'],state=v['state'],state_sha256=v['state_sha256'],state_receipt=str(p),receipt_sha256=sha(p) if p.exists() else None,historical=oldvalue,receipt_value=new)
                if new is not None:
                    x['difference']=abs(new-oldvalue);x['outside_tolerance']=abs(new-oldvalue)>=1e-6+abs(oldvalue)*1e-4
                    if x['outside_tolerance']:differences.append(x)
                out.append(x)
    write(OUT/'historical_state_label_inventory.json',dict(records=out,differences=differences,count=len(out),different=len(differences),missing_state_validation=sum(x['receipt_value'] is None for x in out),role='Inventory only; no state or original historical label changed'))
    print(json.dumps(dict(count=len(out),different=len(differences),missing=sum(x['receipt_value'] is None for x in out))))
if __name__=='__main__':main()
