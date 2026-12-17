"""Compare completed fresh diagnostics to archived results, never used in fitting."""
from common import *
import pandas as pd
DATA=OUT/'publication_data'


def compare():
    result=[]
    jobs=[('A_TASK_RESULTS.csv.gz','A_TASK_RESULTS_fresh.csv.gz',['slug','task_id','method','V_requested'],['MSE','MAE','Worst10','norm_risk','normscale'],6120),
          ('A_SUMMARY.csv','A_SUMMARY_fresh.csv',['task_id','method','comparison','V_requested'],None,98),
          ('B_TASK_RESULTS.csv','B_TASK_RESULTS_fresh.csv',['slug'],None,120),
          ('B_PAIRED_COMPARISONS.csv','B_PAIRED_COMPARISONS_fresh.csv',['comparison'],None,8),
          ('D_UFCG_ROUTING.csv','D_UFCG_ROUTING_fresh.csv',['project','slug','budget'],None,144),
          ('D_UFCG_ROUTING_SUMMARY.csv','D_UFCG_ROUTING_SUMMARY_fresh.csv',['project'],None,1)]
    for reference,fresh,keys,columns,n in jobs:
        oldpath=PACKAGE/'diagnostics/data'/reference
        a=pd.read_csv(oldpath,dtype={'V_requested':str});b=pd.read_csv(DATA/fresh,dtype={'V_requested':str})
        for key in keys:
            a[key]=a[key].fillna('').astype(str);b[key]=b[key].fillna('').astype(str)
        comparison_keys=list(keys);duplicate_rows=[]
        if reference=='A_SUMMARY.csv':
            # The original 98-row summary emits the same A4-vs-SPA comparison
            # twice. Retain both rows; never drop one or relax metric checks.
            expected=('A4','R44 + SPA, recent support','Frozen R44 + SPA, original windows','')
            for frame in (a,b):
                repeated=frame[frame.duplicated(keys,keep=False)]
                assert len(repeated)==2 and {tuple(row) for row in repeated[keys].itertuples(index=False,name=None)}=={expected},(reference,'unexpected duplicate keys')
                assert repeated.nunique(dropna=False).eq(1).all(),(reference,'duplicate rows contain different values')
                frame['_occurrence']=frame.groupby(keys,dropna=False,sort=False).cumcount()
            comparison_keys.append('_occurrence');duplicate_rows=[dict(key=list(expected),occurrences=2)]
        a=a.set_index(comparison_keys).sort_index();b=b.set_index(comparison_keys).sort_index()
        assert a.index.equals(b.index) and not a.index.has_duplicates and len(a)==n,(reference,len(a),len(b))
        if columns is None:columns=[k for k in a.columns.intersection(b.columns) if pd.api.types.is_numeric_dtype(a[k]) or k in ('family','selected_body')]
        assert columns
        fields=[];examples=[]
        for col in columns:
            if col in ('family','selected_body'):
                same=a[col].fillna('').eq(b[col].fillna(''))
                fields.append(dict(column=col,rows=len(same),outside_tolerance=int((~same).sum())))
                for key in a.index[~same][:10]:examples.append(dict(key=list(key) if isinstance(key,tuple) else key,column=col,reference=a.loc[key,col],new=b.loc[key,col]))
                continue
            expected=pd.to_numeric(a[col],errors='coerce');actual=pd.to_numeric(b[col],errors='coerce')
            # A few legacy reference arms retained only MSE. Newly computed
            # MAE/Worst10 there cannot be compared to a missing archived value.
            mask=expected.notna();x=expected[mask].to_numpy(float);y=actual[mask].to_numpy(float)
            close=np.isclose(x,y,rtol=1e-6,atol=1e-11);delta=np.abs(x-y)
            finite=delta[np.isfinite(delta)]
            fields.append(dict(column=col,rows=len(x),reference_missing=int((~mask).sum()),outside_tolerance=int((~close).sum()),max_absolute_difference=float(finite.max()) if len(finite) else None))
            for key in a.index[mask][~close][:10]:
                value=actual.loc[key]
                examples.append(dict(key=list(key) if isinstance(key,tuple) else key,column=col,reference=float(expected.loc[key]),new=float(value) if np.isfinite(value) else None))
        result.append(dict(file=reference,new_file=fresh,reference_sha256=file_hash(oldpath),new_sha256=file_hash(DATA/fresh),rows=n,duplicate_keys_paired_by_occurrence=duplicate_rows,columns=fields,examples=examples,status='PASS' if all(x['outside_tolerance']==0 for x in fields) else 'DIFFERENCES'))
    return result
